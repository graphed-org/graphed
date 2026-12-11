"""AwkwardBackend: typetracer form inference + real-array evaluation (plan M3).

`op_form` runs ops on **typetracer** arrays (metadata only — no event data is read), `eval_stage`
runs the same ops on real arrays. Both go through the single `apply` dispatch in `_ops`.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import re
import threading
import weakref
from collections import ChainMap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, cast, overload

import awkward as ak
import cloudpickle
import numpy as np
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracerArray
from awkward.types._awkward_datashape_parser import LarkError

from graphed import Array, Session
from graphed.aggregate import resolved_backend
from graphed.array import NEEDS_VALUES
from graphed.backend import PYTHON_TYPES, Form
from graphed.core import PayloadDescriptor
from graphed.session import reader
from graphed.shuffle import join_blocks

from . import functions as gak
from . import join, payloads, shuffle
from . import projection as _projection
from ._form_order import ordered_form
from ._ops import _BINARY, _INTROSPECT_EAGER, _ak_own, _listed_names, _no_field, apply
from .array import AwkwardArray


@dataclass(frozen=True)
class _AsRead:
    """Pickles as its array's buffers.

    So the buffers a projected read skipped reload as the same placeholders; ``ak.Array``'s own
    pickling packs the array, which reads them and raises.
    """

    array: ak.Array

    def __reduce__(self) -> tuple[Any, ...]:
        form, length, buffers = ak.to_buffers(self.array)
        # "@"-prefixed attrs are transient, which ak.Array's own pickling drops too
        attrs = {k: v for k, v in self.array.attrs.items() if not k.startswith("@")}
        rebuild = functools.partial(ak.from_buffers, behavior=self.array.behavior, attrs=attrs)
        return rebuild, (ordered_form(form), length, buffers)


def _canonical(behavior: Mapping[Any, Any]) -> dict[Any, Any]:
    """Return ``behavior`` in an order that does not depend on how it was built.

    Awkward's ufunc fallback is first-match, and two keys can match one signature only if they
    differ in nothing but types, so a stable sort that ignores types keeps the order of such keys.
    """

    def overload(item: tuple[Any, Any]) -> list[bytes]:
        key = item[0]
        parts = key if isinstance(key, tuple) else (key,)
        # each part alone: a pickle's memo would make the order depend on shared string objects
        return [b"" if isinstance(part, type) else cloudpickle.dumps(part) for part in parts]

    return dict(sorted(behavior.items(), key=overload))


class _KeyedBehavior(dict[Any, Any]):
    """A backend's behavior, which a task key holds in canonical order.

    Canonicalizing only here keeps a backend's construction, per task on a worker, a copy.
    """

    def _keyed_as(self) -> dict[Any, Any]:
        return _canonical(self)


class _BehaviorByRef(_KeyedBehavior):
    """A backend's behavior that pickles as the import ref its backend was resolved from.

    Its lambdas do not pickle; every array derived from one carrying it keeps this same object.
    """

    def __init__(self, behavior: Mapping[Any, Any], ref: str) -> None:
        super().__init__(behavior)
        self.ref = ref

    def __reduce__(self) -> tuple[Any, ...]:
        return _behavior_from, (self.ref,)


def _behavior_from(ref: str) -> Any:
    return resolved_backend(ref)._behavior


class _BehaviorByValue(dict[Any, Any]):
    """A backend's behavior that pickles as the cloudpickle blob it was loaded from.

    A process loads one object per blob, so every array a plan's tasks return carries one that
    adopts back to it, as with :class:`_BehaviorByRef`.
    """

    def __init__(self, behavior: Mapping[Any, Any], blob: bytes) -> None:
        super().__init__(behavior)
        self.blob = blob

    def _keyed_as(self) -> dict[Any, Any]:
        return dict(self)

    def __reduce__(self) -> tuple[Any, ...]:
        return _behavior_by_value, (self.blob,)


@functools.cache
def _behavior_by_value(blob: bytes) -> _BehaviorByValue:
    return _BehaviorByValue(cloudpickle.loads(blob), blob)


#: each behavior this process shipped, as given, beside what it shipped as
_SHIPPED: list[tuple[list[tuple[Any, Any]], _BehaviorByValue]] = []


def shipped_behavior(behavior: Mapping[Any, Any]) -> _BehaviorByValue:
    """Return ``behavior`` as a plan ships it to workers: by value, lambdas included.

    Each distinct behavior is pickled once per process, however many plans ship it.
    """
    given = list(behavior.items())  # dict equality ignores the order that picks an overload
    for seen, shipped in _SHIPPED:
        if seen == given:
            return shipped
    try:
        blob = cloudpickle.dumps(_canonical(behavior))
    except Exception as err:
        raise TypeError(
            f"this behavior does not pickle to workers ({err}); name it by an import reference: "
            "a plan's backend='module:factory', or to_parquet's behavior='module:attr'"
        ) from err
    shipped = _behavior_by_value(blob)
    _SHIPPED.append((given, shipped))
    return shipped


def _adopt(value: Any, behavior: Mapping[Any, Any] | None) -> Any:
    """Give each array in ``value`` whose behavior merely equals ``behavior`` that object.

    Awkward merges the behaviors of several arrays into a new dict, which loses its pickling.
    """
    if not behavior:
        return value
    if isinstance(value, ak.Array):
        if value.behavior is behavior or value.behavior != behavior:
            return value
        return ak.Array(value.layout, behavior=behavior, attrs=value.attrs)
    if type(value) in (list, tuple):
        return type(value)(_adopt(item, behavior) for item in value)
    if type(value) is dict:
        return {key: _adopt(item, behavior) for key, item in value.items()}
    return value


# Entries hold canonical layouts weakly and are dereferenced on use, so a dead layout's entry never
# matches; a live canonical holds the content whose id is in its key, so that id is not reused.
_CANONICAL: dict[tuple[type, int, np.dtype[Any]], weakref.ref[Any]] = {}
_KEPT: dict[int, weakref.ref[Any]] = {}  # id(canonical) -> it, to skip a sub-layout already shared
_CANONICAL_LOCK = threading.RLock()  # reentrant: `_forget` may run on a thread holding it


_WIDE = 100


def _wide(tt: Any) -> bool:
    """Return whether ``tt``'s outer record has so many fields its structure outcosts inference."""
    layout = tt.layout if isinstance(tt, ak.Array) else None
    while layout is not None and (layout.is_list or layout.is_option or layout.is_indexed):
        layout = layout.content
    return layout is not None and layout.is_record and len(layout.fields) >= _WIDE


def _sharing(result: Any, behavior: Mapping[Any, Any] | None) -> Any:
    """Return a recorded typetracer ``result`` with its indexed sub-layouts shared (#282).

    It carries the backend's ``behavior`` object, when there is one, rather than awkward's merged
    copy per result (#297): `_with_behavior` lays that object over a form's own at every read.
    """
    if not isinstance(result, ak.Array) or result.layout.backend.name != "typetracer":
        return result
    layout = _shared(result.layout)
    behavior = behavior or result.behavior
    if layout is result.layout and behavior is result.behavior:
        return result
    return ak.Array(layout, behavior=behavior, attrs=result._attrs)


def _shared(layout: Any) -> Any:
    """Return ``layout`` with each indexed sub-layout swapped for one recorded over its content.

    An unknown-length index with no report carries no information, so two such indexed layouts of
    one class over one content are interchangeable. ``ak.with_field`` re-wraps every field this
    way, and keeping each copy makes the recorded forms quadratic in the number of fields.
    """
    kept = _KEPT.get(id(layout))
    if kept is not None and kept() is layout:
        return layout
    if layout.is_record or layout.is_union:
        contents = [_shared(content) for content in layout.contents]
        if all(a is b for a, b in zip(contents, layout.contents, strict=True)):
            return layout
        return layout.copy(contents=contents)
    if layout.is_numpy or layout.is_unknown:
        return layout
    content = _shared(layout.content)
    if content is not layout.content:
        layout = layout.copy(content=content)
    if not layout.is_indexed or layout.parameters:
        return layout
    data = layout.index.data
    if not isinstance(data, TypeTracerArray) or data.report is not None:
        return layout
    if data.shape[0] is not unknown_length:
        return layout
    key = (type(layout), id(layout.content), data.dtype)
    with _CANONICAL_LOCK:
        ref = _CANONICAL.get(key)
        canonical = ref() if ref is not None else None
        if canonical is None:
            canonical = layout
            ref = weakref.ref(layout, functools.partial(_forget, key, id(layout)))
            _CANONICAL[key] = _KEPT[id(layout)] = ref
    return canonical


def _forget(key: tuple[type, int, np.dtype[Any]], ident: int, ref: weakref.ref[Any]) -> None:
    with _CANONICAL_LOCK:
        if _CANONICAL.get(key) is ref:
            del _CANONICAL[key]
        if _KEPT.get(ident) is ref:
            del _KEPT[ident]


@dataclass(eq=False)
class AwkwardForm:
    """Opaque form backed by a metadata-only typetracer array (implements graphed.backend.Form)."""

    tt: ak.Array
    #: made by inference, so a wide one is keyed by identity rather than by its costly structure
    inferred: bool = field(default=False, repr=False)

    @cached_property
    def key(self) -> object:
        """Return what an op's inferred form depends on in this form, or ``None`` if not known.

        The form's JSON holds its parameters, record names and regular sizes; the length, a known
        one; the behavior and each attr's value count by identity, and the memo keeps them alive.
        """
        tt = self.tt
        if not isinstance(tt, ak.Array):
            return None
        if self.inferred and _wide(tt):
            return id(self)
        layout = tt.layout
        attrs = tuple(sorted((str(k), id(v)) for k, v in (tt._attrs or {}).items()))
        return (layout.form.to_json(), str(layout.length), id(tt.behavior), attrs)

    def describe(self) -> str:
        """Return the awkward type string of this form."""
        tt_type = getattr(self.tt, "type", None)
        if tt_type is not None:
            return str(tt_type)
        # a whole-array reduction's form is a scalar typetracer, or an option scalar's MaybeNone
        # around one; a behavior property may also hand back a plain Python value
        content = getattr(self.tt, "content", None)
        if content is not None:
            return f"?{AwkwardForm(content).describe()}"
        return str(getattr(self.tt, "dtype", type(self.tt).__name__))

    @property
    def has_rows(self) -> bool:
        """Return whether a row axis is left; a whole-array reduction's scalar has none."""
        return _is_array(self.tt)

    @property
    def ndim(self) -> int:
        """Return the number of dimensions; a scalar has none."""
        return int(getattr(self.tt, "ndim", 0))

    @property
    def is_typetracer(self) -> bool:
        """Return whether this form is backed by a typetracer."""
        return ak.backend(self.tt) == "typetracer"


_BOUNDARY = frozenset(
    {"source", "external", "correction", "onnx", "map", "ak.sum", "ak.any", "ak.all", "ak.count"}
)


_EXTERNAL = frozenset({"map", "correction", "onnx", "external"})


#: a regular size unknown at record time, as `gak.to_regular` records it (the grammar has no `##`),
#: or a quoted name or parameter, whose `##` is text
_UNKNOWN_SIZE = re.compile(r'"(?:[^"\\]|\\.)*"|##(?= \* )')


@functools.cache  # checked once per chunk
def _unknown_size(s: str) -> bool:
    return any(m.group() == "##" for m in _UNKNOWN_SIZE.finditer(s))


@functools.cache  # a declared type is parsed once, not on every checked call
def _type(canonical: str) -> ak.types.Type:
    """Return the awkward type of a canonical ``output_type``.

    A primitive the datashape grammar lacks (``float16`` on awkward 2.14) but awkward's dtype table
    knows is built directly.
    """
    if _unknown_size(canonical):
        return _tracer(canonical).type.content
    try:
        return ak.types.from_datashape(canonical, highlevel=False)
    except LarkError:
        ak.types.numpytype.primitive_to_dtype(canonical)  # TypeError unless a known primitive
        return ak.types.NumpyType(canonical)


def _tracer(canonical: str) -> ak.Array:
    """Return a typetracer of unknown length whose element type is ``canonical``.

    An unknown regular size is built at a size no other in ``canonical`` has, then marked unknown.
    """
    if not _unknown_size(canonical):
        return _typetracer(ak.forms.from_type(_type(canonical)).length_one_array())
    sizes = {int(n) for n in re.findall(r"(\d+) \*", canonical)}
    # the smallest free size: the length-one array holds the product of every size
    stand_in = next(n for n in range(1, len(sizes) + 2) if n not in sizes)
    known = _UNKNOWN_SIZE.sub(
        lambda m: str(stand_in) if m.group() == "##" else m.group(), canonical
    )
    tracer = _tracer(known)

    def unknown(layout: Any, continuation: Callable[[], Any], **_: Any) -> Any:
        if not (layout.is_regular and layout.size == stand_in):
            return None
        return ak.contents.RegularArray(
            continuation().content, ak.typetracer.unknown_length, parameters=layout.parameters
        )

    return ak.transform(unknown, tracer)


#: declares one value per call, not one per row: the prefix the check prints a scalar with
SCALAR = "scalar "


def canonical_output_type(spec: object) -> str:
    """Reduce an ``output_type`` spelling to awkward's type string, a fixpoint.

    The spelling is a datashape string, awkward Type/Form/ArrayType, numpy dtype-like, Python type,
    or an inferred ``AwkwardForm``; refuse what cannot be built. ``"scalar <type>"`` declares a
    function that returns one value of that type, such as ``"scalar string"`` for a Python ``str``.
    """
    if isinstance(spec, str) and spec.startswith(SCALAR):
        return SCALAR + _canonical_string(spec.removeprefix(SCALAR))
    return _canonical_string(spec) if isinstance(spec, str) else _canonical_output_type(spec)


def _value_type(value: object) -> ak.types.Type:
    """Return awkward's type of ``value``; a Python ``str``/``bytes`` is one string, not chars."""
    if isinstance(value, str | bytes):
        return ak.types.ScalarType(_type("string" if isinstance(value, str) else "bytes"))
    return ak.type(value)


def _canonical_output_type(spec: object) -> str:
    try:
        s = PYTHON_TYPES[spec] if isinstance(spec, type) and spec in PYTHON_TYPES else spec
        if isinstance(s, AwkwardForm):
            s = _value_type(s.tt)
        if isinstance(s, ak.forms.Form):
            s = s.type
        if isinstance(s, (ak.types.ArrayType, ak.types.ScalarType)):
            s = s.content
        canonical = str(s) if isinstance(s, ak.types.Type) else None
        if isinstance(s, str):
            with contextlib.suppress(LarkError):  # datashape first: `"byte"` is awkward's byte
                parsed = (
                    _type(s) if _unknown_size(s) else ak.types.from_datashape(s, highlevel=False)
                )
                canonical = str(parsed)
        if canonical is None:
            # length one: a zero-length `U` array raises on the awkward 2.6 floor
            canonical = str(
                ak.from_numpy(np.zeros(1, dtype=np.dtype(cast("Any", s)))).type.content
            )
        rebuilt = _type(canonical)
        # the installed grammar misreads it (2.14: `float16[parameters=`)
        if str(rebuilt) != canonical:
            raise TypeError(f"rebuilds as {str(rebuilt)!r}")
        _tracer(canonical)
    except (LarkError, TypeError, ValueError) as exc:
        raise TypeError(
            f"output_type {spec!r} is neither a type string the installed awkward can parse and "
            "build nor a numpy dtype it represents"
        ) from exc
    return canonical


# a string spelling (``"float64"`` on every apply_correction) is parsed once, not per record
_canonical_string = functools.cache(_canonical_output_type)


def _bare_leaf(layout: Any, **kwargs: Any) -> Any:
    if layout.is_numpy:
        return layout.copy(parameters=None)
    return None


def astype_form(form: AwkwardForm, dtype: object) -> AwkwardForm:
    """Return ``form`` with its leaves replaced by bare leaves of the primitive ``dtype``.

    ``dtype`` is any `canonical_output_type` spelling of one; a scalar stays a scalar. A leaf's
    parameters (NanoAOD's ``typename``) describe the input's values, so the new leaf has none, as
    a computed value has none; list-level parameters (a multidimensional leaf's included) stay, as
    the value keeps them.
    """
    t = _type(canonical_output_type(dtype))
    if not isinstance(t, ak.types.NumpyType) or t.parameters:
        raise TypeError(f"output_dtype {dtype!r} is not a primitive dtype")
    if ak.typetracer.is_unknown_scalar(form.tt):
        return AwkwardForm(ak.typetracer.create_unknown_scalar(np.dtype(t.primitive)))
    cast = ak.values_astype(form.tt, t.primitive)
    return AwkwardForm(ak.transform(_bare_leaf, cast, numpy_to_regular=True))


def broadcast_form(forms: Sequence[AwkwardForm]) -> AwkwardForm:
    """Return the form the array ``forms`` broadcast to.

    Scalars broadcast away; the first form when none is an array. Only the parameters every input
    shares survive (``ak.broadcast_arrays``, then ``ak.transform``).
    """
    arrays = [f for f in forms if isinstance(f.tt, ak.Array)]
    if len(arrays) < 2:
        return (arrays or list(forms))[0]
    broadcast = ak.broadcast_arrays(*(f.tt for f in arrays))
    return AwkwardForm(ak.transform(lambda *_, **__: None, *broadcast)[0])


def declared_form(forms: Sequence[AwkwardForm], canonical: str) -> AwkwardForm:
    """Return the form of an External declared ``canonical``.

    That element type over an array input's length, or a scalar (a record one included) when no
    input is an array.
    """
    if canonical.startswith(SCALAR):
        return _scalar_form(canonical.removeprefix(SCALAR))
    t = _type(canonical)
    if not any(isinstance(f.tt, ak.Array) for f in forms):
        if isinstance(t, ak.types.NumpyType) and not t.parameters:
            return AwkwardForm(ak.typetracer.create_unknown_scalar(np.dtype(t.primitive)))
        raise TypeError(f"output_type {canonical!r} over a scalar input must be a primitive dtype")
    return AwkwardForm(_tracer(canonical))


_EMPTY: dict[str, str | bytes] = {"string": "", "bytes": b""}


def _scalar_form(canonical: str) -> AwkwardForm:
    """Return the form of one value of type ``canonical``: a primitive, a string or bytes."""
    if canonical in _EMPTY:  # no typetracer scalar holds one: the empty value does
        return AwkwardForm(_EMPTY[canonical])
    t = _type(canonical)
    if isinstance(t, ak.types.NumpyType) and not t.parameters:
        return AwkwardForm(ak.typetracer.create_unknown_scalar(np.dtype(t.primitive)))
    raise TypeError(
        f"a scalar output_type is a primitive dtype, string or bytes, not {canonical!r}"
    )


def _fits(value: ak.types.Type, declared: ak.types.Type) -> bool:
    """``value`` is ``declared`` wherever it holds data, for a value awkward cannot compare itself.

    Parameters and record fields match by key and every parameter counts; union members match in
    any order, as awkward compares them.
    ``unknown``, the type of a buffer holding no values (an all-empty list), fits any declared
    type.
    """
    if isinstance(value, ak.types.UnknownType):
        return True
    if type(value) is not type(declared) or value.parameters != declared.parameters:
        return False
    other: Any = declared
    if isinstance(value, ak.types.RecordType):
        mine, theirs = (
            dict(zip(range(len(t.contents)) if t.is_tuple else t.fields, t.contents, strict=True))
            for t in (value, other)
        )
        return (
            value.is_tuple == other.is_tuple
            and mine.keys() == theirs.keys()
            and all(_fits(c, theirs[k]) for k, c in mine.items())
        )
    if isinstance(value, ak.types.UnionType):
        return len(value.contents) == len(other.contents) and _matched(
            value.contents, other.contents
        )
    if (
        isinstance(value, ak.types.RegularType)
        and other.size is not ak.typetracer.unknown_length
        and value.size != other.size
    ):
        return False
    if isinstance(value, (ak.types.ListType, ak.types.RegularType, ak.types.OptionType)):
        return _fits(value.content, other.content)
    return value.is_equal_to(declared, all_parameters=True)


def _matched(values: Sequence[ak.types.Type], declared: Sequence[ak.types.Type]) -> bool:
    """Whether each of ``values`` fits a member of ``declared`` of its own (Kuhn's matching)."""
    owner: dict[int, int] = {}

    def place(i: int, seen: set[int]) -> bool:
        for j, d in enumerate(declared):
            if j not in seen and _fits(values[i], d):
                seen.add(j)
                if j not in owner or place(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return all(place(i, set()) for i in range(len(values)))


def _leaves(t: ak.types.Type) -> list[str]:
    """Return the primitive of every leaf of ``t``.

    An ``unknown`` leaf holds no values and has none.
    """
    if isinstance(t, ak.types.NumpyType):
        return [t.primitive]
    if isinstance(t, (ak.types.RecordType, ak.types.UnionType)):
        return [p for c in t.contents for p in _leaves(c)]
    if isinstance(t, (ak.types.ListType, ak.types.RegularType, ak.types.OptionType)):
        return _leaves(t.content)
    return []


def _holds_unknown(t: ak.types.Type, *, size_zero: bool = False) -> bool:
    """Return whether ``t`` has an ``unknown`` node, by structure: a field may be named so.

    ``size_zero`` counts a regular of size 0 too: a length-zero call cannot tell it from a size
    the data decides.
    """
    if isinstance(t, ak.types.UnknownType):
        return True
    if size_zero and isinstance(t, ak.types.RegularType) and t.size == 0:
        return True
    if isinstance(t, (ak.types.RecordType, ak.types.UnionType)):
        return any(_holds_unknown(c, size_zero=size_zero) for c in t.contents)
    if isinstance(t, (ak.types.ListType, ak.types.RegularType, ak.types.OptionType)):
        return _holds_unknown(t.content, size_zero=size_zero)
    return False


def _is_array(x: object) -> bool:
    """Array-ness at run time: a 0-d ndarray and an `ak.Record` are scalars."""
    # never np.ndim: it converts the value, and a ragged list raises
    return isinstance(x, (ak.Array, list, tuple)) or getattr(x, "ndim", 0) > 0


def check_output_type(
    value: object, inputs: Sequence[object], key: str, declared: str
) -> str | None:
    """``None`` when an External's ``value`` has its declared type, else the value's type string.

    ``output_type`` is the whole element type: the value's type must equal it as awkward compares
    types (option-ness, regular vs var, record names and every parameter included, keys in any
    order), except that ``unknown`` inside an array fits anything. It is an array exactly when an
    input is one; an inferred ``array output_type`` or ``scalar output_type`` states its own.
    ``output_dtype`` is a static leaf dtype: every leaf must have it.
    """
    if declared.startswith(SCALAR):
        key, declared = "scalar output_type", declared.removeprefix(SCALAR)
    try:
        t = _value_type(value)
    except (TypeError, ValueError):  # not array-like at all
        return type(value).__name__
    content = t.content if isinstance(t, (ak.types.ArrayType, ak.types.ScalarType)) else t
    if key == "output_dtype":
        return None if all(p == declared for p in _leaves(content)) else str(content)
    # as `declared_form`: an array when any input is one; value and inputs share the predicate
    scalar = not _is_array(value)
    array = any(map(_is_array, inputs)) if key == "output_type" else key == "array output_type"
    if scalar == array:
        return f"scalar {content}" if scalar else str(t)
    want, any_size = _type(declared), _unknown_size(declared)
    # awkward cannot compare a known size with an unknown one; `_fits` lets that one match any
    if not any_size and content.is_equal_to(want, all_parameters=True):
        return None
    if not scalar and (any_size or _holds_unknown(content)) and _fits(content, want):
        return None
    return str(content)


class AwkwardBackend:
    #: the backend's versioned shuffle-format token (folded into the V2 task ids, §7.2)
    """The awkward backend: typetracer forms at record time, awkward arrays in eval."""

    identity = "graphed-awkward/0"

    #: M59: this backend evaluates the shared inner-axis tuple key (`subscript`)
    subscript_keys = True

    def rows_unaligned(self, op: str, params: Mapping[str, object]) -> bool:
        """Return whether ``op`` may take inputs holding different rows of one chunk."""
        # array counts are as long as the lists they cut, not as the array they cut
        return op == "ak.unflatten"

    def pairs_by_chunk(self, op: str, params: Mapping[str, object]) -> bool:
        """Return whether ``op`` pairs inputs by chunk, so one run over joined chunks errs."""
        # an unflatten's counts join chunk for chunk with the content they cut
        return op != "ak.unflatten" and self.rows_unaligned(op, params)

    def positional_key(self, form: AwkwardForm) -> bool:
        """Return whether a key of ``form`` picks rows by position: a flat key that is no mask."""
        if getattr(form.tt, "ndim", 0) != 1:
            return False
        layout = form.tt.layout
        content = layout.content if layout.is_option or layout.is_indexed else layout
        return not (content.is_numpy and content.dtype == np.bool_)

    def __init__(self, behavior: Mapping[str, object] | None = None) -> None:
        # M18: a registered behavior dict (e.g. vector's) makes behavior PROPERTIES work through
        # plain attribute access — on the typetracer at record time and on real arrays in eval.
        """Use ``behavior``, when given, for behavior properties and methods."""
        self._behavior: dict[Any, Any] | None = (
            behavior
            if isinstance(behavior, _BehaviorByValue)
            else _KeyedBehavior(behavior)
            if behavior
            else None
        )

    def array_type(self) -> type[Array]:
        """Return the awkward-idiom proxy.

        Sessions return ``AwkwardArray``, so ``ak.<fn>`` records ``gak.<fn>``.
        """
        return AwkwardArray

    def op_form(
        self, op: str, inputs: Sequence[Form], params: Mapping[str, object]
    ) -> AwkwardForm:
        # `inputs` is the protocol-wide `Sequence[Form]`, not `Sequence[AwkwardForm]`: narrowing a
        # parameter would make AwkwardBackend structurally incompatible with `Backend`
        # (contravariance), so `Session(AwkwardBackend())` would not type-check. A session only
        # ever feeds a backend the forms that same backend produced.
        """Infer the form ``op`` gives ``inputs`` from their typetracers."""
        forms = cast("Sequence[AwkwardForm]", inputs)
        if op == "exchange":
            # a pure data-movement boundary is identity on the payload form (§3.3a)
            return forms[0]
        if op == "join":
            # M40 (§3.3): flat relational record-merge form; how=left/outer ⇒ missing side
            # option-typed
            return AwkwardForm(
                _sharing(join.join_form([f.tt for f in forms], params), self._behavior)
            )
        if op in _EXTERNAL:
            # an External's value type is not derivable from its inputs: a declared `output_type`
            # is recorded as given, a plugin's `value_form` gives it, a plugin's static leaf
            # `output_dtype` casts the leaves of the inputs' broadcast, and anything else records
            # the first input's form
            declared = params.get("output_type")
            if declared is not None:
                return declared_form(forms, str(declared))
            shaped = params.get("value_form")
            if callable(shaped):
                return AwkwardForm(shaped(params, [f.tt for f in forms]))
            leaf = params.get("output_dtype")
            if leaf is not None:
                return astype_form(broadcast_form(forms), leaf)
            return forms[0]
        operands = [self._with_behavior(f.tt) for f in forms]
        result = apply(op, operands, params, behavior=self._behavior)
        return AwkwardForm(_sharing(result, self._behavior), inferred=True)

    def op_key(
        self, op: str, forms: Sequence[AwkwardForm], params: Mapping[str, object]
    ) -> tuple[object, ...] | None:
        """Return what ``op``'s form over ``forms`` with ``params`` depends on, or ``None``.

        The registries' sizes stand for the behaviors: a registration partway through a recording
        is a new key, while replacing an entry already registered is not supported.
        """
        keys = tuple(f.key for f in forms)
        if None in keys:
            return None
        try:  # a node's identity holds its params as JSON, so its form can depend on no more
            text = json.dumps(params, sort_keys=True)
        except (TypeError, ValueError):
            return None
        return (op, text, keys, len(ak.behavior), len(self._behavior or ()))

    def ordered_operands(self, op: str, inputs: Sequence[Form]) -> bool:
        """Return whether ``op`` over ``inputs`` may resolve to a behavior overload.

        Such an overload (vector's record ``+``) need not be bitwise commutative, so the session
        marks the node and the optimizer keeps its operand order.
        """
        return (
            op in _BINARY
            and len(inputs) == 2
            and any(
                isinstance(f.tt, ak.Array | ak.Record)
                and f.tt.layout.purelist_parameters("__record__", "__list__")
                for f in cast("Sequence[AwkwardForm]", inputs)
            )
        )

    def traced_form(self, fn: Callable[..., object], inputs: Sequence[Form]) -> AwkwardForm | None:
        """Return the form ``fn`` gives ``inputs``.

        Their typetracers' result, else the type of one call on length-zero arrays of their forms,
        raising, from the typetracer's failure, when that gives no array of a known type.
        """
        forms = cast("Sequence[AwkwardForm]", inputs)
        failure: Exception | None = None
        try:
            result = fn(*(self._with_behavior(f.tt) for f in forms))
        except Exception as exc:
            failure = exc
        else:
            traced = isinstance(result, ak.Array) and ak.backend(result) == "typetracer"
            if traced or ak.typetracer.is_unknown_scalar(result):
                return AwkwardForm(_sharing(result, self._behavior))
        if not all(isinstance(f.tt, ak.Array) for f in forms):  # a scalar has no length zero
            if failure is None:
                return None
            raise failure
        try:
            zeros = [
                ak.Array(f.tt.layout.form.length_zero_array(highlevel=False), attrs=f.tt.attrs)
                for f in forms
            ]
        except TypeError as exc:  # a size-0 stand-in would infer a regular size the data lacks
            raise TypeError(
                "an input has no length-zero instance (a regular size unknown at record time, as "
                f"after ak.to_regular): {exc}"
            ) from failure
        try:
            value = fn(*(self._with_behavior(z) for z in zeros))
        except Exception as exc:
            raise exc from failure
        if isinstance(value, str | bytes):  # one value per call: a string or bytes scalar
            return AwkwardForm(value[:0])
        if not isinstance(value, ak.Array):
            raise TypeError(
                f"on length-zero arrays it returns {type(value).__name__}, not an array"
            ) from failure
        if _holds_unknown(value.type.content, size_zero=True):
            raise ValueError(
                f"on length-zero arrays its type is {str(value.type)!r} (an unknown regular size "
                "declares as ##)"
            ) from failure
        layout = value.layout.to_typetracer(forget_length=True)
        return AwkwardForm(
            _sharing(ak.Array(layout, behavior=value.behavior, attrs=value.attrs), self._behavior)
        )

    def eval_stage(
        self, op: str, inputs: Sequence[object], params: Mapping[str, object]
    ) -> object:
        """Evaluate ``op`` over real awkward ``inputs``."""
        if op == "join":  # needs `self` (the shared kernel routes through JoinBackend primitives)
            return self._eval_join(inputs, params)
        return self.adopt(apply(op, inputs, params, behavior=self._behavior))

    # ---- M54: behavior methods with arguments ------------------------------------------------
    canonical_output_type = staticmethod(canonical_output_type)
    check_output_type = staticmethod(check_output_type)

    def attribute_kind(self, form: AwkwardForm, name: str) -> str:
        """Classify `arr.<name>` as a field, method, introspection or property.

        A record FIELD shadows the behavior (as `apply`'s `field` branch resolves it), a behavior
        function is a "method" the frontend hands back as a callable, ak.Array's own descriptors
        (`fields`, `ndim`, ...) are "introspection" answered by `introspect`, and anything else
        that resolves is a "property" recorded as a `field` op. An unresolved name raises
        `AttributeError` saying so, and the frontend still records the `field` op.
        """
        tt = self._with_behavior(form.tt)
        if not isinstance(tt, ak.Array | ak.Record):
            raise AttributeError(_no_field(tt, name))
        if name in tt.fields:
            return "field"
        try:
            static = inspect.getattr_static(tt, name)
        except AttributeError:
            raise AttributeError(_no_field(tt, name)) from None
        # the PROPERTY side is the closed set (a data descriptor or a cached_property is read
        # like a field); anything else that is callable or a descriptor is a method, so a method
        # descriptor the stdlib adds later (partialmethod, singledispatchmethod, ...) still counts
        if hasattr(type(static), "__set__") or isinstance(static, functools.cached_property):
            # ak.Array's own descriptors describe the array, they are not per-element data
            return "introspection" if _ak_own(tt, name) else "property"
        return "method" if callable(static) or hasattr(static, "__get__") else "property"

    def attribute_names(self, form: AwkwardForm) -> set[str]:
        """Return what `arr.<name>` answers beyond the frontend's own: fields, then behaviors."""
        tt = self._with_behavior(form.tt)
        if not isinstance(tt, ak.Array | ak.Record):  # a scalar has neither
            return set()
        return _listed_names(tt)

    def introspect(self, form: AwkwardForm, name: str) -> object:
        """Answer an `introspection` attribute from the record-time typetracer.

        Raise `AttributeError` when the typetracer cannot answer it as the data would.
        """
        if name not in _INTROSPECT_EAGER:
            raise AttributeError(
                f"a deferred graphed array cannot answer {name!r}; materialize the array and read "
                "it there"
            )
        return getattr(form.tt, name)

    def read_fields(self, arrays: Sequence[Array], source_nid: int) -> tuple[str, ...] | None:
        """Narrow a read list :func:`graphed.read_columns` gave up on; ``None`` is every field."""
        return _projection.read_fields(arrays, source_nid)

    def method_outputs(
        self, forms: Sequence[AwkwardForm], params: Mapping[str, object]
    ) -> tuple[object, ...] | None:
        """Run the call on the typetracers BEFORE anything is recorded.

        `None` for one awkward array, and for a tuple of them the same NESTING with `None` at every
        leaf (the shape `metric_table(return_combinations=True)` answers in). Anything else raises.
        """
        inputs = [self._with_behavior(f.tt) for f in forms]
        name = str(params["method"])
        # ak.from_iter sniffs `hasattr(x, "to_list")`, so ak's own conversions refuse at the call
        if _ak_own(inputs[0], name):
            raise TypeError(NEEDS_VALUES)
        return self._output_shape(apply("method", inputs, params, behavior=self._behavior), params)

    def _output_shape(
        self, result: object, params: Mapping[str, object]
    ) -> tuple[object, ...] | None:
        if isinstance(result, ak.Array):
            return None
        if isinstance(result, tuple) and result:
            return tuple(self._output_shape(item, params) for item in result)
        raise TypeError(
            f"{params['method']}() returned {type(result).__name__}, which is not an awkward "
            "array or a tuple of awkward arrays, so it cannot be recorded"
        )

    def worker_factory(self) -> Callable[[], AwkwardBackend]:
        """Return the factory a plan's workers rebuild this backend with, behavior included."""
        if not self._behavior:
            return type(self)
        return functools.partial(type(self), behavior=shipped_behavior(self._behavior))

    def resolved_from(self, ref: str) -> AwkwardBackend:
        """Return this backend as a worker resolved it from the import ``ref``.

        Its behavior, and so every partial carrying it, pickles as ``ref``.
        """
        if self._behavior and not isinstance(self._behavior, _BehaviorByRef):
            self._behavior = _BehaviorByRef(self._behavior, ref)
        return self

    def adopt(self, value: Any) -> Any:
        """Return ``value`` carrying this backend's behavior object.

        ``value`` is an array, or a list, tuple or dict of them; it carries the object wherever it
        carries an equal copy.
        """
        return _adopt(value, self._behavior)

    def capturable(self, chunk: ak.Array) -> _AsRead:
        """Return ``chunk`` in a form that pickles back to the chunk as read.

        It pickles with cloudpickle, as behaviors hold lambdas.
        """
        return _AsRead(chunk)

    def behavior_in_effect(self) -> Mapping[Any, Any]:
        """Return the behavior this backend's arrays resolve names in: its own over ak.behavior."""
        return ChainMap(self._behavior or {}, ak.behavior)

    def _with_behavior(self, tt: Any) -> Any:
        # a new wrapper, never the stored typetracer: record-time behavior code may assign into
        # its `self` or attrs, which would rewrite the Session's form for every later read
        if not isinstance(tt, ak.Array):
            return tt
        return ak.Array(tt.layout, behavior=self._behavior or tt.behavior, attrs=tt.attrs)

    def _eval_join(self, inputs: Sequence[object], params: Mapping[str, object]) -> object:
        left, right = inputs[0], inputs[1]
        on = join.on_from_params(params)
        how = str(params.get("how", "inner"))
        # projection replay: structural merge, no matching/data read
        if ak.backend(left) == "typetracer":
            return join.merge_records(left, right, on=on)
        # gak.join(grouped=True): awkward-only regroup post-op
        if bool(params.get("grouped", False)):
            return join.join_grouped(left, right, on=on, how=how)
        # the shared radix-hash kernel (JoinBackend prims only)
        return join_blocks(self, left, right, on=on, how=how)

    def boundary_ops(self) -> frozenset[str]:
        """Return the op names that end a fused stage."""
        return _BOUNDARY

    def project(self, op: str, used: object, params: Mapping[str, object]) -> object:
        """Return ``used`` unchanged; the module-level ``project`` does the column projection."""
        return used  # M5

    def broadcast_like(self, value: object, factor: object) -> object:
        """Broadcast `factor` to `value`'s jagged structure (the optional systematics seam).

        A rectilinear idiom needs nothing here, which is why the seam is optional and
        `graphed.systematics.broadcast_like` falls back to the identity when a backend omits it.
        """
        return gak.broadcast_arrays(value, factor)[1]

    def with_field(self, record: object, value: object, name: str) -> object:
        """Set field ``name`` of ``record`` to ``value`` (the optional event-context seam)."""
        return gak.with_field(record, value, name)  # type: ignore[arg-type]

    def mask(self, value: object, condition: object, valid_when: bool) -> object:
        """Mask ``value`` by ``condition`` as ``ak.mask`` does (an optional event-context seam)."""
        return gak.mask(value, condition, valid_when=valid_when)  # type: ignore[arg-type]

    def external_payload(self, op: str, params: Mapping[str, object]) -> PayloadDescriptor | None:
        """Return the payload descriptor an External ``op`` carries, if any."""
        if op == "correction":
            return payloads.correctionlib_descriptor(str(params["path"]), str(params["name"]))
        if op == "onnx":
            return payloads.onnx_descriptor(str(params["path"]))
        if op == "map":
            return payloads.opaque_callable_descriptor(str(params["fn"]))
        if op == "external":
            # a generic, user-defined External: the caller supplies a pre-computed *deterministic*
            # content hash (e.g. via a graphed-preserve plugin) — the backend is just the conduit.
            return PayloadDescriptor(
                kind=str(params.get("kind", "external")),
                content_hash=str(params["content_hash"]),
                framework=str(params.get("framework", "")),
                version=str(params.get("version", "")),
                io_schema=str(params.get("io_schema", "")),
                preprocessing_ref=None,
            )
        return None

    # --- ShuffleBackend exchange half (M39 §3.0) — thin delegates to the pure `shuffle` module ---
    def partition(
        self,
        block: Any,
        key_field: str,
        parts: int,
        *,
        salt: int = 0,
        boundaries: object = None,
    ) -> tuple[Any, ...]:
        """Route each row of ``block`` to one of ``parts`` sub-blocks by ``key_field``."""
        return shuffle.partition(block, key_field, parts, salt=salt, boundaries=boundaries)

    def concat(self, blocks: Sequence[Any]) -> Any:
        """Concatenate ``blocks`` row-wise."""
        return shuffle.concat(blocks)

    def slice_rows(self, block: Any, start: int, stop: int) -> Any:
        """Return rows ``[start, stop)`` of ``block`` at event boundaries."""
        return shuffle.slice_rows(block, start, stop)

    def estimated_bytes(self, block_or_form: object) -> int:
        """Estimate the bytes of a block or form."""
        return shuffle.estimated_bytes(block_or_form)

    def to_wire(self, block: Any) -> bytes:
        """Serialize ``block`` deterministically."""
        return shuffle.to_wire(block)

    def from_wire(self, data: bytes) -> Any:
        """Deserialize a block :meth:`to_wire` wrote."""
        return shuffle.from_wire(data)

    # ---- JoinBackend join half (M40 §3.3) — thin delegates to the pure `join` module ----
    def match_indices(
        self, build: Any, probe: Any, *, on: Sequence[str], how: str = "inner"
    ) -> tuple[Any, Any]:
        """Match ``build`` and ``probe`` rows on ``on`` as aligned index arrays."""
        return join.match_indices(build, probe, on=on, how=how)

    def take(self, block: Any, index: Any) -> Any:
        """Gather ``block``'s rows at ``index``; ``-1`` gives a missing row."""
        return join.take(block, index)

    def merge_records(self, left: Any, right: Any, *, on: Sequence[str]) -> Any:
        """Merge two aligned record blocks, keeping the ``on`` fields once."""
        return join.merge_records(left, right, on=on)


def _typetracer(array: ak.Array) -> ak.Array:
    return ak.Array(ak.Array(array).layout.to_typetracer(forget_length=True))


@overload
def from_awkward(session: Session, name: str, array: object, **descriptor: object) -> Any: ...
@overload
def from_awkward(
    name: str, array: object, *, session: Session | None = None, **descriptor: object
) -> Any: ...
@reader(AwkwardBackend)
def from_awkward(
    name: str, array: object, *, session: Session | None = None, **descriptor: object
) -> Any:
    """Create a metadata-only source from an in-memory awkward array.

    It records into ``session``, else the current Session. The form comes from the typetracer;
    the real array is retained only for evaluation.

    >>> import awkward as ak
    >>> import graphed
    >>> from graphed.awkward import from_awkward
    >>> events = from_awkward("events", ak.Array({"MET_pt": [10.0, 55.0, 30.0]}))
    >>> graphed.materialize(events.MET_pt[events.MET_pt > 20.0]).tolist()
    [55.0, 30.0]
    """
    real = array if isinstance(array, ak.Array) else ak.Array(array)
    return cast("Session", session).source(name, form=AwkwardForm(_typetracer(real)), data=real)


# from_parquet moved to io.py (M15): the multi-file, blind-partition specialization of the
# graphed.parquet base; the M3 single-file shape is a special case of it.
