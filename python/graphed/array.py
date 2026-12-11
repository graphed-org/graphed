"""The deferred Array proxy (M2 + the awkward op surface added in M3).

An `Array` is a typed handle to one interned node. Operators, field access, indexing, and numpy
ufuncs all record new nodes; repeated identical sub-expressions intern to the same node. The Array
holds no backend data — only a session + node id. Op names recorded here are *canonical* (backend
dispatch keys); they are backend-agnostic strings, so graphed stays free of numpy/awkward.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from itertools import count
from typing import TYPE_CHECKING, Any, SupportsFloat, TypeVar

from .backend import ParamValue
from .errors import DeferredTypeError, GraphedTypeError, MissingFieldError
from .provenance import Provenance, Site, capture

if TYPE_CHECKING:
    from .session import Session

_T = TypeVar("_T")

# numpy ufunc name -> canonical op name (so np.subtract(a, b) and a - b record the same op).
# M11 (dask.array parity P0.2): the FULL single-output ufunc tier. Ufunc application is COMMON to
# both backend idioms (numpy arrays and awkward arrays both accept ufuncs), so it lives here;
# numpy aliases (degrees/rad2deg, divide/true_divide, ...) map to one canonical name so
# hash-consing dedups them.
_UFUNC_TO_OP: dict[str, str] = {
    # arithmetic
    "add": "add",
    "subtract": "sub",
    "multiply": "mul",
    "true_divide": "div",
    "divide": "div",
    "floor_divide": "floordiv",
    "remainder": "mod",
    "power": "power",
    "float_power": "float_power",
    "fmod": "fmod",
    # comparisons
    "greater": "gt",
    "less": "lt",
    "greater_equal": "ge",
    "less_equal": "le",
    "equal": "eq",
    "not_equal": "ne",
    # signs / rounding
    "absolute": "abs",
    "fabs": "fabs",
    "negative": "neg",
    "positive": "pos",
    "sign": "sign",
    "signbit": "signbit",
    "copysign": "copysign",
    "floor": "floor",
    "ceil": "ceil",
    "trunc": "trunc",
    "rint": "rint",
    # exponentials / logs / powers
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log1p": "log1p",
    "log2": "log2",
    "log10": "log10",
    "logaddexp": "logaddexp",
    "logaddexp2": "logaddexp2",
    "sqrt": "sqrt",
    "cbrt": "cbrt",
    "square": "square",
    "reciprocal": "reciprocal",
    # trig / hyperbolic
    "cos": "cos",
    "sin": "sin",
    "tan": "tan",
    "cosh": "cosh",
    "sinh": "sinh",
    "tanh": "tanh",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "arctan2": "arctan2",
    "arcsinh": "arcsinh",
    "arccosh": "arccosh",
    "arctanh": "arctanh",
    "hypot": "hypot",
    "deg2rad": "deg2rad",
    "rad2deg": "rad2deg",
    "degrees": "rad2deg",
    "radians": "deg2rad",
    # extrema
    "maximum": "maximum",
    "minimum": "minimum",
    "fmax": "fmax",
    "fmin": "fmin",
    # floating-point inspection / manipulation
    "isnan": "isnan",
    "isinf": "isinf",
    "isfinite": "isfinite",
    "nextafter": "nextafter",
    "spacing": "spacing",
    "ldexp": "ldexp",
    "heaviside": "heaviside",
    "conjugate": "conj",
    # integer / bitwise
    "gcd": "gcd",
    "lcm": "lcm",
    "bitwise_and": "and",
    "bitwise_or": "or",
    "bitwise_xor": "xor",
    "invert": "invert",
    "left_shift": "lshift",
    "right_shift": "rshift",
    # logical
    "logical_and": "logical_and",
    "logical_or": "logical_or",
    "logical_xor": "logical_xor",
    "logical_not": "logical_not",
}


def _is_full_slice(value: object) -> bool:
    """Whether ``key`` is ``:``, the only axis-0 member a tuple key may carry.

    Checked structurally: an operand's ``__eq__`` would RECORD a comparison instead of answering
    one.
    """
    return isinstance(value, slice) and (value.start, value.stop, value.step) == (None, None, None)


def _refuse_axis0(first: object) -> TypeError:
    if isinstance(first, slice):  # the spelling that does work is two subscripts: a[1:3][:, 0]
        bits = [
            "" if v is None else repr(v) if isinstance(v, EagerRefusals) else str(v)
            for v in (first.start, first.stop, first.step)
        ]
        # `start:stop` always, `:step` only when there is one — rstrip would turn `1::` into `1`,
        # an integer index, which is a different op
        spell = ":".join(bits if first.step is not None else bits[:2])
        return TypeError(
            f"a tuple key must leave the partitioned axis whole; chain it: a[{spell}][:, ...]"
        )
    return TypeError(
        "a tuple key must keep the partitioned axis 0 whole: a[:, inner...], a[..., inner]"
    )


def _is_field(item: object) -> bool:
    return isinstance(item, str) or (
        isinstance(item, list) and bool(item) and all(isinstance(name, str) for name in item)
    )


def split_field(key: object) -> tuple[str | list[str], tuple[object, ...]] | None:
    """Awkward's tuple key as its first field item and the key without it; ``None`` without one.

    A field selection commutes with the slicing members, so ``x[key]`` is ``x[head][rest]``.
    """
    if not isinstance(key, tuple):
        return None
    fields = [i for i, item in enumerate(key) if _is_field(item)]
    if not fields:
        return None
    if any(isinstance(key[i], list) for i in fields[:-1]):
        # awkward applies a later field inside each listed field: not a chain of reads
        raise TypeError(
            f"a field list followed by a field name or field list ({key!r}) is not supported; "
            "read each listed field's path on its own"
        )
    i = fields[0]
    return key[i], key[:i] + key[i + 1 :]


def encode_subscript(key: tuple[object, ...]) -> str:
    """Canonical injective spec for an inner (partition-local) tuple key.

    M13's numpy subscript, widened in M59 to the kinds both array idioms share.

    Members are ``slice``s with int fields, ints, ``None`` (newaxis) and at most one ``Ellipsis``;
    axis 0 must be left whole (``:`` or a leading ``...``), since anything that consumes or
    restructures the partitioned axis inside a tuple is a boundary the MVP does not model.

    Whether a leading ``...`` actually leaves axis 0 whole depends on how deep the receiver is,
    which only a backend knows — see :func:`check_leading_ellipsis`.
    """
    if not key or not (_is_full_slice(key[0]) or key[0] is Ellipsis):
        raise _refuse_axis0(key[0] if key else None)
    parts: list[str] = []
    for elem in key:
        if isinstance(elem, slice):
            bits = []
            for v in (elem.start, elem.stop, elem.step):
                if v is None:
                    bits.append("")
                elif isinstance(v, bool) or not isinstance(v, int):
                    raise TypeError(f"slice fields must be ints, got {v!r}")
                else:
                    bits.append(str(v))
            parts.append(":".join(bits))
        elif elem is None:
            parts.append("N")
        elif elem is Ellipsis:
            if "..." in parts:  # two Ellipses do not name one key
                raise TypeError(f"a tuple key takes at most one Ellipsis, got {key!r}")
            parts.append("...")
        elif not isinstance(elem, bool) and isinstance(elem, int):
            parts.append(str(elem))
        else:
            raise TypeError(f"unsupported tuple-subscript element {elem!r}")
    return ",".join(parts)


def check_leading_ellipsis(key: tuple[object, ...], depth: int) -> None:
    """Check that a leading ``...`` absorbs at least the partitioned axis (M59).

    ``[..., 0]`` leaves axis 0 whole only while the receiver is deeper than the members after the
    Ellipsis: on a flat array the Ellipsis absorbs nothing and the key indexes axis 0. Only the
    receiver knows how deep it is and a Form is opaque to the frontend, so this is a TYPING rule:
    each backend's ``subscript`` rule calls this with its own depth (awkward: the form's minimum
    list depth; numpy: ``ndim``) and a violation is ill-typed at record time. ``None`` members add
    an axis and address none.
    """
    if not key or key[0] is not Ellipsis:
        return
    inner = sum(1 for member in key[1:] if member is not None)
    if inner >= depth:
        raise TypeError(
            f"a leading ... must absorb the partitioned axis: the {inner} member(s) after it "
            f"address all {depth} of the receiver's axes; leave axis 0 whole (a[:, ...]) or index "
            "it on its own"
        )


def decode_subscript(spec: object) -> tuple[object, ...]:
    """Return the inverse of :func:`encode_subscript`, for the backends that evaluate the key."""
    out: list[object] = []
    for part in str(spec).split(","):
        if part == "N":
            out.append(None)
        elif part == "...":
            out.append(Ellipsis)
        elif ":" in part:
            out.append(slice(*(int(b) if b else None for b in part.split(":"))))
        else:
            out.append(int(part))
    return tuple(out)


def _as_param(value: object) -> ParamValue:
    if isinstance(value, bool | int | str):
        return value
    if not isinstance(value, EagerRefusals):  # whose __float__ and __array__ only refuse
        if isinstance(value, SupportsFloat) and getattr(value, "shape", ()) == ():
            return float(value)  # coerces numpy scalars without importing numpy
        if isinstance(value, list | tuple) or hasattr(value, "__array__"):
            raise DeferredTypeError(
                "operand",
                capture(),
                f"cannot combine a deferred array with an eager {type(value).__name__}: record it "
                "as an input with from_awkward('weights', ak.Array(values)) or "
                "graphed.numpy.from_array, or evaluate the deferred side with "
                "graphed.materialize(x)",
            )
    raise TypeError(f"unsupported scalar operand {value!r}")


def scalar_params(
    value: object, key: str = "scalar", dtype_key: str = "dtype"
) -> dict[str, ParamValue]:
    """Return the params a scalar operand records (M59).

    A value carrying a ``dtype`` — a numpy scalar — keeps BOTH halves of what it imposes on the
    result: the dtype, as a ``str`` param read off the object (the frontend never imports numpy),
    and the exact value. An integer too wide for the store's i64 param travels as text, so
    ``np.uint64(2**64 - 1)`` is neither collapsed to a float nor truncated.

    A backend recording an op with a scalar operand stores these params under its own ``key`` /
    ``dtype_key``, so the scalar's dtype reaches the result as it would eagerly.
    """
    dtype = getattr(value, "dtype", None)
    if dtype is None or getattr(value, "shape", None) != () or not hasattr(value, "item"):
        return {key: _as_param(value)}
    item = value.item()  # a 0-d array-like: guarded above
    if isinstance(item, int) and not isinstance(item, bool) and not -(2**63) <= item < 2**63:
        return {key: str(item), dtype_key: str(dtype)}
    return {key: _as_param(item), dtype_key: str(dtype)}


#: the widest type or source text a repr shows
_REPR_WIDTH = 120


def _clip(text: str) -> str:
    """Cut `text` to the repr's width: a whole event record's type runs to thousands of fields."""
    return text if len(text) <= _REPR_WIDTH else f"{text[: _REPR_WIDTH - 3]}..."


def _source_names(session: Session, nids: Iterable[int]) -> str:
    """Return the names of sources ``nids``, quoted, sorted and comma-separated."""
    return ", ".join(map(repr, sorted(map(session.source_name, nids))))


#: the one rule: nothing evaluates implicitly, and every conversion names the two explicit choices
NEEDS_VALUES = (
    "needs values, and a deferred array has none until it runs: evaluate it with "
    "graphed.materialize(x), or peek with graphed.head(x)"
)
#: attributes an array of any backend or shape refuses by that rule when no field has the name
EAGER_VERBS = frozenset({"compute", "to_list", "tolist", "to_numpy", "show"})


def no_eager_value(
    op: str, advice: str = "", kind: type[GraphedTypeError] = GraphedTypeError
) -> GraphedTypeError:
    """Return the refusal for converting a deferred value to an eager one, at the user's line."""
    return kind(op, capture(), f"{NEEDS_VALUES}{advice}")


def spec_refusal(spec: str, value: str, how: str) -> DeferredTypeError:
    """Return the refusal of format ``spec`` on ``value``, which has no value to format yet."""
    return DeferredTypeError(
        "format(...)",
        capture(),
        f"needs values, and {value} has none until it runs: {how}; the format spec {spec!r} asks "
        "for the calculated value, and without a spec the text describes the deferred one",
    )


class Masker:
    """``x.mask[condition]``: awkward's mask accessor, answered by ``masked(condition)``."""

    __slots__ = ("_masked",)

    def __init__(self, masked: Callable[[Any], Any]) -> None:
        """Answer each subscript with ``masked``."""
        self._masked = masked

    def __getitem__(self, condition: object) -> Any:
        """Return the value masked by ``condition``."""
        return self._masked(condition)


class EagerRefusals:
    """The conversions a deferred value refuses, common to an array and a container of them."""

    __slots__ = ()

    #: what a format spec's refusal names, and how to get a value to format
    _formats_as = (
        "a deferred array",
        "format the value graphed.materialize(x) gives, or peek with graphed.head(x)",
    )

    def __iter__(self) -> Any:
        # int __getitem__ (M13) would otherwise make Array INFINITELY iterable through Python's
        # legacy iteration protocol (a[0], a[1], ... never raises IndexError on a deferred graph)
        """Refuse iteration: a deferred array has no known length."""
        raise no_eager_value("iter(...)", kind=DeferredTypeError)

    def __len__(self) -> int:
        """Refuse a length: a deferred array has none until it runs."""
        advice = (
            "; on an awkward array, the length alone is graphed.materialize(gak.num(x, axis=0))"
        )
        raise no_eager_value("len(...)", advice, DeferredTypeError)

    def __float__(self) -> float:
        """Refuse a Python float: a deferred scalar has no value until it runs."""
        raise no_eager_value("float(...)", kind=DeferredTypeError)

    def __int__(self) -> int:
        """Refuse a Python int: a deferred scalar has no value until it runs."""
        raise no_eager_value("int(...)", kind=DeferredTypeError)

    def __bool__(self) -> bool:
        """Refuse a truth value: a deferred value has none."""
        raise no_eager_value(
            "bool(...)",
            "; to select elementwise, use np.where on a numpy-backed array or ak.where/gak.where "
            "on an awkward-backed one (or &/|/~)",
        )

    def __str__(self) -> str:
        """Describe the deferred value, as its repr does."""
        return repr(self)

    def __format__(self, spec: str) -> str:
        """Describe the deferred value without a spec; refuse a spec, which asks for its value."""
        if spec:
            raise spec_refusal(spec, *self._formats_as)
        return repr(self)

    def __array__(self, dtype: object = None, copy: object = None) -> Any:
        """Refuse an eager numpy value: a deferred value has none."""
        raise no_eager_value(
            "np.asarray(...)", "; a histogram fills deferred with hist.graphed.Hist"
        )


def select(array: Any, mask: Any) -> Any:
    """Record ``array[mask]`` per universe, stamping no handle."""
    if isinstance(array, Array) and isinstance(mask, Array):
        return array.session.record_op("getitem", [array, mask], reduction=_positional(mask))
    from .varied import expand

    return expand(select, (array, mask), {})


def _positional(key: Array) -> bool:
    """Return whether ``key`` picks rows by position, which each chunk would read as its own."""
    positional = getattr(key.session.backend, "positional_key", None)
    return positional is not None and positional(key.session.form(key))


class Deferred(EagerRefusals):
    """The one slot layout of `Array` and `Varied`.

    Shared so `x[field] = varied` can turn an array proxy into a container in place, by
    `__class__` assignment; a slot the class does not use stays unset.
    """

    # M48 adds two frontend-only slots (§2.3e): `_context` is the event-context handle a read was
    # performed through, `_labels` the variation labels flowing into this expression. Both are
    # underscore-prefixed so `__getattr__`'s guard keeps them out of field access, and NEITHER
    # reaches NodeKey params/tokens/hashes — interning and §1.2 stay intact.
    __slots__ = (
        "__weakref__",
        "_context",
        "_labels",
        "_members",
        "_node_id",
        "_rows",
        "_session",
        "_site",
        "_tags",
    )


def take_state(proxy: Deferred, source: Deferred) -> None:
    """Make ``proxy`` the same value as ``source``: its class and its slots, the rest unset."""
    for name in _USED[isinstance(proxy, Array)]:
        delattr(proxy, name)
    proxy.__class__ = type(source)
    _copy_state(source, proxy)


class Array(Deferred):
    """A deferred array: a proxy for one node of a Session's recorded graph."""

    __slots__ = ()

    # let numpy defer to us for ufuncs (np.cos(array), np.hypot(a, b), ...)
    __array_priority__ = 1000.0

    def __init__(self, session: Session, node_id: int) -> None:
        """Wrap node ``node_id`` of ``session``."""
        self._session = session
        self._node_id = node_id
        self._context: object = None
        self._labels: frozenset[str] | None = None
        # a context a row cut put this value in, read only to re-index it there (#280)
        self._rows: object = None
        # the recording this proxy came from: interning shares the node, not the line
        self._site: Site | None = None

    @property
    def node_id(self) -> int:
        """The id of the node this proxy stands for."""
        return self._node_id

    @property
    def session(self) -> Session:
        """The Session this array records into."""
        return self._session

    # ---- elementwise recording -------------------------------------------------
    def _binary(self, op: str, other: object, *, reflected: bool = False) -> Array:
        if getattr(type(other), "_varied_container", False):
            # the container's reflected dunder maps the op per universe (mypy special-cases a
            # NotImplemented return only in the dunders themselves, not in this shared helper)
            return NotImplemented  # type: ignore[no-any-return]
        if isinstance(other, Array):
            inputs = [other, self] if reflected else [self, other]
            return self._session.record_op(op, inputs)
        try:
            scalar = scalar_params(other)
        except DeferredTypeError:  # an eager array: its own reflected dunder cannot answer
            raise
        except TypeError:
            if op in ("eq", "ne"):  # Python's fallback would answer a plain bool
                raise
            return NotImplemented  # type: ignore[no-any-return]
        params: dict[str, ParamValue] = {**scalar, "side": "l" if reflected else "r"}
        return self._session.record_op(op, [self], params)

    def _unary(self, op: str) -> Array:
        return self._session.record_op(op, [self])

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: object, **kwargs: object) -> Any:
        """Record a supported numpy ufunc call over this array as its graph op."""
        if method != "__call__" or kwargs:
            return NotImplemented
        op = _UFUNC_TO_OP.get(getattr(ufunc, "__name__", ""))
        if op is None:
            return NotImplemented
        if len(inputs) == 1:
            return self._unary(op)
        if len(inputs) == 2:
            left, right = inputs
            if left is self:
                return self._binary(op, right)
            return self._binary(op, left, reflected=True)
        return NotImplemented

    # arithmetic
    def __add__(self, other: object) -> Array:
        """Record ``self + other`` as a ``add`` node."""
        return self._binary("add", other)

    def __radd__(self, other: object) -> Array:
        """Record ``other + self`` as a ``add`` node."""
        return self._binary("add", other, reflected=True)

    def __sub__(self, other: object) -> Array:
        """Record ``self - other`` as a ``sub`` node."""
        return self._binary("sub", other)

    def __rsub__(self, other: object) -> Array:
        """Record ``other - self`` as a ``sub`` node."""
        return self._binary("sub", other, reflected=True)

    def __mul__(self, other: object) -> Array:
        """Record ``self * other`` as a ``mul`` node."""
        return self._binary("mul", other)

    def __rmul__(self, other: object) -> Array:
        """Record ``other * self`` as a ``mul`` node."""
        return self._binary("mul", other, reflected=True)

    def __truediv__(self, other: object) -> Array:
        """Record ``self / other`` as a ``div`` node."""
        return self._binary("div", other)

    def __rtruediv__(self, other: object) -> Array:
        """Record ``other / self`` as a ``div`` node."""
        return self._binary("div", other, reflected=True)

    def __pow__(self, other: object) -> Array:
        """Record ``self ** other`` as a ``power`` node."""
        return self._binary("power", other)

    def __rpow__(self, other: object) -> Array:
        """Record ``other ** self`` as a ``power`` node."""
        return self._binary("power", other, reflected=True)

    def __floordiv__(self, other: object) -> Array:
        """Record ``self // other`` as a ``floordiv`` node."""
        return self._binary("floordiv", other)

    def __rfloordiv__(self, other: object) -> Array:
        """Record ``other // self`` as a ``floordiv`` node."""
        return self._binary("floordiv", other, reflected=True)

    def __mod__(self, other: object) -> Array:
        """Record ``self % other`` as a ``mod`` node."""
        return self._binary("mod", other)

    def __rmod__(self, other: object) -> Array:
        """Record ``other % self`` as a ``mod`` node."""
        return self._binary("mod", other, reflected=True)

    def __abs__(self) -> Array:
        """Record ``abs(self)``."""
        return self._unary("abs")

    def __neg__(self) -> Array:
        """Record ``-self``."""
        return self._unary("neg")

    def __pos__(self) -> Array:
        """Record ``+self``."""
        return self._unary("pos")

    # comparisons (deferred -> Array, not bool)
    def __gt__(self, other: object) -> Array:
        """Record ``self > other`` as a ``gt`` node."""
        return self._binary("gt", other)

    def __lt__(self, other: object) -> Array:
        """Record ``self < other`` as a ``lt`` node."""
        return self._binary("lt", other)

    def __ge__(self, other: object) -> Array:
        """Record ``self >= other`` as a ``ge`` node."""
        return self._binary("ge", other)

    def __le__(self, other: object) -> Array:
        """Record ``self <= other`` as a ``le`` node."""
        return self._binary("le", other)

    def __eq__(self, other: object) -> Array:  # type: ignore[override]
        """Record ``self == other`` as a ``eq`` node."""
        return self._binary("eq", other)

    def __ne__(self, other: object) -> Array:  # type: ignore[override]
        """Record ``self != other`` as a ``ne`` node."""
        return self._binary("ne", other)

    __hash__ = None  # type: ignore[assignment]  # deferred __eq__ makes Array unhashable

    # boolean / bitwise combination
    def __and__(self, other: object) -> Array:
        """Record ``self & other`` as a ``and`` node."""
        return self._binary("and", other)

    def __rand__(self, other: object) -> Array:
        """Record ``other & self`` as a ``and`` node."""
        return self._binary("and", other, reflected=True)

    def __or__(self, other: object) -> Array:
        """Record ``self | other`` as a ``or`` node."""
        return self._binary("or", other)

    def __ror__(self, other: object) -> Array:
        """Record ``other | self`` as a ``or`` node."""
        return self._binary("or", other, reflected=True)

    def __xor__(self, other: object) -> Array:
        """Record ``self ^ other`` as a ``xor`` node."""
        return self._binary("xor", other)

    def __rxor__(self, other: object) -> Array:
        """Record ``other ^ self`` as a ``xor`` node."""
        return self._binary("xor", other, reflected=True)

    def __lshift__(self, other: object) -> Array:
        """Record ``self << other`` as a ``lshift`` node."""
        return self._binary("lshift", other)

    def __rlshift__(self, other: object) -> Array:
        """Record ``other << self`` as a ``lshift`` node."""
        return self._binary("lshift", other, reflected=True)

    def __rshift__(self, other: object) -> Array:
        """Record ``self >> other`` as a ``rshift`` node."""
        return self._binary("rshift", other)

    def __rrshift__(self, other: object) -> Array:
        """Record ``other >> self`` as a ``rshift`` node."""
        return self._binary("rshift", other, reflected=True)

    def __invert__(self) -> Array:
        """Record ``~self``."""
        return self._unary("invert")

    # ---- shared backend-proxy infrastructure (M11/M12, dask.array parity P0/P1) -
    # graphed.Array carries only what is COMMON to the backend idioms. Idiomatic surfaces live on
    # the backend's proxy subclass (graphed.numpy.NumpyArray: .shape/.sum()/__array_function__) or
    # in its function namespace (graphed.awkward.gak — awkward arrays never grow methods). These
    # protected helpers are the infrastructure those surfaces are built from.
    def _form_meta(self, name: str) -> Any:
        """Answer array metadata from the node's form when the backend models it.

        Otherwise fall back to recording a field op, preserving the M3 attribute-access semantics
        for backends whose records may genuinely contain a column of that name.
        """
        form = self._session.form(self)
        if hasattr(form, name):
            return getattr(form, name)
        return self._session.record_op("field", [self], {"field": name})

    def _norm_axis(self, axis: int | None) -> int | None:
        """Resolve a (possibly negative) axis against the form's ndim.

        Only when the backend models it.
        """
        if axis is None:
            return None
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError(f"axis must be an int or None, got {axis!r}")
        if axis < 0:
            ndim = getattr(self._session.form(self), "ndim", None)
            if not isinstance(ndim, int):
                raise TypeError("a negative axis requires a backend form exposing ndim")
            axis += ndim
            if axis < 0:
                raise TypeError(f"axis out of range for a {ndim}-dimensional array")
        return axis

    def _reduction(
        self, kind: str, axis: int | None = None, *, keepdims: bool = False, ddof: int = 0
    ) -> Array:
        """Record one reduction with THE structural rule of M12 (dask.array parity P1.4).

        Reducing over the partitioned axis (``axis`` None or 0) is a stage boundary executed by the
        M7 tree reduction; an inner axis is partition-local and fusible.
        """
        axis = self._norm_axis(axis)
        params: dict[str, ParamValue] = {}
        if axis is not None:
            params["axis"] = axis
        if keepdims:
            params["keepdims"] = True
        if ddof:  # default ddof=0 records nothing, so std(ddof=0) interns with std()
            params["ddof"] = ddof
        return self._session.record_op(kind, [self], params, reduction=axis is None or axis == 0)

    def _scan(self, kind: str, axis: int | None = None) -> Array:
        """Record one cumulative scan; like a reduction, axis None or 0 runs across the chunks."""
        axis = self._norm_axis(axis)
        params: dict[str, ParamValue] = {}
        if axis is not None:
            params["axis"] = axis
        return self._session.record_op(kind, [self], params, reduction=axis is None or axis == 0)

    # ---- structural access -----------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        """Record a field read, or hand back the behavior method the backend names."""
        if name.startswith("_"):
            raise AttributeError(name)
        # M54: a backend that can tell a behavior METHOD from a field or property answers here;
        # a method is handed back as a callable, everything else records `field` as before.
        classify = getattr(self._session.backend, "attribute_kind", None)
        if classify is not None:
            try:
                kind = classify(self._session.form(self), name)
            except AttributeError:
                kind = None
            if kind == "method":
                return BoundMethod(self, name)
            if kind == "introspection":  # answered at record time; nothing is recorded
                backend: Any = self._session.backend  # the optional hook that goes with this kind
                return backend.introspect(self._session.form(self), name)

        try:
            return self._session.record_op("field", [self], {"field": name})
        except GraphedTypeError as err:
            detail = err.detail
            if name in EAGER_VERBS:
                detail = f"{name}(): {NEEDS_VALUES} ({detail})"
            raise MissingFieldError(err.op, err.provenance, detail) from None

    def __getitem__(self, key: object) -> Array:
        """Record a subscript: a mask, a field name, a field list or a tuple key."""
        if isinstance(key, Array) or getattr(type(key), "_varied_container", False):
            from .systematics.handles import cut

            return cut(self, key)  # type: ignore[no-any-return]  # a Varied mask selects PER UNIVERSE
        if isinstance(key, str):
            return self._session.record_op("field", [self], {"field": key})
        # M17: a list of field names selects a RECORD SUBSET — common to both array models
        # (awkward records, numpy structured arrays). Order is part of the selection.
        if isinstance(key, list):
            if not key or not all(isinstance(f, str) for f in key):
                raise TypeError("a field-list selection needs one or more field-name strings")
            return self._session.record_op("fields", [self], {"fields": ",".join(key)})
        # M59: a TUPLE key indexes INNER axes — the key kinds (slice/int/None/Ellipsis) are common
        # to both idioms, so the surface is shared, but only a backend that declares it evaluates
        # the `subscript` op (M13 pins that one which does not still refuses the key). Axis 0 stays
        # whole, so unlike the slice/index below the node is partition-local and fusible;
        # `encode_subscript` refuses every other key before anything is recorded.
        if isinstance(key, tuple) and getattr(self._session.backend, "subscript_keys", False):
            return self._session.record_op("subscript", [self], {"spec": encode_subscript(key)})
        # M13: slices and integer indexing are common to both backend idioms. Both consume or
        # restructure the partitioned axis, so they record BOUNDARY reduction nodes (M12 rule);
        # only the fields the user gave are recorded, so equal slices intern.
        if isinstance(key, slice):
            params: dict[str, ParamValue] = {}
            for name, value in (("start", key.start), ("stop", key.stop), ("step", key.step)):
                if value is None:
                    continue
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"slice fields must be ints, got {value!r}")
                params[name] = value
            return self._session.record_op("slice", [self], params, reduction=True)
        if not isinstance(key, bool) and isinstance(key, int):
            return self._session.record_op("index", [self], {"i": key}, reduction=True)
        raise TypeError(
            f"unsupported index {key!r}; use an Array mask/index, a slice, an int, or a field name"
        )

    # ---- M2 methods (kept) -----------------------------------------------------
    def filter(self, mask: Array) -> Array:
        """Record the selection of this array's rows where ``mask`` is true."""
        if getattr(type(mask), "_varied_container", False):
            from .varied import expand

            return expand(lambda arr, m: arr.filter(m), (self, mask), {})  # type: ignore[no-any-return]  # a Varied in, a Varied out
        return self._session.record_op("filter", [self, mask], reduction=_positional(mask))

    def map(
        self,
        fn: Callable[[object], object],
        *,
        name: str | None = None,
        output_type: object = None,
        partition: bool = False,
    ) -> Array:
        """Record ``fn`` over this array as one opaque External node.

        The callable is opaque to the IR, so the node is flagged as a preservation risk.

        Without ``name=`` two distinct callables that derive one ``__name__`` are told apart by a
        per-Session ordinal. Pass ``name=`` to declare the identity yourself: a rerun of the same
        definition under one name gives the same node, as a notebook cell does, and a callable
        that differs raises :class:`~graphed.GraphedError` (a :class:`~graphed.GraphedWarning`
        when the two cannot be compared).

        ``output_type=`` declares the type of each element of ``fn``'s result (a type string, a
        dtype or a Python type, as the backend accepts); it becomes the recorded form and is part
        of the node's identity. It is a claim, never a cast. Without it, a backend that can trace
        ``fn`` runs it on metadata at this line and records the result's type, which is not part
        of the node's identity; if that fails, a :class:`~graphed.GraphedWarning` says so and the
        backend's default form stands.

        ``partition=True`` calls ``fn`` with ``partition=``, the
        :class:`~graphed.core.Partition` (``uri``, ``tree``, entry range) of the chunk it runs on,
        resolved where its reader can count entries; a sample of the first entries (``head``,
        ``materialize(entries=)``, ``graphed.debug.trace``) hands it the first partition, cut to
        the entries read. It needs ``output_type=``, since recording has
        no partition to trace with, and refuses an array whose rows are not one input chunk's:
        read from several sources, or past a repartition, a join or a reduction.
        """
        return apply(fn, self, name=name, output_type=output_type, partition=partition)

    def reduce(self, kind: str = "sum") -> Array:
        """Record a ``kind`` reduction of this array."""
        return self._session.record_op(kind, [self], reduction=True)

    def repartition(self, *, n: int | None = None, target_bytes: int | None = None) -> Array:
        """Physically rebalance this array's partitions.

        By count (``n``) or by measured size (``target_bytes``). Rebalancing MOVES rows without
        reinterpreting them — a physical, backend-neutral operation (no array idiom) — so it stays
        on ``Array`` (the keyed/join repartition is the neutral module verb
        ``graphed.repartition``, per the factorization rule).
        """
        from .shuffle import repartition as _repartition

        return _repartition(self, n=n, target_bytes=target_bytes)

    def __repr__(self) -> str:
        """Show this array's type and the sources it reads; nothing is recorded.

        With its Session's :attr:`~graphed.Session.preview` on, a line of its first rows follows.
        """
        look = self._session._preview
        return self._type_text() if look is None else look.show(self)

    def _type_text(self) -> str:
        session = self._session
        shown = _source_names(session, session.reachable_sources(self._node_id))
        return f"graphed.Array<{_clip(session.form(self).describe())}, from {_clip(shown)}>"

    def __dir__(self) -> list[str]:
        """List the attributes, with the fields and behaviors the backend names for this form."""
        names = getattr(self._session.backend, "attribute_names", None)
        extra = () if names is None else names(self._session.form(self))
        return dir_with(super().__dir__(), extra)


def dir_with(attributes: Iterable[str], names: Iterable[str]) -> list[str]:
    """Return ``attributes`` with each of ``names`` that ``obj.<name>`` can reach."""
    # `__getattr__` refuses a leading underscore, and `obj.<name>` needs an identifier
    return sorted({*attributes, *(n for n in names if n.isidentifier() and n[0] != "_")})


# ---- the two §2.3e slots, for the systematics layers ---------------------------------------
def handle_of(array: Array) -> object:
    """Return the event-context handle ``array`` was read through, ``None`` when it has none."""
    return array._context


def labels_carried(array: Array) -> frozenset[str] | None:
    """Return the variation labels flowing into ``array``, ``None`` when none do."""
    return array._labels


def attach(array: Array, context: object, labels: frozenset[str] | None) -> Array:
    """Give a freshly built ``array`` its context handle and carried labels; return it."""
    array._context = context
    array._labels = labels
    return array


def add_labels(array: Array, labels: frozenset[str]) -> None:
    """Add ``labels`` to the variation labels ``array`` carries."""
    array._labels = (array._labels or frozenset()) | labels


def apply(
    fn: Callable[..., object],
    *arrays: Array,
    name: str | None = None,
    output_type: object = None,
    partition: bool = False,
) -> Array:
    r"""Record ``fn`` over several deferred arrays as ONE multi-input External node.

    The blockwise/map_blocks analogue. A function over arrays, so it is idiom-neutral (awkward
    style); the numpy-specific signature-aware form is ``graphed.numpy.apply_gufunc``.

    The node carries the backend's ``PayloadDescriptor``: the opaque callable stays a flagged
    preservation risk. With one array this IS ``Array.map`` (interns with it).

    ``name=`` works as for ``Array.map``: a callable that differs under one name raises.

    ``output_type=`` declares the result's element type, and without it the type is inferred,
    as for ``Array.map``. ``partition=True`` hands ``fn`` its chunk's partition, as for
    ``Array.map``.

    >>> import awkward as ak
    >>> import graphed
    >>> from graphed.awkward import from_awkward
    >>> x = from_awkward("x", ak.Array([1.0, 4.0, 9.0]))
    >>> root = graphed.apply(lambda a: a**0.5, x, name="sqrt")
    >>> graphed.materialize(root).tolist()
    [1.0, 2.0, 3.0]

    A per-file constant, read from the path of the file each partition is a chunk of:

    >>> import os, re, tempfile
    >>> from graphed.awkward import from_parquet
    >>> from graphed.core import Partition
    >>> top = tempfile.mkdtemp()
    >>> paths = [os.path.join(top, f"kl_{kl}", "f.parquet") for kl in (1, 5)]
    >>> for path in paths:
    ...     os.makedirs(os.path.dirname(path))
    ...     _ = ak.to_parquet(ak.Array({"x": [0.0, 0.0]}), path)
    >>> events = from_parquet("events", paths)
    >>> def kl(x, *, partition):
    ...     return x + float(re.search(r"kl_(\d+)", partition.uri).group(1))
    >>> per_file = graphed.apply(kl, events.x, name="kl", output_type="float64", partition=True)
    >>> graphed.materialize(per_file, partition=Partition(paths[1], "", 0, 2)).tolist()
    [5.0, 5.0]
    >>> graphed.head(per_file, 1).tolist()
    [1.0]
    """
    from .varied import containers_in, expand

    if containers_in(*arrays):  # §2.3d *expanding*: one External per universe
        return expand(  # type: ignore[no-any-return]  # a Varied in, a Varied out
            lambda *members: apply(
                fn, *members, name=name, output_type=output_type, partition=partition
            ),
            arrays,
            {},
        )
    if not arrays or not all(isinstance(a, Array) for a in arrays):
        raise TypeError("apply needs at least one deferred Array operand")
    session = arrays[0].session
    if any(a.session is not session for a in arrays):
        raise TypeError(
            "apply operands must come from one Session; record them in one (`with "
            "operand.session:` around the later reads)"
        )
    params: dict[str, ParamValue] = {"fn": session._fn_name(fn, name)}
    if partition:
        params["partition"] = True
    return session.record_external("map", fn, list(arrays), params, output_type=output_type)


# ---- M54: behavior methods with arguments ----------------------------------------------------
class BoundMethod:
    """`arr.<name>` when `name` is a behavior METHOD: a callable that records the call.

    It is deliberately not an `Array` — it has no node until it is called — so using it as an
    operand or subscripting it fails at once instead of recording a nonsense `field` op.
    """

    __slots__ = ("_name", "_receiver")

    def __init__(self, receiver: Any, name: str) -> None:
        """Bind behavior method ``name`` to ``receiver``."""
        self._receiver = receiver
        self._name = name

    def __repr__(self) -> str:
        """Show the method name and its receiver: the node for an array, else the container."""
        receiver = self._receiver
        array = isinstance(receiver, Array)
        shown = f"Array(node_id={receiver.node_id})" if array else repr(receiver)
        return f"BoundMethod({self._name!r} of {shown})"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Record the method call, mapped over the label union when an operand is varied."""
        from .varied import containers_in, expand, expand_tuple, narrow

        if containers_in(self._receiver, *args, *kwargs.values()):
            # a `Varied` among the operands maps the call over the label union; the nominal
            # call decides between the single- and the tuple-valued shape (it interns, so the
            # expansion's own nominal call records nothing new)
            def call(receiver: Any, *a: Any, **k: Any) -> Any:
                return getattr(receiver, self._name)(*a, **k)

            nominal = call(
                narrow(self._receiver, "nominal"),
                *(narrow(a, "nominal") for a in args),
                **{key: narrow(value, "nominal") for key, value in kwargs.items()},
            )
            mapper = expand_tuple if isinstance(nominal, tuple) else expand
            return mapper(call, (self._receiver, *args), kwargs)
        return _record_method(self._receiver, self._name, args, kwargs)


def _method_params(
    receiver: Array, name: str, args: tuple[Any, ...], kwargs: dict[str, Any], prov: Provenance
) -> tuple[list[Array], dict[str, ParamValue]]:
    """Return a method call's inputs, the receiver first, and its `method` op params.

    Every `Array` among the arguments joins the input list and stands in the JSON as its input
    index; constants must be JSON-representable so the plan stays IR-canonical (no pickled
    closure).
    """
    inputs: list[Array] = [receiver]

    def refuse(where: str, value: Any) -> GraphedTypeError:
        return GraphedTypeError(
            "method",
            prov,
            f"{name}(): {where} is a {type(value).__name__}; arguments must be recorded graphed "
            "arrays or JSON-representable constants (None, bool, int, finite float, str, and "
            "lists/tuples/dicts of those)",
        )

    def encode(value: Any, where: str) -> Any:
        if isinstance(value, Array):
            inputs.append(value)
            return {"$": len(inputs) - 1}
        if isinstance(value, list | tuple):
            return [encode(item, f"{where}[{i}]") for i, item in enumerate(value)]
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise refuse(where, value)
            # the array-reference and typed-scalar shapes
            if set(value) in (
                {"$"},
                {"$dtype", "v"},
            ):
                raise GraphedTypeError(
                    "method",
                    prov,
                    f"{name}(): {where} is a dict of the reserved shape {sorted(value)}",
                )
            # sorted at every level: nested array inputs join in key order, not spelling order
            return {key: encode(value[key], f"{where}[{key!r}]") for key in sorted(value)}
        if getattr(value, "shape", None) == () and hasattr(value, "item"):
            item = encode(value.item(), where)  # a numpy scalar, refused as its item would be
            dtype = getattr(value, "dtype", None)
            return item if dtype is None else {"$dtype": str(dtype), "v": item}
        if value is None or isinstance(value, bool | int | str):
            return value
        if isinstance(value, float):
            if value != value or value in (float("inf"), float("-inf")):
                raise refuse(where, value)
            return value
        raise refuse(where, value)

    params: dict[str, ParamValue] = {
        "method": name,
        "args": json.dumps([encode(a, f"args[{i}]") for i, a in enumerate(args)], sort_keys=True),
        # keywords are encoded in sorted order so that the input indices, and with them the node,
        # do not depend on the order the call spelled them in
        "kwargs": json.dumps(
            {k: encode(kwargs[k], f"kwargs[{k!r}]") for k in sorted(kwargs)}, sort_keys=True
        ),
    }
    return inputs, params


def _record_method(
    receiver: Array, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Record `receiver.<name>(*args, **kwargs)` as one `method` op per output.

    A refused argument raises before anything is recorded.
    """
    session = receiver._session
    prov = capture()
    inputs, params = _method_params(receiver, name, args, kwargs, prov)
    outputs = getattr(session.backend, "method_outputs", None)
    if outputs is None:
        raise GraphedTypeError(
            "method", prov, f"{name}(): this backend records no behavior methods"
        )
    try:
        forms = [session.form(a) for a in inputs]
        shape = session._memoized("method outputs", forms, params, lambda: outputs(forms, params))
    except Exception as exc:  # the typetracer refused the call -> located at the user's line
        raise GraphedTypeError("method", prov, f"{name}(): {exc}") from exc
    if shape is None:
        return session.record_op("method", inputs, params)
    # M59: the backend answers the result's NESTING (`None` at every array leaf); the call comes
    # back as that same nesting, one node per leaf, numbered depth-first as the backend flattens it
    leaf = count()

    def build(node: object) -> Any:
        if isinstance(node, tuple):
            return tuple(build(item) for item in node)
        return session.record_op("method", inputs, {**params, "index": next(leaf)})

    return build(shape)


#: the slots each kind of proxy sets; the rest of `Deferred`'s stay unset
_USED = {
    True: ("_context", "_labels", "_node_id", "_rows", "_session", "_site"),
    False: ("_context", "_members", "_tags"),
}


def _copy_state(source: Deferred, target: Deferred) -> None:
    for name in _USED[isinstance(source, Array)]:
        setattr(target, name, getattr(source, name))


def detached(value: _T) -> _T:
    """Return a fresh proxy of ``value`` for graphed to keep, ``value`` itself if not a proxy.

    An in-place assignment (``x[field] = ...``) rebinds the object it is made on, so a holder
    keeping the caller's own object would change with it.
    """
    if not isinstance(value, Deferred):
        return value
    fresh = object.__new__(type(value))
    _copy_state(value, fresh)
    return fresh
