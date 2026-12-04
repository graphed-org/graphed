"""Shared helpers for the ML-framework plugins (M26)."""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import os
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

from ...errors import GraphedTypeError
from ...provenance import capture
from ..errors import PreserveError

if TYPE_CHECKING:
    from ...session import Session


@functools.lru_cache(maxsize=8)
def _read_payload(path: str, mtime_ns: int, size: int) -> bytes:
    return Path(path).read_bytes()


def _payload_bytes(
    payload: bytes | bytearray | memoryview | str | os.PathLike[str], session: Session | None
) -> bytes:
    """Return a payload's bytes; equal contents are one object in ``session``'s nodes.

    Without a session (a call that refuses for want of an Array input) the bytes are returned.
    """
    if isinstance(payload, (bytes, bytearray, memoryview)):  # Booster.save_raw is a bytearray
        data = bytes(payload)
    else:
        stat = os.stat(payload)
        data = _read_payload(os.path.abspath(payload), stat.st_mtime_ns, stat.st_size)
    if session is None:
        return data
    hash(data)  # bytes cache it: the hash scan stays outside the Session's lock
    with session._lock:
        if not session._payloads:
            weakref.finalize(session, _forget, session._payloads).atexit = False
        return session._payloads.setdefault(data, data)


def _forget(payloads: dict[bytes, bytes]) -> None:
    """Drop what the process-wide caches hold of a dead Session's payloads."""
    _FORGOTTEN.append(payloads)
    # a collection can finalize a Session on the thread that holds the memo lock: the holder purges
    if _HASH_MEMO_LOCK.acquire(blocking=False):
        try:
            _purge_forgotten()
        finally:
            _HASH_MEMO_LOCK.release()
    _read_payload.cache_clear()


def _purge_forgotten() -> None:
    """Drop the memo entries of the payloads `_forget` queued; the caller holds the memo lock."""
    while _FORGOTTEN:
        payloads = _FORGOTTEN.pop()
        for key in [k for k in _HASH_MEMO if k[1] in payloads]:
            del _HASH_MEMO[key]


def json_bytes(payload: bytes) -> bytes:
    """Return a JSON payload's bytes, gunzipped when gzipped.

    CMS POGs ship correction sets as .json.gz.
    """
    return gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload


def _canonical_json_hash(domain: bytes, payload: bytes) -> str:
    """sha256 over domain-separated, canonicalized JSON (key order + whitespace = formatting)."""
    return memoized_model_hash(
        domain.decode(), payload, lambda p: _canonical_json_hash_impl(domain, p)
    )


def _canonical_json_hash_impl(domain: bytes, payload: bytes) -> str:
    return canonical_document_hash(domain, parse_json(payload))


def parse_json(payload: bytes) -> Any:
    """Return the document of a JSON or gzipped-JSON payload."""
    try:
        return json.loads(json_bytes(payload).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, OSError, EOFError) as err:
        raise PreserveError(f"payload is not valid JSON ({err})") from err


def canonical_document_hash(domain: bytes, document: Any) -> str:
    """sha256 over domain-separated, canonicalized JSON of a parsed ``document``."""
    canon = json.dumps(document, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(domain + canon.encode("utf-8")).hexdigest()


def _stack_feature_columns(inputs: list[Any]) -> Any:
    """Per-event feature arrays -> one (n_events, n_features) matrix in their common dtype.

    A framework that needs one dtype casts it to the model's own.
    """
    import awkward as ak
    import numpy as np

    return np.stack([np.asarray(ak.to_numpy(ak.Array(i))) for i in inputs], axis=1)


#: the shape of one row of a model's output, ``None`` when its payload does not state it
RowShape = tuple[int, ...] | None


def row_shape(shape: Sequence[object]) -> RowShape:
    """Return the row shape of an output of ``shape``, ``None`` unless every row dim is static."""
    tail = tuple(shape[1:])
    if not shape or not all(isinstance(d, int) for d in tail):
        return None
    return cast("tuple[int, ...]", tail)


def unstated_shape(payload: bytes) -> RowShape:
    """Return ``None``: the row shape of a model whose payload states none."""
    return None


def event_type(shape: RowShape) -> str:
    """Return the type `_as_event_array` gives each event of an output whose rows are ``shape``.

    One value per event where ``shape`` is ``None``.
    """
    return " * ".join([*map(str, () if shape in (None, (1,)) else shape), "float64"])


def model_form_params(shape: RowShape) -> dict[str, object]:
    """Return a model External's ``form_params``: a claim where its shape is stated."""
    return {
        "output_type": event_type(shape),
        "output_dtype": "float64",
        "claim": shape is not None,
    }


def _no_float64(dtype: object) -> PreserveError:
    return PreserveError(f"the model's output is {dtype}, which has no float64 value")


def _as_event_array(out: Any) -> Any:
    """Return a model's (n,) or (n, 1) output as one value per event.

    (n, k, ...) as ``ak.from_numpy`` gives it, regular rows of k. A model with several outputs
    gives its first, as ONNX's ``session.run`` lists them.
    """
    import awkward as ak
    import numpy as np

    if isinstance(out, tuple | list):
        out = out[0]
    if isinstance(out, Mapping | tuple | list):  # "first" has no one meaning for keyed outputs
        raise PreserveError(f"the model's first output is a {type(out).__name__}, not an array")
    if type(out).__module__.startswith("torch"):  # numpy has no bfloat16 or float8: cast first
        if out.is_complex():  # .double() would drop the imaginary part with only a warning
            raise _no_float64(out.dtype)
        try:
            out = out.double()
        except RuntimeError as err:  # quantized, sub-byte and bit dtypes have no cast
            raise _no_float64(out.dtype) from err
    # a tensor's own .numpy(): np.asarray on a Keras EagerTensor warns on every call
    values = np.asarray(out.numpy() if hasattr(out, "numpy") else out)
    if np.iscomplexobj(values):  # float64 would drop the imaginary part
        raise _no_float64(values.dtype)
    values = values.astype("float64", copy=False)
    return ak.from_numpy(values.reshape(-1) if values.shape[1:] == (1,) else values)


def _strip_config_names(obj: Any) -> Any:
    """Drop auto-generated layer ``name`` entries from a keras config: incidental, not content."""
    if isinstance(obj, dict):
        return {k: _strip_config_names(v) for k, v in obj.items() if k != "name"}
    if isinstance(obj, list):
        return [_strip_config_names(v) for v in obj]
    return obj


# ---- M27: variadic call templates ---------------------------------------------------------------
# params["args"] (positional) / params["kwargs"] (keyword) route a node's graph inputs to the
# callee's REAL signature. Entries: "$i" (input slot i), ["$i", "$j"] (a group — for ML plugins,
# stacked into one feature matrix), or — where a plugin allows it — a constant (correctionlib's
# systematic names; "$$x" is the constant "$x"). Stored in the IR as canonical-JSON strings (the
# ParamMap is scalar-typed); accepted here as either the decoded structure or the JSON string.
# Replay obeys the template exactly; an unknown shape is a loud PreserveError, never a guess.

TemplateEntry = tuple[str, Any]  # ("slot", i) | ("group", [i, ...]) | ("const", value)


def _decode_spec(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError as err:
            raise PreserveError(f"call template is not valid JSON: {value!r}") from err
    return value


def _parse_entry(
    entry: Any, n_inputs: int, *, allow_constants: bool, allow_groups: bool
) -> TemplateEntry:
    if allow_constants and isinstance(entry, str) and entry.startswith("$$"):
        return ("const", entry[1:])
    if isinstance(entry, str) and entry.startswith("$"):
        digits = entry[1:]
        # int() also takes " 1", "1_0" and non-ASCII digits
        if not (digits.isascii() and digits.isdecimal()):
            escape = f"; write '${entry}' for the constant {entry!r}" if allow_constants else ""
            raise PreserveError(f"call template slot {entry!r} is not '$<int>'{escape}")
        i = int(digits)
        if not 0 <= i < n_inputs:
            raise PreserveError(
                f"call template slot {entry} out of range (node has {n_inputs} inputs)"
            )
        return ("slot", i)
    if isinstance(entry, list):
        if not allow_groups:
            raise PreserveError(
                "this plugin's callee takes scalar/array arguments, not stacked groups"
            )
        return (
            "group",
            [
                _parse_entry(e, n_inputs, allow_constants=False, allow_groups=False)[1]
                for e in entry
            ],
        )
    if allow_constants and isinstance(entry, (str, int, float, bool)):
        return ("const", entry)
    raise PreserveError(f"call template entry {entry!r} is not a slot, group, or allowed constant")


def parse_call_template(
    params: Any,
    n_inputs: int,
    *,
    allow_constants: bool = False,
    allow_groups: bool = True,
    allow_kwargs: bool = True,
) -> tuple[list[TemplateEntry], dict[str, TemplateEntry]] | None:
    """Parse the node's call template; ``None`` when absent (callers use their legacy shape)."""
    raw_args = _decode_spec(params.get("args")) if params.get("args") is not None else None
    raw_kwargs = _decode_spec(params.get("kwargs")) if params.get("kwargs") is not None else None
    if raw_args is None and raw_kwargs is None:
        return None
    if raw_kwargs and not allow_kwargs:
        raise PreserveError("this plugin's callee does not take keyword arguments")
    kwargs: dict[str, TemplateEntry] = {
        str(k): _parse_entry(
            v, n_inputs, allow_constants=allow_constants, allow_groups=allow_groups
        )
        for k, v in (raw_kwargs or {}).items()
    }
    if isinstance(raw_args, dict):
        # the NAMED form (onnx feeds, triton InferInputs): named protocol inputs, not python kwargs
        named = {
            str(k): _parse_entry(
                v, n_inputs, allow_constants=allow_constants, allow_groups=allow_groups
            )
            for k, v in raw_args.items()
        }
        return ([("named", named)], kwargs)
    args = [
        _parse_entry(e, n_inputs, allow_constants=allow_constants, allow_groups=allow_groups)
        for e in (raw_args or [])
    ]
    return (args, kwargs)


def named_feeds(args: list[TemplateEntry]) -> dict[str, TemplateEntry] | None:
    """Return the named-feed form's entries, or ``None`` for positional ``args``."""
    return args[0][1] if len(args) == 1 and args[0][0] == "named" else None


@dataclass(frozen=True)
class TemplateRules:
    """The call templates a plugin's callee takes: its replay and record time both parse by these.

    The defaults take every form.
    """

    constants: bool = True
    groups: bool = True
    keywords: bool = True
    positional: bool = True  # ``args`` as a list
    named: bool = True  # ``args`` as a ``{name: entry}`` mapping
    arity: int | None = None  # the exact positional count, where the callee takes one
    needs_positional: bool = False  # keywords alone do not make a call
    #: the refusal of a template of the wrong form or arity
    shape: str = "this plugin's callee does not take a call template of this form"

    def parse(
        self, params: Any, n_inputs: int
    ) -> tuple[list[TemplateEntry], dict[str, TemplateEntry]] | None:
        """Parse ``params``' call template by these rules; ``None`` when it has none."""
        template = parse_call_template(
            params,
            n_inputs,
            allow_constants=self.constants,
            allow_groups=self.groups,
            allow_kwargs=self.keywords,
        )
        if template is not None:
            args = template[0]
            named = named_feeds(args) is not None
            arity_ok = (self.arity is None or len(args) == self.arity) and (
                bool(args) or not self.needs_positional
            )
            if not (self.named if named else self.positional and arity_ok):
                raise PreserveError(self.shape)
        return template


#: every form: record time's rules for a plugin that states none
ANY_TEMPLATE = TemplateRules()
#: a framework model called as ``model(*args, **kwargs)`` on feature matrices
ML_RULES = TemplateRules(
    constants=False,
    named=False,
    shape="this plugin's callee takes args= as a list, not named feeds",
)


def refuse_unread_inputs(
    op: str,
    params: Mapping[str, Any],
    n_inputs: int,
    rules: TemplateRules | None,
) -> None:
    """Refuse a call template the callee's ``rules`` refuse, or one that leaves an input unread.

    ``rules=None`` takes no template. An unread input would be recorded, then ignored.
    """
    try:
        template = (rules or ANY_TEMPLATE).parse(params, n_inputs)
    except PreserveError as err:
        raise GraphedTypeError(op, capture(), str(err)) from err
    if template is None:
        return
    if rules is None:
        raise GraphedTypeError(op, capture(), "this plugin's callee takes no call template")
    read: set[int] = set()
    entries = [*template[0], *template[1].values()]
    while entries:
        kind, value = entries.pop()
        if kind == "slot":
            read.add(value)
        elif kind == "group":
            read.update(value)
        elif kind == "named":
            entries.extend(value.values())
    unread = [str(i) for i in range(n_inputs) if i not in read]
    if unread:
        raise GraphedTypeError(
            op,
            capture(),
            f"the call template reads no ${', $'.join(unread)}; pass only the inputs it reads",
        )


def ml_matrix(entry: TemplateEntry, inputs: list[Any]) -> Any:
    """Materialize one template entry as the ML convention: an (n_events, k) matrix."""
    kind, value = entry
    if kind == "slot":
        return _stack_feature_columns([inputs[value]])
    if kind == "group":
        return _stack_feature_columns([inputs[i] for i in value])
    raise PreserveError(f"constants are not valid model inputs (got {value!r})")


# ---- M36: memoize the EXPENSIVE (model-parsing) content hashes ----------------------------------
# A model's content hash is computed at record time AND re-verified at bundle-build time; each call
# re-parses the model (onnx.load, torch.jit.load, keras load, jax deserialize). Cache the result by
# the payload bytes so the same payload parses once. Bounded FIFO; keyed per (domain, bytes) so
# distinct plugins never collide. Cold in a fresh process, so the by-value validate subprocess
# still computes correctly.
# keyed by the payload itself: bytes cache their hash, so a repeat with the same object is O(1)
_HASH_MEMO: OrderedDict[tuple[str, bytes], Any] = OrderedDict()
_HASH_MEMO_CAP = 64  # also bounds the payloads the keys keep alive
_HASH_MEMO_LOCK = threading.Lock()
_FORGOTTEN: list[dict[bytes, bytes]] = []
_T = TypeVar("_T")


def memoized_model_hash(domain: str, payload: bytes, compute: Callable[[bytes], _T]) -> _T:
    key = (domain, bytes(payload))
    with _HASH_MEMO_LOCK:  # get + move_to_end must not interleave with another thread's eviction
        _purge_forgotten()
        if key in _HASH_MEMO:
            _HASH_MEMO.move_to_end(key)
            cached: _T = _HASH_MEMO[key]
            return cached
    result = compute(payload)
    with _HASH_MEMO_LOCK:
        _HASH_MEMO[key] = result
        while len(_HASH_MEMO) > _HASH_MEMO_CAP:
            _HASH_MEMO.popitem(last=False)
    return result
