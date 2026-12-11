"""Necessary-buffer (column) projection via a reporting typetracer (plan M5 + M10).

Builds a reporting typetracer per source from its form, replays the recorded stages symbolically
(no event data is read), and collects the touched buffer form-keys. Two granularities share the
replay:

- `project` (M5) maps touched LEAF buffers to column names — the column-level view.
- `project_buffers` (M10) keeps the full buffer-level information awkward already reports: every
  touched structural node (list offsets / index / option masks) is attributed to its dotted path,
  so a count-only access reports `{collection: OFFSETS}` instead of the under-specified empty set,
  and a reader can serve it from a counter branch (TTree) or an index column (RNTuple) without the
  payload. `project_buffers(...).to_projection()` collapses exactly to the M5 column view.

Opaque ops (`map`) honor the on-fail policy. Projection is correct whether or not the graph has
been reduced (it replays the ops, which a fused stage contains unchanged).
"""

from __future__ import annotations

import contextlib
import functools
import glob
import hashlib
import importlib.metadata
import json
import os
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np

from graphed import Array, Session
from graphed.checkpoint.resume import _environment
from graphed.core.plan import _sha256_hex
from graphed.projection import (
    CONSERVATIVE,
    BufferNeed,
    BufferProjection,
    Projection,
    handle_opaque,
)
from graphed.session import CheckedExternal
from graphed.systematics.by_label import _reach
from graphed.systematics.varied import expanding

from . import backend as _backend  # module-qualified: backend imports this module back
from ._form_order import ordered_form

_STRUCTURAL = ("is_list", "is_regular", "is_option", "is_indexed")


def _leaf_columns(form: object, path: tuple[str, ...] = ()) -> dict[str, str]:
    """Map each leaf buffer's form_key -> its dotted column path."""
    out: dict[str, str] = {}
    if getattr(form, "is_record", False):
        for field, content in zip(form.fields, form.contents, strict=True):  # type: ignore[attr-defined]
            out.update(_leaf_columns(content, (*path, field)))
    elif any(getattr(form, a, False) for a in _STRUCTURAL):
        out.update(_leaf_columns(form.content, path))  # type: ignore[attr-defined]
    elif getattr(form, "is_numpy", False):
        key = getattr(form, "form_key", None)
        if key is not None:
            out[key] = ".".join(path) if path else "<root>"
    return out


def _structural_paths(form: object, path: tuple[str, ...] = ()) -> dict[str, str]:
    """Map each STRUCTURAL buffer's form_key to the dotted path it shapes.

    Structural buffers are list offsets / index / option masks. The outermost event structure
    (empty path) carries no column to read, so it is deliberately absent.
    """
    out: dict[str, str] = {}
    if getattr(form, "is_record", False):
        for field, content in zip(form.fields, form.contents, strict=True):  # type: ignore[attr-defined]
            out.update(_structural_paths(content, (*path, field)))
    elif any(getattr(form, a, False) for a in _STRUCTURAL):
        key = getattr(form, "form_key", None)
        if key is not None and path:
            out[key] = ".".join(path)
        out.update(_structural_paths(form.content, path))  # type: ignore[attr-defined]
    return out


def _readers(session: Session, arrays: Sequence[Array]) -> Counter[int]:
    """Count, per node of ``arrays``' cones, the reads by other nodes of those cones."""
    cone = _reach(arrays)
    with session._lock:
        return Counter(i for nid in cone for i in session._inputs_of(nid))


@dataclass(frozen=True)
class _Summary:
    """What a memo entry's evaluated node did, by position in its inputs' buffer ids."""

    width: int  # how many input positions
    alias: np.ndarray  # (position, first position holding its buffer) where they differ
    derived: np.ndarray  # [start, stop) runs of positions holding no source buffer
    data: np.ndarray  # the positions whose data it touched
    shape: np.ndarray  # the positions whose shape it touched
    through: np.ndarray  # each output buffer -> the input position it is, -1 if derived

    def carries(self, flat: np.ndarray) -> bool:
        """Whether ``flat`` has the alias pattern and no source buffer where this had none."""
        if len(flat) != self.width or (flat[self.alias[:, 0]] != flat[self.alias[:, 1]]).any():
            return False
        if not len(self.derived):
            return True
        keyed = np.concatenate([[0], np.cumsum(flat >= 0)])
        return not (keyed[self.derived[:, 1]] - keyed[self.derived[:, 0]]).any()


_BUFFERS = {
    "NumpyArray": ("data",),
    "ListOffsetArray": ("offsets",),
    "ListArray": ("starts", "stops"),
    "IndexedArray": ("index",),
    "IndexedOptionArray": ("index",),
    "ByteMaskedArray": ("mask",),
    "BitMaskedArray": ("mask",),
    "UnionArray": ("tags", "index"),
}
_TRACED = (ak.Array, ak.typetracer.TypeTracerArray)  # a scalar's tracer is its one buffer


def _buffers_of(value: object) -> Iterator[Any]:
    """Yield the typetracer buffers of an array or scalar ``value``, preorder."""
    if not isinstance(value, ak.Array):
        yield value
        return
    stack = [value.layout]
    while stack:
        node = stack.pop()
        kind = type(node).__name__
        for name in _BUFFERS.get(kind, ()):
            buffer = getattr(node, name)
            yield buffer if kind == "NumpyArray" else buffer.data  # an Index wraps its buffer
        contents = getattr(node, "contents", None)
        if contents is not None:
            stack.extend(reversed(contents))
        elif hasattr(node, "content"):
            stack.append(node.content)


def _positions(found: set[int]) -> np.ndarray:
    out: np.ndarray = np.fromiter(sorted(found), dtype=np.int32, count=len(found))
    return out


class _Summaries:
    """The walk's op handler: a memo entry's later nodes replay its first node's summary.

    Each source buffer is an id; a summarized node carries its output's buffer ids (an int32
    array) instead of a tracer, and touches what the entry's first node touched at the same input
    positions. A node the summary does not carry to is rebuilt and evaluated alone.
    """

    def __init__(
        self,
        session: Session,
        reports: dict[int, tuple[object, object, str]],
        tracers: dict[int, ak.Array],
        real: set[int],
        learn: set[int],
        entries: Sequence[int],
    ) -> None:
        self.session, self.real, self.learn, self.entries = session, real, learn, entries
        self.ids: dict[str, int] = {}  # source buffer key -> id
        self.held: list[tuple[object, str]] = []  # id -> (report, source buffer key)
        self.log: list[tuple[str, str]] = []  # the source touches since the last clear
        for nid, tracer in tracers.items():
            report = reports[nid][0]
            for buffer in _buffers_of(tracer):
                self.ids[buffer.form_key] = len(self.held)
                self.held.append((report, buffer.form_key))
            for kind in ("touch_data", "touch_shape"):
                setattr(report, kind, self._logged(getattr(report, kind), kind))
        self.keys: dict[int, np.ndarray] = {}  # an evaluated node read by a summarized one
        self.summaries: dict[int, _Summary | None] = {}

    @classmethod
    def plan(
        cls,
        session: Session,
        arrays: Sequence[Array],
        reports: dict[int, tuple[object, object, str]],
        tracers: dict[int, ak.Array],
    ) -> _Summaries | None:
        """Return the handler, or ``None`` when every node must be evaluated anyway.

        Evaluated: each entry's first node in walk order, every node of no entry or whose
        typetracers are not arrays or scalars, and every ancestor of those. An External stands in
        its recorded form's tracer, so it needs no real input -- unless it stands in its first.
        """
        order: list[int] = []
        externals: list[int] = []
        dry: dict[int, object] = {}
        for array in arrays:
            session.walk(
                array,
                source=lambda nid: None,
                op=lambda nid, *_: order.append(nid),
                external=lambda nid, *_: externals.append(nid),
                memo=dry,
            )
        with session._lock:
            entries = session._entries[:]
            ins = {nid: session._inputs_of(nid) for nid in order}
            ins.update(
                (nid, session._inputs_of(nid)[:1])
                for nid in externals
                if not isinstance(session._forms[nid], _backend.AwkwardForm)
            )
            traced = {
                nid: isinstance(getattr(session._forms[nid], "tt", None), _TRACED)
                for nid in {*order, *(i for nid in order for i in ins[nid])}
            }
        first: dict[int, int] = {}
        seed = [
            nid
            for nid in order
            if _entry(entries, nid) < 0
            or not all(traced[i] for i in (nid, *ins[nid]))
            or first.setdefault(_entry(entries, nid), nid) == nid
        ]
        real: set[int] = set()
        while seed:
            nid = seed.pop()
            if nid not in real and nid in ins:
                real.add(nid)
                seed.extend(ins[nid])
        learn = {first[_entry(entries, nid)] for nid in order if nid not in real}
        return cls(session, reports, tracers, real, learn, entries) if learn else None

    def _logged(self, touch: Callable[[str], None], kind: str) -> Callable[[str], None]:
        def logged(key: str) -> None:
            self.log.append((kind, key))
            touch(key)

        return logged

    def __call__(
        self, nid: int, name: str, ins: list[object], params: Mapping[str, object]
    ) -> object:
        """Evaluate node ``nid``, or replay its entry's summary on its inputs' buffer ids."""
        if nid in self.real:
            self.log.clear()
            out = self.session.backend.eval_stage(name, ins, params)
            if nid in self.learn:
                self.summaries[_entry(self.entries, nid)] = self._summary(nid, ins, out)
            return out
        summary = self.summaries.get(_entry(self.entries, nid))
        flat = self._flat(nid, ins)
        if summary is None or not summary.carries(flat):
            return self._rebuilt(nid, name, ins, params)
        self.touch(flat[summary.data], "touch_data")
        self.touch(flat[summary.shape], "touch_shape")
        out = np.full(len(summary.through), -1, dtype=np.int32)
        passed = summary.through >= 0
        out[passed] = flat[summary.through[passed]]
        return out

    def _rebuilt(
        self, nid: int, name: str, ins: list[object], params: Mapping[str, object]
    ) -> np.ndarray:
        """Evaluate node ``nid`` on reporting tracers rebuilt from its summarized inputs."""
        with self.session._lock:
            ids = self.session._inputs_of(nid)
        rebuilt: dict[str, int] = {}  # a rebuilt buffer's key -> its source id
        reports, tracers = [], []
        for n, (i, value) in enumerate(zip(ids, ins, strict=True)):
            if not isinstance(value, np.ndarray):
                tracers.append(value)
                continue
            # a summarized input is an array: an op reading a scalar has no memo entry
            tracer, report, _ = _reporting(self.session, i, f"r{n}-{{id}}")
            tracers.append(tracer)
            reports.append(report)
            for buffer, source in zip(_buffers_of(tracer), value.tolist(), strict=True):
                rebuilt[buffer.form_key] = source
        out = self.session.backend.eval_stage(name, tracers, params)
        for report in reports:
            self.touch(_ids(report.data_touched, rebuilt), "touch_data")  # type: ignore[attr-defined]
            self.touch(_ids(report.shape_touched, rebuilt), "touch_shape")  # type: ignore[attr-defined]
        return self._ids(out, rebuilt)

    def _ids(self, value: object, rebuilt: Mapping[str, int]) -> np.ndarray:
        """Each buffer of ``value``: its source buffer's id, ``-1`` for a derived one."""
        keys = (buffer.form_key for buffer in _buffers_of(value))
        out: np.ndarray = np.fromiter(
            (self.ids.get(k, rebuilt.get(k, -1)) for k in keys),
            dtype=np.int32,
        )
        return out

    def _keys_of(self, nid: int, value: object) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return value
        got = self.keys.get(nid)
        if got is None:
            got = self.keys[nid] = self._ids(value, {})
        return got

    def forget(self, nid: int) -> None:
        """Drop the buffer ids of evaluated node ``nid``, which no later node reads."""
        self.keys.pop(nid, None)

    def _flat(self, nid: int, ins: list[object]) -> np.ndarray:
        with self.session._lock:
            ids = self.session._inputs_of(nid)
        parts = [self._keys_of(i, value) for i, value in zip(ids, ins, strict=True)]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)

    def _summary(self, nid: int, ins: list[object], out: object) -> _Summary | None:
        flat = self._flat(nid, ins)
        firsts: dict[int, int] = {}
        alias = []
        for position, key in enumerate(flat.tolist()):
            if key >= 0 and firsts.setdefault(key, position) != position:
                alias.append((position, firsts[key]))
        touched: dict[str, set[int]] = {"touch_data": set(), "touch_shape": set()}
        for kind, label in self.log:
            at = firsts.get(self.ids.get(label, -1))
            if at is None:
                return None  # a touch outside its inputs
            touched[kind].add(at)
        through = []
        for key in self._keys_of(nid, out).tolist():
            at = -1 if key < 0 else firsts.get(key)
            if at is None:
                return None  # a source buffer that none of its inputs holds
            through.append(at)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], (flat < 0).view(np.int8), [0]])))
        return _Summary(
            width=len(flat),
            alias=np.array(alias, dtype=np.int32).reshape(-1, 2),
            derived=edges.astype(np.int32).reshape(-1, 2),
            data=_positions(touched["touch_data"]),
            shape=_positions(touched["touch_shape"]),
            through=np.array(through, dtype=np.int32),
        )

    def touch(self, found: np.ndarray, kind: str) -> None:
        """Touch ``kind`` of each source buffer ``found`` names."""
        if found.size:
            for i in np.unique(found[found >= 0]).tolist():
                report, key = self.held[i]
                getattr(report, kind)(key)


def _entry(entries: Sequence[int], nid: int) -> int:
    return entries[nid] if nid < len(entries) else -1


def _ids(keys: Iterable[str], rebuilt: Mapping[str, int]) -> np.ndarray:
    out: np.ndarray = np.fromiter((rebuilt[k] for k in keys), dtype=np.int32)
    return out


def _reporting(
    session: Session, nid: int, key: str, columns: Sequence[str] | None = None
) -> tuple[ak.Array, object, object]:
    """Return a reporting typetracer of node ``nid``'s form, its buffers keyed by ``key``.

    ``columns`` narrows the form to those column paths.
    """
    layout: Any = session.form_of(nid).tt.layout  # type: ignore[attr-defined]
    if columns is not None:
        # escaped: a column name is literal, never a glob or brace pattern
        escaped = [glob.escape(c) for c in columns]
        narrowed = layout.form.select_columns(escaped, expand_braces=False)
        layout = ak.typetracer.typetracer_from_form(narrowed, highlevel=False)
    form = layout.form_with_key(form_key=key)
    layout, report = ak.typetracer.typetracer_with_report(form, highlevel=False)
    return ak.Array(layout), report, form


def _sources(
    session: Session, narrowed: Mapping[int, Sequence[str]] | None = None
) -> tuple[dict[int, tuple[object, object, str]], dict[int, ak.Array]]:
    reports: dict[int, tuple[object, object, str]] = {}
    tracers: dict[int, ak.Array] = {}
    for nid in session.source_ids():
        columns = (narrowed or {}).get(nid)
        tracers[nid], report, form = _reporting(session, nid, f"s{nid}-n{{id}}", columns)
        reports[nid] = (report, form, session.source_name(nid))
    return reports, tracers


def _replay(
    arrays: Sequence[Array], on_fail: str
) -> tuple[dict[int, tuple[object, object, str]], bool]:
    """Run the recorded graph of every output on ONE set of reporting typetracers.

    So each report is the union of the outputs' touches. Returns per-source (report, form, name)
    keyed by source node id, plus whether an opaque op forced conservative projection. A node
    whose form came from a Session memo entry another node evaluates replays that node's summary
    (`_Summaries`).
    """
    if not arrays:
        raise ValueError("projection needs at least one output array")
    return _walked(arrays, on_fail, summarize=True)


def _walked(
    arrays: Sequence[Array],
    on_fail: str,
    *,
    summarize: bool,
    narrowed: Mapping[int, Sequence[str]] | None = None,
) -> tuple[dict[int, tuple[object, object, str]], bool]:
    """`_replay`; ``summarize=False`` evaluates every node, the result summaries must equal.

    ``narrowed`` maps a source node id to the only columns its tracer holds.
    """
    session = arrays[0].session
    backend = session.backend
    reports, tracers = _sources(session, narrowed)
    summaries = _Summaries.plan(session, arrays, reports, tracers) if summarize else None
    conservative = False

    def read_fully(value: object) -> None:
        if isinstance(value, ak.Array):
            ak.typetracer.touch_data(value)
        elif summaries is not None and isinstance(value, np.ndarray):
            summaries.touch(value, "touch_data")  # a summarized array

    def on_external(nid: int, _fn: object, inputs: list[object]) -> object:
        nonlocal conservative
        if handle_opaque("map", on_fail) is CONSERVATIVE:
            conservative = True
        # an opaque op reads its inputs fully -> mark their data touched so the input columns are
        # reported (dask-awkward does the same). Then continue with a stand-in.
        for t in inputs:
            read_fully(t)
        # The stand-in is a typetracer of the node's RECORDED form (M23 `record_external(form=)`):
        # a package recording its own External family may declare a type its first input does not
        # have, and a downstream op is well-typed against that declaration alone. A recorded form
        # from another backend (graphed-histogram's HistogramForm) has no typetracer -> first
        # input. `eval_stage` re-wraps every operand with the backend's behavior, so the bare
        # typetracer is enough — a behavior property on the External's output still resolves.
        form = session.form_of(nid)
        return form.tt if isinstance(form, _backend.AwkwardForm) else inputs[0]

    memo: dict[int, object] = {}  # one memo, so a sub-DAG the outputs share is replayed once
    readers = _readers(session, [a for a in arrays if a.session is session])
    readers.update(a.node_id for a in arrays)  # an output is read by the caller, so it is kept

    def replayed(nid: int, value: object) -> object:
        # a tracer no later node of any output's cone reads is dropped as soon as that holds
        with session._lock:
            read = session._inputs_of(nid)
        for i in read:
            readers[i] -= 1
            if not readers[i]:
                del memo[i]
                if summaries is not None:
                    summaries.forget(i)
        return value

    def evaluate(nid: int, name: str, ins: list[object], params: Mapping[str, object]) -> object:
        return backend.eval_stage(name, ins, params)

    op = evaluate if summaries is None else summaries
    for array in arrays:  # `walk` refuses an array from another Session
        result = session.walk(
            array,
            source=lambda nid: tracers[nid],
            op=lambda nid, name, ins, params: replayed(nid, op(nid, name, ins, params)),
            external=lambda nid, fn, ins: replayed(nid, on_external(nid, fn, ins)),
            memo=memo,
        )
        # the output is materialized, so its own columns are read — touch them (covers a bare
        # field-access output that otherwise only touches shape, not leaf data).
        read_fully(result)
    return reports, conservative


@expanding
def project(array: Array, *, on_fail: str = "raise") -> Projection:
    """Compute the columns each source must read for ``array`` (metadata-only)."""
    reports, conservative = _replay([array], on_fail)
    read_columns: dict[str, frozenset[str]] = {}
    for report, form, name in reports.values():
        key_map = _leaf_columns(form)
        if conservative:
            cols = set(key_map.values())
        else:
            cols = {key_map[k] for k in report.data_touched if k in key_map}  # type: ignore[attr-defined]
        read_columns[name] = frozenset(cols)
    return Projection(read_columns)


@expanding
def project_buffers(array: Array, *, on_fail: str = "raise") -> BufferProjection:
    """Compute each source's needed columns with their :class:`graphed.projection.BufferNeed`.

    Metadata-only.

    ``DATA`` marks columns whose leaf values are read. ``OFFSETS`` marks paths whose list/option/
    index STRUCTURE alone is needed (a multiplicity, a mask) with no leaf data beneath them — the
    truthful, non-empty answer for a count-only analysis, which the column-level `project`
    necessarily reports as the empty set.
    """
    return _buffers(*_replay([array], on_fail))


@expanding
def project_buffers_many(arrays: Sequence[Array], *, on_fail: str = "raise") -> BufferProjection:
    """:func:`project_buffers` for several outputs of one Session at once.

    The union of their needs, from one reporting typetracer per source rather than one per source
    per output.

    With ``GRAPHED_PROJECTION_CACHE`` naming a directory, the answer is kept there under a key of
    everything it is computed from (each output's recorded graph, its sources' forms, the
    behaviors, ``on_fail``, the installed distributions, and the files of every loaded module no
    installed distribution's RECORD lists), and a later run with the same key reads it back
    instead of replaying. Nothing is kept when the program has no file (a REPL or notebook) or an
    External's function has none.
    """
    kept = os.environ.get(_KEPT_ENV)
    graph = _content_key(arrays, on_fail) if kept and arrays else None
    path = _kept_path(kept, graph) if kept and graph else None
    if path is not None:
        try:
            stored = json.loads(path.read_text())
            return BufferProjection(
                {
                    name: {c: BufferNeed(n) for c, n in needs.items()}
                    for name, needs in stored.items()
                }
            )
        except (OSError, ValueError, AttributeError):
            pass
    reports, conservative = _replay(arrays, on_fail)
    result = _buffers(reports, conservative)
    # a kept answer would skip the warning an opaque op gives under on_fail='warn'
    if path is not None and not (conservative and on_fail == "warn"):
        _keep(path, {name: dict(needs) for name, needs in result.read_buffers.items()})
    return result


def _behaved_records(form: Any, behaved: set[str], inside: bool = False) -> Iterator[set[str]]:
    """Yield the fields of each record at any depth of ``form`` behavior code can see.

    That is every record at or below one whose name has a behavior, or every record when
    ``inside``.
    """
    if isinstance(form, ak.forms.RecordForm):
        inside = inside or form.parameters.get("__record__") in behaved
        if inside:
            yield set(form.fields)
    for content in getattr(form, "contents", None) or [getattr(form, "content", None)]:
        if content is not None:
            yield from _behaved_records(content, behaved, inside)


def _named_fields(arrays: Sequence[Array], top: set[str]) -> set[str] | None:
    """Return every field name the arrays' graphs access.

    ``None`` when a value in them holds a behaved record with fields of ``top``: behavior code on
    it can test which of them are present without reading any.
    """
    session = arrays[0].session
    assert isinstance(session.backend, _backend.AwkwardBackend)  # this backend recorded them
    keys = list(session.backend.behavior_in_effect())
    behaved = {k for key in keys for k in (key if isinstance(key, tuple) else (key,))}
    names: set[str] = set()
    seen: list[tuple[int, bool]] = []

    def on_op(nid: int, name: str, _ins: list[object], params: Mapping[str, Any]) -> object:
        if name == "field":
            names.add(str(params["field"]))
        elif name == "fields":
            names.update(f for f in str(params["fields"]).split(",") if f)
        elif name == "method":  # a behavior method sees every record it is given
            with session._lock:
                seen.extend((i, True) for i in session._inputs_of(nid))
        seen.append((nid, False))
        return None

    def on_node(nid: int, *_: object) -> object:
        seen.append((nid, False))
        return None

    memo: dict[int, object] = {}
    for array in arrays:
        session.walk(array, source=on_node, op=on_op, external=on_node, memo=memo)
    if not top:
        return names
    for nid, inside in seen:
        tt = getattr(session.form_of(nid), "tt", None)
        layout = getattr(tt, "layout", None)
        form = getattr(getattr(layout, "array", layout), "form", None)
        if any(fields & top for fields in _behaved_records(form, behaved, inside)):
            return None
    return names


def read_fields(arrays: Sequence[Array], source_nid: int) -> tuple[str, ...] | None:
    """Return the top-level fields of one source that ``arrays`` read, ``None`` for all of them.

    The fields the typetracer touches, plus every source field a recorded access names, kept only
    when the graphs replay on a source holding just those fields (`replays_on`).
    """
    session = arrays[0].session
    form = session.form_of(source_nid)
    assert isinstance(form, _backend.AwkwardForm)  # this backend recorded the source
    fields = set(form.tt.fields)
    named = _named_fields(arrays, fields)
    if named is None:
        return None
    needs = project_buffers_many(arrays, on_fail="pass").buffers_for(
        session.source_name(source_nid)
    )
    touched = {f for f in fields if any(p == f or p.startswith(f + ".") for p in needs)}
    read = (touched | named) & fields
    if not read or read == fields or not replays_on(arrays, source_nid, sorted(read)):
        return None
    return tuple(sorted(read))


def replays_on(arrays: Sequence[Array], source_nid: int, columns: Sequence[str]) -> bool:
    """Return whether each node of the arrays' graphs evaluates on a source of only ``columns``."""
    try:
        _walked(arrays, "pass", summarize=False, narrowed={source_nid: columns})
    except Exception:  # an op the narrowed source cannot satisfy: the read list must widen
        return False
    return True


_KEPT_ENV = "GRAPHED_PROJECTION_CACHE"
# read once per process, so a distribution installed after the first projection is not seen
_installed = functools.cache(_environment)


def _kept_path(kept: str, graph: str) -> Path | None:
    """Return the file keeping ``graph``'s answer under the code loaded now, if it can be kept."""
    code = _code_digest()
    return None if code is None else Path(kept, f"{_sha256_hex(graph.encode(), code)}.json")


@functools.cache
def _owned() -> frozenset[str]:
    """Every file an installed distribution's RECORD lists; their versions key them instead."""
    owned = set()
    for dist in importlib.metadata.distributions():
        base = str(dist.locate_file(""))
        for line in (dist.read_text("RECORD") or "").splitlines():
            owned.add(os.path.normpath(os.path.join(base, line.partition(",")[0])))
    return frozenset(owned)


def _code_digest() -> bytes | None:
    """Digest the loaded module files no RECORD lists, ``None`` when the program has no file."""
    if not isinstance(getattr(sys.modules.get("__main__"), "__file__", None), str):
        return None
    files = {
        os.path.normpath(os.path.abspath(file))
        for module in list(sys.modules.values())
        # a module object whose __file__ names no file (torch.classes) carries no code of its own
        if isinstance(file := getattr(module, "__file__", None), str) and os.path.isfile(file)
    }
    parts = []
    for file in sorted(files - _owned()):
        try:
            parts += [file.encode(), hashlib.sha256(Path(file).read_bytes()).digest()]
        except OSError:
            return None
    return _sha256_hex(*parts).encode()


def _keep(path: Path, doc: object) -> None:
    """Write ``doc`` to ``path`` whole or not at all; a failed write only loses the reuse."""
    # builtin open keeps the default file mode, where mkstemp would hide the entry from other users
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "x") as handle:
            json.dump(doc, handle)  # unsorted: a read-back keeps the replay's order
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _behavior_text(behavior: Mapping[Any, Any] | None) -> list[str]:
    """Name each behavior entry's key and what it registers (an edited class keeps its name)."""
    return sorted(
        f"{[_named(p) for p in (k if isinstance(k, tuple) else (k,))]}={_named(v)}"
        for k, v in (behavior or {}).items()
    )


def _named(value: object) -> str:
    """Name ``value``: a string as is, else by module and qualname (a repr may hold an id)."""
    if isinstance(value, str):
        return value
    kind = getattr(value, "__qualname__", type(value).__qualname__)
    return f"{getattr(value, '__module__', '')}.{kind}"


def _content_key(arrays: Sequence[Array], on_fail: str) -> str | None:
    """Return a digest of the recorded analysis ``arrays``' buffer projection is computed from.

    The outputs' cone IR is independent of node ids but carries no forms, so the forms of every
    source of the Session (each has an entry in the answer) and of each External the cone reaches
    are digested beside it. ``None`` when an External's function has no file to key its code by.
    """
    session = arrays[0].session

    def form_text(nid: int) -> bytes:
        # the replay stands in another backend's form (a histogram's) by the External's input
        form = session.form_of(nid)
        tt = getattr(form, "tt", None)
        text = ordered_form(tt.layout.form).to_json() if isinstance(tt, ak.Array) else ""
        return f"{type(form).__name__}:{text}".encode()

    with session._lock:
        cone = session._store.cone(outputs=[a.node_id for a in arrays])
        ir, landings = bytes(cone.serialize()), cone.node_map()
        externals = sorted(
            (landed[0], nid)
            for nid in session._externals
            if nid < len(landings) and (landed := landings[nid]) is not None
        )
    for _, nid in externals:
        fn = session._externals[nid][0]
        while isinstance(fn, CheckedExternal):
            fn = fn.fn
        code = getattr(fn, "__code__", None)
        if code is not None and not os.path.isfile(code.co_filename):
            return None
    sources = sorted(
        _sha256_hex(session.source_name(nid).encode(), form_text(nid))
        for nid in session.source_ids()
    )
    behaviors = (
        _behavior_text(ak.behavior),
        _behavior_text(getattr(session.backend, "_behavior", None)),
    )
    return _sha256_hex(
        b"graphed-projection-v1",
        on_fail.encode(),
        json.dumps(behaviors).encode(),
        _installed(),
        len(sources).to_bytes(8, "big"),
        *(s.encode() for s in sources),
        ir,
        *(form_text(nid) for _, nid in externals),
    )


def _buffers(
    reports: dict[int, tuple[object, object, str]], conservative: bool
) -> BufferProjection:
    read_buffers: dict[str, dict[str, BufferNeed]] = {}
    for report, form, name in reports.values():
        leaf_map = _leaf_columns(form)
        if conservative:
            read_buffers[name] = dict.fromkeys(leaf_map.values(), BufferNeed.DATA)
            continue
        needs: dict[str, BufferNeed] = {}
        for key in report.data_touched:  # type: ignore[attr-defined]
            if key in leaf_map:
                needs[leaf_map[key]] = BufferNeed.DATA
        struct_map = _structural_paths(form)
        touched = set(report.data_touched) | set(report.shape_touched)  # type: ignore[attr-defined]
        data_cols = set(needs)
        for key, path in struct_map.items():
            if key not in touched:
                continue
            # a DATA read at-or-under this path already brings its structure along
            covered = any(c == path or c.startswith(path + ".") for c in data_cols)
            if not covered:
                needs.setdefault(path, BufferNeed.OFFSETS)
        read_buffers[name] = needs
    return BufferProjection(read_buffers)
