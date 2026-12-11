"""Necessary-buffer (column) projection support (plan M5).

The frontend supplies a backend-agnostic graph `walk` and the `Projection` result type; each
backend computes the actually-touched columns its own way (graphed-awkward via a reporting
typetracer, graphed-numpy via record-field touch tracking). Opaque ops (`map`) cannot be projected
through, so a configurable on-fail policy (`pass | warn | raise`) governs them — mirroring
dask-awkward.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, overload

from .array import Array
from .backend import ParamValue
from .errors import GraphedError
from .systematics.lineage import ContextNode
from .varied import Varied, universes_of


class OnFail(StrEnum):
    """What a projection check does when a read column goes unused."""

    PASS = "pass"
    WARN = "warn"
    RAISE = "raise"


class ProjectionError(GraphedError):
    """Raised when projection cannot proceed (e.g. an opaque op under the ``raise`` policy)."""


@dataclass(frozen=True)
class Projection:
    """The columns each source must actually read.

    ``read_columns`` maps source name -> column set.
    """

    read_columns: Mapping[str, frozenset[str]]

    def columns_for(self, source: str) -> frozenset[str]:
        """Return the columns ``source`` must read."""
        return frozenset(self.read_columns.get(source, frozenset()))

    def total_columns(self) -> int:
        """Return the number of columns read across all sources."""
        return sum(len(cols) for cols in self.read_columns.values())


class BufferNeed(StrEnum):
    """How much of a column a graph actually needs (buffer-level projection).

    ``DATA``: the leaf values (implies the structure needed to interpret them).
    ``OFFSETS``: only the list structure — e.g. a multiplicity/count; the leaf values are never
    read. At column granularity this case collapsed to "nothing", which under-specifies the read
    (a count-only analysis projected to the empty column set).
    """

    DATA = "data"
    OFFSETS = "offsets"


@dataclass(frozen=True)
class BufferProjection:
    """Buffer-granular projection: per source, each needed column with its `BufferNeed`.

    Strictly finer than :class:`Projection`: `columns_for` (data-bearing columns) reproduces the
    column-level view, while `offsets_only_for` names the columns whose *structure alone* is needed
    — readable as a counter branch (TTree) or an index column (RNTuple) without the payload.
    """

    read_buffers: Mapping[str, Mapping[str, BufferNeed]]

    def buffers_for(self, source: str) -> dict[str, BufferNeed]:
        """Return the buffer needs of ``source``, by buffer key."""
        return dict(self.read_buffers.get(source, {}))

    def columns_for(self, source: str) -> frozenset[str]:
        """Columns whose leaf DATA is read (the column-level view)."""
        return frozenset(
            c for c, need in self.read_buffers.get(source, {}).items() if need is BufferNeed.DATA
        )

    def offsets_only_for(self, source: str) -> frozenset[str]:
        """Columns needed only for their list structure (counts), never their values."""
        return frozenset(
            c
            for c, need in self.read_buffers.get(source, {}).items()
            if need is BufferNeed.OFFSETS
        )

    def to_projection(self) -> Projection:
        """Collapse to the column-level :class:`Projection` (data-bearing columns only)."""
        return Projection({src: frozenset(self.columns_for(src)) for src in self.read_buffers})


# sentinel returned by `handle_opaque` to signal "conservatively assume everything is read"
CONSERVATIVE = object()


def handle_opaque(op: str, on_fail: str, detail: str = "") -> object | None:
    """Apply the on-fail policy when projection hits an opaque op.

    Returns CONSERVATIVE for ``warn``, None for ``pass``, and raises for ``raise``.
    """
    policy = OnFail(on_fail)
    if policy is OnFail.RAISE:
        msg = f"cannot project through opaque op {op!r}"
        raise ProjectionError(f"{msg}: {detail}" if detail else msg)
    if policy is OnFail.WARN:
        warnings.warn(
            f"projecting through opaque op {op!r}; conservatively reading all columns",
            stacklevel=3,
        )
        return CONSERVATIVE
    return None


def _union(answers: Sequence[tuple[str, ...] | None]) -> tuple[str, ...] | None:
    """Union read sets; a conservative ``None`` dominates, so does having no answer at all."""
    narrowed = [answer for answer in answers if answer is not None]
    if not narrowed or len(narrowed) != len(answers):
        return None
    return tuple(sorted({column for answer in narrowed for column in answer}))


@overload
def read_columns(
    arrays: Array | Varied | Iterable[Array | Varied],
) -> dict[str, tuple[str, ...] | None]: ...


@overload
def read_columns(
    arrays: Array | Varied | Iterable[Array | Varied], source_nid: int
) -> tuple[str, ...] | None: ...


def read_columns(
    arrays: Array | Varied | Iterable[Array | Varied], source_nid: int | None = None
) -> dict[str, tuple[str, ...] | None] | tuple[str, ...] | None:
    """Return the minimal set of columns the graphs read, per source or from one source.

    ``read_columns(x)`` takes one array or a list and answers ``{source_name: columns}`` for every
    source they read; ``read_columns(arrays, source_nid)`` answers for that one source.

    The answer is always a superset of the columns evaluation reads. It is SYNTACTIC where that
    narrows — every field accessed on the source across ``arrays`` via a ``field``/``fields`` op,
    sorted. A graph that consumes the whole source record instead (a mask, slice, zip or join of
    the record, a bare source read) is answered by the backend's own report through its optional
    ``read_fields(arrays, source_nid)`` hook, once for all such graphs; ``None`` (meaning "read
    every column") when the backend has no hook or its report needs every column. Walks *through*
    External nodes (a histogram fill, an ONNX/correctionlib op): they read their declared array
    inputs, never extra source columns, so projection flows to those inputs.

    This is the read set the compiled-IR *evaluation* needs — every field the IR replays must exist
    in the chunk, a superset of buffer-level projection — and is what a plan passes to
    ``PartitionedSource.read_partition(partition, columns, ...)`` (``None`` reads the source's full
    selection). The dask-awkward ``necessary_columns`` analogue for graphed plans. A ``field`` op
    the backend's ``attribute_kind`` hook does not classify as a column (a behavior property)
    answers ``None``.

    A ``Varied`` entry contributes EVERY universe: the answer is one union read set, and the
    ``None`` a conservative member reports dominates it.
    """
    single = isinstance(arrays, Array | Varied | ContextNode)
    outputs: list[Any] = [arrays] if single else list(arrays)
    members = [member for output in outputs for member in universes_of(output)]
    if source_nid is None:
        # a name can repeat across Sessions or source params, so one key may be several sources
        # one call per source, so the backend's read_fields report runs once for all its readers
        readers: dict[tuple[int, int], list[Array]] = {}
        for member in members:
            for nid in sorted(member.session.reachable_sources(member.node_id)):
                readers.setdefault((id(member.session), nid), []).append(member)
        by_name: dict[str, list[tuple[str, ...] | None]] = {}
        for (_, nid), group in readers.items():
            name = group[0].session.source_name(nid)
            by_name.setdefault(name, []).append(read_columns(group, nid))
        return {name: _union(reads) for name, reads in by_name.items()}

    sentinel = object()

    def one(array: Array) -> tuple[tuple[str, ...] | None, bool]:
        """Return the graph's read list and whether a backend report may narrow a ``None``."""
        needed: set[str] = set()
        conservative = False
        opaque = False

        def on_source(nid: int) -> object:
            return (sentinel, nid)

        def reads_source(ins: list[object]) -> bool:
            return any(
                isinstance(x, tuple) and len(x) == 2 and x[0] is sentinel and x[1] == source_nid
                for x in ins
            )

        kind_of = getattr(array.session.backend, "attribute_kind", None)

        def is_column(field: str) -> bool:
            if kind_of is None:
                return True
            try:
                return bool(kind_of(array.session.form_of(source_nid), field) == "field")
            except AttributeError:  # a behavior __getattr__ resolves it only at run time
                return False

        def on_op(
            _nid: int, name: str, ins: list[object], params: Mapping[str, ParamValue]
        ) -> object:
            nonlocal conservative, opaque
            if reads_source(ins):
                # a behavior property on the record is not a column, and may read any of them
                if name == "field" and not is_column(str(params["field"])):
                    opaque = True
                elif name == "field":
                    needed.add(str(params["field"]))
                elif name == "fields":
                    needed.update(f for f in str(params["fields"]).split(",") if f)
                else:  # a non-field op consumes the whole source record -> cannot narrow
                    conservative = True
            return None

        def on_external(_nid: int, _fn: Callable[..., object], ins: list[object]) -> object:
            """Mark the read conservative when an External is handed the source RECORD.

            Such an External reads every column, exactly as a non-field op does. Walking THROUGH
            externals narrows to their declared inputs, which is right when those inputs are fields
            and wrong when one of them is the record itself.
            """
            nonlocal conservative
            if reads_source(ins):
                conservative = True
            return None

        array.session.walk(array, source=on_source, op=on_op, external=on_external)
        # whole-record consumption or a bare source read -> read all
        if opaque or conservative or not needed:
            return None, not opaque
        return tuple(sorted(needed)), False

    # PER graph, so a conservative one dominates the union rather than being masked by a sibling
    # that happens to narrow: reading a subset for one output still reads the whole record.
    reading = [m for m in members if source_nid in m.session.reachable_sources(m.node_id)]
    walked = [one(member) for member in reading]
    answers = [answer for answer, _ in walked]
    gave_up: dict[int, list[int]] = {}
    for i, member in enumerate(reading):
        if walked[i][1]:  # a behavior property's None stands: its code may read any column
            gave_up.setdefault(id(member.session), []).append(i)
    for at in gave_up.values():
        refine = getattr(reading[at[0]].session.backend, "read_fields", None)
        if callable(refine):  # one backend report for every graph syntax gave up on
            refined = refine([reading[i] for i in at], source_nid)
            for i in at:
                answers[i] = refined
    return _union(answers)
