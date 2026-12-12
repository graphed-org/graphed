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

    The read is SYNTACTIC — every field accessed on the source across ``arrays`` via a
    ``field``/``fields`` op, sorted. Returns ``None`` (meaning "read every column") when any graph
    consumes the whole source record — a non-field op applied directly to the source, or a bare
    source read — which a column-level read cannot narrow. Walks *through* External nodes (a
    histogram fill, an ONNX/correctionlib op): they read their declared array inputs, never extra
    source columns, so projection flows to those inputs.

    This is the read set the compiled-IR *evaluation* needs — every field the IR replays must exist
    in the chunk, a superset of buffer-level projection — and is what a plan passes to
    ``PartitionedSource.read_partition(partition, columns, ...)`` (``None`` reads the source's full
    selection) for a source that declares no ``projected_columns``; a source that declares one,
    such as ``graphed.awkward.from_parquet`` or ``uproot.graphed``, is passed its own answer
    instead. The dask-awkward ``necessary_columns`` analogue for graphed plans;
    backend-agnostic, using the generic ``session.walk`` graph traversal and, when the backend has
    one, its ``attribute_kind`` hook: a ``field`` op it does not classify as a column (a behavior
    property) also returns ``None``.

    A ``Varied`` entry contributes EVERY universe: the answer is one union read set, and the
    ``None`` a conservative member reports dominates it.
    """
    single = isinstance(arrays, Array | Varied | ContextNode)
    outputs: list[Any] = [arrays] if single else list(arrays)
    members = [member for output in outputs for member in universes_of(output)]
    if source_nid is None:
        # a name can repeat across Sessions or source params, so one key may be several sources
        by_name: dict[str, list[tuple[str, ...] | None]] = {}
        for member in members:
            session = member.session
            for nid in sorted(session.reachable_sources(member.node_id)):
                by_name.setdefault(session.source_name(nid), []).append(read_columns(member, nid))
        return {name: _union(reads) for name, reads in by_name.items()}

    sentinel = object()

    def one(array: Array) -> tuple[str, ...] | None:
        needed: set[str] = set()
        conservative = False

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
            nonlocal conservative
            if reads_source(ins):
                # a behavior property on the record is not a column, and may read any of them
                if name == "field" and not is_column(str(params["field"])):
                    conservative = True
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
        if conservative or not needed:
            return None
        return tuple(sorted(needed))

    # PER graph, so a conservative one dominates the union rather than being masked by a sibling
    # that happens to narrow: reading a subset for one output still reads the whole record.
    return _union(
        [
            one(member)
            for member in members
            if source_nid in member.session.reachable_sources(member.node_id)
        ]
    )
