"""Show a deferred value's first rows beside its type, from a small sample its Session caches.

Only a ``repr`` reads this module's cache: nothing it holds reaches a recording or a result.
"""

from __future__ import annotations

import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from graphed.core import Partition
from graphed.core.execution import LocalResources

from .array import Array, _clip, _source_names
from .materialization import (
    _chunks_join,
    _columns,
    _first,
    _first_entries,
    _first_label,
    _holder,
    _Joint,
    _partition_chunk,
    _past_boundary,
    _run_whole,
)
from .write import PartitionedSource, sources_read

if TYPE_CHECKING:
    from .session import Session

#: the entries ``Session.preview = True`` samples
DEFAULT_ENTRIES = 1000
#: the rows a look shows
ROWS_SHOWN = 5
#: the outcomes one Session keeps
_KEPT = 256
_PAST = (
    "  past a reduction: over these {held} entries, not the dataset; graphed.materialize(x) for it"
)
_NOT_SHOWN = "  not shown: {why}; graphed.head(x) to look"

#: an outcome: its lines, and its value boxed, or ``None`` for a failure
_Outcome = tuple[list[str], tuple[Any] | None]


def _may_look(
    session: Session,
    x: Array,
    spec: int | Partition,
    columns: dict[int, Any],
    every: dict[int, Any],
) -> str:
    """Return why a look at ``x`` is not computed, or ``""``; fills ``columns`` for the read.

    ``every`` holds each source's own read list, the one its whole record takes.
    """
    holder = _holder([x], spec) if isinstance(spec, Partition) else None
    for nid, data in sources_read([x]).items():
        name = repr(session.source_name(nid))
        if isinstance(data, PartitionedSource) and (
            holder is not None and nid == holder[0]
            if isinstance(spec, Partition)
            else _chunks_join(session, data)
        ):
            read = columns[nid] = _columns(data, [x], nid)
            if nid not in every:
                every[nid] = _columns(data, session._proxies([nid], [x]), nid)
            if read is None or (every[nid] is not None and set(every[nid]) <= set(read)):
                return f"reads every column of {name}"
        elif isinstance(spec, Partition) or callable(data):
            return f"reads {name} whole"
    return ""


class Preview:
    """One Session's preview: its sample, its open files, and the outcomes of looks so far.

    An outcome is keyed by node and by the rows its look held, as two looks hold the same rows of
    every source exactly when they hold the same count.
    """

    def __init__(self, session: Session, spec: bool | int | Partition) -> None:
        """Sample ``spec`` (``True``: the default entries) of ``session``'s sources."""
        self._spec: int | Partition = DEFAULT_ENTRIES if spec is True else spec
        self._resources = LocalResources()
        self._close = weakref.finalize(session, self._resources.close)
        self._outcomes: OrderedDict[tuple[int, int | None], _Outcome] = OrderedDict()
        self._every: dict[int, Any] = {}
        self._lock = threading.RLock()
        self._depth = 0

    def close(self) -> None:
        """Close the files looks opened; a look after this shows the type alone."""
        with self._lock:
            self._close()

    def show(self, x: Array) -> str:
        """Return ``x``'s type line, and its sample's lines unless a look is already running."""
        return "\n".join([x._type_text(), *(self.lines(x) or ())])

    def lines(self, x: Array) -> list[str] | None:
        """Return the lines showing ``x``'s sample, or ``None`` inside a look on this thread."""
        with self._lock:
            # a map callable printing a deferred array inside a look would look without end
            if self._depth or not self._close.alive:
                return None
            self._depth += 1
            try:
                return self._look(x)
            finally:
                self._depth -= 1

    def _keep(self, key: tuple[int, int | None], outcome: _Outcome) -> list[str]:
        self._outcomes[key] = outcome
        while len(self._outcomes) > _KEPT:
            self._outcomes.popitem(last=False)
        return outcome[0]

    def _look(self, x: Array) -> list[str]:
        # ponytail: a scan of at most _KEPT keys; a node's own look always holds the same rows
        own = next((key for key in self._outcomes if key[0] == x.node_id), None)
        if own is not None:
            self._outcomes.move_to_end(own)
            return self._outcomes[own][0]
        session, spec = x.session, self._spec
        columns: dict[int, Any] = {}
        held: int | None = None
        label = str(spec) if isinstance(spec, Partition) else _first_label(spec)
        part: Callable[[], Partition] | None
        exhausted = False
        try:
            why = _may_look(session, x, spec, columns, self._every)
            if why:
                return self._keep((x.node_id, None), ([_NOT_SHOWN.format(why=why)], None))
            if isinstance(spec, Partition):
                nid, chunk, where, part = _partition_chunk([x], spec, self._resources, columns)
                reads = {nid: chunk()}
                held = _first(reads[nid], sys.maxsize)[1]
                label = where()
            else:
                reads, exhausted, part, held = _first_entries(
                    session, [x], spec, session.source_value, columns, True, self._resources
                )
                label = f"{_first_label(held)} of {_source_names(session, reads)}"
            nodes = session._reached([x])
            cone = {nid for nid, _ in nodes}
            for (nid, kept), (_, box) in self._outcomes.items():
                if kept == held and box is not None and nid in cone:
                    reads[nid] = box[0]
            past = x.node_id in _past_boundary(nodes)
            # head's row-set check before a boundary, materialize(entries=)'s broadcasting past it
            chunked = isinstance(spec, Partition) or not past
            value = _run_whole(
                session, _Joint(), [x], reads, label, chunked=chunked, partition=part
            )[id(x)]
            if getattr(session.form(x), "ndim", None) == 0:
                shown = [f"  sample, {label}: {_clip(str(value))}"]
            else:
                rows = _first(value, sys.maxsize)[1]
                text = str(_first(value, ROWS_SHOWN)[0]).replace("\n", " ")
                shown = [f"  sample, {label} ({rows} rows): {_clip(text)}"]
        except Exception as error:
            text, name = str(error), type(error).__name__
            # unclipped: a StageError's cause ends its one line
            failure = (text if text.startswith(name) else f"{name}: {text}").splitlines()[0]
            return self._keep((x.node_id, held), ([f"  sample, {label}: {failure}"], None))
        # a sample that holds every entry of its sources is the dataset
        if past and not exhausted:
            shown.append(_PAST.format(held=held))
        return self._keep((x.node_id, held), (shown, (value,)))
