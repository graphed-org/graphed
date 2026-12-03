"""The format-agnostic partitioned-write base (M20; user-directed refactor of parity P3.6).

Every deferred writer — parquet in the array backends, ROOT in the reader integration — shares
the same skeleton: a set of partitions becomes a TASK GRAPH of write tasks (each writes one
output part and reports its path), the compute-disabled graph run later IS the compute-enabled
mode (R15.4), workers derive their own part index from their partition plus an O(#files) base
table (R15.9 — no per-partition path map pickled into every task), and any R7 executor runs the
plan (the dependency-free key-ordered reference is ``graphed.core.execution.SequentialRunner``).
This module carries that skeleton with NO format content; specializations supply only the array
codec and naming suffix.
"""

from __future__ import annotations

import logging
import os
import shutil
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from graphed.core import Partition
from graphed.core.execution import Plan, Task, WorkerResources

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from graphed.services import ServiceSpec

    from .array import Array


# ---- the deferred write plan --------------------------------------------------------------------
def _concat_paths(a: list[str], b: list[str]) -> list[str]:
    return [*a, *b]


def _no_paths() -> list[str]:
    return []


def write_plan(
    partitions: Sequence[Partition],
    write_part: Callable[[Partition, WorkerResources], list[str]],
    services: tuple[ServiceSpec, ...] | None = None,
) -> Plan[list[str]]:
    """Return a task graph of write tasks (R15.4 compute-disabled form).

    Each task writes one output part and returns its path; the combine concatenates path lists up
    the FIXED key-ordered tree, so the final path list is deterministic. ``write_part`` must be
    picklable (a module-level function, ``functools.partial`` of one, or a frozen dataclass) so the
    plan runs on a process-pool executor unchanged. ``services`` is the plan's ``Plan.services``.
    """
    tasks = tuple(Task(i, p) for i, p in enumerate(partitions))
    return Plan(
        process=write_part,
        combine=_concat_paths,
        empty=_no_paths,
        tasks=tasks,
        services=services or (),
    )


# ---- a write as one output of a multi-output plan -----------------------------------------------
@dataclass(frozen=True, eq=False)
class PartWrite:
    """One part per task of ``array``, written beside a plan's reductions.

    Written by :func:`graphed.aggregate_plan` (``writes=``) in the same read and evaluation.

    The part lands at :func:`join_part` ``(destination, name(partition))`` for the task's partition
    as the plan holds it (a blind partition is unresolved); a ``destination`` containing ``://`` is
    an fsspec URL and the part lands on its filesystem. ``codec(value, path, kv)`` writes it: the
    backend's format. ``metadata`` values that are Arrays are evaluated per part, so a reduction
    there is THIS part's partial; any other value is ``str()``-ed once at build. ``kv`` is
    ``None`` exactly when ``metadata`` is. ``storage_options`` go to the fsspec filesystem the
    part's directory is created on; the codec opens its own.

    A task writes each part as soon as its values are computed, under its final name in a hidden
    ``.graphed-staging-<attempt>`` directory of ``destination``, and moves every part to its final
    path once the task has succeeded, so a failed task leaves no part under a final name and a
    failing attempt never touches another attempt's parts. The move is a rename where the
    filesystem has one and a copy then a delete where it does not (an object store). If one move
    fails, the parts moved before it keep their final names; a retry writes the same names. A
    worker killed outright can leave a ``.graphed-staging-*`` directory behind, safe to delete
    when no task writes there. A part is one file: a codec that writes a directory fails its
    task, and one that writes other files beside its part loses them.
    """

    array: Array
    destination: str
    name: Callable[[Partition], str]
    codec: Callable[[object, str, Mapping[str, str] | None], None]
    metadata: Mapping[str, Any] | None = None
    storage_options: Mapping[str, Any] | None = None


# ---- writer-side part naming and indexing (R15.9) -----------------------------------------------
def file_bases(keys: Sequence[Hashable], steps_per_file: int) -> dict[Hashable, int]:
    """Key -> first output-part index of that file.

    Keys are GENERIC: a plain uri for flat-file formats, a (uri, tree) pair for container formats
    holding several objects per file. A key listed twice is refused: a worker derives its part
    index from the partition alone, so two partitions of one file and step would overwrite each
    other's part.
    """
    seen: set[Hashable] = set()
    for k in keys:
        if k in seen:
            raise ValueError(f"duplicate input {k!r}: list each file (or file, tree) once")
        seen.add(k)
    return {k: i * steps_per_file for i, k in enumerate(keys)}


def blind_part_index(partition: Partition, bases: Mapping[Any, int]) -> int:
    """Return the output-part index a worker derives from ITS OWN blind partition.

    File base + blind step — no I/O. The base table may be keyed by ``(uri, tree)`` or plain
    ``uri``.
    """
    if partition.blind_step is None:
        raise ValueError(f"{partition} is not blind; derive its step with step_of() instead")
    pair = (partition.uri, partition.tree)
    if pair in bases:
        return bases[pair] + partition.blind_step
    return bases[partition.uri] + partition.blind_step


def eager_ranges(n_entries: int, steps_per_file: int) -> list[tuple[int, int]]:
    """Return the entry ranges of ``steps_per_file`` even steps over ``n_entries``, all distinct.

    Empty steps are dropped (an empty input keeps one), since equal ranges would map to one step
    in :func:`step_of` and so to one part.
    """
    ranges = [
        ((s * n_entries) // steps_per_file, ((s + 1) * n_entries) // steps_per_file)
        for s in range(steps_per_file)
    ]
    return [r for r in ranges if r[1] > r[0]] or ranges[:1]


def step_of(entry_start: int, entry_stop: int, n_entries: int, steps_per_file: int) -> int:
    """Reconstruct which step an EAGER partition is, exactly.

    ``entry_start`` alone is not invertible (n=5, steps=3 gives starts 0, 1, 3).
    """
    for s in range(steps_per_file):
        if ((s * n_entries) // steps_per_file, ((s + 1) * n_entries) // steps_per_file) == (
            entry_start,
            entry_stop,
        ):
            return s
    raise ValueError(
        f"({entry_start}, {entry_stop}) matches none of {steps_per_file} steps over {n_entries} "
        "rows"
    )


def part_path(destination: str, index: int, *, prefix: str = "part", suffix: str) -> str:
    """Deterministic part naming; the SUFFIX is the specialization's (".parquet", ".root", ...)."""
    return join_part(destination, f"{prefix}-{index:05d}{suffix}")


# ---- where a part lands: a local path or an fsspec URL ------------------------------------------
def is_url(destination: str) -> bool:
    """Return whether ``destination`` contains ``://``, making it an fsspec URL.

    As for a checkpoint store's root.
    """
    return "://" in destination


def join_part(destination: str, name: str) -> str:
    """``name`` under ``destination``.

    Joined by ``/`` with the URL's own spelling kept, or by the OS separator for a local directory.
    """
    if is_url(destination):
        # the strip stops at "://", so a scheme-only root ("memory://") stays a URL
        head, sep, tail = destination.partition("://")
        return f"{head}{sep}{tail.rstrip('/')}/{name}"
    return os.path.join(destination, name)


def url_fs(url: str, **storage_options: Any) -> tuple[Any, str]:
    """``(filesystem, path on it)`` for an fsspec ``url``, with ``storage_options`` given to it."""
    try:
        from fsspec.core import url_to_fs
    except ImportError as exc:
        raise ImportError(
            "a URL needs fsspec — install the optional extra: pip install 'graphed[checkpoint]'"
        ) from exc
    if url.startswith("dir::"):
        # fsspec hands a "dir::" chain the wrapped path, which the dir filesystem nests under
        # itself, and gives the options to the wrapper; the wrapped URL alone is the same root
        warnings.warn(
            "graphed treats 'dir::<url>' as '<url>', because fsspec nests a 'dir::' chain's "
            "wrapped path under itself; pass the wrapped URL instead",
            stacklevel=3,
        )
    # a cached listing would predate what another task or process wrote (fsspec-xrootd, s3)
    options = {"use_listings_cache": False, **storage_options}
    fs, stripped = url_to_fs(url.removeprefix("dir::"), **options)
    return fs, stripped


def info_or_none(fs: Any, path: str) -> dict[str, Any] | None:
    """``fs.info(path)``, or ``None`` only once ``path`` is confirmed absent; other errors raise.

    fsspec-xrootd raises a plain ``OSError`` for a missing path, so such an error is settled by
    listing the parent: absent when that listing succeeds without ``path``, or when it fails
    because the parent is itself confirmed absent.
    """
    try:
        info: dict[str, Any] = fs.info(path)
    except FileNotFoundError:
        return None
    except OSError:
        parent, _, name = path.rstrip("/").rpartition("/")
        try:
            listing = fs.ls(parent, detail=True)
        except OSError:
            if not name or info_or_none(fs, parent) is not None:
                raise
            return None
        if any(entry["name"].rstrip("/").rpartition("/")[2] == name for entry in listing):
            raise
        return None
    return info


def part_fs(path: str, **storage_options: Any) -> tuple[Any, str]:
    """``(filesystem, path on it)`` for a part.

    The pair pyarrow's ``filesystem=`` takes: fsspec's for a URL, with ``storage_options``,
    ``(None, path)`` for a local path, which never imports fsspec.
    """
    if not is_url(path):
        return None, path
    return url_fs(path, **storage_options)


def prepare_part(path: str, **storage_options: Any) -> tuple[Any, str]:
    """Create ``path``'s parent directory on the part's own filesystem; return :func:`part_fs`."""
    fs, where = part_fs(path, **storage_options)
    if fs is None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    else:
        fs.makedirs(where.rsplit("/", 1)[0], exist_ok=True)
    return fs, where


def staging_dir(destination: str, attempt: str) -> str:
    """Return the hidden directory under ``destination`` that task attempt ``attempt`` writes into.

    Beside the final parts, so a move stays on one filesystem; hidden, so dataset readers skip it.
    """
    return join_part(destination, f".graphed-staging-{attempt}")


def staged_file(staged: str, path: str, **storage_options: Any) -> bool:
    """Whether a codec wrote part ``path`` at ``staged``, refusing a directory: a part is one file.

    A codec that wrote nothing there (one that only reports, say) leaves nothing to move.
    """
    fs, where = part_fs(staged, **storage_options)
    if fs is None:
        found, isdir = os.path.lexists(where), os.path.isdir(where)
    else:
        info = info_or_none(fs, where)
        found, isdir = info is not None, info is not None and info["type"] == "directory"
    if isdir:
        raise IsADirectoryError(f"part {path!r} was written as a directory, not one file")
    return found


def commit_part(staged: str, path: str, **storage_options: Any) -> None:
    """Move part ``staged`` to its final ``path``, replacing what is there."""
    fs, source = part_fs(staged, **storage_options)
    _, where = prepare_part(path, **storage_options)
    if fs is None:
        os.replace(source, where)
    else:
        fs.mv(source, where)


def remove_staging(directory: str, **storage_options: Any) -> None:
    """Remove a staging directory and whatever an attempt left in it.

    A failure is logged, never raised: it must not fail or mask the task's outcome.
    """
    fs, where = part_fs(directory, **storage_options)
    try:
        if fs is None:
            shutil.rmtree(where)
            return
        try:
            found = fs.find(where, withdirs=True, detail=True, on_error="raise")
        except OSError:
            # an attempt that wrote nothing never created it
            if info_or_none(fs, where) is not None:
                raise
            return
        # entry by entry, children before parents: fsspec-xrootd's rm(recursive=True) removes a
        # directory as a file
        for path in sorted(found, reverse=True):
            if found[path]["type"] != "directory":
                fs.rm_file(path)
                continue
            try:
                fs.rmdir(path)
            except OSError:
                # an object store's directory is implicit, gone once empty
                if info_or_none(fs, path) is not None:
                    raise
    except FileNotFoundError:
        pass
    except OSError as exc:
        _LOG.warning("could not remove staging directory %s: %s", directory, exc)


# ---- the partitioned-source protocol (read side of the base) ------------------------------------
@runtime_checkable
class PartitionedSource(Protocol):
    """A source DATA object that can be read partition by partition.

    The read-side counterpart of the write plan. Writers (and any partition-wise consumer) dispatch
    on this protocol instead of materializing the whole dataset through the source's lazy loader:
    ``partitions`` describes the dataset's partitioning (BLIND preferred — R7.9: no file opened at
    planning time) and ``read_partition`` reads exactly one partition, restricted to ``columns``
    (``None`` = the source's own selection), with ``resources.open_once`` available for the
    file-locality directive. Implemented by the parquet dataset loader and the ROOT reader
    integration's source.

    A source MAY additionally declare its own read list with an optional
    ``projected_columns(outputs) -> Sequence[str]`` — deliberately NOT a member of this Protocol,
    since adding one would make ``isinstance`` false for every source that lacks it. See
    :func:`declared_columns`. Likewise an optional ``num_entries(partition) -> int``, the entry
    count of ``partition``'s file: it resolves a blind partition's range for an error's label.
    """

    def partitions(self, steps_per_file: int) -> tuple[Partition, ...]:
        """Return the partitions of the source, ``steps_per_file`` per file."""
        ...

    def read_partition(
        self, partition: Partition, columns: Sequence[str] | None, resources: WorkerResources
    ) -> object:
        """Read ``partition``'s ``columns`` (every column when ``None``)."""
        ...


def sources_read(outputs: Sequence[Any]) -> dict[int, object]:
    """Return the sources ``outputs`` read, by node id.

    Their one Session may record several datasets; outputs from more than one are refused.
    """
    session = outputs[0].session
    if any(a.session is not session for a in outputs):
        raise TypeError(
            "all outputs of sources_read must record into one session; call it once per Session"
        )
    reached = frozenset[int]().union(*(session.reachable_sources(a.node_id) for a in outputs))
    return {nid: data for nid, data in session.sources().items() if nid in reached}


def sole_source(outputs: Sequence[Any]) -> tuple[int, object]:
    """Return the node id and data of the one source a write's ``outputs`` read."""
    sources = sources_read(outputs)
    if len(sources) != 1:
        raise TypeError(f"a write needs exactly one source; these arrays read {len(sources)}")
    ((node_id, data),) = sources.items()
    return node_id, data


def declared_columns(source: object, outputs: Sequence[object]) -> tuple[str, ...] | None:
    """Return the read list a source DECLARES for ``outputs``, or ``None`` when it declares none.

    A driver that gets an answer ships it verbatim — unsorted, undeduped, an empty answer honoured
    — and does NOT run its own column computation: a source that maps the graph's field names onto
    something other than file columns (a form-mapped flat-tree reader, say) makes that computation
    meaningless and possibly raising. Asked driver-side, once per driver call, with the output
    arrays that driver evaluates; the built plan carries the result, so no worker asks again.

    The answer is a SEQUENCE of column names — a bare ``str`` would be taken apart into its
    characters.
    """
    hook = getattr(source, "projected_columns", None)
    if not callable(hook):
        return None
    return tuple(hook(tuple(outputs)))


def steps_for(source: object, steps_per_file: int | None) -> int:
    """Return a driver's ``steps_per_file``, or the source's own default when it is ``None``.

    A partitioned source declares that default with an optional ``steps_per_file`` attribute (not
    a protocol member, for the reason ``projected_columns`` is not); without one, a file is one
    step.
    """
    if steps_per_file is not None:
        return steps_per_file
    return (
        int(getattr(source, "steps_per_file", 1)) if isinstance(source, PartitionedSource) else 1
    )
