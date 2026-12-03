"""The checkpoint store at a URL: :class:`FsspecStore`, on any fsspec filesystem.

The layout mirrors :class:`~graphed.checkpoint.Store`, with one change forced by object stores,
which cannot append in place: each log file becomes a prefix of one-record objects.

- ``<root>/objects/<sha256>`` holds the blobs, with the same names and bytes as the local store.
- ``<root>/journal.log/``, ``<root>/journal.<node>.log/`` and ``<root>/dead_letter.log/`` hold one
  object per record, each the exact line ``Store`` would append for the same call. The object name
  is ``<writer>-<seq>``: ``writer`` is fixed per instance and process (creation time plus a random
  id) and ``seq`` counts that writer's records. Records replay in name order, so order is exact
  within a writer and follows creation time across writers.

A blob write is one whole-object write, and ``get`` verifies the bytes against the name. A torn or
tampered object is therefore never served. ``put`` of a present blob costs one ``info`` request,
not a read, and rewrites a copy of the wrong size or one this instance's ``get`` refused; a
same-size corruption that no instance has read stays until a ``get`` refuses it.
Identical-content writers need no exclusion, because they write the same bytes to the same name.
"""

from __future__ import annotations

import copy
import glob
import os
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Any

from ..write import info_or_none, url_fs
from .store import (
    ENVIRONMENT_JOURNAL,
    Completed,
    Store,
    _done_record,
    _parse_record,
    _record_line,
    _replay,
)

# a record object is written once and never changes, so a parsed one is kept for every later
# listing
_RECORDS: dict[tuple[Any, str], Any] = {}
_RECORDS_LOCK = threading.Lock()


class FsspecStore:
    """A :class:`~graphed.checkpoint.CheckpointStore` rooted at an fsspec ``url``.

    ``storage_options`` pass through to :func:`fsspec.core.url_to_fs` (credentials, endpoint, ...).
    ``node`` selects the writer's own journal prefix, as for :class:`~graphed.checkpoint.Store`.
    A root belongs to one store class: ``Store`` and ``FsspecStore`` cannot share a directory,
    because a log is a file for one and a prefix for the other.
    """

    def __init__(self, url: str, node: str | None = None, **storage_options: Any) -> None:
        """Open the store at ``url``; ``node`` names this writer's own journal."""
        self.url = url
        self.storage_options = storage_options
        self.node = node
        # a caching backend (s3) would serve a listing taken before another process wrote
        self.fs, self.root = url_fs(url, **{**storage_options, "use_listings_cache": False})
        self.objects = f"{self.root}/objects"
        journal_name = "journal.log" if node is None else f"journal.{node}.log"
        self.journal_path = f"{self.root}/{journal_name}"
        self.dead_letter_path = f"{self.root}/dead_letter.log"
        # file:// does not create parent directories on write
        for prefix in (self.objects, self.journal_path, self.dead_letter_path):
            self.fs.makedirs(prefix, exist_ok=True)
        self._lock = threading.Lock()
        self._bad: set[str] = set()
        self._tmp: str | None = None
        # protocol is a str, tuple or list by filesystem; the record cache key must be hashable
        self._protocol = str(self.fs.protocol)
        self._new_writer()

    # ---- content-addressed blobs ----------------------------------------------------------------
    def put(self, data: bytes) -> str:
        """Store ``data`` under its content hash and return the hash."""
        digest = Store.content_hash(data)
        path = f"{self.objects}/{digest}"
        if digest in self._bad or self._size(path) != len(data):
            self._write(path, data)
            self._bad.discard(digest)
        return digest

    def _size(self, path: str) -> int | None:
        try:
            size: int | None = self.fs.info(path)["size"]
        # any failure, not only FileNotFoundError (fsspec-xrootd's missing path is a plain
        # OSError): rewriting a content-addressed blob is harmless, and confirming its absence
        # would list objects/ on every put
        except OSError:
            return None
        return size

    def _write(self, path: str, data: bytes) -> None:
        try:
            self.fs.pipe_file(path, data)
            return
        # fsspec-xrootd 0.5.5 does not implement pipe_file
        except NotImplementedError:
            pass
        # an open file fills in place, so it is written beside the store and renamed into place:
        # a reader of the final name sees nothing or all of it. A failed write may leave its
        # uniquely named temporary in <root>/.tmp, which nothing reads.
        if self._tmp is None:
            self.fs.makedirs(f"{self.root}/.tmp", exist_ok=True)
            self._tmp = f"{self.root}/.tmp"
        tmp = f"{self._tmp}/{uuid.uuid4().hex}"
        with self.fs.open(tmp, "wb") as handle:
            handle.write(data)
        self.fs.mv(tmp, path)

    def get(self, digest: str) -> bytes | None:
        """Return the blob named ``digest``.

        ``None`` when it is absent or its bytes do not hash to it.
        """
        path = f"{self.objects}/{digest}"
        try:
            # start and end spelled out: fsspec-xrootd 0.5.5's cat_file requires them
            data: bytes = self.fs.cat_file(path, start=None, end=None)
        except FileNotFoundError:
            return None
        except OSError:
            if info_or_none(self.fs, path) is None:
                return None
            # written since the read, or the read failed: one more read answers which
            data = self.fs.cat_file(path, start=None, end=None)
        if Store.content_hash(data) == digest:
            return data
        self._bad.add(digest)
        return None

    # ---- manifest / journal ---------------------------------------------------------------------
    def record_done(
        self,
        task_id: str,
        partition: str,
        blob: str,
        *,
        stage: str = "",
        deps: tuple[str, ...] = (),
    ) -> None:
        """Journal ``task_id`` as done with its result blob."""
        self._append(self.journal_path, _done_record(task_id, partition, blob, stage, deps))

    def record_environment(self, task_id: str, blob: str) -> None:
        """Append an environment record under its own prefix, ``journal.environment.log/``."""
        prefix = f"{self.root}/{ENVIRONMENT_JOURNAL}"
        self.fs.makedirs(prefix, exist_ok=True)
        self._append(prefix, _done_record(task_id, "", blob, "environment", ()))

    def completed(self) -> Completed:
        """Replay the union of every writer's journal prefix into ``task_id -> JournalEntry``."""
        present = {path.rsplit("/", 1)[-1] for path in self.fs.find(self.objects)}
        return _replay(
            self._records(f"{glob.escape(self.root)}/journal*.log/*"), present.__contains__
        )

    # ---- dead-letter set ------------------------------------------------------------------------
    def record_dead(self, descriptor: Mapping[str, object]) -> None:
        """Append ``descriptor`` to the dead-letter log."""
        self._append(self.dead_letter_path, dict(descriptor))

    def dead_letters(self) -> list[dict[str, object]]:
        """Return every dead-letter record."""
        return copy.deepcopy(self._records(f"{glob.escape(self.dead_letter_path)}/*"))

    # ---- internals ------------------------------------------------------------------------------
    def _new_writer(self) -> None:
        self._pid = os.getpid()
        self._writer = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
        self._seq = 0

    def _append(self, prefix: str, record: Mapping[str, object]) -> None:
        # a lock, not itertools.count: free-threaded builds make no promise for the latter
        with self._lock:
            # a forked copy inherits the parent's writer and count, so it would reuse its names
            if self._pid != os.getpid():
                self._new_writer()
            seq = self._seq
            self._seq += 1
        self._write(f"{prefix}/{self._writer}-{seq:012d}", _record_line(record).encode())

    def _records(self, pattern: str) -> list[Any]:
        # the root is escaped because a user's path is data, not glob syntax
        found = self.fs.glob(pattern, detail=True)
        paths = sorted(found)
        if not paths:
            return []
        # async fsspec (2025.9 and older) returns a failed read in the list whatever on_error says
        # a record is one small object: s3fs's concurrent-read path would spend a HEAD on each to
        # size it
        opts = {"max_concurrency": 1} if hasattr(self.fs, "max_concurrency") else {}
        keys = [(self._protocol, path) for path in paths]
        with _RECORDS_LOCK:
            missing = [path for path, key in zip(paths, keys, strict=True) if key not in _RECORDS]
        if missing:
            # bounds from the listing: fsspec-xrootd's vector read cannot take None
            ends = [found[path]["size"] for path in missing]
            data = self.fs.cat_ranges(missing, [0] * len(missing), ends, **opts)
            for raw in data:
                if isinstance(raw, Exception):
                    raise raw
            with _RECORDS_LOCK:
                for path, raw in zip(missing, data, strict=True):
                    if (rec := _parse_record(raw)) is not None:
                        _RECORDS[(self._protocol, path)] = rec
        with _RECORDS_LOCK:
            return [rec for key in keys if (rec := _RECORDS.get(key)) is not None]
