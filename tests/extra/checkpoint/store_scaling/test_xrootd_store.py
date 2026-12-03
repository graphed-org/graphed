"""A checkpoint store on a filesystem with fsspec-xrootd 0.5.5's semantics."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any, ClassVar

import pytest

from graphed.checkpoint import FsspecStore, Store, resumable, run_resumable
from graphed.checkpoint.resume import _Resumable
from graphed.core import DurablePlan, OpSpec, Partition, SequentialRunner

fsspec = pytest.importorskip("fsspec")
from fsspec.implementations.memory import MemoryFile, MemoryFileSystem  # noqa: E402
from fsspec.registry import _registry  # noqa: E402
from fsspec.spec import AbstractFileSystem  # noqa: E402

_DATA = b"hello world" * 100


class InPlaceWriter:
    """A file opened for writing whose bytes are visible under its name as they are written."""

    def __init__(self, fs: XrootdLike, path: str) -> None:
        self.fs, self.path, self.data = fs, path, b""

    def write(self, data: bytes) -> int:
        half = len(data) // 2
        for part in (data[:half], data[half:]):
            if self.fs.fail_writes and self.data:
                raise OSError("File did not write properly: [3012] server timeout")
            self.data += part
            self.fs.store[self.path] = MemoryFile(self.fs, self.path, self.data)
            self.fs.seen.append(self.fs.visible())
        return len(data)

    def __enter__(self) -> InPlaceWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class XrootdLike(MemoryFileSystem):  # type: ignore[misc]  # fsspec is untyped
    """The memory filesystem with fsspec-xrootd 0.5.5's semantics.

    ``info``, ``ls`` and ``cat_file`` of a missing path raise a plain ``OSError`` (errno ``None``)
    with the server's ``[3011]`` text; ``cat_file`` requires ``start`` and ``end``, and
    ``cat_ranges`` integer bounds; ``pipe_file`` is not implemented; a file opened for writing
    fills in place. ``seen`` keeps what a reader would find outside ``.tmp`` at each step of a
    write.
    """

    protocol = "xrdstore"
    # a walk over ls, not the memory filesystem's scan of its store
    find = AbstractFileSystem.find
    fail_writes = False
    seen: ClassVar[list[dict[str, bytes]]] = []

    def visible(self) -> dict[str, bytes]:
        return {
            path: bytes(MemoryFileSystem.cat_file(self, path))
            for path in list(self.store)
            if "/.tmp/" not in path
        }

    def _open(self, path: str, mode: str = "rb", **kwargs: Any) -> Any:
        if "w" in mode:
            return InPlaceWriter(self, self._strip_protocol(path))
        return super()._open(path, mode=mode, **kwargs)

    @classmethod
    def _strip_protocol(cls, path: str) -> str:
        return str(MemoryFileSystem._strip_protocol(path.removeprefix(f"{cls.protocol}://")))

    def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            return dict(super().info(path, **kwargs))
        except FileNotFoundError as exc:
            raise OSError(f"File stat request failed: [3011] Unable to stat {path}") from exc

    def ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[Any]:
        try:
            return list(super().ls(path, detail=detail, **kwargs))
        except FileNotFoundError as exc:
            raise OSError(f"[3011] Unable to stat {path}") from exc

    def pipe_file(self, path: str, value: bytes, **kwargs: Any) -> None:
        raise NotImplementedError

    def cat_ranges(
        self, paths: list[str], starts: list[Any], ends: list[Any], **kwargs: Any
    ) -> list[bytes]:
        # the vector read sizes each range by arithmetic on its bounds
        for start, end in zip(starts, ends, strict=True):
            range(start + 1, end)
        return list(super().cat_ranges(paths, starts, ends, **kwargs))

    def cat_file(self, path: str, start: int | None, end: int | None, **kwargs: Any) -> bytes:
        try:
            return bytes(super().cat_file(path, start=start, end=end, **kwargs))
        except FileNotFoundError as exc:
            message = f"[3011] Unable to open file {path}; No such file or directory"
            raise OSError(f"Failed to open file: {message}") from exc


class Unreachable(XrootdLike):
    """A server that fails to stat or read an existing blob."""

    protocol = "downstore"

    def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        if "/objects/" in path:
            raise OSError("File stat request failed: [3012] server timeout")
        return super().info(path, **kwargs)

    def cat_file(self, path: str, start: int | None, end: int | None, **kwargs: Any) -> bytes:
        if "/objects/" in path:
            raise OSError("Bytes failed to read from open file: [3012] server timeout")
        return super().cat_file(path, start, end, **kwargs)


class FailingWrite(XrootdLike):
    """A server whose writes fail partway."""

    protocol = "failstore"
    fail_writes = True


class FlakyRead(XrootdLike):
    """A server whose first read of each blob fails."""

    protocol = "flakystore"
    failed: ClassVar[set[str]] = set()

    def cat_file(self, path: str, start: int | None, end: int | None, **kwargs: Any) -> bytes:
        if "/objects/" in path and path not in self.failed:
            self.failed.add(path)
            raise OSError("Bytes failed to read from open file: [3012] server timeout")
        return super().cat_file(path, start, end, **kwargs)


@pytest.fixture
def root(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setitem(_registry, "xrdstore", XrootdLike)
    monkeypatch.setitem(_registry, "downstore", Unreachable)
    monkeypatch.setitem(_registry, "flakystore", FlakyRead)
    monkeypatch.setitem(_registry, "failstore", FailingWrite)
    monkeypatch.setattr(XrootdLike, "seen", [])
    name = f"/store-{uuid.uuid4().hex}"
    yield name
    MemoryFileSystem().rm(name, recursive=True)


def test_a_blob_and_a_record_round_trip_and_a_missing_blob_reads_as_none(root: str) -> None:
    store = FsspecStore(f"xrdstore://{root}")
    digest = store.put(_DATA)
    assert store.get(digest) == _DATA
    assert store.get(Store.content_hash(b"never written")) is None
    store.record_dead({"task": "t"})
    assert store.dead_letters() == [{"task": "t"}]


def test_a_blob_the_server_cannot_stat_or_read_is_rewritten_by_put_and_raises_on_get(
    root: str,
) -> None:
    digest = FsspecStore(f"xrdstore://{root}").put(_DATA)
    store = FsspecStore(f"downstore://{root}")
    assert store.put(_DATA) == digest
    with pytest.raises(OSError, match="server timeout"):
        store.get(digest)


def test_a_read_that_fails_once_on_a_present_blob_is_read_again(root: str) -> None:
    digest = FsspecStore(f"xrdstore://{root}").put(_DATA)
    assert FsspecStore(f"flakystore://{root}").get(digest) == _DATA


def _whole(root: str) -> dict[str, bytes]:
    fs = MemoryFileSystem()
    return {p: bytes(fs.cat_file(p)) for p in fs.find(root) if "/.tmp/" not in p}


def test_a_reader_never_sees_a_blob_or_record_half_written(root: str) -> None:
    store = FsspecStore(f"xrdstore://{root}")
    store.put(_DATA)
    store.put(b"other")
    store.record_dead({"task": "t"})
    whole = _whole(root)
    assert XrootdLike.seen
    for visible in XrootdLike.seen:
        assert {p: v for p, v in visible.items() if p.startswith(root)}.items() <= whole.items()


def test_a_failed_write_leaves_no_final_name_and_a_later_put_succeeds(root: str) -> None:
    with pytest.raises(OSError, match="server timeout"):
        FsspecStore(f"failstore://{root}").put(_DATA)
    with pytest.raises(OSError, match="server timeout"):
        FsspecStore(f"failstore://{root}").record_dead({"task": "t"})
    assert _whole(root) == {}
    store = FsspecStore(f"xrdstore://{root}")
    digest = store.put(_DATA)
    assert store.get(digest) == _DATA
    assert store.dead_letters() == []


def process(p: Partition, _r: Any) -> int:
    if p.uri == "mem://bad":
        raise RuntimeError("poisoned partition")
    return p.entry_stop - p.entry_start


def combine(a: int, b: int) -> int:
    return a + b


def empty() -> int:
    return 0


def _plan(*uris: str) -> DurablePlan:
    def op(fn: Any) -> OpSpec:
        return OpSpec("ref", f"t:{fn.__name__}", live=fn)

    return DurablePlan(
        ir=b"xrootd-store",
        process=op(process),
        combine=op(combine),
        empty=op(empty),
        partitions=tuple(Partition(u, "t", 0, i + 1) for i, u in enumerate(uris)),
    )


def test_a_resumed_run_reuses_every_task_and_reads_its_dead_letters(root: str) -> None:
    plan = _plan("mem://a", "mem://b", "mem://c")
    store = FsspecStore(f"xrdstore://{root}/run")
    first, again = run_resumable(plan, store), run_resumable(plan, store)
    assert (first.value, first.report.executed, first.report.skipped) == (6, 3, 0)
    assert (again.value, again.report.executed, again.report.skipped) == (6, 0, 3)
    assert len(store.completed()) == 3
    wrapped = f"xrdstore://{root}/wrapped"
    assert SequentialRunner().run(resumable(plan, wrapped)).value == 6
    runtime = resumable(plan, wrapped)
    assert SequentialRunner().run(runtime).value == 6
    assert isinstance(runtime.process, _Resumable) and runtime.process.reused == 3
    dead = FsspecStore(f"xrdstore://{root}/dead")
    run_resumable(_plan("mem://a", "mem://bad"), dead, error_budget=1)
    letters = [(d["uri"], d["error_type"]) for d in dead.dead_letters()]
    assert letters == [("mem://bad", "RuntimeError")]
