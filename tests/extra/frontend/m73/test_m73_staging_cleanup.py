"""A task removes its staging directory on a filesystem whose ``rm`` cannot remove a directory."""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import graphed
import graphed.write as gw
from graphed import Session
from graphed.core import Partition
from graphed.core.execution import SequentialRunner
from graphed.errors import StageError
from graphed.numpy import NumpyBackend, NumpyForm

fsspec = pytest.importorskip("fsspec")
from fsspec.implementations.memory import MemoryFileSystem  # noqa: E402
from fsspec.registry import _registry  # noqa: E402
from fsspec.spec import AbstractFileSystem  # noqa: E402


class _Memory(MemoryFileSystem):  # type: ignore[misc]  # fsspec is untyped
    """The memory filesystem under its own scheme."""

    @classmethod
    def _strip_protocol(cls, path: str) -> str:
        return str(MemoryFileSystem._strip_protocol(path.removeprefix(f"{cls.protocol}://")))


class XrootdLike(_Memory):
    """The memory filesystem with fsspec-xrootd 0.5.5's removal, listing cache and missing paths.

    ``rm`` removes each expanded path as a file, and removing a directory as a file fails;
    ``info`` answers from a cached listing of the parent when there is one; only ``mv`` and
    ``invalidate_cache`` drop a cached listing. ``info``, ``ls``, ``rm_file`` and ``rmdir`` of a
    missing path raise a plain ``OSError`` (errno ``None``) with the server's ``[3011]`` text.
    """

    protocol = "xrdmem"
    rm = AbstractFileSystem.rm
    # a walk over ls, not the memory filesystem's scan of its store
    find = AbstractFileSystem.find

    def rm_file(self, path: str) -> None:
        if self.isdir(path):
            raise OSError(
                f"File not removed properly: [3016] Unable to remove {path}; Is a directory"
            )
        try:
            super().rm_file(path)
        except FileNotFoundError as exc:
            raise OSError(f"File not removed properly: [3011] Unable to remove {path}") from exc

    def rmdir(self, path: str) -> None:
        try:
            super().rmdir(path)
        except OSError as exc:
            raise OSError(
                f"Directory not removed properly: [3011] Unable to rmdir {path}"
            ) from exc

    def ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[Any]:
        try:
            listing = super().ls(path, detail=True, **kwargs)
        except FileNotFoundError as exc:
            raise OSError(f"[3011] Unable to stat {path}; No such file or directory") from exc
        self.dircache[self._strip_protocol(path)] = listing
        return listing if detail else [entry["name"] for entry in listing]

    def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        path = self._strip_protocol(path)
        cached = self.dircache.get(path.rsplit("/", 1)[0])
        if cached:
            for entry in cached:
                if entry["name"] == path:
                    return dict(entry)
            raise OSError("_ls_from_cache() failed to function")
        try:
            return dict(super().info(path, **kwargs))
        except FileNotFoundError as exc:
            message = f"[3011] Unable to stat {path}; No such file or directory"
            raise OSError(f"File stat request failed: {message}") from exc

    def invalidate_cache(self, path: str | None = None) -> None:
        if path is None:
            self.dircache.clear()
        else:
            self.dircache.pop(self._strip_protocol(path), None)

    def mv(self, path1: str, path2: str, **kwargs: Any) -> None:
        super().mv(path1, path2, **kwargs)
        self.invalidate_cache(self._parent(path1))
        self.invalidate_cache(self._parent(path2))


class StuckDirectories(XrootdLike):
    """A filesystem where no directory can be removed."""

    protocol = "stuckmem"

    def rmdir(self, path: str) -> None:
        raise OSError(f"Directory not removed properly: {path}")


class S3Like(_Memory):
    """The memory filesystem with an object store's implicit directories.

    As s3fs's ``rmdir`` of a key: a directory goes once empty, and removing it raises.
    """

    protocol = "s3mem"

    def rmdir(self, path: str) -> None:
        super().rmdir(path)
        raise FileNotFoundError(path)


class VanishingDirectories(XrootdLike):
    """A filesystem where a directory is gone by the time its rmdir answers."""

    protocol = "gonemem"

    def rmdir(self, path: str) -> None:
        super().rmdir(path)
        super().rmdir(path)


class FlakyStat(XrootdLike):
    """A filesystem whose server fails to stat one written part."""

    protocol = "flakymem"

    def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        if ".graphed-staging-" in path and path.endswith("/b.json"):
            raise OSError("File stat request failed: [3012] server timeout")
        return super().info(path, **kwargs)


class UnlistableStaging(XrootdLike):
    """A filesystem that cannot list a staging directory."""

    protocol = "unlistmem"

    def ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[Any]:
        if ".graphed-staging-" in path:
            raise OSError("Server failed to provide directory info")
        return super().ls(path, detail=detail, **kwargs)


class FileSource:
    def __call__(self) -> np.ndarray:
        raise AssertionError("the whole-dataset loader must never run inside a plan")

    def partitions(self, steps_per_file: int = 1) -> tuple[Partition, ...]:
        return (Partition.blind("fa", "t", 0, 1),)

    def read_partition(self, partition: Partition, columns: Any, resources: Any) -> np.ndarray:
        return np.arange(3.0)


def json_codec(value: object, path: str, kv: Mapping[str, str] | None) -> None:
    fs, stripped = gw.url_fs(path)
    with fs.open(stripped, "w") as handle:
        json.dump(np.asarray(value).tolist(), handle)


@pytest.fixture
def top(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    registry = _registry
    monkeypatch.setitem(registry, "xrdmem", XrootdLike)
    monkeypatch.setitem(registry, "stuckmem", StuckDirectories)
    monkeypatch.setitem(registry, "s3mem", S3Like)
    monkeypatch.setitem(registry, "flakymem", FlakyStat)
    monkeypatch.setitem(registry, "gonemem", VanishingDirectories)
    monkeypatch.setitem(registry, "unlistmem", UnlistableStaging)
    name = f"/staging-{uuid.uuid4().hex}"
    yield name
    with contextlib.suppress(FileNotFoundError):
        MemoryFileSystem().rm(name, recursive=True)


def nothing_codec(value: object, path: str, kv: Mapping[str, str] | None) -> None:
    """Write no part, as a codec that only reports."""


def _named(part: str) -> Callable[[Partition], str]:
    return lambda partition: f"sub/{part}.json"


def _plan(
    destination: str,
    reduce: Any = None,
    codec: Any = json_codec,
    divide: bool = False,
    parts: tuple[str, ...] = ("fa",),
) -> Any:
    x = Session(NumpyBackend()).source(
        "x", form=NumpyForm(np.dtype("float64"), shape=(None,)), data=FileSource()
    )
    # a subdirectory in the part's name leaves a directory inside the staging one
    writes = [
        gw.PartWrite(
            array=x / 0.0 if divide else x,
            destination=destination,
            name=_named(part),
            codec=codec,
        )
        for part in parts
    ]
    plan = graphed.aggregate_plan(
        reduce=reduce or (lambda vs: [v for v in vs if isinstance(v, str)]),
        combine=lambda a, b: a + b,
        empty=list,
        writes=writes,
    )
    # an evaluation that fails before any part is written
    return graphed.raise_on_floating_point(plan) if divide else plan


def _left(top: str) -> list[str]:
    return sorted(MemoryFileSystem().find(top, withdirs=True))


def test_a_committed_part_leaves_no_staging_directory(top: str) -> None:
    assert SequentialRunner().run(_plan(f"xrdmem://{top}")).value == [
        f"xrdmem://{top}/sub/fa.json"
    ]
    assert _left(top) == [top, f"{top}/sub", f"{top}/sub/fa.json"]
    assert json.loads(MemoryFileSystem().cat_file(f"{top}/sub/fa.json")) == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("scheme", ["xrdmem", "s3mem", "gonemem"])
def test_a_failed_attempt_leaves_no_staging_directory_and_earlier_parts_intact(
    scheme: str, top: str
) -> None:
    SequentialRunner().run(_plan(f"{scheme}://{top}"))

    def refuse(values: list[object]) -> list[str]:
        raise RuntimeError("reduce failed")

    with pytest.raises(Exception, match="reduce failed"):
        SequentialRunner().run(_plan(f"{scheme}://{top}", refuse))
    assert _left(top) == [top, f"{top}/sub", f"{top}/sub/fa.json"]
    assert json.loads(MemoryFileSystem().cat_file(f"{top}/sub/fa.json")) == [0.0, 1.0, 2.0]


def test_a_failed_cleanup_is_logged_and_the_task_still_succeeds(
    top: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="graphed.write"):
        value = SequentialRunner().run(_plan(f"stuckmem://{top}")).value
    assert value == [f"stuckmem://{top}/sub/fa.json"]
    assert json.loads(MemoryFileSystem().cat_file(f"{top}/sub/fa.json")) == [0.0, 1.0, 2.0]
    (record,) = [r for r in caplog.records if r.name == "graphed.write"]
    assert ".graphed-staging-" in record.getMessage()
    assert "Directory not removed properly" in record.getMessage()


def test_a_listing_cached_before_the_attempt_does_not_hide_its_staging_directory(top: str) -> None:
    SequentialRunner().run(_plan(f"xrdmem://{top}"))
    gw.url_fs(f"xrdmem://{top}")[0].ls(top)
    SequentialRunner().run(_plan(f"xrdmem://{top}"))
    assert _left(top) == [top, f"{top}/sub", f"{top}/sub/fa.json"]


def test_a_codec_that_writes_nothing_leaves_nothing(
    top: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="graphed.write"):
        SequentialRunner().run(_plan(f"xrdmem://{top}", codec=nothing_codec))
    assert _left(top) == [top]
    assert not [r for r in caplog.records if r.name == "graphed.write"]


@pytest.mark.parametrize("local", [True, False], ids=["local", "url"])
def test_a_task_failing_before_any_write_logs_nothing(
    local: bool, top: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    destination = str(tmp_path / "out") if local else f"xrdmem://{top}"
    with (
        caplog.at_level(logging.WARNING, logger="graphed.write"),
        pytest.raises(StageError, match="FloatingPointError"),
    ):
        SequentialRunner().run(_plan(destination, divide=True))
    assert not (tmp_path / "out").exists()
    assert _left(top) == []
    assert not [r for r in caplog.records if r.name == "graphed.write"]


def test_a_written_part_that_cannot_be_stated_fails_its_task_and_commits_nothing(
    top: str,
) -> None:
    with pytest.raises(OSError, match="server timeout"):
        SequentialRunner().run(_plan(f"flakymem://{top}", parts=("a", "b")))
    assert _left(top) == [top]


def test_a_part_whose_absence_cannot_be_confirmed_fails_its_task(top: str) -> None:
    with pytest.raises(OSError, match="directory info"):
        SequentialRunner().run(_plan(f"unlistmem://{top}", codec=nothing_codec))


def test_a_staging_directory_that_cannot_be_listed_is_logged(
    top: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="graphed.write"):
        value = SequentialRunner().run(_plan(f"unlistmem://{top}")).value
    assert value == [f"unlistmem://{top}/sub/fa.json"]
    (record,) = [r for r in caplog.records if r.name == "graphed.write"]
    assert "directory info" in record.getMessage()


class Unreachable:
    """A filesystem that can neither stat nor list anything."""

    def info(self, path: str) -> dict[str, Any]:
        raise OSError(f"File stat request failed: {path}")

    def ls(self, path: str, detail: bool = True) -> list[Any]:
        raise OSError(f"Server failed to provide directory info: {path}")


def test_absence_that_cannot_be_confirmed_up_to_the_root_raises() -> None:
    with pytest.raises(OSError, match="directory info"):
        gw.info_or_none(Unreachable(), "/eos/a/b.json")
