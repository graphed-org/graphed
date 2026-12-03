"""A checkpoint store on a filesystem with fsspec-xrootd 0.5.5's missing paths and ``cat_file``."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from graphed.checkpoint import FsspecStore, Store

fsspec = pytest.importorskip("fsspec")
from fsspec.implementations.memory import MemoryFileSystem  # noqa: E402
from fsspec.registry import _registry  # noqa: E402

_DATA = b"hello world" * 100


class XrootdLike(MemoryFileSystem):  # type: ignore[misc]  # fsspec is untyped
    """The memory filesystem with fsspec-xrootd 0.5.5's semantics, as measured on EOS.

    ``info``, ``ls`` and ``cat_file`` of a missing path raise a plain ``OSError`` (errno ``None``)
    with the server's ``[3011]`` text; ``cat_file`` requires ``start`` and ``end``.
    """

    protocol = "xrdstore"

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


@pytest.fixture
def root(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setitem(_registry, "xrdstore", XrootdLike)
    monkeypatch.setitem(_registry, "downstore", Unreachable)
    name = f"/store-{uuid.uuid4().hex}"
    yield name
    MemoryFileSystem().rm(name, recursive=True)


def test_a_blob_round_trips_and_a_missing_one_reads_as_none(root: str) -> None:
    store = FsspecStore(f"xrdstore://{root}")
    digest = store.put(_DATA)
    assert store.get(digest) == _DATA
    assert store.get(Store.content_hash(b"never written")) is None


def test_a_blob_the_server_cannot_stat_or_open_raises(root: str) -> None:
    digest = FsspecStore(f"xrdstore://{root}").put(_DATA)
    store = FsspecStore(f"downstore://{root}")
    with pytest.raises(OSError, match="server timeout"):
        store.put(_DATA)
    with pytest.raises(OSError, match="server timeout"):
        store.get(digest)
