"""A task removes its staging directory on a filesystem whose ``rm`` cannot remove a directory."""

from __future__ import annotations

import importlib
import json
import logging
import uuid
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import pytest

import graphed
import graphed.write as gw
from graphed import Session
from graphed.core import Partition
from graphed.core.execution import SequentialRunner
from graphed.numpy import NumpyBackend, NumpyForm

fsspec = pytest.importorskip("fsspec")
from fsspec.implementations.memory import MemoryFileSystem  # noqa: E402
from fsspec.spec import AbstractFileSystem  # noqa: E402


class XrootdLike(MemoryFileSystem):  # type: ignore[misc]  # fsspec is untyped
    """The memory filesystem with fsspec-xrootd 0.5.5's removal.

    ``rm`` removes each expanded path as a file, and removing a directory as a file fails.
    """

    protocol = "xrdmem"
    rm = AbstractFileSystem.rm

    @classmethod
    def _strip_protocol(cls, path: str) -> str:
        return str(MemoryFileSystem._strip_protocol("memory://" + path.removeprefix("xrdmem://")))

    def rm_file(self, path: str) -> None:
        if self.isdir(path):
            raise OSError(
                f"File not removed properly: [3016] Unable to remove {path}; Is a directory"
            )
        super().rm_file(path)


class StuckDirectories(XrootdLike):
    """A filesystem where no directory can be removed."""

    protocol = "stuckmem"

    @classmethod
    def _strip_protocol(cls, path: str) -> str:
        return str(
            MemoryFileSystem._strip_protocol("memory://" + path.removeprefix("stuckmem://"))
        )

    def rmdir(self, path: str) -> None:
        raise OSError(f"Directory not removed properly: {path}")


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
    registry = importlib.import_module("fsspec.registry")._registry
    monkeypatch.setitem(registry, "xrdmem", XrootdLike)
    monkeypatch.setitem(registry, "stuckmem", StuckDirectories)
    name = f"/staging-{uuid.uuid4().hex}"
    yield name
    MemoryFileSystem().rm(name, recursive=True)


def _plan(destination: str, reduce: Any = None) -> Any:
    x = Session(NumpyBackend()).source(
        "x", form=NumpyForm(np.dtype("float64"), shape=(None,)), data=FileSource()
    )
    # a subdirectory in the part's name leaves a directory inside the staging one
    write = gw.PartWrite(
        array=x, destination=destination, name=lambda p: f"sub/{p.uri}.json", codec=json_codec
    )
    return graphed.aggregate_plan(
        reduce=reduce or (lambda vs: [v for v in vs if isinstance(v, str)]),
        combine=lambda a, b: a + b,
        empty=list,
        writes=[write],
    )


def _left(top: str) -> list[str]:
    return sorted(MemoryFileSystem().find(top, withdirs=True))


def test_a_committed_part_leaves_no_staging_directory(top: str) -> None:
    assert SequentialRunner().run(_plan(f"xrdmem://{top}")).value == [
        f"xrdmem://{top}/sub/fa.json"
    ]
    assert _left(top) == [top, f"{top}/sub", f"{top}/sub/fa.json"]
    assert json.loads(MemoryFileSystem().cat_file(f"{top}/sub/fa.json")) == [0.0, 1.0, 2.0]


def test_a_failed_attempt_leaves_no_staging_directory_and_earlier_parts_intact(top: str) -> None:
    SequentialRunner().run(_plan(f"xrdmem://{top}"))

    def refuse(values: list[object]) -> list[str]:
        raise RuntimeError("reduce failed")

    with pytest.raises(Exception, match="reduce failed"):
        SequentialRunner().run(_plan(f"xrdmem://{top}", refuse))
    assert _left(top) == [top, f"{top}/sub", f"{top}/sub/fa.json"]
    assert json.loads(MemoryFileSystem().cat_file(f"{top}/sub/fa.json")) == [0.0, 1.0, 2.0]


def test_a_failed_cleanup_is_logged_and_the_task_still_succeeds(
    top: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="graphed.write"):
        value = SequentialRunner().run(_plan(f"stuckmem://{top}")).value
    assert value == [f"stuckmem://{top}/sub/fa.json"]
    assert json.loads(MemoryFileSystem().cat_file(f"{top}/sub/fa.json")) == [0.0, 1.0, 2.0]
    (record,) = caplog.records
    assert ".graphed-staging-" in record.getMessage()
    assert "Directory not removed properly" in record.getMessage()
