"""A task ships its frames as one blob that only a failure decodes, in a worker process too."""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import awkward as ak
import pytest

import graphed
import graphed.awkward as ga
import graphed.debug as gd
from graphed.core import LocalResources, Partition, Plan, SequentialRunner
from graphed.execute import PackedFrames


def _touch(path: str) -> str:
    Path(path).touch()
    return "marker"


class _Marker:
    """Unpickles by touching ``path``: its file exists once the frames holding it are decoded."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return _touch, (self.path,)


def _first(values: list[Any]) -> Any:
    return values[0]


def _add(a: Any, b: Any) -> Any:
    return a + b


def _zero() -> float:
    return 0.0


def _run(process: Any, partition: Partition) -> Any:
    return process(partition, LocalResources())


def _plan(tmp_path: Path, *, fail: bool) -> tuple[Plan[Any], int, Path]:
    pytest.importorskip("pyarrow")
    tmp_path.mkdir(exist_ok=True)
    path = str(tmp_path / "e.parquet")
    ak.to_parquet(ak.Array({"x": [1.0, 2.0, 3.0]}), path)
    x = ga.from_parquet("events", [path], session=graphed.Session(ga.AwkwardBackend())).x
    line = sys._getframe().f_lineno + 1
    out = x[x > 100.0][0] if fail else x[x > 0.0][0]
    plan = graphed.aggregate_plan(out, reduce=_first, combine=_add, empty=_zero)
    assert isinstance(plan, Plan)
    shipped: Any = plan.process
    assert isinstance(shipped.frames, PackedFrames)
    marker = tmp_path / "decoded"
    frames = (*shipped.frames, ((10**6, None), ("m.py", 1, "f", "x", (_Marker(str(marker)),))))
    process = dataclasses.replace(shipped, frames=PackedFrames.pack(frames))
    return dataclasses.replace(plan, process=process), line, marker


def test_the_shipped_frames_are_one_blob(tmp_path: Path) -> None:
    _, _, marker = _plan(tmp_path, fail=False)
    assert not marker.exists()
    assert not PackedFrames.pack(()) and list(PackedFrames.pack(())) == []


def test_a_worker_decodes_the_frames_only_when_a_task_fails(tmp_path: Path) -> None:
    clean, _, clean_marker = _plan(tmp_path / "clean", fail=False)
    failing, line, failing_marker = _plan(tmp_path / "failing", fail=True)
    with mp.get_context("spawn").Pool(processes=1) as pool:
        assert pool.apply(_run, (clean.process, clean.tasks[0].partition)) == [1.0]
        with pytest.raises(gd.StageError) as info:
            pool.apply(_run, (failing.process, failing.tasks[0].partition))
    assert not clean_marker.exists()
    assert failing_marker.exists()
    frame = info.value.user_frame
    assert (frame.filename, frame.lineno, info.value.cause_type) == (__file__, line, "IndexError")


def test_a_failing_task_in_process_names_the_users_line(tmp_path: Path) -> None:
    failing, line, marker = _plan(tmp_path, fail=True)
    with pytest.raises(gd.StageError) as info:
        SequentialRunner().run(failing)
    assert (info.value.user_frame.lineno, marker.exists()) == (line, True)
