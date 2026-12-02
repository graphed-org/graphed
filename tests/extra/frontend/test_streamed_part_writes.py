"""A task writes each part once its values are computed; a failed task leaves no final part."""

from __future__ import annotations

import json
import os
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import graphed
import graphed.write as gw
from graphed import Array, Session
from graphed.core import Partition
from graphed.core.execution import SequentialRunner
from graphed.errors import StageError
from graphed.numpy import NumpyBackend, NumpyForm

DATA = np.arange(0.0, 8.0)
N = 4


class Source:
    """One in-memory file, two steps."""

    def __call__(self) -> np.ndarray:
        raise AssertionError("the whole-dataset loader must never run inside a plan")

    def partitions(self, steps_per_file: int = 1) -> tuple[Partition, ...]:
        return tuple(Partition.blind("f", "t", s, steps_per_file) for s in range(steps_per_file))

    def read_partition(self, partition: Partition, columns: Any, resources: Any) -> np.ndarray:
        part = partition.resolve(len(DATA))
        return DATA[part.entry_start : part.entry_stop]


class Recorder:
    """Weakly tracks every evaluated value; snapshots which are alive at each evaluation."""

    def __init__(self) -> None:
        self.values: list[weakref.ref[Any]] = []
        self.alive_at_eval: list[set[int]] = []
        self.parts: list[int] = []
        self.codec_calls = 0
        self.fail_eval_after_codec = False

    def alive(self) -> set[int]:
        return {i for i, ref in enumerate(self.values) if ref() is not None}

    def index_of(self, value: object) -> int:
        return next(i for i, ref in enumerate(self.values) if ref() is value)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    rec = Recorder()
    real = NumpyBackend.eval_stage

    def eval_stage(
        self: NumpyBackend, op: str, inputs: Sequence[Any], params: Mapping[str, Any]
    ) -> Any:
        if rec.fail_eval_after_codec and rec.codec_calls:
            raise RuntimeError("evaluation fails after the first part is written")
        rec.alive_at_eval.append(rec.alive())
        out = real(self, op, inputs, params)
        rec.values.append(weakref.ref(out))
        return out

    monkeypatch.setattr(NumpyBackend, "eval_stage", eval_stage)
    return rec


def codec_for(rec: Recorder, fail_on: int | None = None) -> Any:
    def codec(value: object, path: str, kv: Mapping[str, str] | None) -> None:
        rec.codec_calls += 1
        rec.parts.append(rec.index_of(value))
        with open(path, "w") as handle:
            json.dump(np.asarray(value).tolist(), handle)
        if rec.codec_calls == fail_on:
            raise OSError("the codec fails after writing its part")

    return codec


def by_step(k: int) -> Any:
    return lambda p: f"w{k}-{p.blind_step}.json"


def paths_of(values: list[object]) -> list[str]:
    return [v for v in values if isinstance(v, str)]


def run(out: Path | str, codec: Any, reduce: Any = paths_of, raising: bool = False) -> list[str]:
    session = Session(NumpyBackend())
    x: Array = session.source(
        "x", form=NumpyForm(np.dtype("float64"), shape=(None,)), data=Source()
    )
    writes = [
        gw.PartWrite(
            array=(x + float(k)) * 2.0, destination=str(out), name=by_step(k), codec=codec
        )
        for k in range(N)
    ]
    plan = graphed.aggregate_plan(
        reduce=reduce,
        combine=lambda a, b: a + b,
        empty=list,
        steps_per_file=2,
        writes=writes,
    )
    if raising:
        plan = graphed.raise_on_floating_point(plan)
    value: list[str] = SequentialRunner().run(plan).value
    return value


def test_each_part_is_released_before_the_next_part_is_evaluated(
    recorder: Recorder, tmp_path: Path
) -> None:
    paths = run(tmp_path, codec_for(recorder))
    assert len(paths) == 2 * N and all(os.path.exists(p) for p in paths)
    parts = set(recorder.parts)
    assert len(parts) == 2 * N
    assert max(len(alive & parts) for alive in recorder.alive_at_eval) <= 1


@pytest.mark.parametrize("failure", ["codec", "evaluation"])
def test_a_failed_task_leaves_no_final_part_and_a_retry_writes_all(
    recorder: Recorder, tmp_path: Path, failure: str
) -> None:
    if failure == "evaluation":
        recorder.fail_eval_after_codec = True
    with pytest.raises(OSError if failure == "codec" else StageError):
        run(tmp_path, codec_for(recorder, fail_on=2 if failure == "codec" else None))
    assert recorder.codec_calls >= 1
    assert sorted(os.listdir(tmp_path)) == []
    recorder.fail_eval_after_codec = False
    paths = run(tmp_path, codec_for(recorder))
    assert sorted(os.listdir(tmp_path)) == sorted(
        f"w{k}-{s}.json" for k in range(N) for s in range(2)
    )
    for k in range(N):
        with open(tmp_path / f"w{k}-0.json") as handle:
            assert json.load(handle) == ((DATA[:4] + k) * 2.0).tolist()
    assert len(paths) == 2 * N


def test_a_failed_reduce_leaves_no_final_part(recorder: Recorder, tmp_path: Path) -> None:
    def reduce(values: list[object]) -> list[str]:
        raise ValueError("reduce fails after every part is written")

    with pytest.raises(ValueError, match="reduce fails"):
        run(tmp_path, codec_for(recorder), reduce)
    assert recorder.codec_calls == N
    assert sorted(os.listdir(tmp_path)) == []


def test_a_codec_runs_outside_the_floating_point_trap(tmp_path: Path) -> None:
    def codec(value: object, path: str, kv: Mapping[str, str] | None) -> None:
        with open(path, "w") as handle:
            json.dump(float(np.log(np.float64(0.0))), handle)  # divides by zero

    with np.errstate(divide="ignore"):
        assert len(run(tmp_path, codec, raising=True)) == 2 * N


def test_a_failing_attempt_keeps_another_attempts_parts(
    recorder: Recorder, tmp_path: Path
) -> None:
    paths = run(tmp_path, codec_for(recorder))
    before = {p: Path(p).read_text() for p in paths}
    with pytest.raises(OSError, match="codec fails"):
        run(tmp_path, codec_for(recorder, fail_on=recorder.codec_calls + 2))
    assert {p: Path(p).read_text() for p in paths} == before
    assert sorted(os.listdir(tmp_path)) == sorted(os.path.basename(p) for p in paths)


def test_a_part_written_as_a_directory_fails_its_task(tmp_path: Path) -> None:
    def codec(value: object, path: str, kv: Mapping[str, str] | None) -> None:
        os.makedirs(path)

    with pytest.raises(IsADirectoryError, match=r"w0-0\.json' was written as a directory"):
        run(tmp_path, codec)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("url", [False, True])
def test_a_codec_that_writes_nothing_leaves_no_part(tmp_path: Path, url: bool) -> None:
    def codec(value: object, path: str, kv: Mapping[str, str] | None) -> None:
        pass

    if not url:
        assert len(run(tmp_path, codec)) == 2 * N
        assert os.listdir(tmp_path) == []
        return
    fsspec = pytest.importorskip("fsspec")
    out = f"memory://streamed-{tmp_path.name}/out"
    assert len(run(out, codec)) == 2 * N
    assert fsspec.filesystem("memory").find(out) == []
