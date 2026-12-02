"""run_resumable reuses a task when only the frames its process ships differ, and only then."""

from __future__ import annotations

import operator
import pickle
import runpy
import threading
from pathlib import Path

import awkward as ak
import pytest

from graphed.checkpoint import Store, run_resumable
from graphed.core import DurablePlan, OpSpec, Partition

_USER = """\
import graphed
from graphed.awkward import from_parquet, gak
x = from_parquet("events", {path!r}).x
plan = graphed.aggregate_plan(gak.sum(x * {scale}, axis=None), steps_per_file=2)
"""


def _plan(tmp_path: Path, *, comments: int = 0, scale: float = 2.0) -> DurablePlan:
    pytest.importorskip("pyarrow")
    path = tmp_path / "events.parquet"
    ak.to_parquet(ak.Array({"x": [1.0, 2.0, 3.0, 4.0]}), path)
    user = tmp_path / "analysis.py"
    user.write_text("# a comment\n" * comments + _USER.format(path=str(path), scale=scale))
    plan = runpy.run_path(str(user))["plan"]
    return DurablePlan(
        ir=b"ir",
        process=OpSpec.from_callable(plan.process),
        combine=OpSpec.from_callable(operator.add),
        empty=OpSpec.from_callable(float),
        partitions=tuple(task.partition for task in plan.tasks),
    )


def _ids(plan: DurablePlan) -> list[str]:
    return [plan.task_id(part) for part in plan.partitions]


def test_a_rebuild_with_a_comment_shifted_reuses_every_task(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    first = _plan(tmp_path)
    done = run_resumable(first, store)
    rebuilt = _plan(tmp_path, comments=1)
    assert _ids(rebuilt) != _ids(first)  # the shipped frames really differ
    again = run_resumable(rebuilt, store)
    total = len(first.partitions)
    assert total > 1
    assert (done.report.executed, again.report.executed, again.report.skipped) == (total, 0, total)
    assert again.value == done.value


def test_another_process_reuses_no_task(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    done = run_resumable(_plan(tmp_path), store)
    other = run_resumable(_plan(tmp_path, scale=3.0), store)
    total = done.report.executed
    assert (other.report.executed, other.report.skipped) == (total, 0)
    assert (sum(done.value), sum(other.value)) == (20.0, 30.0)


class _LockCodec:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    def encode(self, value: object) -> bytes:
        return pickle.dumps(value)

    def decode(self, blob: bytes) -> object:
        return pickle.loads(blob)


def test_an_unkeyable_codec_is_refused_by_name(tmp_path: Path) -> None:
    plan = DurablePlan(
        ir=b"ir",
        process=OpSpec.from_ref("builtins:len"),
        combine=OpSpec.from_ref("operator:add"),
        empty=OpSpec.from_ref("builtins:int"),
        partitions=(Partition("abc", "", 0, 1),),
    )
    with pytest.raises(TypeError, match=r"cannot key the codec <.*_thread\.lock"):
        run_resumable(plan, tmp_path / "store", codec=_LockCodec())
    assert not (tmp_path / "store").exists()
