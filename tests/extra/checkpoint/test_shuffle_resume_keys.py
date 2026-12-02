"""A resumed join reuses its blocks when only the frames or endpoints its tasks ship differ."""

from __future__ import annotations

import pickle
import runpy
import sys
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import awkward as ak
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "frozen" / "awkward" / "m68c"))
from m68c_services_harness import SF_PLUGIN, corrected, serve, two_sources

import graphed
import graphed.execute
from graphed.awkward import functions as gak
from graphed.checkpoint import Store, run_shuffle_resumable
from graphed.core import DurablePlanV2, OpSpec, Partition, StageSpec, Task
from graphed.preserve.externals._base import ExternalPlugin, record_external
from graphed.services import ServiceSpec, bind_services

_USER = """\
import graphed
from graphed.awkward import from_parquet
events = from_parquet("events", {events!r})
lumi = from_parquet("lumi", {lumi!r})
joined = graphed.join(events, lumi, on=["run"])
plan = graphed.join_plan(joined.MET_pt * joined.lumi_w)
"""


def _plan(tmp_path: Path, *, comments: int = 0) -> DurablePlanV2:
    pytest.importorskip("pyarrow")
    events, lumi = str(tmp_path / "events.parquet"), str(tmp_path / "lumi.parquet")
    ak.to_parquet(ak.Array({"run": [1, 1, 2, 3], "MET_pt": [10.0, 20.0, 30.0, 5.0]}), events)
    ak.to_parquet(ak.Array({"run": [1, 2, 3], "lumi_w": [0.5, 2.0, 1.0]}), lumi)
    user = tmp_path / "analysis.py"
    user.write_text("# a comment\n" * comments + _USER.format(events=events, lumi=lumi))
    plan = runpy.run_path(str(user))["plan"]
    assert isinstance(plan, DurablePlanV2)
    return plan


def _identities(plan: DurablePlanV2) -> list[bytes]:
    return [stage.process.identity() for stage in plan.stages]


def _level_9(frames: Any) -> graphed.execute.PackedFrames:
    return graphed.execute.PackedFrames(zlib.compress(pickle.dumps(tuple(frames), protocol=5), 9))


@pytest.mark.parametrize("change", ["comment line", "compression level"])
def test_a_rebuild_differing_only_in_frames_reuses_every_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    store = Store(tmp_path / "store")
    first = _plan(tmp_path)
    done = run_shuffle_resumable(first, store)
    if change == "comment line":
        rebuilt = _plan(tmp_path, comments=1)
    else:
        monkeypatch.setattr(graphed.execute.PackedFrames, "pack", staticmethod(_level_9))
        rebuilt = _plan(tmp_path)
    assert _identities(rebuilt) != _identities(first)  # the shipped processes really differ
    again = run_shuffle_resumable(rebuilt, store)
    total = sum(len(stage.tasks) for stage in first.stages)
    assert (done.report.executed, again.report.executed, again.report.skipped) == (total, 0, total)
    assert again.value == done.value


def test_a_rebound_endpoint_reuses_every_block(tmp_path: Path) -> None:
    ev, lu = two_sources()
    plan = graphed.join_plan(graphed.join(corrected(ev), lu, on=["run"]), steps_per_file=2)
    store = Store(tmp_path / "store")
    with serve() as first:
        done = run_shuffle_resumable(bind_services(plan, {"sf": first.url}), store)
    with serve() as second:
        assert second.url != first.url
        again = run_shuffle_resumable(bind_services(plan, {"sf": second.url}), store)
    total = sum(len(stage.tasks) for stage in plan.stages)
    assert (done.report.executed, again.report.executed, again.report.skipped) == (total, 0, total)


def _payload_plan(plugin: ExternalPlugin, payload: bytes) -> DurablePlanV2:
    ev, lu = two_sources()
    x = record_external(ev.session, plugin, payload, [ev.x], params={"service": "sf"})
    scaled = gak.zip({"run": ev.run, "x": x}, depth_limit=1)
    return graphed.join_plan(graphed.join(scaled, lu, on=["run"]), steps_per_file=2)


@pytest.mark.parametrize("change", ["content hash", "framework"])
def test_a_service_of_another_payload_reuses_no_block(tmp_path: Path, change: str) -> None:
    store = Store(tmp_path / "store")
    other = (
        (SF_PLUGIN, b"sf-v2")
        if change == "content hash"
        else (replace(SF_PLUGIN, framework="sf-2"), b"sf-v1")
    )
    with serve() as server:
        done = run_shuffle_resumable(
            bind_services(_payload_plan(SF_PLUGIN, b"sf-v1"), {"sf": server.url}), store
        )
        same = run_shuffle_resumable(
            bind_services(_payload_plan(SF_PLUGIN, b"sf-v1"), {"sf": server.url}), store
        )
        again = run_shuffle_resumable(
            bind_services(_payload_plan(*other), {"sf": server.url}), store
        )
    total = done.report.executed
    assert (same.report.executed, same.report.skipped) == (0, total)
    assert (again.report.executed, again.report.skipped) == (total, 0)


class _Unflagged:
    def bind_services(self, endpoints: Any) -> _Unflagged:
        return self

    def __call__(self, task: Task, inputs: Any, resources: Any) -> bytes:
        return b"block"


def test_a_plan_resumable_refuses_is_refused_before_the_store_opens(tmp_path: Path) -> None:
    tasks = (Task(0, Partition("src", "e", 0, 1)),)
    stage = StageSpec("map_write", process=OpSpec.from_callable(_Unflagged()), tasks=tasks)
    plan = DurablePlanV2(ir=b"x", stages=(stage,), services=(ServiceSpec("sf", "http"),))
    root = tmp_path / "store"
    with pytest.raises(TypeError, match="does not declare checkpointable"):
        run_shuffle_resumable(bind_services(plan, {"sf": "http://h:1"}), root)
    assert not root.exists()
