"""A resumed join reuses its blocks when only the frames its tasks ship differ."""

from __future__ import annotations

import pickle
import runpy
import zlib
from pathlib import Path
from typing import Any

import awkward as ak
import pytest

import graphed.execute
from graphed.checkpoint import Store, run_shuffle_resumable
from graphed.core import DurablePlanV2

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
    frames = tuple(frames)
    return graphed.execute.PackedFrames(zlib.compress(pickle.dumps(frames, protocol=5), 9))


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
