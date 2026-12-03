"""A projection kept under ``GRAPHED_PROJECTION_CACHE`` is read back by the same analysis only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

from graphed import BufferNeed, Session
from graphed.awkward import AwkwardBackend, from_awkward, project_buffers_many, projection

EVENTS = ak.Array({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})


def _outputs(field: str = "x") -> list[Any]:
    events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
    return [events[field] * 2]


@pytest.fixture
def replays(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    real = projection._replay

    def counting(arrays: Any, on_fail: str) -> Any:
        calls.append(len(arrays))
        return real(arrays, on_fail)

    monkeypatch.setattr(projection, "_replay", counting)
    return calls


@pytest.fixture
def kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GRAPHED_PROJECTION_CACHE", str(tmp_path / "kept"))
    return tmp_path / "kept"


def test_a_rebuilt_analysis_reads_its_kept_projection(kept: Path, replays: list[int]) -> None:
    first = project_buffers_many(_outputs())
    again = project_buffers_many(_outputs())
    assert replays == [1]
    assert again.read_buffers == first.read_buffers == {"events": {"x": BufferNeed.DATA}}
    assert len(list(kept.glob("*.json"))) == 1


def test_another_analysis_replays_and_reads_its_own_columns(
    kept: Path, replays: list[int]
) -> None:
    project_buffers_many(_outputs("x"))
    other = project_buffers_many(_outputs("y"))
    assert replays == [1, 1]
    assert other.read_buffers == {"events": {"y": BufferNeed.DATA}}


def test_another_environment_replays(
    kept: Path, replays: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    project_buffers_many(_outputs())
    monkeypatch.setattr(projection, "_environment", lambda: b'{"distributions":{"x":"2"}}')
    project_buffers_many(_outputs())
    assert replays == [1, 1]


def test_without_the_variable_nothing_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replays: list[int]
) -> None:
    monkeypatch.delenv("GRAPHED_PROJECTION_CACHE", raising=False)
    monkeypatch.chdir(tmp_path)
    project_buffers_many(_outputs())
    project_buffers_many(_outputs())
    assert replays == [1, 1]
    assert list(tmp_path.iterdir()) == []


def test_params_without_json_text_keep_nothing(kept: Path, replays: list[int]) -> None:
    events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
    scaled = events.session.record_op("mul", [events.x], {"scalar": np.float32(2)})
    project_buffers_many([scaled])
    project_buffers_many([scaled])
    assert replays == [1, 1]
    assert not kept.exists()


def test_an_unreadable_or_unwritable_store_only_loses_the_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replays: list[int]
) -> None:
    monkeypatch.setenv("GRAPHED_PROJECTION_CACHE", str(tmp_path))
    project_buffers_many(_outputs())
    (stored,) = tmp_path.glob("*.json")
    stored.write_text("{")
    assert project_buffers_many(_outputs()).read_buffers == {"events": {"x": BufferNeed.DATA}}
    assert replays == [1, 1]
    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setenv("GRAPHED_PROJECTION_CACHE", str(blocked))
    assert project_buffers_many(_outputs()).read_buffers == {"events": {"x": BufferNeed.DATA}}
    assert replays == [1, 1, 1]
