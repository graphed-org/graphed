"""A projection kept under ``GRAPHED_PROJECTION_CACHE`` is read back by the same analysis only."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

from graphed import Session
from graphed.awkward import AwkwardBackend, from_awkward, project_buffers_many, projection
from graphed.projection import BufferNeed

EVENTS = ak.Array({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})


def _outputs(field: str = "x") -> list[Any]:
    events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
    return [events[field] * 2]


@pytest.fixture
def replays(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    real = projection._replay

    def counting(arrays: Any, on_fail: str) -> Any:
        calls.append(1)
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
    monkeypatch.setattr(projection, "_installed", lambda: b'{"distributions":{"x":"2"}}')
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


def test_params_without_json_text_are_kept(kept: Path, replays: list[int]) -> None:
    events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
    scaled = events.session.record_op("mul", [events.x], {"scalar": np.float32(2)})
    project_buffers_many([scaled])
    project_buffers_many([scaled])
    assert replays == [1]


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


def _rec_behavior(field: str) -> dict[Any, Any]:
    class Rec(ak.Array):  # type: ignore[misc]
        @property
        def pt(self) -> Any:
            return self[field]

    Rec.__qualname__ = f"Rec_{field}"
    return {("*", "Rec"): Rec}


def test_another_backend_behavior_replays(kept: Path, replays: list[int]) -> None:
    records = ak.with_name(EVENTS, "Rec")
    answers = []
    for field in ("x", "y"):
        session = Session(AwkwardBackend(behavior=_rec_behavior(field)))
        answers.append(project_buffers_many([from_awkward("events", records, session=session).pt]))
    assert replays == [1, 1]
    assert [a.read_buffers for a in answers] == [
        {"events": {"x": BufferNeed.DATA}},
        {"events": {"y": BufferNeed.DATA}},
    ]


def test_another_source_in_the_session_replays(kept: Path, replays: list[int]) -> None:
    project_buffers_many(_outputs())
    session = Session(AwkwardBackend())
    events = from_awkward("events", EVENTS, session=session)
    from_awkward("aux", EVENTS, session=session)
    both = project_buffers_many([events["x"] * 2])
    assert replays == [1, 1]
    assert both.read_buffers == {"events": {"x": BufferNeed.DATA}, "aux": {}}


def test_a_kept_answer_keeps_the_replays_order(kept: Path) -> None:
    session = Session(AwkwardBackend())
    z, a = from_awkward("z", EVENTS, session=session), from_awkward("a", EVENTS, session=session)
    out = [z["y"] + a["x"]]
    cold = project_buffers_many(out)
    warm = project_buffers_many(out)
    assert list(cold.read_buffers) == ["z", "a"]
    assert list(warm.read_buffers) == list(cold.read_buffers)


def test_a_conservative_answer_is_kept_unless_it_warns(kept: Path, replays: list[int]) -> None:
    events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
    out = [events.x.map(lambda x: x)]
    for _ in range(2):
        with pytest.warns(UserWarning, match="conservatively"):
            project_buffers_many(out, on_fail="warn")
    assert replays == [1, 1]
    assert not kept.exists()
    silent = project_buffers_many(out, on_fail="pass")
    assert project_buffers_many(out, on_fail="pass").read_buffers == silent.read_buffers
    assert replays == [1, 1, 1]
    with pytest.warns(UserWarning, match="conservatively"):
        project_buffers_many(out, on_fail="warn")


def test_an_edited_op_replays(kept: Path, replays: list[int]) -> None:
    events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
    project_buffers_many([events.x * 2])
    project_buffers_many([events.x + 2])
    assert replays == [1, 1]


def test_another_source_schema_replays(kept: Path, replays: list[int]) -> None:
    project_buffers_many(_outputs())
    other = ak.Array({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})
    events = from_awkward("events", other, session=Session(AwkwardBackend()))
    assert project_buffers_many([events.x * 2]).read_buffers == {"events": {"x": BufferNeed.DATA}}
    assert replays == [1, 1]


def test_a_kept_file_of_another_shape_only_loses_the_reuse(kept: Path, replays: list[int]) -> None:
    project_buffers_many(_outputs())
    (stored,) = kept.glob("*.json")
    for text in ("[]", '{"events": {"x": "bogus"}}'):
        stored.write_text(text)
        assert project_buffers_many(_outputs()).read_buffers == {"events": {"x": BufferNeed.DATA}}
    assert replays == [1, 1, 1]


def test_a_failed_write_leaves_no_temporary_file(
    kept: Path, replays: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> None:
        raise OSError("full")

    monkeypatch.setattr(os, "replace", refuse)
    project_buffers_many(_outputs())
    assert list(kept.iterdir()) == []


def test_a_function_in_a_behavior_key_is_named_not_addressed() -> None:
    text = projection._behavior_text({(ak.count, "Rec"): len})
    assert text == ["['awkward.operations.ak_count.count', 'Rec']=builtins.len"]


def test_an_edited_function_of_the_same_name_replays(kept: Path, replays: list[int]) -> None:
    def fn(e: Any) -> Any:
        return e.x

    def edited(e: Any) -> Any:
        return e.x > 0

    for _ in range(2):
        events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
        project_buffers_many([events.map(fn)], on_fail="pass")
        fn.__code__ = edited.__code__
    assert replays == [1, 1]


def test_an_entry_appears_only_whole(
    kept: Path, replays: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    present: list[list[Path]] = []
    real = json.dump

    def dump(doc: Any, handle: Any) -> None:
        present.append(list(kept.glob("*.json")))
        real(doc, handle)

    monkeypatch.setattr(json, "dump", dump)
    project_buffers_many(_outputs())
    assert present == [[]]
    assert len(list(kept.glob("*.json"))) == 1
