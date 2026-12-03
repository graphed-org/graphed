"""A projection kept under ``GRAPHED_PROJECTION_CACHE`` is read back by the same analysis only."""

from __future__ import annotations

import importlib
import json
import os
import pickle
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
from graphed import Session
from graphed.awkward import AwkwardBackend, from_awkward, project_buffers_many, projection
from graphed.errors import StageError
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
def module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """Write a module file and import it, or reload it when imported already."""
    monkeypatch.syspath_prepend(str(tmp_path))
    names: list[str] = []

    def write(name: str, text: str) -> Any:
        (tmp_path / f"{name}.py").write_text(text)
        importlib.invalidate_caches()
        names.append(name)
        if name in sys.modules:
            return importlib.reload(sys.modules[name])
        return importlib.import_module(name)

    yield write
    for name in names:
        sys.modules.pop(name, None)


@pytest.fixture
def kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GRAPHED_PROJECTION_CACHE", str(tmp_path / "kept"))
    return tmp_path / "kept"


@pytest.fixture(autouse=True)
def program_file(monkeypatch: pytest.MonkeyPatch) -> None:
    # an xdist worker's __main__ has no file, and a program without one keeps nothing
    monkeypatch.setattr(sys.modules["__main__"], "__file__", __file__, raising=False)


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


def _mapped(fn: Any) -> list[Any]:
    events = from_awkward("events", EVENTS, session=Session(AwkwardBackend()))
    return [events.map(fn)]


def test_an_edited_function_that_reads_another_field_replays(
    kept: Path, replays: list[int], module: Callable[..., Any]
) -> None:
    for body in ("e.x", "e.x", "e.x + 0 * e.y"):
        mod = module("kept_fn", f"def fn(e):\n    return {body}\n")
        project_buffers_many(_mapped(mod.fn), on_fail="pass")
    assert replays == [1, 1]


def test_an_edited_helper_two_imports_away_replays(
    kept: Path, replays: list[int], module: Callable[..., Any]
) -> None:
    module("kept_helper", "def pick(e):\n    return e.x\n")
    caller = module(
        "kept_caller", "from kept_helper import pick\n\ndef fn(e):\n    return pick(e)\n"
    )
    project_buffers_many(_mapped(caller.fn), on_fail="pass")
    project_buffers_many(_mapped(caller.fn), on_fail="pass")
    module("kept_helper", "def pick(e):\n    return e.x + 0 * e.y\n")
    project_buffers_many(_mapped(caller.fn), on_fail="pass")
    assert replays == [1, 1]


_BEHAVIOR = "import awkward as ak\n\nclass Rec(ak.Array):\n    @property\n    def pt(self):\n{}"


def _pt(mod: Any) -> list[Any]:
    behavior: dict[Any, Any] = {("*", "Rec"): mod.Rec}
    session = Session(AwkwardBackend(behavior=behavior))
    return [from_awkward("events", ak.with_name(EVENTS, "Rec"), session=session).pt]


def test_an_edited_behavior_method_replays_and_reads_its_new_field(
    kept: Path, replays: list[int], module: Callable[..., Any]
) -> None:
    answers = []
    for body in ('self["x"]', 'self["x"]', 'self["x"] + 0 * self["y"]'):
        mod = module("kept_behavior", _BEHAVIOR.format(f"        return {body}\n"))
        answers.append(project_buffers_many(_pt(mod)).read_buffers)
    assert replays == [1, 1]
    assert answers[2] == {"events": {"x": BufferNeed.DATA, "y": BufferNeed.DATA}}


def test_a_function_without_a_file_is_never_kept(kept: Path, replays: list[int]) -> None:
    namespace: dict[str, Any] = {}
    exec("def fn(e):\n    return e.x\n", namespace)
    for _ in range(2):
        project_buffers_many(_mapped(namespace["fn"]), on_fail="pass")
    assert replays == [1, 1]
    assert not kept.exists()


def test_a_program_without_a_file_keeps_nothing(
    kept: Path, replays: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    project_buffers_many(_outputs())
    project_buffers_many(_outputs())
    assert replays == [1, 1]
    assert not kept.exists()


def test_an_entry_is_read_as_data_never_unpickled(
    kept: Path, replays: list[int], tmp_path: Path
) -> None:
    project_buffers_many(_outputs())
    (stored,) = kept.glob("*.json")
    ran = tmp_path / "ran"
    stored.write_bytes(pickle.dumps(_Planted(str(ran))))
    assert project_buffers_many(_outputs()).read_buffers == {"events": {"x": BufferNeed.DATA}}
    assert replays == [1, 1]
    assert not ran.exists()


class _Planted:
    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[Any, ...]:
        return (os.mkdir, (self.path,))


def test_a_stale_entry_fails_loudly_and_names_the_cache(kept: Path, tmp_path: Path) -> None:
    uproot = pytest.importorskip("uproot")
    path = tmp_path / "ev.root"
    with uproot.recreate(path) as out:
        out["Events"] = {"x": np.arange(3.0), "y": np.arange(3.0)}

    def run() -> Any:
        events = uproot.graphed({str(path): "Events"})
        return graphed.materialize(events.x + events.y)

    assert run().tolist() == [0.0, 2.0, 4.0]
    (stored,) = kept.glob("*.json")
    stored.write_text(json.dumps({"Events": {"x": "data"}}))
    with pytest.raises(StageError, match="GRAPHED_PROJECTION_CACHE"):
        run()


def test_a_module_whose_file_names_no_file_still_keeps(
    kept: Path, replays: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    named = types.ModuleType("kept_named")
    named.__file__ = "_nowhere.py"
    monkeypatch.setitem(sys.modules, "kept_named", named)
    project_buffers_many(_outputs())
    project_buffers_many(_outputs())
    assert replays == [1]


def test_an_unreadable_module_file_keeps_nothing(
    kept: Path, replays: list[int], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "kept_unreadable.py"
    source.write_text("")
    unreadable = types.ModuleType("kept_unreadable")
    unreadable.__file__ = str(source)
    monkeypatch.setitem(sys.modules, "kept_unreadable", unreadable)
    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self == source:
            raise PermissionError(self)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    project_buffers_many(_outputs())
    project_buffers_many(_outputs())
    assert replays == [1, 1]
    assert not kept.exists()
