"""No plan path decodes every stage's members: the driver reads none, a task one at a time."""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from typing import Any

import awkward as ak
import pytest

import graphed
import graphed.aggregate
import graphed.awkward as ga
import graphed.awkward.functions as gak
import graphed.core
import graphed.execute
from graphed.core import GraphStore, Plan, SequentialRunner

_SF = {
    "schema_version": 2,
    "corrections": [
        {
            "name": "sf",
            "version": 1,
            "inputs": [{"name": "x", "type": "real"}],
            "output": {"name": "w", "type": "real"},
            "data": {
                "nodetype": "formula",
                "expression": "2*x",
                "parser": "TFormula",
                "variables": ["x"],
            },
        }
    ],
}


class _Members(list[Any]):
    """A stage's members as the spy hands them out (a list subclass, so it can be weakly held)."""


class _Store:
    """A deserialized store that logs the decodes asked of it."""

    def __init__(self, real: Any, spy: _Spy) -> None:
        self._real, self._spy = real, spy

    def nodes(self, *, members: bool = True) -> list[dict[str, Any]]:
        self._spy.log.append(("nodes", members))
        return self._real.nodes(members=members)  # type: ignore[no-any-return]

    def stage_members(self, nid: int) -> _Members:
        self._spy.alive_at_fetch.append(sum(r() is not None for r in self._spy.handed))
        self._spy.log.append(("stage", nid))
        out = _Members(self._real.stage_members(nid))
        self._spy.handed.append(weakref.ref(out))
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class _Spy:
    """Stands in for `graphed.core.GraphStore` where plan code deserializes an IR."""

    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []
        self.handed: list[weakref.ref[_Members]] = []
        self.alive_at_fetch: list[int] = []
        self.stores: list[weakref.ref[_Store]] = []

    def __call__(self) -> Any:
        return GraphStore()  # a recording Session's own store

    def deserialize(self, data: bytes) -> _Store:
        store = _Store(GraphStore.deserialize(data), self)
        self.stores.append(weakref.ref(store))
        return store


def _plan(tmp_path: Path) -> Plan[Any]:
    pytest.importorskip("pyarrow")
    pytest.importorskip("correctionlib")
    path = str(tmp_path / "e.parquet")
    ak.to_parquet(ak.Array({"x": [1.0, 2.0, 3.0]}), path)
    events = ga.from_parquet("events", [path], session=graphed.Session(ga.AwkwardBackend()))
    corrected = gak.apply_correction(json.dumps(_SF).encode(), "sf", x=events.x * 3.0 + 1.0)
    plan = graphed.aggregate_plan(gak.sum(corrected - 2.0 * events.x, axis=None))
    assert isinstance(plan, Plan)
    return plan


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> _Spy:
    spy = _Spy()
    monkeypatch.setattr(graphed.core, "GraphStore", spy)
    monkeypatch.setattr(graphed.aggregate, "GraphStore", spy)
    return spy


def test_the_driver_decodes_once_without_members(tmp_path: Path, spy: _Spy) -> None:
    _plan(tmp_path)
    assert spy.log == [("nodes", False)]


def test_a_task_decodes_each_stage_once_as_it_evaluates(
    tmp_path: Path, spy: _Spy, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(tmp_path)
    spy.log.clear()
    seen_at_sum: list[int] = []
    dispatch = graphed.execute._dispatch

    def watched(run: Any, name: str, *rest: Any) -> Any:
        if name == "ak.sum":
            seen_at_sum.append(sum(r() is not None for r in spy.stores))
        return dispatch(run, name, *rest)

    monkeypatch.setattr(graphed.execute, "_dispatch", watched)
    assert SequentialRunner().run(plan).value == pytest.approx(30.0)
    stages = [nid for kind, nid in spy.log if kind == "stage"]
    assert spy.log[0] == ("nodes", False) and ("nodes", True) not in spy.log
    assert len(stages) == len(set(stages)) >= 2
    assert spy.alive_at_fetch == [0] * len(stages)  # the earlier stage's members are gone
    assert seen_at_sum == [0]  # the store is gone once the last stage's members are decoded
