"""A field taken after an op on the whole record reads only the columns it needs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
from graphed.awkward import AwkwardBackend, from_awkward, from_parquet, gak
from graphed.core.execution import SequentialRunner
from graphed.session import Session

pytest.importorskip("pyarrow")

_RAW = ak.Array(
    {
        "run": np.arange(6),
        "MET_pt": np.arange(6.0) * 10,
        "Jet": [[{"pt": 40.0 + i, "eta": 0.1 * i}] * (i % 3) for i in range(6)],
        "junk": np.arange(6.0),
    }
)

_ALL = ("Jet.eta", "Jet.pt", "MET_pt", "junk", "run")
_CASES = {
    "a mask": (lambda e: e[e.MET_pt > 15].Jet.pt, ("Jet.pt", "MET_pt")),
    "a slice": (lambda e: e[1:4].Jet.pt, ("Jet.pt",)),
    "an index": (lambda e: e[4].Jet.pt, ("Jet.pt",)),
    "gak.mask": (lambda e: gak.mask(e, e.MET_pt > 15).Jet.pt, ("Jet.pt", "MET_pt")),
    "a zip": (lambda e: gak.zip({"ev": e, "w": e.run}, depth_limit=1).ev.Jet.pt, ("Jet.pt",)),
    "with_field": (lambda e: gak.with_field(e, e.MET_pt * 2, "x").Jet.pt, ("Jet.pt", "MET_pt")),
    "with_field over a field": (
        lambda e: gak.with_field(e, e.MET_pt * 2, "junk").Jet.pt,
        ("Jet.pt", "MET_pt"),
    ),
    "an unused zip leg": (
        lambda e: gak.zip({"a": e[e.run > 0].Jet.pt, "b": e[e.run > 0].Jet.eta}).a,
        ("Jet.eta", "Jet.pt", "run"),
    ),
    "a field list": (
        lambda e: e[e.MET_pt > 15][["Jet", "run"]].Jet.pt,
        ("Jet.pt", "MET_pt"),
    ),
    "a field first": (lambda e: e.Jet.pt[e.MET_pt > 15], ("Jet.pt", "MET_pt")),
    "without_field": (lambda e: gak.without_field(e, "junk").Jet.pt, ("Jet.pt",)),
    "without_field after a mask": (
        lambda e: gak.without_field(e[e.MET_pt > 15], "junk").Jet.pt,
        ("Jet.pt", "MET_pt"),
    ),
    "the whole record": (lambda e: e[e.MET_pt > 15], _ALL),
    "gak.where": (lambda e: gak.where(e.MET_pt > 15, e, e).MET_pt, _ALL),
    "a map over it": (lambda e: e[e.MET_pt > 15].map(lambda chunk: chunk.Jet.pt), _ALL),
}


@pytest.fixture
def events(tmp_path: Path) -> Any:
    path = tmp_path / "ev.parquet"
    ak.to_parquet(_RAW, path)
    return from_parquet("events", [str(path)], session=Session(AwkwardBackend()))


@pytest.fixture
def reads(events: Any, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    loader: Any = type(next(iter(events.session.sources().values())))
    seen: list[Any] = []
    read_partition, load_all = loader.read_partition, loader.__call__

    def logged_read(self: Any, partition: Any, columns: Any, resources: Any) -> Any:
        seen.append(columns)
        return read_partition(self, partition, columns, resources)

    def logged_load(self: Any) -> Any:
        seen.append("all")
        return load_all(self)

    monkeypatch.setattr(loader, "read_partition", logged_read)
    monkeypatch.setattr(loader, "__call__", logged_load)
    return seen


def _reference(build: Any) -> Any:
    return ak.to_list(
        graphed.materialize(build(from_awkward("ref", _RAW, session=Session(AwkwardBackend()))))
    )


@pytest.mark.parametrize(("build", "columns"), _CASES.values(), ids=_CASES)
def test_a_value_reads_only_the_leaves_it_needs(
    events: Any, reads: list[Any], build: Any, columns: tuple[str, ...]
) -> None:
    out = build(events)
    assert ak.to_list(graphed.materialize(out)) == _reference(build)
    assert reads == [columns]


def test_a_plan_declares_and_reads_the_narrowed_columns(events: Any, reads: list[Any]) -> None:
    plan: Any = graphed.aggregate_plan(gak.sum(events[events.MET_pt > 15].Jet.pt))
    assert plan.process.columns == ("Jet.pt", "MET_pt")
    assert SequentialRunner().run(plan).value == pytest.approx(
        _reference(lambda e: gak.sum(e[e.MET_pt > 15].Jet.pt))
    )
    assert reads == [("Jet.pt", "MET_pt")]


def test_a_field_after_a_join_reads_only_the_columns_it_needs(tmp_path: Path) -> None:
    ak.to_parquet(_RAW, tmp_path / "ev.parquet")
    ak.to_parquet(ak.Array({"w": np.arange(6.0) + 1}), tmp_path / "lu.parquet")
    session = Session(AwkwardBackend())
    ev = from_parquet("ev", [str(tmp_path / "ev.parquet")], session=session)
    lu = from_parquet("lu", [str(tmp_path / "lu.parquet")], session=session)
    joined = graphed.join(ev, lu, how="positional")
    out = joined.MET_pt * joined.w
    loader: Any = session.sources()[ev.node_id]
    assert loader.projected_columns([out]) == ("Jet.eta", "MET_pt")
    assert ak.to_list(graphed.materialize(out)) == ak.to_list(_RAW.MET_pt * (np.arange(6.0) + 1))


class _Behaved(ak.Array):  # type: ignore[misc]
    pass


class _Checks(_Behaved):
    @property
    def weight(self) -> Any:
        return self.MET_pt * (2 if "junk" in self.fields else 1)

    def scaled(self) -> Any:
        return self.MET_pt * (2 if "junk" in self.fields else 1)


class _JetChecks(_Behaved):
    @property
    def boosted(self) -> Any:
        return self.pt * (2 if "eta" in self.fields else 1)

    def against(self, event: Any) -> Any:
        return self.pt * (2 if "junk" in event.fields else 1)


class _OuterChecks(_Behaved):
    @property
    def weight(self) -> Any:
        return self.ev.MET_pt * (2 if "junk" in self.ev.fields else 1)


def _add_events(a: Any, b: Any) -> Any:
    return a.MET_pt * (2 if "junk" in a.fields else 1) + b.MET_pt


_BEHAVIOR: Any = {
    ("*", "Event"): _Checks,
    ("*", "Jet"): _JetChecks,
    ("*", "Outer"): _OuterChecks,
    (np.add, "Event", "Event"): _add_events,
}
_NAMED = ak.with_name(
    ak.Array(
        {**{f: _RAW[f] for f in ("run", "MET_pt", "junk")}, "Jet": ak.with_name(_RAW.Jet, "Jet")}
    ),
    "Event",
)
_UNNAMED = ak.Array({**{f: _RAW[f] for f in ("run", "MET_pt", "junk")}, "Jet": _NAMED.Jet})
_MASKED = ("Jet.pt", "MET_pt")
_BEHAVED = {
    "a property": (lambda e: e[e.MET_pt > 15].weight, _BEHAVIOR, _NAMED, ("MET_pt",)),
    "a property off the source": (lambda e: e.weight, _BEHAVIOR, _NAMED, ("MET_pt",)),
    "a method": (lambda e: e[e.MET_pt > 15].scaled(), _BEHAVIOR, _NAMED, ("MET_pt",)),
    "a method given the record": (
        lambda e: e[e.MET_pt > 15].Jet.against(e[e.MET_pt > 15]),
        _BEHAVIOR,
        _NAMED,
        _MASKED,
    ),
    "a record nested in a zip": (
        lambda e: gak.zip({"ev": e[e.MET_pt > 15]}, depth_limit=1, with_name="Outer").weight,
        _BEHAVIOR,
        _NAMED,
        ("MET_pt",),
    ),
    "a ufunc override": (
        lambda e: e[e.MET_pt > 15] + e[e.MET_pt > 15],
        _BEHAVIOR,
        _NAMED,
        ("MET_pt",),
    ),
    "a sub-record property": (
        lambda e: e[e.MET_pt > 15].Jet.boosted,
        {("*", "Jet"): _JetChecks},
        _NAMED,
        _MASKED,
    ),
    "a behaved record around an unnamed one": (
        lambda e: gak.zip({"ev": e[e.MET_pt > 15]}, depth_limit=1, with_name="Outer").weight,
        {("*", "Outer"): _OuterChecks},
        _UNNAMED,
        ("MET_pt",),
    ),
    "a behaved method given an unnamed record": (
        lambda e: e[e.MET_pt > 15].Jet.against(e[e.MET_pt > 15]),
        {("*", "Jet"): _JetChecks},
        _UNNAMED,
        _MASKED,
    ),
}


@pytest.mark.parametrize(("build", "behavior", "data", "columns"), _BEHAVED.values(), ids=_BEHAVED)
def test_behavior_sees_every_field_of_a_narrowed_read(
    tmp_path: Path, reads: list[Any], build: Any, behavior: Any, data: Any, columns: Any
) -> None:
    ak.to_parquet(data, tmp_path / "behaved.parquet")
    session = Session(AwkwardBackend(behavior=behavior))
    events = from_parquet("events", [str(tmp_path / "behaved.parquet")], session=session)
    reference = from_awkward("ref", data, session=Session(AwkwardBackend(behavior=behavior)))
    out = build(events)
    assert ak.to_list(graphed.materialize(out)) == ak.to_list(
        graphed.materialize(build(reference))
    )
    assert reads == [columns]


def test_the_whole_record_reads_columns_whose_names_are_not_paths(tmp_path: Path) -> None:
    names = {"pt[0]": [1.0, 2.0], "a.b": [3.0, 4.0], "z": [5.0, 6.0]}
    ak.to_parquet(ak.Array(names), tmp_path / "odd.parquet")
    events = from_parquet("odd", str(tmp_path / "odd.parquet"), session=Session(AwkwardBackend()))
    assert ak.to_list(graphed.materialize(events)) == ak.to_list(ak.Array(names))
