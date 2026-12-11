"""A field taken after an op on the whole record reads only the columns it needs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
from graphed.awkward import AwkwardBackend, from_awkward, from_parquet, gak
from graphed.awkward.projection import _reporting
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

_NARROWED = {
    "a mask": (lambda e: e[e.MET_pt > 15].Jet.pt, ("Jet", "MET_pt")),
    "a slice": (lambda e: e[1:4].Jet.pt, ("Jet",)),
    "an index": (lambda e: e[4].Jet.pt, ("Jet",)),
    "gak.mask": (lambda e: gak.mask(e, e.MET_pt > 15).Jet.pt, ("Jet", "MET_pt")),
    "a zip": (lambda e: gak.zip({"ev": e, "w": e.run}, depth_limit=1).ev.Jet.pt, ("Jet", "run")),
    "with_field": (lambda e: gak.with_field(e, e.MET_pt * 2, "x").Jet.pt, ("Jet", "MET_pt")),
    "with_field over a field": (
        lambda e: gak.with_field(e, e.MET_pt * 2, "junk").Jet.pt,
        ("Jet", "MET_pt"),
    ),
    "an unused zip leg": (
        lambda e: gak.zip({"a": e[e.run > 0].Jet.pt, "b": e[e.run > 0].Jet.eta}).a,
        ("Jet", "run"),
    ),
    "a field list": (
        lambda e: e[e.MET_pt > 15][["Jet", "run"]].Jet.pt,
        ("Jet", "MET_pt", "run"),
    ),
    "a field first": (lambda e: e.Jet.pt[e.MET_pt > 15], ("Jet", "MET_pt")),
}
_WHOLE = {
    "the whole record": lambda e: e[e.MET_pt > 15],
    "gak.where": lambda e: gak.where(e.MET_pt > 15, e, e).MET_pt,
    "a map over it": lambda e: e[e.MET_pt > 15].map(lambda chunk: chunk.Jet.pt),
    "without_field": lambda e: gak.without_field(e, "junk").Jet.pt,
    "without_field after a mask": lambda e: gak.without_field(e[e.MET_pt > 15], "junk").Jet.pt,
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


@pytest.mark.parametrize(("build", "columns"), _NARROWED.values(), ids=_NARROWED)
def test_a_field_after_a_record_op_reads_only_what_it_needs(
    events: Any, reads: list[Any], build: Any, columns: tuple[str, ...]
) -> None:
    out = build(events)
    assert graphed.read_columns(out, events.node_id) == columns
    assert ak.to_list(graphed.materialize(out)) == _reference(build)
    assert reads == [columns]


@pytest.mark.parametrize("build", _WHOLE.values(), ids=_WHOLE)
def test_a_look_at_the_whole_record_still_reads_every_column(
    events: Any, reads: list[Any], build: Any
) -> None:
    out = build(events)
    assert graphed.read_columns(out, events.node_id) is None
    assert ak.to_list(graphed.materialize(out)) == _reference(build)
    assert reads == ["all"]


def test_a_plan_declares_and_reads_the_narrowed_columns(events: Any, reads: list[Any]) -> None:
    plan = graphed.aggregate_plan(gak.sum(events[events.MET_pt > 15].Jet.pt))
    assert plan.process.columns == ("Jet", "MET_pt")  # type: ignore[union-attr]
    assert SequentialRunner().run(plan).value == pytest.approx(
        _reference(lambda e: gak.sum(e[e.MET_pt > 15].Jet.pt))
    )
    assert reads == [("Jet", "MET_pt")]


def test_a_field_after_a_join_reads_only_the_columns_it_needs(tmp_path: Path) -> None:
    ak.to_parquet(_RAW, tmp_path / "ev.parquet")
    ak.to_parquet(ak.Array({"w": np.arange(6.0) + 1}), tmp_path / "lu.parquet")
    session = Session(AwkwardBackend())
    ev = from_parquet("ev", [str(tmp_path / "ev.parquet")], session=session)
    lu = from_parquet("lu", [str(tmp_path / "lu.parquet")], session=session)
    joined = graphed.join(ev, lu, how="positional")
    out = joined.MET_pt * joined.w
    assert graphed.read_columns(out, ev.node_id) == ("Jet", "MET_pt")
    assert ak.to_list(graphed.materialize(out)) == ak.to_list(_RAW.MET_pt * (np.arange(6.0) + 1))


class _Checks(ak.Array):  # type: ignore[misc]
    @property
    def weight(self) -> Any:
        return self.MET_pt * (2 if "junk" in self.fields else 1)

    def scaled(self) -> Any:
        return self.MET_pt * (2 if "junk" in self.fields else 1)


class _JetChecks(ak.Array):  # type: ignore[misc]
    @property
    def boosted(self) -> Any:
        return self.pt * (2 if "eta" in self.fields else 1)

    def against(self, event: Any) -> Any:
        return self.pt * (2 if "junk" in event.fields else 1)


class _OuterChecks(ak.Array):  # type: ignore[misc]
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
_BEHAVED = {
    "a property": lambda e: e[e.MET_pt > 15].weight,
    "a method": lambda e: e[e.MET_pt > 15].scaled(),
    "a method given the record": lambda e: e[e.MET_pt > 15].Jet.against(e[e.MET_pt > 15]),
    "a record nested in a zip": lambda e: (
        gak.zip({"ev": e[e.MET_pt > 15]}, depth_limit=1, with_name="Outer").weight
    ),
    "a ufunc override": lambda e: e[e.MET_pt > 15] + e[e.MET_pt > 15],
}


def _behaved_events(tmp_path: Path, behavior: Any, data: Any = _NAMED) -> Any:
    ak.to_parquet(data, tmp_path / "ev.parquet")
    session = Session(AwkwardBackend(behavior=behavior))
    return from_parquet("events", [str(tmp_path / "ev.parquet")], session=session)


def _whole(build: Any, behavior: Any, data: Any = _NAMED) -> Any:
    whole = from_awkward("ref", data, session=Session(AwkwardBackend(behavior=behavior)))
    return ak.to_list(graphed.materialize(build(whole)))


@pytest.mark.parametrize("build", _BEHAVED.values(), ids=_BEHAVED)
def test_behavior_on_a_record_holding_source_fields_reads_every_column(
    tmp_path: Path, build: Any
) -> None:
    events = _behaved_events(tmp_path, _BEHAVIOR)
    out = build(events)
    assert graphed.read_columns(out, events.node_id) is None
    assert ak.to_list(graphed.materialize(out)) == _whole(build, _BEHAVIOR)


def test_behavior_on_a_sub_record_still_narrows(tmp_path: Path) -> None:
    behavior = {("*", "Jet"): _JetChecks}
    events = _behaved_events(tmp_path, behavior)
    out = events[events.MET_pt > 15].Jet.boosted
    assert graphed.read_columns(out, events.node_id) == ("Jet", "MET_pt")
    assert ak.to_list(graphed.materialize(out)) == _whole(
        lambda e: e[e.MET_pt > 15].Jet.boosted, behavior
    )


_UNNAMED = ak.Array({**{f: _RAW[f] for f in ("run", "MET_pt", "junk")}, "Jet": _NAMED.Jet})
_REACHED = {
    "a behaved record around it": (
        lambda e: gak.zip({"ev": e[e.MET_pt > 15]}, depth_limit=1, with_name="Outer").weight,
        {("*", "Outer"): _OuterChecks},
    ),
    "a behaved method given it": (
        lambda e: e[e.MET_pt > 15].Jet.against(e[e.MET_pt > 15]),
        {("*", "Jet"): _JetChecks},
    ),
}


@pytest.mark.parametrize(("build", "behavior"), _REACHED.values(), ids=_REACHED)
def test_behavior_reaching_an_unnamed_record_reads_every_column(
    tmp_path: Path, build: Any, behavior: Any
) -> None:
    events = _behaved_events(tmp_path, behavior, _UNNAMED)
    out = build(events)
    assert graphed.read_columns(out, events.node_id) is None
    assert ak.to_list(graphed.materialize(out)) == _whole(build, behavior, _UNNAMED)


def test_a_narrowed_replay_takes_column_names_literally() -> None:
    data = ak.Array([{"x": 1, "xy": 2, "a[1]": 3, "a1": 4, "{b,c}": 5, "b": 6}])
    e = from_awkward("ev", data, session=Session(AwkwardBackend()))
    tracer, _, _ = _reporting(e.session, e.node_id, "k{id}", ["x*", "a[1]", "{b,c}"])
    assert tracer.fields == ["a[1]", "{b,c}"]
