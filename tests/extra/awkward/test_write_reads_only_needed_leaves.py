"""A parquet write reads only the leaves its value needs, and evaluates on every field."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import pytest

import graphed
from graphed.awkward import AwkwardBackend, from_parquet, gak, to_parquet
from graphed.session import Session

pytest.importorskip("pyarrow")

_RAW = ak.Array(
    {
        "run": [0, 1, 2],
        "MET_pt": [10.0, 20.0, 30.0],
        "junk": [0.0, 1.0, 2.0],
        "Jet": [
            [{"pt": 40.0, "eta": 0.1, "sub": {"x": 1.0, "y": 2.0}}],
            [],
            [{"pt": 50.0, "eta": 0.2, "sub": {"x": 3.0, "y": 4.0}}],
        ],
    }
)

_CASES = {
    "an unused zip leg": (
        lambda e: gak.zip({"a": e.Jet.pt, "b": e.Jet.eta}).a,
        {"Jet.pt"},
        _RAW.Jet.pt,
    ),
    "a deeper unused leg": (
        lambda e: gak.zip({"a": e.Jet.sub.x, "b": e.Jet.sub.y}).a,
        {"Jet.sub.x"},
        _RAW.Jet.sub.x,
    ),
    "a leg behind a mask": (
        lambda e: gak.zip({"a": e.Jet.pt[e.run > 0], "b": e.Jet[e.run > 0].eta}).a,
        {"Jet.eta", "Jet.pt", "run"},
        _RAW.Jet.pt[_RAW.run > 0],
    ),
    "a dropped field": (
        lambda e: gak.without_field(e.Jet, "eta").pt,
        {"Jet.pt"},
        _RAW.Jet.pt,
    ),
    "a dropped source field": (
        lambda e: gak.without_field(e, "junk").Jet.pt,
        {"Jet.pt"},
        _RAW.Jet.pt,
    ),
    "a dropped field after a mask": (
        lambda e: gak.without_field(e[e.MET_pt > 15], "junk").Jet.pt,
        {"Jet.pt", "MET_pt"},
        _RAW[_RAW.MET_pt > 15].Jet.pt,
    ),
    "a count through a deep leaf": (
        lambda e: gak.num(e.Jet.sub.x, axis=1),
        {"Jet.eta"},
        ak.num(_RAW.Jet, axis=1),
    ),
    "one used field": (lambda e: e.Jet.pt * 2, {"Jet.pt"}, _RAW.Jet.pt * 2),
}


@pytest.mark.parametrize(("build", "columns", "expected"), _CASES.values(), ids=_CASES)
def test_a_write_reads_only_the_leaves_it_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build: Any, columns: Any, expected: Any
) -> None:
    ak.to_parquet(_RAW, tmp_path / "ev.parquet")
    session = Session(AwkwardBackend())
    events = from_parquet("events", [str(tmp_path / "ev.parquet")], session=session)
    loader: Any = type(next(iter(session.sources().values())))
    reads: list[Any] = []
    read_partition = loader.read_partition

    def logged_read(self: Any, partition: Any, cols: Any, resources: Any) -> Any:
        reads.append(cols)
        return read_partition(self, partition, cols, resources)

    monkeypatch.setattr(loader, "read_partition", logged_read)
    out = build(events)
    plan: Any = to_parquet(out, str(tmp_path / "plan"), compute=False)
    read = None if plan.process.columns is None else set(plan.process.columns)
    assert read == columns
    (written,) = to_parquet(out, str(tmp_path / "out"))
    assert ak.to_list(ak.from_parquet(written).data) == ak.to_list(expected)
    assert reads == [plan.process.columns]


class _Behaved(ak.Array):  # type: ignore[misc]
    pass


class _Doubled(_Behaved):
    @property
    def doubled(self) -> Any:
        return self.run * 2


class _Checked(_Behaved):
    @property
    def checked(self) -> Any:
        return self.pt * (2 if "eta" in self.fields else 1)


_BEHAVED = {
    "a property off the source": (
        lambda e: e.doubled,
        {("*", "Ev"): _Doubled},
        ("run",),
        _RAW.run * 2,
    ),
    "a nested record's presence test": (
        lambda e: e.Jet.checked,
        {("*", "Jet"): _Checked},
        ("Jet.pt",),
        _RAW.Jet.pt * 2,
    ),
}


@pytest.mark.parametrize(
    ("build", "behavior", "columns", "expected"), _BEHAVED.values(), ids=_BEHAVED
)
def test_a_behaved_write_reads_only_what_its_value_needs(
    tmp_path: Path, build: Any, behavior: Any, columns: Any, expected: Any
) -> None:
    named = ak.with_name(ak.with_field(_RAW, ak.with_name(_RAW.Jet, "Jet"), "Jet"), "Ev")
    ak.to_parquet(named, tmp_path / "ev.parquet")
    session = Session(AwkwardBackend(behavior=behavior))
    events = from_parquet("events", [str(tmp_path / "ev.parquet")], session=session)
    plan: Any = to_parquet(build(events), str(tmp_path / "plan"), compute=False)
    assert plan.process.columns == columns
    (written,) = to_parquet(build(events), str(tmp_path / "out"))
    assert ak.to_list(ak.from_parquet(written).data) == ak.to_list(expected)


def test_is_none_of_a_nested_record_writes_a_flag_per_field(tmp_path: Path) -> None:
    ak.to_parquet(_RAW, tmp_path / "ev.parquet")
    events = from_parquet(
        "events", [str(tmp_path / "ev.parquet")], session=Session(AwkwardBackend())
    )
    out = gak.is_none(events.Jet, axis=1)
    plan: Any = to_parquet(out, str(tmp_path / "plan"), compute=False)
    assert plan.process.columns == ("Jet.eta",)
    (written,) = to_parquet(out, str(tmp_path / "out"))
    assert ak.to_list(ak.from_parquet(written)) == ak.to_list(ak.is_none(_RAW.Jet, axis=1))


def _nullable_files(tmp_path: Path) -> list[str]:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [{"a": i, "b": -i} for i in range(21)]
    tables = {
        "n0.parquet": {
            "x": [None if i % 3 == 0 else float(i) for i in range(21)],
            "r": [None if i == 4 else row for i, row in enumerate(rows)],
        },
        "n1.parquet": {"x": [float(i) for i in range(21)], "r": rows},
    }
    for name, columns in tables.items():
        lists = [[i] * (i % 3) for i in range(21)]
        pq.write_table(
            pa.table({**columns, "j": lists, "y": [float(i) for i in range(21)]}), tmp_path / name
        )
    return [str(tmp_path / name) for name in tables]


def test_nullable_columns_read_their_own_masks(tmp_path: Path) -> None:
    paths = _nullable_files(tmp_path)
    raw = ak.concatenate([ak.from_parquet(p) for p in paths])
    events = from_parquet("events", paths, session=Session(AwkwardBackend()), steps_per_file=3)
    assert ak.to_list(graphed.materialize(events.j)) == ak.to_list(raw.j)
    cut = graphed.materialize(events[events.y > 1].r.a)
    assert ak.to_list(cut) == ak.to_list(raw[raw.y > 1].r.a)
    written = to_parquet(events.x * 1, str(tmp_path / "out"), steps_per_file=3)
    back = ak.concatenate([ak.from_parquet(w).data for w in written])
    assert ak.to_list(back) == ak.to_list(raw.x)
