"""A parquet write reads every nested field its graph names, even one whose values go unused."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import pytest

from graphed.awkward import AwkwardBackend, from_parquet, gak, to_parquet
from graphed.session import Session

_RAW = ak.Array(
    {
        "run": [0, 1, 2],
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
        {"Jet.eta", "Jet.pt"},
        _RAW.Jet.pt,
    ),
    "a deeper unused leg": (
        lambda e: gak.zip({"a": e.Jet.sub.x, "b": e.Jet.sub.y}).a,
        {"Jet.sub.x", "Jet.sub.y"},
        _RAW.Jet.sub.x,
    ),
    "a leg behind a mask": (
        lambda e: gak.zip({"a": e.Jet.pt[e.run > 0], "b": e.Jet[e.run > 0].eta}).a,
        {"Jet.eta", "Jet.pt", "run"},
        _RAW.Jet.pt[_RAW.run > 0],
    ),
    "a dropped field": (
        lambda e: gak.without_field(e.Jet, "eta").pt,
        {"Jet.eta", "Jet.pt"},
        _RAW.Jet.pt,
    ),
    "a deep leaf carries its ancestors": (
        lambda e: gak.num(e.Jet.sub.x, axis=1),
        {"Jet.sub.x"},
        ak.num(_RAW.Jet, axis=1),
    ),
    "one used field": (lambda e: e.Jet.pt * 2, {"Jet.pt"}, _RAW.Jet.pt * 2),
}


@pytest.mark.parametrize(("build", "columns", "expected"), _CASES.values(), ids=_CASES)
def test_a_write_reads_each_named_nested_field(
    tmp_path: Path, build: Any, columns: set[str], expected: Any
) -> None:
    ak.to_parquet(_RAW, tmp_path / "ev.parquet")
    session = Session(AwkwardBackend())
    events = from_parquet("events", [str(tmp_path / "ev.parquet")], session=session)
    out = build(events)
    plan: Any = to_parquet(out, str(tmp_path / "plan"), compute=False)
    assert set(plan.process.columns) == columns
    (written,) = to_parquet(out, str(tmp_path / "out"))
    assert ak.to_list(ak.from_parquet(written).data) == ak.to_list(expected)
