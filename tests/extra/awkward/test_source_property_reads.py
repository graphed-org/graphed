"""A behavior property read straight off a source is not a column: it reads every column."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
from graphed.awkward import AwkwardBackend, from_parquet, to_parquet
from graphed.session import Session

pytest.importorskip("pyarrow")


class _Event(ak.Array):  # type: ignore[misc]
    @property
    def doubled(self) -> Any:
        return self.a * 2

    @property
    def checked(self) -> Any:
        return self.a * (2 if "b" in self.fields else 1)

    def __getattr__(self, name: str) -> Any:
        if name == "tripled":
            return self.a * 3
        return super().__getattr__(name)


_BEHAVIOR: Any = {("*", "Event"): _Event}
_RAW = ak.with_name(ak.Array({"a": np.arange(4.0), "b": np.arange(4.0) + 10}), "Event")
_EAGER = ak.Array(_RAW, behavior=_BEHAVIOR)


@pytest.fixture
def events(tmp_path: Path) -> Any:
    ak.to_parquet(_RAW, tmp_path / "ev.parquet")
    session = Session(AwkwardBackend(behavior=_BEHAVIOR))
    return from_parquet("events", [str(tmp_path / "ev.parquet")], session=session)


@pytest.mark.parametrize("name", ["doubled", "checked", "tripled"])
def test_a_source_property_reads_every_column(events: Any, name: str, tmp_path: Path) -> None:
    out = getattr(events, name)
    assert graphed.read_columns(out, events.node_id) is None
    assert ak.to_list(graphed.materialize(out)) == ak.to_list(getattr(_EAGER, name))
    (written,) = to_parquet(out, str(tmp_path / "out"))
    assert ak.to_list(ak.from_parquet(written).data) == ak.to_list(getattr(_EAGER, name))


def test_a_field_of_a_behaved_source_still_narrows(events: Any) -> None:
    assert graphed.read_columns(events.a * 2, events.node_id) == ("a",)
    assert ak.to_list(graphed.materialize(events.a * 2)) == ak.to_list(_EAGER.a * 2)
