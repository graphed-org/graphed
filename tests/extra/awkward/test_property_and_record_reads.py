"""A behavior property read off one source and a field after a record cut of another, together."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
from graphed.awkward import AwkwardBackend, from_parquet
from graphed.session import Session

pytest.importorskip("pyarrow")


class _Event(ak.Array):  # type: ignore[misc]
    @property
    def doubled(self) -> Any:
        return self.a * 2


_BEHAVIOR: Any = {("*", "Event"): _Event}
_RAW = ak.Array({"a": np.arange(4.0), "b": np.arange(4.0) + 10, "c": np.arange(4.0) + 20})
_NAMED = ak.with_name(_RAW, "Event")


@pytest.fixture
def both(tmp_path: Path) -> tuple[Any, Any]:
    ak.to_parquet(_NAMED, tmp_path / "events.parquet")
    ak.to_parquet(_RAW, tmp_path / "plain.parquet")
    session = Session(AwkwardBackend(behavior=_BEHAVIOR))
    events = from_parquet("events", [str(tmp_path / "events.parquet")], session=session)
    plain = from_parquet("plain", [str(tmp_path / "plain.parquet")], session=session)
    return events.doubled, plain[plain.b > 11].a


def test_each_rule_answers_its_own_source(both: tuple[Any, Any]) -> None:
    prop, cut = both
    assert graphed.read_columns([prop, cut]) == {"events": None, "plain": ("a", "b")}
    eager = ak.Array(_NAMED, behavior=_BEHAVIOR)
    assert ak.to_list(graphed.materialize(prop)) == ak.to_list(eager.doubled)
    assert ak.to_list(graphed.materialize(cut)) == ak.to_list(_RAW[_RAW.b > 11].a)


def test_a_property_read_is_not_narrowed_by_the_backend_report(
    both: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    prop, _ = both
    monkeypatch.setattr(AwkwardBackend, "read_fields", lambda self, arrays, nid: ("a",))
    (events,) = prop.session.reachable_sources(prop.node_id)
    assert graphed.read_columns(prop, events) is None
