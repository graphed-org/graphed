"""An exchange carries a projected chunk's unread buffers as placeholders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest
from awkward._nplikes.placeholder import PlaceholderArray

import graphed
from graphed import Session, repartition, shuffle_plan
from graphed.awkward import AwkwardBackend, from_parquet, gak, shuffle
from graphed.core import SequentialRunner

_FORM = ak.forms.from_dict(
    {
        "class": "RecordArray",
        "fields": ["x", "junk"],
        "contents": [
            {"class": "NumpyArray", "primitive": "float64", "form_key": "x"},
            {"class": "NumpyArray", "primitive": "int32", "form_key": "j"},
        ],
    }
)


def _chunk() -> ak.Array:
    unread = PlaceholderArray(np, (4,), np.int32)
    return ak.from_buffers(_FORM, 4, {"x-data": np.arange(4.0), "j-data": unread})


def test_a_placeholder_crosses_the_wire_as_a_placeholder() -> None:
    wire = shuffle.to_wire(_chunk())
    back = shuffle.from_wire(wire)
    buffers = ak.to_buffers(back, form_key="{id}")[2]
    placeholders = [b for b in buffers.values() if isinstance(b, PlaceholderArray)]
    assert [b.dtype for b in placeholders] == [np.dtype(np.int32)]
    assert np.asarray(back.x).tobytes() == np.arange(4.0).tobytes()
    assert wire == shuffle.to_wire(_chunk())
    with pytest.raises(RuntimeError, match="PlaceholderArray"):
        ak.to_list(back.junk)


def test_a_placeholder_is_sized_as_nothing() -> None:
    assert shuffle.estimated_bytes(_chunk()) == np.arange(4.0).nbytes


def _floats(values: Any) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _add(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _zero() -> tuple[float, ...]:
    return (0.0,)


def _shuffled(source: Any) -> Any:
    plan = shuffle_plan(
        gak.sum(repartition(source, n=2).x),
        reduce=_floats,
        combine=_add,
        empty=_zero,
        steps_per_file=2,
    )
    return SequentialRunner().run(plan).value


def test_a_field_after_repartition_of_a_parquet_record(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    ak.to_parquet(ak.Array({"x": np.arange(10.0), "junk": np.arange(10)}), tmp_path / "e.parquet")
    events = from_parquet("events", str(tmp_path / "e.parquet"), session=Session(AwkwardBackend()))
    assert _shuffled(events) == (45.0,)


def test_a_field_after_repartition_of_an_uproot_record(tmp_path: Path) -> None:
    uproot = pytest.importorskip("uproot")
    path = tmp_path / "e.root"
    with uproot.recreate(path) as out:
        out["Events"] = {"x": np.arange(10.0), "junk": np.arange(10, dtype=np.int32)}
    events = uproot.graphed({str(path): "Events"}, session=Session(AwkwardBackend()))
    assert _shuffled(events) == (45.0,)
    assert graphed.materialize(gak.sum(events.x)) == 45.0
