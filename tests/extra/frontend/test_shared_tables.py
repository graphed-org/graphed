"""Nodes share one object per distinct params mapping, line and row set, and one Site alone."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, cast

import awkward as ak
import numpy as np
import pytest

from graphed import Session
from graphed.awkward import AwkwardBackend, from_parquet
from graphed.numpy import NumpyBackend, from_array
from graphed.provenance import Site


def _arrays() -> tuple[Session, Any, Any]:
    session = Session(NumpyBackend())
    a = from_array("a", np.arange(4.0), session=session)
    b = from_array("b", np.arange(4.0) + 1, session=session)
    return session, a, b


def test_equal_params_share_one_read_only_mapping_and_typed_values_stay_apart() -> None:
    session, a, b = _arrays()

    def params(x: Any) -> Any:
        recorded = session.recorded_op(x.node_id)
        assert recorded is not None
        return recorded[1]

    shared = params(a.sum(axis=0))
    assert params(b.sum(axis=0)) is shared
    with pytest.raises(TypeError):
        shared["axis"] = 1
    zero, negative = params(a * 0.0), params(a * -0.0)
    assert math.copysign(1.0, zero["scalar"]) == 1.0
    assert math.copysign(1.0, negative["scalar"]) == -1.0
    one, true = params(a * 1), params(a * True)
    assert (type(one["scalar"]), type(true["scalar"])) == (int, bool)
    zero32, negative32 = (
        session.record_op("mul", [a], {"scalar": cast("Any", np.float32(z))}) for z in (0, -0.0)
    )
    assert math.copysign(1.0, params(negative32)["scalar"]) == -1.0
    assert params(zero32) is not params(negative32)


def test_a_node_holds_its_one_site_alone_and_the_sourcemap_reads_its_first() -> None:
    session, a, _ = _arrays()
    first, first_line = a * 2.0, sys._getframe().f_lineno
    assert isinstance(session._sites[first.node_id], Site)
    again, again_line = a * 2.0, sys._getframe().f_lineno
    assert again.node_id == first.node_id
    assert [site.provenance.lineno for site in session._sites_of(first.node_id)] == [
        first_line,
        again_line,
    ]
    entry = session.sourcemap()[first.node_id]
    assert (entry["lineno"], entry["filename"]) == (first_line, __file__)
    assert session._provenance[first.node_id].lineno == first_line


def test_nodes_recorded_on_one_line_share_its_provenance() -> None:
    session, a, b = _arrays()
    x, y = (arr * 3.0 for arr in (a, b))
    assert x.node_id != y.node_id
    assert session.provenance(x) is session.provenance(y)


def test_nodes_reading_one_partitioned_source_share_its_row_set(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    path = tmp_path / "ev.parquet"
    ak.to_parquet(ak.Array({"m": [1.0, 2.0, 3.0]}), path)
    session = Session(AwkwardBackend())
    ev = from_parquet("ev", str(path), session=session)
    x, y = ev.m * 2, ev.m + 1
    rows = session._row_sources[x.node_id]
    assert rows == session._row_sources[ev.node_id] != ()
    assert session._row_sources[y.node_id] is rows
