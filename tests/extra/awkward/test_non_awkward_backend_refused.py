"""gak functions refuse an array on another backend at the user's line (#351)."""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pytest

import graphed.numpy as gn
from graphed import Array, Session
from graphed.awkward import gak, to_parquet
from graphed.errors import GraphedTypeError

CORRECTION = json.dumps(
    {
        "schema_version": 2,
        "corrections": [
            {
                "name": "two",
                "version": 1,
                "inputs": [{"name": "x", "type": "real"}, {"name": "y", "type": "real"}],
                "output": {"name": "w", "type": "real"},
                "data": {
                    "nodetype": "formula",
                    "expression": "x*y",
                    "parser": "TFormula",
                    "variables": ["x", "y"],
                },
            }
        ],
    }
).encode()


def _identity_model() -> bytes:
    onnx = pytest.importorskip("onnx")
    helper, tensor = onnx.helper, onnx.TensorProto
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", tensor.FLOAT, ["N", 1])],
        [helper.make_tensor_value_info("y", tensor.FLOAT, ["N", 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    return bytes(model.SerializeToString())


CALLS: dict[str, tuple[str, Callable[[Array], object]]] = {
    "correction positional": (
        "correction",
        lambda x: gak.apply_correction(CORRECTION, "two", [x], args=["$0", 1.0]),
    ),
    "correction keyword": (
        "correction",
        lambda x: gak.apply_correction(CORRECTION, "two", x=x, y=1.0),
    ),
    "onnx": ("onnx", lambda x: gak.onnx_inference(_identity_model(), [x], print, args=[["$0"]])),
    "unzip": ("gak.unzip", gak.unzip),
    "fields": ("gak.fields", gak.fields),
    "sort": ("ak.sort", gak.sort),
    "sum along the last axis": ("ak.sum", lambda x: gak.sum(x, axis=-1)),
    "to_parquet": ("to_parquet", lambda x: to_parquet(x, "never-written")),
    "to_parquet select": ("to_parquet", lambda x: to_parquet(x, "never-written", select=x > 0)),
}


@pytest.mark.parametrize("label", CALLS)
def test_an_array_on_another_backend_is_refused(label: str) -> None:
    op, call = CALLS[label]
    x = gn.from_array("x", np.ones(3, dtype=np.float32), session=Session(gn.NumpyBackend()))
    with pytest.raises(
        GraphedTypeError, match="awkward backend; got one on NumpyBackend"
    ) as refused:
        call(x)
    assert refused.value.op == op
    assert refused.value.provenance.filename == __file__
