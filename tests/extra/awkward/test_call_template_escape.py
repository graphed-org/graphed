"""A ``"$$"`` template entry is the constant that follows its first ``"$"`` (#352)."""

from __future__ import annotations

import json

import awkward as ak
import correctionlib
import pytest

from graphed import Array, Session
from graphed.awkward import AwkwardBackend, from_awkward, gak
from graphed.errors import GraphedTypeError
from graphed.preserve.errors import PreserveError
from graphed.preserve.externals._helpers import parse_call_template

CSET = json.dumps(
    {
        "schema_version": 2,
        "corrections": [
            {
                "name": "scale",
                "version": 1,
                "inputs": [{"name": "syst", "type": "string"}, {"name": "pt", "type": "real"}],
                "output": {"name": "w", "type": "real"},
                "data": {
                    "nodetype": "category",
                    "input": "syst",
                    "content": [
                        {"key": "$up", "value": 3.0},
                        {"key": "$0", "value": 5.0},
                        {"key": "nominal", "value": 1.0},
                    ],
                },
            }
        ],
    }
).encode()
PT = [[10.0, 20.0], [], [30.0]]


def _eager(syst: str) -> list[object]:
    scale = correctionlib.CorrectionSet.from_string(CSET.decode())["scale"]
    return list(scale.evaluate(syst, ak.Array(PT)).to_list())


def _pt() -> tuple[Session, Array]:
    session = Session(AwkwardBackend())
    return session, from_awkward("events", ak.Array({"pt": PT}), session=session).pt


@pytest.mark.parametrize("literal", ["$up", "$0"])
def test_an_escaped_constant_reaches_the_correction_as_the_literal(literal: str) -> None:
    session, pt = _pt()
    out = gak.apply_correction(CSET, "scale", [pt], args=[f"${literal}", "$0"])
    assert ak.to_list(session.materialize(out)) == _eager(literal)


def test_a_keyword_constant_starting_with_dollar_is_the_literal() -> None:
    session, pt = _pt()
    out = gak.apply_correction(CSET, "scale", syst="$up", pt=pt)
    assert ak.to_list(session.materialize(out)) == _eager("$up")


def test_an_unescaped_dollar_constant_is_refused_naming_the_escape() -> None:
    _, pt = _pt()
    with pytest.raises(
        GraphedTypeError, match=r"write '\$\$up' for the constant '\$up'"
    ) as refused:
        gak.apply_correction(CSET, "scale", [pt], args=["$up", "$0"])
    assert refused.value.provenance.filename == __file__


def test_replay_reads_an_escaped_constant_as_the_literal() -> None:
    params = {"args": json.dumps(["$$up", "$0"])}
    parsed = parse_call_template(params, 1, allow_constants=True, allow_groups=False)
    assert parsed == ([("const", "$up"), ("slot", 0)], {})


def test_replay_refuses_an_unescaped_dollar_constant_naming_the_escape() -> None:
    with pytest.raises(PreserveError, match=r"write '\$\$up' for the constant '\$up'"):
        parse_call_template({"args": ["$up", "$0"]}, 1, allow_constants=True)


@pytest.mark.parametrize("slot", ["$1_0", "$ 1", "$+1", "$\uff11"])
def test_a_slot_is_dollar_then_decimal_digits(slot: str) -> None:
    with pytest.raises(PreserveError, match=r"is not '\$<int>'$"):
        parse_call_template({"args": [slot]}, 11)


def test_a_callee_without_constants_takes_no_escaped_constant() -> None:
    with pytest.raises(PreserveError, match=r"is not '\$<int>'$"):
        parse_call_template({"args": ["$x"]}, 1)
    with pytest.raises(PreserveError, match=r"is not '\$<int>'$"):
        parse_call_template({"args": ["$$x"]}, 1)


def test_an_onnx_template_slot_out_of_range_is_refused_at_the_line() -> None:
    onnx = pytest.importorskip("onnx")
    helper, tensor = onnx.helper, onnx.TensorProto
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", tensor.FLOAT, ["N", 2])],
        [helper.make_tensor_value_info("y", tensor.FLOAT, ["N", 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    _, pt = _pt()
    with pytest.raises(GraphedTypeError, match=r"slot \$5 out of range") as refused:
        gak.onnx_inference(model.SerializeToString(), [pt], print, args=[["$0", "$5"]])
    assert refused.value.provenance.filename == __file__
