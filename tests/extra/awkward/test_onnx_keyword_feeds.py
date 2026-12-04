"""``onnx_inference(kwargs=)`` feeds the model's named inputs on replay as in-process (#353)."""

from __future__ import annotations

import pickle
from typing import Any

import awkward as ak
import numpy as np
import pytest

from graphed import Session
from graphed.awkward import AwkwardBackend, from_awkward, gak
from graphed.errors import GraphedTypeError
from graphed.preserve.errors import PreserveError

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from graphed.preserve.externals import record_external  # noqa: E402
from graphed.preserve.externals._helpers import _as_event_array  # noqa: E402
from graphed.preserve.externals.onnx_external import ONNX_PLUGIN, eval_onnx, load_onnx  # noqa: E402


def _sub_model() -> bytes:
    """``y = a - b``: swapping the two feeds flips the sign, so a misrouted name shows."""
    helper, tensor = onnx.helper, onnx.TensorProto
    graph = helper.make_graph(
        [helper.make_node("Sub", ["a", "b"], ["y"])],
        "g",
        [helper.make_tensor_value_info(n, tensor.FLOAT, ["N", 1]) for n in ("a", "b")],
        [helper.make_tensor_value_info("y", tensor.FLOAT, ["N", 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    return bytes(model.SerializeToString())


MODEL = _sub_model()
P, Q = [5.0, 7.0], [1.0, 2.0]


def _runner(*args: Any, **kwargs: Any) -> Any:
    session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    feeds = {**dict(zip(names, args, strict=False)), **kwargs}
    return _as_event_array(
        session.run(None, {k: np.asarray(v, "float32") for k, v in feeds.items()})
    )


def _inputs() -> tuple[Session, Any, Any]:
    session = Session(AwkwardBackend())
    events = from_awkward("ev", ak.Array({"p": P, "q": Q}), session=session)
    return session, events.p, events.q


@pytest.mark.parametrize(
    "template",
    [{"kwargs": {"b": "$1", "a": "$0"}}, {"args": ["$0"], "kwargs": {"b": "$1"}}],
    ids=["keywords only", "positional and keyword"],
)
def test_a_keyword_call_replays_as_it_ran_in_process(template: dict[str, Any]) -> None:
    session, p, q = _inputs()
    out = gak.onnx_inference(MODEL, [p, q], _runner, **template)
    in_process = ak.to_list(session.materialize(out))
    restored = pickle.loads(pickle.dumps(session._externals[out.node_id][0]))
    assert restored.fn.call is None  # the runner does not ride the pickle: the plugin replays
    replayed = ak.to_list(ak.Array(restored(ak.Array(P), ak.Array(Q))))
    assert replayed == in_process == [4.0, 5.0]


@pytest.mark.parametrize(
    ("template", "message"),
    [
        ({"args": ["$0"], "kwargs": {"a": "$1"}}, "'a' is fed twice: by args= and by keyword"),
        ({"kwargs": {"a": "$0", "c": "$1"}}, r"has no input 'c'; its inputs are \(a, b\)"),
        (
            {"args": ["$0", "$1", "$0"], "kwargs": {"a": "$0"}},
            r"takes 2 inputs \(a, b\); got 3 positional entries",
        ),
    ],
    ids=["fed twice", "unknown name", "too many positional"],
)
def test_a_bad_keyword_feed_is_refused_at_the_line(template: dict[str, Any], message: str) -> None:
    session, p, q = _inputs()
    with pytest.raises(GraphedTypeError, match=message) as refused:
        gak.onnx_inference(MODEL, [p, q], _runner, **template)
    assert refused.value.provenance.filename == __file__
    with pytest.raises(GraphedTypeError, match=message) as refused:
        record_external(session, ONNX_PLUGIN, MODEL, [p, q], params=template)
    assert refused.value.provenance.filename == __file__


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"args": '["$0"]', "kwargs": '{"a": "$1"}'},
            "'a' is fed twice: by args= and by keyword",
        ),
        ({"kwargs": '{"a": "$0", "c": "$1"}'}, r"has no input 'c'; its inputs are \(a, b\)"),
        (
            {"args": '{"a": "$0"}', "kwargs": '{"a": "$1"}'},
            "'a' is fed twice: by args= and by keyword",
        ),
        ({"args": '["$0", "$1", "$0"]'}, r"takes 2 inputs \(a, b\); got 3 positional entries"),
    ],
    ids=["fed twice", "unknown name", "named then keyword", "too many positional"],
)
def test_replay_refuses_a_bad_keyword_feed_naming_it(params: dict[str, str], message: str) -> None:
    with pytest.raises(PreserveError, match=message):
        eval_onnx(load_onnx(MODEL, params), params, [np.array(P), np.array(Q)])


@pytest.mark.parametrize(
    ("template", "want"),
    [
        ({"args": ["$0", "$1"]}, {"args": '["$0", "$1"]'}),
        ({"kwargs": {"b": "$1", "a": "$0"}}, {"kwargs": '{"a": "$0", "b": "$1"}'}),
    ],
    ids=["positional", "keywords"],
)
def test_a_call_records_the_template_params_it_always_did(
    template: dict[str, Any], want: dict[str, str]
) -> None:
    session, p, q = _inputs()
    out = gak.onnx_inference(MODEL, [p, q], _runner, **template)
    recorded: Any = session._externals[out.node_id][0]
    assert {k: v for k, v in recorded.fn.params.items() if k in ("args", "kwargs")} == want
