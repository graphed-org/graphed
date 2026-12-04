"""The ``onnx_model`` plugin: hash of WEIGHTS (+ graph op structure), not file bytes."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from ...errors import GraphedTypeError
from ...provenance import capture
from ..errors import PreserveError
from ._base import ExternalPlugin
from ._helpers import (
    RowShape,
    TemplateEntry,
    TemplateRules,
    _as_event_array,
    memoized_model_hash,
    ml_matrix,
    row_shape,
)

_RULES = TemplateRules(constants=False)

#: onnxruntime's input type strings whose element name is not numpy's
_ORT_DTYPES = {"tensor(float)": "float32", "tensor(double)": "float64"}


def onnx_content_hash(payload: bytes) -> str:
    """Return the content hash of an ONNX payload."""
    return memoized_model_hash("onnx", payload, _onnx_identity)[0]


def onnx_output_shape(payload: bytes) -> RowShape:
    """Return the row shape of the graph's first output, as its static dims state it."""
    return memoized_model_hash("onnx", payload, _onnx_identity)[1]


def _onnx_identity(payload: bytes) -> tuple[str, RowShape, tuple[str, ...]]:
    import onnx

    model = onnx.load_from_string(payload)
    return (*model_identity(model), model_inputs(model))


def model_inputs(model: Any) -> tuple[str, ...]:
    """Return a loaded ONNX ``model``'s feedable inputs, in onnxruntime's ``get_inputs`` order."""
    weights = {t.name for t in model.graph.initializer}  # an initializer listed as input: no feed
    return tuple(i.name for i in model.graph.input if i.name not in weights)


def feed_conflict(
    inputs: Sequence[str], template: tuple[list[TemplateEntry], dict[str, TemplateEntry]]
) -> str | None:
    """Return why a parsed call template's feeds do not fit the model's ``inputs``, or ``None``."""
    args, kwargs = template
    named = _named(args)
    n_positional = 0 if named is not None else len(args)
    if n_positional > len(inputs):
        return (
            f"the ONNX model takes {len(inputs)} inputs ({', '.join(inputs)}); got "
            f"{n_positional} positional entries"
        )
    fed = {*inputs[:n_positional], *(named or ())}
    for name in kwargs:
        if name not in inputs:
            return f"the ONNX model has no input {name!r}; its inputs are ({', '.join(inputs)})"
        if name in fed:
            return f"ONNX input {name!r} is fed twice: by args= and by keyword"
    return None


def _named(args: list[TemplateEntry]) -> dict[str, TemplateEntry] | None:
    """Return the named-feed form's entries, or ``None`` for positional ``args``."""
    return args[0][1] if len(args) == 1 and args[0][0] == "named" else None


def model_identity(model: Any) -> tuple[str, RowShape]:
    """Return a loaded ONNX ``model``'s weights hash and its first output's static row shape."""
    from onnx import numpy_helper

    h = hashlib.sha256()
    h.update(b"onnx-weights-v1")
    for init in sorted(model.graph.initializer, key=lambda t: t.name):
        h.update(init.name.encode("utf-8"))
        h.update(numpy_helper.to_array(init).tobytes())
    for node in model.graph.node:  # structure too: same weights, different graph -> different hash
        h.update(node.op_type.encode("utf-8"))
    if not model.graph.output:
        return "sha256:" + h.hexdigest(), None
    out = model.graph.output[0].type
    dims = out.tensor_type.shape.dim if out.tensor_type.HasField("shape") else []
    shape = row_shape([d.dim_value if d.HasField("dim_value") else None for d in dims])
    return "sha256:" + h.hexdigest(), shape


def load_onnx(payload: bytes, params: Mapping[str, Any]) -> Any:
    """Create the ONNX Runtime session once (per worker) — not per call."""
    import onnxruntime as ort

    return ort.InferenceSession(payload, providers=["CPUExecutionProvider"])


def eval_onnx(session: Any, params: Mapping[str, Any], inputs: list[Any]) -> Any:
    """Run the ONNX session on ``inputs``, one value per event."""
    import awkward as ak
    import numpy as np

    # onnxruntime takes no implicit cast: feed each input the dtype the graph declares for it
    declared = {i.name: i.type for i in session.get_inputs()}
    template = _RULES.parse(params, len(inputs))
    if template is None:  # legacy: one (-1, 1) feed
        name = str(params.get("input_name", "")) or session.get_inputs()[0].name
        feeds = {name: np.asarray(ak.to_numpy(ak.Array(inputs[0]))).reshape(-1, 1)}
    else:
        if (why := feed_conflict(list(declared), template)) is not None:
            raise PreserveError(why)
        args, kwargs = template
        # ONNX feeds are named — the natural form; positional entries take the declared order;
        # keywords are the model's named inputs
        entries = _named(args)
        if entries is None:
            entries = dict(zip(declared, args, strict=False))  # feed_conflict bounds len(args)
        feeds = {name: ml_matrix(e, inputs) for name, e in {**entries, **kwargs}.items()}
    feeds = {
        name: x.astype(_ORT_DTYPES.get(declared[name], declared[name][7:-1]), copy=False)
        if name in declared
        else x
        for name, x in feeds.items()
    }
    return _as_event_array(session.run(None, feeds))


def _onnx_samples() -> list[bytes]:
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    def _model(weight: float) -> bytes:
        w = numpy_helper.from_array(np.array([[weight]], dtype=np.float32), name="W")
        b = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="B")
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 1])
        graph = helper.make_graph(
            [helper.make_node("Gemm", ["x", "W", "B"], ["y"])], "m", [x], [y], initializer=[w, b]
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
        return model.SerializeToString()  # type: ignore[no-any-return]

    return [_model(0.5), _model(0.9)]


def _check_onnx_params(params: Mapping[str, Any], payload: bytes, n_inputs: int) -> None:
    if params.get("args") is None and params.get("kwargs") is None and n_inputs > 1:
        raise GraphedTypeError(
            "external",
            capture(),
            f"an ONNX node without args= feeds its first input alone; got {n_inputs} inputs",
        )
    try:
        template = _RULES.parse(params, n_inputs)
    except PreserveError:
        return  # refuse_unread_inputs reports a malformed template at the user's line
    if template is not None and template[1]:  # keywords: a positional call records as it did
        inputs = memoized_model_hash("onnx", payload, _onnx_identity)[2]
        if (why := feed_conflict(inputs, template)) is not None:
            raise GraphedTypeError("external", capture(), why)


ONNX_PLUGIN = ExternalPlugin(
    template=_RULES,
    kind="onnx_model",
    content_hash=onnx_content_hash,
    evaluate=eval_onnx,
    samples=_onnx_samples,
    load=load_onnx,  # build the inference session once per worker
    framework="onnxruntime",
    check_params=_check_onnx_params,
    output_dtype="float64",
    output_shape=onnx_output_shape,
)
