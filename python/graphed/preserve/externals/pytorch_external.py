"""The ``pytorch_model`` plugin (M26): TorchScript archives; hash = sorted state_dict + code."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from typing import Any

from ...errors import GraphedTypeError
from ...provenance import capture
from ..errors import PreserveError
from ._base import ExternalPlugin
from ._helpers import (
    ML_RULES,
    _as_event_array,
    _stack_feature_columns,
    memoized_model_hash,
    ml_matrix,
    unstated_shape,
)


def pytorch_content_hash(payload: bytes) -> str:
    """Return the content hash of a TorchScript payload."""
    return memoized_model_hash("pytorch", payload, _pytorch_content_hash_impl)


def _pytorch_content_hash_impl(payload: bytes) -> str:
    """Weights (sorted state_dict) + TorchScript code — stable across re-saves of one model."""
    import torch

    model = torch.jit.load(io.BytesIO(payload), map_location="cpu")
    h = hashlib.sha256(b"torch-weights-code-v1")
    for name, tensor in sorted(model.state_dict().items()):
        if tensor.is_quantized:  # raw bytes omit scale and zero point: distinct weights collide
            raise PreserveError(f"weight {name!r} is {tensor.dtype}, which has no content hash")
        h.update(name.encode("utf-8"))
        # its raw bytes: numpy has no bfloat16 or float8 to read them through
        h.update(
            tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        )
    h.update(model.code.encode("utf-8"))  # architecture is content too: same weights, new graph
    return "sha256:" + h.hexdigest()


def load_pytorch(payload: bytes, params: Mapping[str, Any]) -> Any:
    """Load a TorchScript payload on the CPU, in eval mode."""
    import torch

    model = torch.jit.load(io.BytesIO(payload), map_location="cpu")
    model.eval()
    return model


def eval_pytorch(model: Any, params: Mapping[str, Any], inputs: list[Any]) -> Any:
    """Run the TorchScript model on ``inputs``, one value per event."""
    import numpy as np
    import torch

    template = ML_RULES.parse(params, len(inputs))
    dtype = _input_dtype(model, params)

    # torch keeps numpy's strides and its matmul rounds by layout: order="F" is a pandas-fed matrix
    fortran = params.get("order") == "F"

    def tensor(matrix: Any) -> Any:
        if fortran:
            matrix = np.asfortranarray(matrix)
        return (
            torch.from_numpy(matrix).to(dtype) if dtype is not None else torch.from_numpy(matrix)
        )

    with torch.no_grad():
        if template is None:  # legacy: one stacked feature matrix
            out = model(tensor(_stack_feature_columns(inputs)))
        else:
            args, kwargs = template
            tensors = [tensor(ml_matrix(e, inputs)) for e in args]
            kwtensors = {k: tensor(ml_matrix(e, inputs)) for k, e in kwargs.items()}
            out = model(*tensors, **kwtensors)
    return _as_event_array(out)


def _input_dtype(model: Any, params: Mapping[str, Any]) -> Any:
    """Return the dtype to feed ``model``, or None to feed each input as it is (#252)."""
    import torch

    if "input_dtype" in params:
        return getattr(torch, str(params["input_dtype"]))
    # TorchScript takes no implicit cast: feed the weights' dtype, unless numpy has none for it,
    # where the cast would round the inputs before a forward that upcasts them itself
    dtype = next((p.dtype for p in model.parameters()), None)
    if dtype is None:
        return None
    try:
        torch.empty(0, dtype=dtype).numpy()
    except TypeError:
        return None
    return dtype


def _check_pytorch_params(params: Mapping[str, Any], _payload: bytes, _n_inputs: int) -> None:
    if "input_dtype" in params:
        import torch

        name = str(params["input_dtype"])
        dtype = getattr(torch, name, None)
        if not isinstance(dtype, torch.dtype):
            raise GraphedTypeError(
                "external",
                capture(),
                f"input_dtype={params['input_dtype']!r} names no torch dtype; spell it as torch "
                "does, such as 'float32' or 'bfloat16'",
            )
        if str(dtype) != f"torch.{name}":  # one spelling per dtype: an alias is a second node
            raise GraphedTypeError(
                "external",
                capture(),
                f"input_dtype={name!r} is {dtype}; spell it {str(dtype).removeprefix('torch.')!r}",
            )
    if params.get("order", "F") != "F":  # one spelling of the default: omit it
        raise GraphedTypeError(
            "external",
            capture(),
            f"order={params['order']!r}: order='F' feeds a column-major matrix; omit order for "
            "the row-major default",
        )


def _pytorch_samples() -> list[bytes]:
    import torch

    def _model(weight: float) -> bytes:
        m = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Sigmoid())
        with torch.no_grad():
            m[0].weight.fill_(weight)
            m[0].bias.fill_(0.0)
        m.eval()
        buf = io.BytesIO()
        torch.jit.save(torch.jit.trace(m, torch.zeros(1, 1)), buf)
        return buf.getvalue()

    return [_model(0.5), _model(0.9)]


PYTORCH_PLUGIN = ExternalPlugin(
    template=ML_RULES,
    kind="pytorch_model",
    content_hash=pytorch_content_hash,
    evaluate=eval_pytorch,
    samples=_pytorch_samples,
    load=load_pytorch,
    check_params=_check_pytorch_params,
    framework="torch",
    output_dtype="float64",
    output_shape=unstated_shape,  # TorchScript states no output shape
)
