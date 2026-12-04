"""The ``tensorflow_model`` plugin (M26): ``.keras`` archives.

The hash is name-stripped config + weights.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._base import ExternalPlugin
from ._helpers import (
    RowShape,
    TemplateRules,
    _as_event_array,
    _stack_feature_columns,
    _strip_config_names,
    memoized_model_hash,
    ml_matrix,
    row_shape,
)

#: a Keras model's first input is positional; keywords ride beside it
_RULES = TemplateRules(
    constants=False,
    named=False,
    needs_positional=True,
    shape="a Keras model takes args= as a non-empty list, its first input positional",
)


def tensorflow_content_hash(payload: bytes) -> str:
    """Return the content hash of a ``.keras`` payload."""
    return memoized_model_hash("tensorflow", payload, _tensorflow_identity)[0]


def tensorflow_output_shape(payload: bytes) -> RowShape:
    """Return the row shape of a single-output model, as its ``output_shape`` states it."""
    return memoized_model_hash("tensorflow", payload, _tensorflow_identity)[1]


def _tensorflow_identity(payload: bytes) -> tuple[str, RowShape]:
    """Architecture (name-stripped config) + weights — stable across re-saves of one model."""
    model = _keras_load_from_bytes(payload)
    import numpy as np

    h = hashlib.sha256(b"keras-config-weights-v1")
    h.update(
        json.dumps(_strip_config_names(model.get_config()), sort_keys=True, default=str).encode()
    )
    for weights in model.get_weights():
        h.update(np.ascontiguousarray(weights).tobytes())
    shape = getattr(model, "output_shape", None)  # a list for several outputs
    return "sha256:" + h.hexdigest(), row_shape(shape) if isinstance(shape, tuple) else None


def _keras_load_from_bytes(payload: bytes) -> Any:
    import keras

    with tempfile.TemporaryDirectory() as tmp:  # keras loads from a path; fully in-memory after
        path = Path(tmp) / "model.keras"
        path.write_bytes(payload)
        return keras.models.load_model(path, compile=False)


def load_tensorflow(payload: bytes, params: Mapping[str, Any]) -> Any:
    """Load a ``.keras`` payload."""
    return _keras_load_from_bytes(payload)


def eval_tensorflow(model: Any, params: Mapping[str, Any], inputs: list[Any]) -> Any:
    """Run the Keras model on ``inputs``, one value per event."""
    template = _RULES.parse(params, len(inputs))
    if template is None:  # legacy: one stacked feature matrix
        out = model(_stack_feature_columns(inputs))
    else:
        args, kwargs = template
        tensors = [ml_matrix(e, inputs) for e in args]
        kwtensors = {k: ml_matrix(e, inputs) for k, e in kwargs.items()}
        out = model(tensors if len(tensors) > 1 else tensors[0], **kwtensors)
    return _as_event_array(out)


def _tensorflow_samples() -> list[bytes]:
    import keras
    import numpy as np

    def _model(weight: float) -> bytes:
        m = keras.Sequential(
            [keras.layers.Input(shape=(1,)), keras.layers.Dense(1, activation="sigmoid")]
        )
        m.layers[0].set_weights(
            [np.array([[weight]], dtype="float32"), np.array([0.0], dtype="float32")]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.keras"
            m.save(path)
            return path.read_bytes()

    return [_model(0.5), _model(0.9)]


TENSORFLOW_PLUGIN = ExternalPlugin(
    template=_RULES,
    kind="tensorflow_model",
    content_hash=tensorflow_content_hash,
    evaluate=eval_tensorflow,
    samples=_tensorflow_samples,
    load=load_tensorflow,
    framework="tensorflow",
    output_dtype="float64",
    output_shape=tensorflow_output_shape,
)
