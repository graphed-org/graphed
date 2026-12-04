"""M28 call templates: a recorded External's ``"$i"`` slots, ``[..]`` groups and constants.

``_ml_matrix`` materializes one entry as the float32 feature matrix an ONNX call takes.
"""

from __future__ import annotations

from collections.abc import Sequence

import awkward as ak
import numpy as np

from ..preserve.errors import PreserveError
from ..preserve.externals._helpers import TemplateEntry, _parse_entry


def _parse_template(
    spec: object, n_inputs: int, *, constants: bool, groups: bool
) -> list[TemplateEntry]:
    if not isinstance(spec, list):
        raise TypeError("a call template's args must be a list (use kwargs= for keywords)")
    try:  # replay's entry parser, so an entry means here what it means on replay
        return [
            _parse_entry(e, n_inputs, allow_constants=constants, allow_groups=groups) for e in spec
        ]
    except PreserveError as err:
        raise TypeError(str(err)) from err


def _ml_matrix(entry: TemplateEntry, vals: Sequence[object]) -> object:
    kind, value = entry
    idxs = [value] if kind == "slot" else list(value)
    cols = [np.asarray(ak.to_numpy(ak.Array(vals[i])), dtype="float32") for i in idxs]
    return np.stack(cols, axis=1)
