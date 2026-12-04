"""A registered External refuses at record time each call template its replay refuses (#356)."""

from __future__ import annotations

import json
from typing import Any

import awkward as ak
import pytest

from graphed import Session
from graphed.awkward import AwkwardBackend, from_awkward
from graphed.errors import GraphedTypeError
from graphed.preserve.errors import PreserveError
from graphed.preserve.externals import record_external
from graphed.preserve.externals._base import get_plugin, registered_kinds

X, Y = [1.0, 2.0], [3.0, 4.0]
TEMPLATES: dict[str, dict[str, Any]] = {
    "positional": {"args": ["$0", "$1"]},
    "group": {"args": [["$0", "$1"]]},
    "constant": {"args": ["$0", "$1", 0.5]},
    "keywords": {"kwargs": {"a": "$0", "b": "$1"}},
    "positional and keyword": {"args": ["$0"], "kwargs": {"b": "$1"}},
    "named": {"args": {"a": "$0", "b": "$1"}},
}
#: what a plugin's ``check_params`` needs before it reaches the template
BASE = {"url": "localhost:1", "model": "scorer"}


def _params(template: dict[str, Any]) -> dict[str, str]:
    return {**BASE, **{k: json.dumps(v) for k, v in template.items()}}


def _replay_refusal(kind: str, params: dict[str, str]) -> PreserveError | None:
    """Return the PreserveError replay raises before it reaches the callee (no resource)."""
    plugin = get_plugin(kind)
    assert plugin is not None
    try:
        plugin.evaluate(None, params, [ak.Array(X), ak.Array(Y)])
    except ImportError:
        pytest.skip(f"{kind}'s framework is not installed")
    except PreserveError as err:
        return err
    except Exception:  # the template passed; the absent resource failed
        return None
    return None


@pytest.mark.parametrize("template", list(TEMPLATES), ids=list(TEMPLATES))
@pytest.mark.parametrize("kind", registered_kinds())
def test_record_refuses_what_replay_refuses_at_the_line(kind: str, template: str) -> None:
    params = _params(TEMPLATES[template])
    refused = _replay_refusal(kind, params)
    if refused is None:
        return
    plugin = get_plugin(kind)
    assert plugin is not None
    try:
        payload = plugin.samples()[0]
    except ImportError:
        payload = b""
    session = Session(AwkwardBackend())
    events = from_awkward("ev", ak.Array({"x": X, "y": Y}), session=session)
    with pytest.raises(GraphedTypeError) as caught:
        record_external(session, plugin, payload, [events.x, events.y], params=params)
    assert str(refused) in str(caught.value)
    assert caught.value.provenance.filename == __file__


def test_a_fill_takes_no_call_template_at_the_line() -> None:
    plugin = get_plugin("histogram")
    assert plugin is not None
    session = Session(AwkwardBackend())
    events = from_awkward("ev", ak.Array({"x": X, "y": Y}), session=session)
    with pytest.raises(GraphedTypeError, match="takes no call template") as caught:
        record_external(
            session, plugin, plugin.samples()[0], [events.x], params={"args": '["$0"]'}
        )
    assert caught.value.provenance.filename == __file__
