"""What a look at an awkward-backed deferred array shows, and what it reuses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
from graphed import Session
from graphed.awkward import AwkwardBackend, AwkwardForm, from_awkward, from_parquet, gak
from graphed.awkward.array import AwkwardArray
from graphed.core import Partition
from graphed.preserve import ExternalPlugin, record_external, sha256_bytes
from graphed.preview import _PAST
from graphed.services import ServiceSpec

EVENTS = ak.Array(
    {"jet": [[1.0, 2.0], [], [3.0], [4.0, 5.0]], "mu": [[1.0], [2.0], [3.0, 4.0], []]}
)


def _events(session: Session | None = None) -> Any:
    session = Session(AwkwardBackend()) if session is None else session
    events = from_awkward("events", EVENTS, session=session)
    session.preview = True
    return events


def _value_lines(x: Any) -> list[str]:
    return repr(x).splitlines()[1:]


class _Files:
    """Two files of records, read partition by partition; none is read whole."""

    def __init__(self, *chunks: ak.Array) -> None:
        self.chunks = chunks

    def partitions(self, steps_per_file: int) -> tuple[Partition, ...]:
        return tuple(Partition(f"f{i}", "t", 0, len(c)) for i, c in enumerate(self.chunks))

    def read_partition(self, partition: Partition, columns: Any, resources: Any) -> Any:
        chunk = self.chunks[int(partition.uri[1:])]
        return chunk[partition.entry_start : partition.entry_stop]

    def __call__(self) -> Any:
        raise AssertionError("a look never reads a source whole")


class _Declared(_Files):
    """Files that name their own read list, as a reader mapping fields to branches does."""

    def projected_columns(self, outputs: Any) -> list[str]:
        whole = any(o.node_id in o.session.source_ids() for o in outputs)
        return ["jet", "mu"] if whole else ["jet"]


def _files(data: _Files) -> Any:
    session = Session(AwkwardBackend())
    form = AwkwardForm(ak.Array(EVENTS.layout.to_typetracer(forget_length=True)))
    x = session.source("files", form=form, data=data)
    session.preview = True
    return x


def test_a_failing_op_shows_its_stage_error_and_repr_returns() -> None:
    ev = _events()
    (line,) = _value_lines(ev.jet / ev.mu)
    assert line.startswith("  sample, first 1000 entries of 'events': StageError in op 'div' at ")
    assert line.endswith("ValueError: cannot broadcast nested list")


def test_a_value_past_a_reduction_is_labelled_as_the_sample_s() -> None:
    ev = _events()
    ht = gak.sum(ev.jet, axis=1)
    centred = ht - gak.mean(ht, axis=0)
    assert _value_lines(centred) == [
        "  sample, first 1000 entries of 'events' (4 rows): [-0.75, -3.75, -0.75, 5.25]"
    ]
    ev.session.preview = 3
    assert _value_lines(centred) == [
        "  sample, first 3 entries of 'events' (3 rows): [1, -2, 1]",
        _PAST.format(held=3),
    ]
    assert _value_lines(ht) == ["  sample, first 3 entries of 'events' (3 rows): [3, 0, 3]"]


def test_a_varied_array_shows_nominal_and_names_the_other_universes() -> None:
    ev = _events()
    v = graphed.vary(ev.jet, "jes", up=ev.jet * 1.1, down=ev.jet * 0.9)
    assert repr(v).splitlines() == [
        "Varied(labels=['nominal', 'jes_up', 'jes_down'])",
        *_value_lines(ev.jet),
        "  other universes: graphed.systematics.universe(v, 'jes_up')",
    ]


def _plus_one_plugin(calls: list[int]) -> ExternalPlugin:
    def plus_one(resource: Any, params: Any, inputs: list[Any]) -> Any:
        calls.append(len(inputs[0]))
        return inputs[0] + 1

    return ExternalPlugin(
        kind="preview_plus_one", content_hash=sha256_bytes, evaluate=plus_one, samples=lambda: []
    )


def test_an_unbound_service_shows_its_error() -> None:
    ev = _events()
    ev.session.declare_service(ServiceSpec("svc", "http"))
    with pytest.warns(graphed.GraphedWarning, match="could not infer"):
        served = record_external(
            ev.session, _plus_one_plugin([]), b"s", [ev.jet], params={"service": "svc"}
        )
    (line,) = _value_lines(served)
    assert "UnboundServiceError: service 'svc' has no endpoint" in line


def test_an_external_is_called_once_across_two_looks() -> None:
    ev = _events()
    calls: list[int] = []
    out = record_external(ev.session, _plus_one_plugin(calls), b"p", [ev.jet])
    calls.clear()
    assert repr(out) == repr(out)
    assert calls == [4]


def test_a_whole_record_is_not_shown_and_its_fields_are() -> None:
    for data in (_Files(EVENTS), _Declared(EVENTS)):
        x = _files(data)
        assert _value_lines(x) == [
            "  not shown: reads every column of 'files'; graphed.head(x) to look"
        ]
        assert _value_lines(x.jet) == [
            "  sample, first 1000 entries of 'files' (4 rows): [[1, 2], [], [3], [4, 5]]"
        ]


def test_a_source_read_whole_is_not_shown() -> None:
    session = Session(AwkwardBackend())
    form = AwkwardForm(ak.Array(EVENTS.layout.to_typetracer(forget_length=True)))
    lazy = session.source("lazy", form=form, data=lambda: EVENTS)
    session.preview = True
    assert _value_lines(lazy.jet) == ["  not shown: reads 'lazy' whole; graphed.head(x) to look"]


def test_a_partition_sample_shows_that_chunk() -> None:
    data = _Files(EVENTS[:2], EVENTS[2:])
    x = _files(data)
    x.session.preview = data.partitions(1)[1]
    assert _value_lines(x.jet) == ["  sample, f1:t (entries 0-2) (2 rows): [[3], [4, 5]]"]
    beside = from_awkward("beside", EVENTS, session=x.session)
    assert _value_lines(x.jet * beside.jet[:2]) == [
        "  not shown: reads 'beside' whole; graphed.head(x) to look"
    ]


def test_a_second_source_holding_the_chunk_is_not_shown() -> None:
    data = _Files(EVENTS[:2], EVENTS[2:])
    x = _files(data)
    other = x.session.source("other", form=x.session.form(x), data=_Files(*data.chunks))
    x.session.preview = data.partitions(1)[1]
    joined = graphed.join(x[["jet"]], other[["mu"]], how="positional")
    assert _value_lines(joined.jet) == [
        "  not shown: reads 'other' whole; graphed.head(x) to look"
    ]


def test_a_scalar_prints_its_value_without_len() -> None:
    ev = _events()
    assert _value_lines(gak.sum(ev.jet, axis=None)) == [
        "  sample, first 1000 entries of 'events': 15.0"
    ]
    total = ev.jet.map(ak.sum)
    assert _value_lines(total)[0] == "  sample, first 1000 entries of 'events': 15.0"


def test_an_interrupt_in_a_look_propagates_and_leaves_nothing_cached() -> None:
    ev = _events()
    interrupt: list[bool] = []

    def gated(a: Any) -> Any:
        if interrupt:
            raise KeyboardInterrupt
        return a

    y = ev.jet.map(gated, output_type="var * float64")
    interrupt.append(True)
    with pytest.raises(KeyboardInterrupt):
        repr(y)
    assert all(key[0] != y.node_id for key in ev.session._preview._outcomes)
    interrupt.clear()
    assert _value_lines(y) == _value_lines(ev.jet)


class _Nano(AwkwardArray):
    """A reader's own proxy class, as coffea's is."""


class _NanoBackend(AwkwardBackend):
    def array_type(self) -> type[_Nano]:
        return _Nano


def test_a_reader_s_proxy_subclass_shows_its_values() -> None:
    ev = _events(Session(_NanoBackend()))
    assert type(ev.jet) is _Nano
    assert _value_lines(ev.jet[ev.jet > 1.5]) == [
        "  sample, first 1000 entries of 'events' (4 rows): [[2], [], [3], [4, 5]]"
    ]


def test_held_rows_key(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")

    def files() -> Any:
        ak.to_parquet(
            ak.Array({"x": np.arange(500.0), "u": np.zeros(500)}), tmp_path / "ev0.parquet"
        )
        ak.to_parquet(
            ak.Array({"x": np.arange(500.0, 2000.0), "u": np.zeros(1500)}),
            tmp_path / "ev1.parquet",
        )
        ak.to_parquet(ak.Array({"w": np.ones(2000), "v": np.zeros(2000)}), tmp_path / "lu.parquet")
        session = Session(AwkwardBackend())
        ev = from_parquet(
            "ev", [str(tmp_path / f"ev{i}.parquet") for i in (0, 1)], session=session
        )
        lu = from_parquet("lu", str(tmp_path / "lu.parquet"), session=session)
        session.preview = True
        cut = lu[["w"]][lu.w > 0]
        joined = graphed.join(ev[["x"]], cut, how="positional")
        return cut, joined.x * joined.w

    cut, out = files()
    assert "first 1000 entries of 'lu' (1000 rows)" in repr(cut)
    looked = repr(out)
    _, fresh = files()
    assert looked == repr(fresh)
    assert "first 500 entries of 'ev', 'lu' (500 rows): [0, 1, 2, 3, 4]" in looked
