"""``Session.preview``: the switch, the per-Session cache of sample values, and threads."""

from __future__ import annotations

import itertools
import threading
from typing import Any

import numpy as np
import pytest

import graphed
import graphed.preview as preview
from graphed import Session, apply
from graphed.core import Partition
from graphed.numpy import NumpyBackend, NumpyForm, from_array
from graphed.session import PREVIEW_ENV

_FORM = NumpyForm(np.dtype(object), kind="record", fields=(("a", "<f8"), ("b", "<f8")))


class _Records:
    """A record source in chunks, counting its reads and its file opens."""

    def __init__(self, *sizes: int) -> None:
        bounds: Any = np.cumsum((0, *sizes))
        self.chunks = [
            {"a": np.arange(lo, hi, dtype=np.float64), "b": np.arange(lo, hi) * 10.0}
            for lo, hi in itertools.pairwise(bounds)
        ]
        self.reads = 0
        self.opens = 0

    def partitions(self, steps_per_file: int) -> tuple[Partition, ...]:
        return tuple(Partition(f"c{i}", "t", 0, len(c["a"])) for i, c in enumerate(self.chunks))

    def read_partition(self, partition: Partition, columns: Any, resources: Any) -> Any:
        resources.open_once(partition.uri, self._open)
        self.reads += 1
        chunk = self.chunks[int(partition.uri[1:])]
        cut = slice(partition.entry_start, partition.entry_stop)
        return {name: chunk[name][cut] for name in columns or chunk}

    def _open(self, uri: str) -> str:
        self.opens += 1
        return uri


def _source(*sizes: int, spec: Any = True) -> tuple[Any, _Records]:
    session = Session(NumpyBackend())
    data = _Records(*sizes)
    x = session.source("x", form=_FORM, data=data)
    session.preview = spec
    return x, data


def _counting(x: Any) -> tuple[Any, list[int]]:
    """Return ``x["a"] + 1`` through a callable, and the list it appends to on each call."""
    calls: list[int] = []

    def plus_one(a: Any) -> Any:
        calls.append(len(a))
        return a + 1

    return apply(plus_one, x["a"], output_type="float64"), calls


def _outcomes(x: Any) -> Any:
    return x.session._preview._outcomes


# ---- T6: the switch -------------------------------------------------------------------------
def test_off_is_the_type_alone_with_no_read_and_no_state() -> None:
    x, data = _source(10, spec=False)
    assert repr(x["a"] * 2) == "graphed.Array<vector[float64], from 'x'>"
    assert str(x["a"]) == "graphed.Array<vector[float64], from 'x'>"
    assert (data.reads, data.opens, x.session._preview) == (0, 0, None)


@pytest.mark.parametrize(
    ("text", "spec"), [(None, False), ("", False), ("0", False), ("1", True), ("250", 250)]
)
def test_a_new_session_starts_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, text: str | None, spec: object
) -> None:
    if text is None:
        monkeypatch.delenv(PREVIEW_ENV, raising=False)
    else:
        monkeypatch.setenv(PREVIEW_ENV, text)
    session = Session(NumpyBackend())
    assert session.preview is spec if isinstance(spec, bool) else session.preview == spec
    assert (session._preview is None) == (spec is False)


@pytest.mark.parametrize("text", ["yes", "-3", "1.5", "00", "true"])
def test_a_bad_environment_value_is_refused_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    monkeypatch.setenv(PREVIEW_ENV, text)
    with pytest.raises(ValueError, match=PREVIEW_ENV):
        Session(NumpyBackend())


@pytest.mark.parametrize("spec", [0, -1, 2.5, "1", None, np.int64(5)])
def test_a_bad_setting_is_refused_naming_the_forms(spec: object) -> None:
    session = Session(NumpyBackend())
    with pytest.raises(ValueError, match=r"Session\.preview is False, True"):
        session.preview = spec  # type: ignore[assignment]
    assert session.preview is False


def test_a_partition_samples_that_chunk_and_labels_it() -> None:
    x, data = _source(4, 6)
    x.session.preview = data.partitions(1)[1]
    assert repr(x["a"]).endswith("sample, c1:t (entries 0-6) (6 rows): [4. 5. 6. 7. 8.]")


# ---- T5: what the cache saves ----------------------------------------------------------------
def test_a_second_look_reads_and_evaluates_nothing() -> None:
    x, data = _source(10)
    y, calls = _counting(x)
    first = repr(y)
    reads = data.reads
    assert (len(calls), reads) == (1, 1)
    assert repr(y) == first
    assert (len(calls), data.reads) == (1, reads)
    assert first.endswith("(10 rows): [1. 2. 3. 4. 5.]")


def test_a_downstream_look_takes_the_upstream_value_from_the_cache() -> None:
    x, _ = _source(10)
    y, calls = _counting(x)
    repr(y)
    assert repr(y * 2).endswith("[ 2.  4.  6.  8. 10.]")
    assert len(calls) == 1
    x.session.preview = True
    repr(y * 3)
    assert len(calls) == 2


def test_one_open_per_source_across_ten_looks() -> None:
    x, data = _source(10)
    for i in range(10):
        repr(x["a"] + i)
    assert (data.opens, data.reads) == (1, 10)


def test_setting_preview_drops_the_cache_and_closes_its_files() -> None:
    x, _ = _source(10)
    y, calls = _counting(x)
    repr(y)
    old = x.session._preview
    x.session.preview = 3
    assert repr(y).endswith("first 3 entries of 'x' (3 rows): [1. 2. 3.]")
    assert len(calls) == 2
    assert old._resources._handles == {}
    x.session.preview = False
    assert repr(y) == "graphed.Array<vector[float64], from 'x'>"


def test_a_replaced_preview_opens_nothing() -> None:
    x, data = _source(10)
    old = x.session._preview
    x.session.preview = True
    assert (old.lines(x["a"]), data.opens) == (None, 0)


def test_a_failing_display_is_shown_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(text: str) -> str:
        raise RuntimeError("cannot show")

    monkeypatch.setattr(preview, "_clip", boom)
    x, _ = _source(10)
    assert repr(x["a"]).endswith("sample, first 1000 entries of 'x': RuntimeError: cannot show")


def test_the_cache_keeps_the_most_recent_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview, "_KEPT", 3)
    x, _ = _source(10)
    y, calls = _counting(x)
    repr(y)
    for i in range(3):
        repr(x["b"] + i)
    assert len(_outcomes(x)) == 3
    repr(y)
    assert len(calls) == 2


# ---- T3: the cache never feeds a recording or a result ----------------------------------------
def test_the_cache_never_feeds_a_recording_or_a_result() -> None:
    x, _ = _source(4, 6, spec=False)
    y, _ = _counting(x)
    outputs = [y, y * 2, (y * 2).sum()]
    expected = (
        [graphed.materialize(o, entries=3) for o in outputs[:2]],
        graphed.head(outputs[1], 3),
        x.session.serialized_ir(*outputs, optimize=False),
    )
    x.session.preview = True
    for o in outputs:
        repr(o)
    outcomes = _outcomes(x)
    for key, (lines, _) in outcomes.items():
        outcomes[key] = (lines, (np.full(4, -1.0),))
    got = (
        [graphed.materialize(o, entries=3) for o in outputs[:2]],
        graphed.head(outputs[1], 3),
        x.session.serialized_ir(*outputs, optimize=False),
    )
    np.testing.assert_array_equal(got[0][0], expected[0][0])
    np.testing.assert_array_equal(got[0][1], expected[0][1])
    np.testing.assert_array_equal(got[1], expected[1])
    assert got[2] == expected[2]
    assert repr(y - 1).endswith("[-2. -2. -2. -2.]")


# ---- T7: threads ------------------------------------------------------------------------------
def test_one_node_looked_at_from_many_threads_evaluates_once() -> None:
    x, _ = _source(10)
    y, calls = _counting(x)
    start = threading.Barrier(8)
    seen: list[str] = []

    def look() -> None:
        start.wait()
        seen.append(repr(y))

    threads = [threading.Thread(target=look) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert len(set(seen)) == 1 and "(10 rows)" in seen[0]


def test_a_callable_printing_its_own_output_shows_the_type_alone() -> None:
    session = Session(NumpyBackend())
    x = from_array("x", np.arange(4.0), session=session)
    held: list[Any] = []
    printed: list[str] = []

    def shout(a: Any) -> Any:
        if held:
            printed.append(repr(held[0]))
        return a

    held.append(apply(shout, x, output_type="float64"))
    session.preview = True
    assert repr(held[0]).endswith("(4 rows): [0. 1. 2. 3.]")
    assert printed == [held[0]._type_text()]
