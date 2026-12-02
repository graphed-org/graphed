"""head and materialize decode only the nodes their arrays reach, never the whole store."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import awkward as ak
import pytest
from test_chunks_match_whole import _chunk_paired

import graphed
from graphed import Session
from graphed.awkward import AwkwardBackend, from_parquet


class _Counting:
    """The session's store, noting the node count of each whole-store decode."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.decoded: list[int] = []

    def nodes(self, *args: Any, **kwargs: Any) -> Any:
        out = self.real.nodes(*args, **kwargs)
        self.decoded.append(len(out))
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)


def test_head_and_a_sample_decode_no_node_their_arrays_do_not_reach(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    for name in ("ev", "other"):
        ak.to_parquet(ak.Array({"m": [1.0, 2.0, 3.0]}), tmp_path / f"{name}.parquet")
    session = Session(AwkwardBackend())
    ev = from_parquet("ev", str(tmp_path / "ev.parquet"), session=session)
    other = from_parquet("other", str(tmp_path / "other.parquet"), session=session).m
    for i in range(200):
        other = other + i
    out = ev.m * 2
    counting = _Counting(session._store)
    session._store = cast("Any", counting)
    assert graphed.head(out, 2).tolist() == [2.0, 4.0]
    assert graphed.materialize(out, entries=2).tolist() == [2.0, 4.0]
    assert graphed.materialize(out).tolist() == [2.0, 4.0, 6.0]
    assert counting.decoded == []
    reached = session._reached([out])
    assert [nd["id"] for _, nd in reached] == [nid for nid, _ in reached] != []


def test_a_sample_spanning_chunks_asks_what_pairs_by_chunk_of_no_whole_store() -> None:
    outlier = _chunk_paired()
    counting = _Counting(outlier.session._store)
    outlier.session._store = cast("Any", counting)
    with pytest.raises(ValueError, match="span 2 partitions"):
        graphed.materialize(outlier, entries=4)
    assert counting.decoded == []
