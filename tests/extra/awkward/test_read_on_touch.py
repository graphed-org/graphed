"""A projected parquet chunk reads its columns up front, and another leaf when touched."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
from graphed.awkward import AwkwardBackend, from_awkward, from_parquet, gak, to_parquet
from graphed.awkward import io as gio
from graphed.awkward import shuffle as gshuffle
from graphed.session import Session

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _schema(nullable: bool) -> Any:
    def field(name: str, kind: Any) -> Any:
        return pa.field(name, kind, nullable)

    jet = pa.struct(
        [field("pt", pa.float64()), field("eta", pa.float64()), field("tag", pa.int64())]
    )
    return pa.schema(
        [
            field("run", pa.int64()),
            field("MET_pt", pa.float64()),
            field("x", pa.float64()),
            field("Jet", pa.list_(field("item", jet))),
            field("junk", pa.float64()),
        ]
    )


def _rows(lo: int, nulls: bool) -> list[dict[str, Any]]:
    return [
        {
            "run": i + lo,
            "MET_pt": i * 10.0 + lo,
            "x": None if (nulls and i % 2) else float(i + lo),
            "Jet": [
                {"pt": 40.0 + i + lo, "eta": 0.1 * i, "tag": None if (nulls and i == 2) else i}
            ]
            * (i % 3),
            "junk": i * 1.0,
        }
        for i in range(6)
    ]


@pytest.fixture(params=[True, False], ids=["nullable", "required"])
def files(request: pytest.FixtureRequest, tmp_path: Path) -> list[str]:
    nullable = request.param
    paths = []
    for k, lo in enumerate((0, 100)):  # the second file holds no nulls
        paths.append(str(tmp_path / f"e-{k}.parquet"))
        table = pa.Table.from_pylist(_rows(lo, nullable and k == 0), schema=_schema(nullable))
        pq.write_table(table, paths[-1])
    return paths


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...] | None]:
    log: list[tuple[str, ...] | None] = []
    read = gio.read_parquet_partition

    def logged(partition: Any, columns: Any = None) -> ak.Array:
        log.append(tuple(columns) if columns else None)
        return read(partition, columns)

    monkeypatch.setattr(gio, "read_parquet_partition", logged)
    return log


_CASES: dict[str, tuple[Callable[[Any], Any], tuple[str, ...]]] = {
    "a mask": (lambda e: e[e.MET_pt > 15].Jet.pt, ("Jet.pt", "MET_pt")),
    "without_field": (lambda e: gak.without_field(e, "junk").Jet.pt, ("Jet.pt",)),
    "without_field of an option": (lambda e: gak.without_field(e, "x").Jet.pt, ("Jet.pt",)),
    "with_field": (lambda e: gak.with_field(e, e.MET_pt * 2, "y").Jet.pt, ("Jet.pt", "MET_pt")),
    "a zip of the record": (
        lambda e: gak.zip({"ev": e, "w": e.run}, depth_limit=1).ev.Jet.pt,
        ("Jet.pt",),
    ),
    "a field list": (lambda e: e[["Jet", "run"]].Jet.pt, ("Jet.pt",)),
    "a nested without_field": (lambda e: gak.without_field(e.Jet, "tag").pt, ("Jet.pt",)),
    "a nested with_field": (
        lambda e: gak.with_field(e.Jet, e.Jet.pt * 2, "pt2").eta,
        ("Jet.eta", "Jet.pt"),
    ),
    "is_none of a record": (lambda e: gak.is_none(e.Jet, axis=1), ("Jet.eta",)),
    "broadcast of a record": (
        lambda e: gak.broadcast_arrays(e.Jet, e.Jet.pt)[0].eta,
        ("Jet.eta",),
    ),
}


def _eager(files: list[str], build: Callable[[Any], Any]) -> Any:
    whole = ak.concatenate([ak.from_parquet(f) for f in files])
    return ak.to_list(
        graphed.materialize(build(from_awkward("r", whole, session=Session(AwkwardBackend()))))
    )


@pytest.mark.parametrize("case", [*_CASES, "a row slice"])
def test_a_value_equals_eager(files: list[str], case: str) -> None:
    build = _CASES[case][0] if case in _CASES else (lambda e: e[1:4].Jet.pt)
    events = from_parquet("events", files, session=Session(AwkwardBackend()))
    assert ak.to_list(graphed.materialize(build(events))) == _eager(files, build)


@pytest.mark.parametrize("case", list(_CASES))
def test_a_write_reads_its_columns_up_front_and_nothing_on_touch(
    files: list[str], reads: list[tuple[str, ...] | None], tmp_path: Path, case: str
) -> None:
    build, columns = _CASES[case]
    events = from_parquet("events", files, session=Session(AwkwardBackend()))
    nullable = ak.from_parquet(files[0]).run.layout.is_option
    up_front = _up_front(case, columns, nullable)
    written = to_parquet(build(events), str(tmp_path / "out"))
    assert ak.to_list(ak.concatenate([ak.from_parquet(w) for w in written])) == ak.to_list(
        _written(files, build)
    )
    assert reads == [up_front, up_front]


def _up_front(case: str, columns: tuple[str, ...], nullable: bool) -> tuple[str, ...]:
    # the typetracer reads an option node's mask through the first leaf under it
    widened = {
        "a zip of the record": ("Jet.pt", "MET_pt", "junk", "run", "x"),
        "a nested with_field": ("Jet.eta", "Jet.pt", "Jet.tag"),
        "broadcast of a record": ("Jet.eta", "Jet.pt", "Jet.tag"),
    }
    return widened.get(case, columns) if nullable else columns


def _written(files: list[str], build: Callable[[Any], Any]) -> ak.Array:
    whole = ak.concatenate([ak.from_parquet(f) for f in files])
    value = graphed.materialize(build(from_awkward("r", whole, session=Session(AwkwardBackend()))))
    return value if value.fields else ak.Array({"data": value})


def _chunk(files: list[str], columns: tuple[str, ...]) -> ak.Array:
    events = from_parquet("events", files, session=Session(AwkwardBackend()))
    loader: Any = events.session.sources()[events.node_id]
    return loader.read_partition(loader.partitions(1)[0], columns, None)


_SLICES: dict[str, Callable[[ak.Array], object]] = {
    "a row slice": lambda c: c[1:4],
    "an empty row slice": lambda c: AwkwardBackend().slice_rows(c, 0, 0),
    "slice_rows": lambda c: AwkwardBackend().slice_rows(c, 1, 4),
    "partition": lambda c: AwkwardBackend().partition(c, "MET_pt", 2),
    "a boolean mask": lambda c: c[np.arange(6) % 2 == 0],
}


@pytest.mark.parametrize("op", list(_SLICES))
def test_selecting_rows_reads_no_unread_column(
    files: list[str], reads: list[tuple[str, ...] | None], op: str
) -> None:
    chunk = _chunk(files, ("MET_pt",))
    _SLICES[op](chunk)
    assert reads == [("MET_pt",)]


def test_an_unread_column_is_read_when_touched(
    files: list[str], reads: list[tuple[str, ...] | None]
) -> None:
    chunk = _chunk(files, ("MET_pt",))
    eager = ak.from_parquet(files[0])
    assert chunk.fields == eager.fields
    assert ak.to_list(chunk.junk) == ak.to_list(eager.junk)
    rest = ("run", "x", "Jet.pt", "Jet.eta", "Jet.tag", "junk")
    assert reads == [("MET_pt",), rest]
    assert ak.to_list(chunk.Jet.tag) == ak.to_list(eager.Jet.tag)
    assert ak.to_list(chunk) == ak.to_list(eager)
    assert reads == [("MET_pt",), rest]


def test_a_dictionary_and_a_fixed_size_column_read_narrowed_and_on_touch(
    tmp_path: Path, reads: list[tuple[str, ...] | None]
) -> None:
    table = pa.table(
        {
            "c": pa.array(["a", "b", None, "a"]).dictionary_encode(),
            "r": pa.array([1, 2, 3, 4]),
            "fx": pa.array([[1, 2], [3, 4], None, [5, 6]], type=pa.list_(pa.int64(), 2)),
        }
    )
    pq.write_table(table, tmp_path / "x.parquet")
    events = from_parquet("e", str(tmp_path / "x.parquet"), session=Session(AwkwardBackend()))
    eager = ak.from_parquet(tmp_path / "x.parquet")
    cut = eager[eager.r > 1]
    assert ak.to_list(graphed.materialize(events[events.r > 1].c)) == ak.to_list(cut.c)
    assert ak.to_list(graphed.materialize(events[events.r > 1].fx)) == ak.to_list(cut.fx)
    del reads[:]
    loader: Any = events.session.sources()[events.node_id]
    chunk = loader.read_partition(loader.partitions(1)[0], ("r",), None)
    assert ak.to_list(chunk.c) == ak.to_list(eager.c)
    assert reads == [("r",), ("c", "fx")]


def test_a_dotted_field_name_is_not_a_nested_path(tmp_path: Path) -> None:
    table = pa.table(
        {"a.b": [1, 2, 3], "a": [{"b": 5}, {"b": 6}, {"b": 7}], "z": [0, 1, 1], "w": [0, 0, 0]}
    )
    pq.write_table(table, tmp_path / "d.parquet")
    events = from_parquet("e", str(tmp_path / "d.parquet"), session=Session(AwkwardBackend()))
    assert graphed.materialize(events[events.z > 0]["a.b"]).tolist() == [2, 3]
    assert graphed.materialize(events[events.z > 0].a.b).tolist() == [6, 7]


def test_a_bracketed_field_name_is_not_a_pattern(tmp_path: Path) -> None:
    pq.write_table(pa.table({"a[0]": [1, 2, 3], "w": [0, 0, 0]}), tmp_path / "g.parquet")
    events = from_parquet("e", str(tmp_path / "g.parquet"), session=Session(AwkwardBackend()))
    assert graphed.materialize(events["a[0]"]).tolist() == [1, 2, 3]


@pytest.mark.parametrize("files", [False], ids=["required"], indirect=True)
def test_a_chunk_with_unread_columns_is_sized_as_read_in_full(files: list[str]) -> None:
    full = _chunk(files, ())
    assert gshuffle.estimated_bytes(_chunk(files, ("MET_pt",))) == full.nbytes


_DISAGREE: dict[str, tuple[tuple[Any, bool, list[Any]], ...]] = {
    "required then nullable": (
        (pa.float64(), False, [1.0, 2.0]),
        (pa.float64(), True, [None, 3.0]),
    ),
    "nullable then required": (
        (pa.float64(), True, [None, 3.0]),
        (pa.float64(), False, [1.0, 2.0]),
    ),
    "int32 then int64": ((pa.int32(), False, [1, 2]), (pa.int64(), False, [3, 4])),
    "int64 then int32": ((pa.int64(), False, [1, 2]), (pa.int32(), False, [3, 4])),
}


@pytest.mark.parametrize("case", list(_DISAGREE))
def test_a_file_whose_schema_differs_reads_on_its_own_form(tmp_path: Path, case: str) -> None:
    paths = []
    for name, (kind, nullable, x) in zip("ab", _DISAGREE[case], strict=True):
        schema = pa.schema([pa.field("y", pa.int64(), False), pa.field("x", kind, nullable)])
        paths.append(str(tmp_path / f"{name}.parquet"))
        pq.write_table(pa.table({"y": [1, 2], "x": x}, schema=schema), paths[-1])
    events = from_parquet("e", paths, session=Session(AwkwardBackend()))
    x = _DISAGREE[case][0][2] + _DISAGREE[case][1][2]
    assert graphed.materialize(events.x).tolist() == x
    loader: Any = events.session.sources()[events.node_id]
    for path, part in zip(paths, loader.partitions(1), strict=True):
        chunk, eager = loader.read_partition(part, ("y",), None), ak.from_parquet(path)
        assert (str(chunk.x.type), chunk.x.tolist()) == (str(eager.x.type), eager.x.tolist())
    joined = gshuffle.concat(
        [loader.read_partition(p, ("y",), None) for p in loader.partitions(1)]
    )
    whole = ak.concatenate([ak.from_parquet(path) for path in paths])
    assert (str(joined.x.type), joined.x.tolist()) == (str(whole.x.type), x)
    first, second = (loader.read_partition(p, ("y",), None) for p in loader.partitions(1))
    ak.to_list(second)
    assert gshuffle.concat([first, second]).x.tolist() == x


def test_a_rewritten_file_reads_on_its_new_form(tmp_path: Path) -> None:
    path = str(tmp_path / "a.parquet")
    for nullable, x in ((False, [1.0, 2.0]), (True, [None, 3.0])):
        schema = pa.schema([pa.field("y", pa.int64()), pa.field("x", pa.float64(), nullable)])
        pq.write_table(pa.table({"y": [1, 2], "x": x}, schema=schema), path)
        events = from_parquet("e", path, session=Session(AwkwardBackend()))
        assert graphed.materialize(events.x).tolist() == x


def test_a_later_file_s_extra_field_is_not_in_the_chunk(tmp_path: Path) -> None:
    paths = [str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")]
    pq.write_table(pa.table({"y": [1], "x": [1.0]}), paths[0])
    pq.write_table(pa.table({"y": [2], "x": [2.0], "a.b": [3]}), paths[1])
    events = from_parquet("e", paths, session=Session(AwkwardBackend()))
    loader: Any = events.session.sources()[events.node_id]
    chunk = loader.read_partition(loader.partitions(1)[1], ("x",), None)
    assert (chunk.fields, ak.to_list(chunk)) == (["y", "x"], [{"y": 2, "x": 2.0}])


def test_materializing_several_files_reads_the_projected_columns_once_per_file(
    files: list[str], reads: list[tuple[str, ...] | None]
) -> None:
    whole = ak.concatenate([ak.from_parquet(f) for f in files])
    events = from_parquet("events", files, session=Session(AwkwardBackend()))
    assert graphed.materialize(events.MET_pt).tolist() == whole.MET_pt.tolist()
    assert reads == [("MET_pt",), ("MET_pt",)]
    del reads[:]
    cut = graphed.materialize(events[events.MET_pt > 15])
    assert cut.tolist() == whole[whole.MET_pt > 15].tolist()
    assert reads == [None] * len(files)


def test_joining_a_read_chunk_leaves_another_s_unread_columns_unread(
    files: list[str], reads: list[tuple[str, ...] | None]
) -> None:
    events = from_parquet("events", files, session=Session(AwkwardBackend()))
    loader: Any = events.session.sources()[events.node_id]
    first, second = (loader.read_partition(p, ("MET_pt",), None) for p in loader.partitions(1))
    ak.to_list(second)
    del reads[:]
    joined = gshuffle.concat([first, second])
    assert reads == []
    whole = ak.concatenate([ak.from_parquet(f) for f in files])
    assert ak.to_list(joined) == ak.to_list(whole)
    assert reads == [("run", "x", "Jet.pt", "Jet.eta", "Jet.tag", "junk")]


@pytest.mark.parametrize("steps", [1, 3])
def test_a_lazy_join_of_partitions_equals_eager(files: list[str], steps: int) -> None:
    events = from_parquet("events", files, session=Session(AwkwardBackend()))
    loader: Any = events.session.sources()[events.node_id]
    whole = ak.concatenate([ak.from_parquet(f) for f in files])
    parts = loader.partitions(steps)
    for blocks in ([parts[0]], parts):
        chunks = [loader.read_partition(p, ("MET_pt",), None) for p in blocks]
        joined = gshuffle.concat(chunks)
        want = whole[: len(joined)]
        assert joined.Jet.tag.tolist() == want.Jet.tag.tolist()
        assert joined.tolist() == want.tolist()


def test_a_joined_column_that_was_read_reads_nothing_when_touched(
    files: list[str], reads: list[tuple[str, ...] | None]
) -> None:
    events = from_parquet("events", files, session=Session(AwkwardBackend()))
    loader: Any = events.session.sources()[events.node_id]
    joined = gshuffle.concat(
        [loader.read_partition(p, ("Jet.pt",), None) for p in loader.partitions(1)]
    )
    whole = ak.concatenate([ak.from_parquet(f) for f in files])
    assert joined.Jet.pt.tolist() == whole.Jet.pt.tolist()
    assert reads == [("Jet.pt",), ("Jet.pt",)]
