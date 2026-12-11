"""A program records the same graph whether a debugger pane looks at every value or not."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable
from types import FrameType
from typing import Any

import awkward as ak
import numpy as np
import pytest

import graphed
import graphed.numpy as gnp
from graphed import Array, Session, Varied
from graphed.awkward import AwkwardBackend, AwkwardForm, from_awkward, gak
from graphed.awkward.array import AwkwardArray
from graphed.core import Partition
from graphed.numpy import NumpyBackend

correctionlib = pytest.importorskip("correctionlib")

EVENTS = ak.Array(
    {"jet": [[1.0, 2.0], [], [3.0], [4.0, 5.0]], "mu": [[1.0], [2.0], [3.0, 4.0], []]}
)
CSET = json.dumps(
    {
        "schema_version": 2,
        "corrections": [
            {
                "name": "double",
                "version": 1,
                "inputs": [{"name": "pt", "type": "real"}],
                "output": {"name": "sf", "type": "real"},
                "data": {
                    "nodetype": "formula",
                    "expression": "2*x",
                    "parser": "TFormula",
                    "variables": ["pt"],
                },
            }
        ],
    }
).encode()


class _Files:
    """The events in two files, read partition by partition."""

    chunks = (EVENTS[:2], EVENTS[2:])

    def partitions(self, steps_per_file: int) -> tuple[Partition, ...]:
        return tuple(Partition(f"f{i}", "t", 0, len(c)) for i, c in enumerate(self.chunks))

    def read_partition(self, partition: Partition, columns: Any, resources: Any) -> Any:
        return self.chunks[int(partition.uri[1:])][partition.entry_start : partition.entry_stop]


def _starts(a: Any, *, partition: Partition) -> Any:
    return a * 0 + partition.entry_start


def _numpy(session: Session) -> list[Array]:
    r = gnp.from_record("r", a=np.arange(6.0), b=np.arange(6.0) * 2, session=session)
    mixed = r["a"] * 2 + r["b"]
    total = mixed.sum()
    return [mixed, total]


def _awkward(session: Session) -> list[Array]:
    ev = from_awkward("events", EVENTS, session=session)
    cut = ev.jet[ev.jet > 1.5]
    ht = gak.sum(cut, axis=1)
    centred = ht - gak.mean(ht, axis=0)
    varied = graphed.vary(ev.jet, "jes", up=ev.jet * 1.1, down=ev.jet * 0.9)
    shifted = gak.sum(varied, axis=1)
    sf = gak.apply_correction(CSET, "double", pt=ev.mu)
    files = session.source(
        "files",
        form=AwkwardForm(ak.Array(EVENTS.layout.to_typetracer(forget_length=True))),
        data=_Files(),
    )
    starts = graphed.apply(_starts, files.jet, output_type="var * float64", partition=True)
    joined = graphed.join(ev[["jet"]], files[["mu"]], how="positional")
    paired = joined.jet[:, :1] * 2
    with contextlib.suppress(Exception):
        ev.jet[1 : gak.num(ev.jet, axis=0)]
    return [cut, centred, graphed.systematics.nominal(shifted), sf, starts, paired]


class _Nano(AwkwardArray):
    """A reader's own proxy class, as coffea's is."""


class _NanoBackend(AwkwardBackend):
    def array_type(self) -> type[_Nano]:
        return _Nano


PROGRAMS: dict[str, tuple[Callable[[], Any], Callable[[Session], list[Array]]]] = {
    "numpy": (NumpyBackend, _numpy),
    "awkward": (AwkwardBackend, _awkward),
    "reader subclass": (_NanoBackend, _awkward),
}


def _pane(looks: list[str], prior: Any) -> Any:
    """Return a trace function showing every deferred local of a program, at each of its lines.

    Every other frame goes to ``prior``, so a coverage tracer keeps measuring it.
    """
    programs = {fn.__code__ for _, fn in PROGRAMS.values()}

    def lines(frame: FrameType, event: str, arg: object) -> Any:
        for value in list(frame.f_locals.values()):
            if isinstance(value, Array | Varied):
                looks.append(repr(value))
        return lines

    def calls(frame: FrameType, event: str, arg: object) -> Any:
        if frame.f_code in programs:
            return lines
        if prior is None:
            return None
        local = prior(frame, event, arg)
        sys.settrace(calls)  # coverage's tracer makes itself the global one on each call
        return local

    return calls


@pytest.mark.parametrize("name", PROGRAMS)
def test_looking_records_nothing(name: str) -> None:
    backend, program = PROGRAMS[name]
    recorded = []
    looks: list[str] = []
    for preview in (False, 3):
        session = Session(backend())
        session.preview = preview
        prior = sys.gettrace()
        sys.settrace(_pane(looks, prior) if preview else prior)
        try:
            outputs = program(session)
        finally:
            sys.settrace(prior)
        recorded.append((session.node_count(), session.serialized_ir(*outputs, optimize=False)))
    assert recorded[0] == recorded[1]
    assert any("\n  past a reduction" in look for look in looks)
