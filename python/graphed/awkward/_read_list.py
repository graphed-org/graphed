"""The per-task read list of a parquet write: syntactic field accesses refined by projection.

The recorded graph's SYNTACTIC source-field accesses decide which fields must exist (R15.3); the
buffer projection decides which leaves each one reads (R15.8).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .backend import AwkwardForm
from .projection import _named_fields, project_buffers, replays_on


def _syntactic_fields(array: Any, source_node_id: int) -> set[str] | None:
    """Return the top-level source fields the recorded graph ACCESSES (a session walk).

    ``None`` means the whole source is consumed (a bare source, or a non-field op or behavior
    property applied to it directly).
    """
    found: set[str] = set()
    whole = [False]
    sentinel = object()

    def on_source(nid: int) -> object:
        return (sentinel, nid)

    def touches_source(ins: list[object]) -> bool:
        return any(
            isinstance(x, tuple) and len(x) == 2 and x[0] is sentinel and x[1] == source_node_id
            for x in ins
        )

    columns = set(array.session.form_of(source_node_id).tt.fields)

    def on_op(_nid: int, name: str, ins: list[object], params: Any) -> object:
        if touches_source(ins):
            # any other name is a behavior property, which may read every column
            if name == "field" and str(params["field"]) in columns:
                found.add(str(params["field"]))
            elif name == "fields":
                found.update(f for f in str(params["fields"]).split(",") if f)
            else:
                whole[0] = True
        return None

    def on_external(_nid: int, _fn: Any, ins: list[object]) -> object:
        """Return an External handed the source RECORD replays against every column.

        So the read list cannot narrow — the same rule `on_op` applies to a non-field op.
        """
        if touches_source(ins):
            whole[0] = True
        return None

    array.session.walk(array, source=on_source, op=on_op, external=on_external)
    return None if (whole[0] or not found) else found


def _candidates(
    array: Any, source_node_id: int, source_name: str, source_form: AwkwardForm
) -> tuple[set[str], set[str]] | None:
    """Return the leaves one output's graph reads, and every leaf of the fields it accesses.

    The graph's SYNTACTIC source-field accesses, refined per field by the buffer projection.

    Evaluation replays EVERY recorded node — including field accesses whose buffers the output
    never touches (a zip's untouched legs) — so the syntactic set decides WHICH fields must
    exist; the buffer view then decides which LEAVES to read for each: DATA needs read their
    leaves, an offsets-only field reads its CHEAPEST CARRIER leaf (parquet has no standalone
    counter column — R15.8's translation). ``None`` means the whole source is consumed.
    """
    accessed = _syntactic_fields(array, source_node_id)
    if accessed is None:
        return None
    leaves = source_form.tt.layout.form.columns()
    needs = project_buffers(array, on_fail="pass").buffers_for(source_name)
    names = _named_fields([array], set()) or set()  # no behavior rule on this path: #374
    out: set[str] = set()
    whole: set[str] = set()
    for f in sorted(accessed):
        under = sorted(c for c in leaves if c == f or c.startswith(f + "."))
        whole.update(under)
        for p, need in needs.items():
            if need.value == "data" and (p == f or p.startswith(f + ".")):
                out.update(c for c in under if c == p or c.startswith(p + "."))
        # a nested path the graph names is replayed too, so it keeps at least one leaf; deepest
        # first, so a descendant's leaf also carries its ancestors
        named = {f} | {
            ".".join(parts[:i])
            for parts in (c.split(".") for c in under)
            for i in range(2, len(parts) + 1)
            if parts[i - 1] in names
        }
        for path in sorted(named, reverse=True):
            below = [c for c in under if c == path or c.startswith(path + ".")]
            if not any(c in out for c in below):
                out.add(below[0] if below else path)
    return out, whole


def _replayed(
    arrays: Sequence[Any], source_node_id: int, out: set[str], whole: set[str]
) -> tuple[str, ...]:
    """Return the first of ``out``, ``whole`` the graphs replay on, else ``()`` (everything)."""
    for read in dict.fromkeys((tuple(sorted(out)), tuple(sorted(whole)))):
        if replays_on(arrays, source_node_id, read):
            return read
    return ()


def _evaluation_columns(
    array: Any, source_node_id: int, source_name: str, source_form: AwkwardForm
) -> tuple[str, ...]:
    """Return the per-task read list (`_candidates`, kept when the graph replays on it).

    An empty tuple means "everything".
    """
    found = _candidates(array, source_node_id, source_name, source_form)
    return () if found is None else _replayed([array], source_node_id, *found)


def _evaluation_columns_union(
    outputs: Sequence[Any], source_node_id: int, source_name: str, source_form: AwkwardForm
) -> tuple[str, ...]:
    """Return the read list widened over EVERY marked output (§6.4f).

    The union of each output's candidates, checked by one replay of all of them; `()` (read
    everything) absorbing when any output consumes the whole source.
    """
    out: set[str] = set()
    whole: set[str] = set()
    for array in outputs:
        found = _candidates(array, source_node_id, source_name, source_form)
        if found is None:
            return ()
        out |= found[0]
        whole |= found[1]
    return _replayed(outputs, source_node_id, out, whole)
