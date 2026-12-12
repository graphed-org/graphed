"""The awkward ``ShuffleBackend`` exchange primitives.

``AwkwardBackend`` supplies the vectorized exchange half the generic engine calls:
``partition``/``concat``/``slice_rows``/``estimated_bytes``/``to_wire``/``from_wire`` over awkward
arrays (records with a packed-u64 ``__joinkey__`` column; row payloads may be jagged). Routing is
the pinned rule —
``int.from_bytes(sha256(key.to_bytes(8, "big") [+ salt]).digest()[:8], "big") % P`` on the join
key — process-independent (no Python ``hash()``), so a key lands in the same dest in every
producer process, and the golden vectors pin it against any other pure hash.
"""

from __future__ import annotations

import functools
import hashlib
import pickle
import threading
from collections.abc import Sequence
from typing import Any

import awkward as ak
import numpy as np

from ._form_order import ordered_form

#: the pinned §4 route hash (the golden vectors require exactly this).
PINNED_ROUTING_HASH = "sha256"


def route(key: int, parts: int, *, salt: int = 0) -> int:
    """Return the pinned exchange route.

    The route is the sha256 of the 8-byte big-endian key (salt=0 == no bytes appended).
    """
    key_bytes = int(key).to_bytes(8, "big") + (int(salt).to_bytes(8, "big") if salt else b"")
    return int.from_bytes(hashlib.sha256(key_bytes).digest()[:8], "big") % parts


def _dests(keys: np.ndarray, parts: int, salt: int) -> np.ndarray:
    """Per-row destination indices under the pinned route (one sha256 per row)."""
    return np.fromiter(
        (route(int(k), parts, salt=salt) for k in keys), dtype=np.intp, count=len(keys)
    )


def partition(
    block: ak.Array,
    key_field: str,
    parts: int,
    *,
    salt: int = 0,
    boundaries: object = None,
) -> tuple[ak.Array, ...]:
    """Route each row to one of ``parts`` sub-blocks by the pinned hash of ``block[key_field]``.

    Row-conserving; order- and jaggedness-preserving within each dest; deterministic.
    """
    keys = np.asarray(ak.to_numpy(block[key_field])).astype(np.uint64)
    dest = _dests(keys, parts, salt)
    return tuple(block[dest == d] for d in range(parts))


def _unread(layout: Any, length: int) -> Any:
    """``length`` rows of ``layout``'s form with every buffer a placeholder."""
    form, nplike = layout.form, layout.backend.nplike
    placeholders = {
        key: ak.typetracer.PlaceholderArray(nplike, (ak.typetracer.unknown_length,), dtype)
        for key, dtype in form.expected_from_buffers().items()
    }
    return ak.from_buffers(form, length, placeholders, highlevel=False)


def _is_placeholder(buffer: Any) -> bool:
    return isinstance(buffer, ak.typetracer.PlaceholderArray)


def _is_read(layout: Any) -> bool:
    # an on-touch buffer is unread too, and its flag reads without touching it
    return layout.is_all_materialized and not _holds_placeholder(layout)


def _own(layout: Any) -> list[Any]:
    """Return the buffers of ``layout``'s own node, untouched."""
    names = ("offsets", "starts", "stops", "index", "mask", "tags")
    own = [getattr(layout, n).data for n in names if hasattr(layout, n)]
    return [*own, layout.data] if layout.is_numpy else own


def _holds_placeholder(layout: Any) -> bool:
    if any(_is_placeholder(b) for b in _own(layout)):
        return True
    if layout.is_record or layout.is_union:
        return any(_holds_placeholder(c) for c in layout.contents)
    return hasattr(layout, "content") and _holds_placeholder(layout.content)


def _lazy(parts: list[Any], length: int) -> Any:
    """``parts`` concatenated when first touched; their joined form comes from empty arrays."""
    # packed on both sides, since a concatenation's node classes depend on where parts start
    empties = [*{str(p.form): p.form.length_zero_array(highlevel=False) for p in parts}.values()]
    if len(parts) > 1 and len(empties) == 1:
        empties *= 2  # one array concatenates unmerged
    joined_empty = ak.concatenate(empties, axis=0, highlevel=False)
    form = ak.to_packed(joined_empty, highlevel=False).form_with_key()
    lock = threading.Lock()
    cached = functools.cache(
        lambda: ak.to_buffers(ak.to_packed(ak.concatenate(parts, axis=0, highlevel=False)))[2]
    )

    def joined() -> dict[str, Any]:
        with lock:  # threads touching one join concatenate it once
            return cached()

    buffers = {key: lambda k=key: np.asarray(joined()[k]) for key in form.expected_from_buffers()}
    return ak.from_buffers(form, length, buffers, highlevel=False)


def _content_starts(parts: list[Any]) -> Any:
    """Return where each part's content starts in their concatenated content."""
    return np.cumsum([0, *(p.content.length for p in parts[:-1])])


def _rebased(parts: list[Any], indexes: list[Any]) -> Any:
    """Return each part's ``indexes`` into their content, shifted to the concatenated content."""
    held = [np.asarray(i.data)[: p.length] for p, i in zip(parts, indexes, strict=True)]
    shifted = [i + s for i, s in zip(held, _content_starts(parts), strict=True)]
    return ak.index.Index64(np.concatenate(shifted))


def _joined(parts: list[Any]) -> Any:
    """Concatenate layouts of one form row-wise; what a read left unread stays unread.

    Its fields stay too, since a behavior may look for them without reading them.
    """
    if all(_is_read(part) for part in parts):
        return ak.concatenate(parts, axis=0, highlevel=False)
    head, length = parts[0], sum(part.length for part in parts)
    if head.is_record:
        contents = [_joined([p.content(f) for p in parts]) for f in head.fields]
        return head.copy(contents=contents, length=length)
    # a node some part has not read, or whose class its file changed, joins when touched
    if not any(_holds_placeholder(p) for p in parts) and (
        any(type(p) is not type(head) for p in parts)
        or not all(getattr(b, "is_materialized", True) for p in parts for b in _own(p))
    ):
        return _lazy(parts, length)
    if isinstance(head, ak.contents.ListOffsetArray) and not any(
        _is_placeholder(p.offsets.data) for p in parts
    ):
        offsets = [np.asarray(p.offsets.data) for p in parts]
        counts = np.concatenate([np.diff(o) for o in offsets])
        return head.copy(
            offsets=ak.index.Index64(np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))),
            content=_joined(
                [p.content[o[0] : o[-1]] for p, o in zip(parts, offsets, strict=True)]
            ),
        )
    if isinstance(head, ak.contents.ListArray) and not any(
        _is_placeholder(p.starts.data) or _is_placeholder(p.stops.data) for p in parts
    ):
        # rebased, not compacted: compacting would carry content a read may have left unread
        return head.copy(
            starts=_rebased(parts, [p.starts for p in parts]),
            stops=_rebased(parts, [p.stops for p in parts]),
            content=_joined([p.content for p in parts]),
        )
    if isinstance(head, ak.contents.RegularArray):
        return head.copy(
            content=_joined([p.content[: p.length * p.size] for p in parts]),
            zeros_length=length,
        )
    if isinstance(head, (ak.contents.ByteMaskedArray, ak.contents.BitMaskedArray)) and not any(
        _is_placeholder(p.mask.data) for p in parts
    ):
        return _joined([p.to_IndexedOptionArray64() for p in parts])
    if isinstance(head, ak.contents.UnmaskedArray):
        return head.copy(content=_joined([p.content for p in parts]))
    if head.is_union and not any(
        _is_placeholder(p.tags.data) or _is_placeholder(p.index.data) for p in parts
    ):
        tags = [np.asarray(p.tags.data)[: p.length] for p in parts]
        sizes = [[0] * len(head.contents), *([c.length for c in p.contents] for p in parts[:-1])]
        return head.copy(
            tags=ak.index.Index8(np.concatenate(tags)),
            index=ak.index.Index64(
                np.concatenate(
                    [
                        np.asarray(p.index.data)[: p.length] + s[t]
                        for p, t, s in zip(parts, tags, np.cumsum(sizes, axis=0), strict=True)
                    ]
                )
            ),
            contents=[_joined(list(c)) for c in zip(*(p.contents for p in parts), strict=True)],
        )
    if head.is_indexed and not any(_is_placeholder(p.index.data) for p in parts):
        indexes = [np.asarray(p.index.data) for p in parts]
        rebased = [
            np.where(i < 0, -1, i + s)
            for i, s in zip(indexes, _content_starts(parts), strict=True)
        ]
        return head.copy(
            index=ak.index.Index64(np.concatenate(rebased)),
            content=_joined([p.content for p in parts]),
        )
    return _unread(head, length)


def concat(blocks: Sequence[ak.Array]) -> ak.Array:
    """Vertically concatenate blocks in order (the deterministic ascending-src_pid merge).

    Fields a projected read left as placeholders stay placeholders, of the concatenated length.
    """
    if all(_is_read(block.layout) for block in blocks):
        return ak.concatenate(list(blocks), axis=0)
    head = blocks[0]
    joined = _joined([block.layout for block in blocks])
    return ak.Array(joined, behavior=head.behavior, attrs=head.attrs)


def slice_rows(block: ak.Array, start: int, stop: int) -> ak.Array:
    """Return a half-open row slice at EVENT boundaries.

    Each kept row's list stays intact.
    """
    return block[start:stop]


def estimated_bytes(block_or_form: object) -> int:
    """Measured buffer bytes (NOT entry count — jagged bytes are not a function of #rows)."""
    if isinstance(block_or_form, ak.Array):
        if isinstance(nbytes := block_or_form.layout.nbytes, int):
            return nbytes
        # an unknown length: read the on-touch columns `to_wire` ships; a placeholder crosses empty
        buffers = ak.to_buffers(block_or_form)[2].values()
        return sum(np.asarray(b).nbytes for b in buffers if not _is_placeholder(b))
    return int(getattr(block_or_form, "nbytes", 0))


def to_wire(block: ak.Array) -> bytes:
    """Serialize deterministically via ``ak.to_buffers``: the form, read buffers, and placeholders.

    An unread buffer crosses as its placeholder, so the receiver still holds the full form.
    """
    form, length, container = ak.to_buffers(block)
    packed = {k: v if _is_placeholder(v) else np.asarray(v) for k, v in container.items()}
    return pickle.dumps((ordered_form(form).to_dict(), int(length), packed), protocol=5)


def from_wire(data: bytes) -> ak.Array:
    """Inverse of :func:`to_wire` — rebuilds values AND jaggedness."""
    form_dict, length, container = pickle.loads(data)
    return ak.from_buffers(ak.forms.from_dict(form_dict), length, container)
