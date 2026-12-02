"""IR-driven execution (M10, plan A.1-A.3): the REDUCED serialized IR is what executes.

Before this milestone the only evaluators were `Session.materialize` (a node-by-node walk of the
un-reduced Python op log) and per-partition *re-recording* of the analysis — one interpreter
dispatch per recorded op per partition, the dask failure mode the project exists to avoid
(§A.3 #2/#6/#7). This module closes that gap:

- `compile_ir(session, *outputs)` is the compile step: mark the outputs, reduce (DCE + CSE +
  equality-saturation stage fusion), serialize. The result is a small, picklable
  :class:`CompiledGraph` — pure bytes plus the source names it needs, no Session, no user code.
- `evaluate_ir(compiled, backend, sources)` runs that artifact: deserialize once, then ONE backend
  dispatch per *reduced* node (fused stage members evaluate inline), with sources bound by name.
  A worker holds no Session and never re-records; dispatch count scales with the reduced graph,
  not the recorded history.

Opaque `External` nodes are not embedded in the IR (they are a preservation risk, plan A.3.1);
`evaluate_ir` resolves them through an explicit ``externals`` mapping keyed by payload content
hash, and fails loudly when one is missing.
"""

from __future__ import annotations

import graphlib
import heapq
import pickle
import zlib
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from typing import Any, ClassVar

import graphed.core

from .array import labels_carried
from .backend import Backend
from .errors import GraphedError
from .provenance import Provenance
from .session import Session, _CompileView, evaluator_key, wants_partition
from .varied import refuse_container

__all__ = [
    "CompiledGraph",
    "Correspondence",
    "OnFailure",
    "PackedFrames",
    "compile_ir",
    "evaluate_ir",
    "ir_nodes",
    "refuse_chunk_partials",
]

#: A user source location — `SourceFrame`'s fields, in its field order; `also` only when not empty.
Frame = tuple[str, int, str, str] | tuple[str, int, str, str, tuple[Provenance, ...]]
#: A reduced-store address: the node id, plus the position inside a fused stage (`None` when the
#: node reduced to itself, i.e. a boundary).
Key = tuple[int, int | None]
#: §8.2(iii)'s attribution hook: `(key, op name, input values, the failure) -> the exception to
#: raise instead`, or `None` to re-raise the original untouched.
OnFailure = Callable[[Key, str, list[object], BaseException], BaseException | None]


@dataclass(frozen=True)
class PackedFrames:
    """§8.2(i)'s per-key frames as one compressed blob, decoded only when a task fails."""

    blob: bytes = b""

    @classmethod
    def pack(cls, frames: Iterable[tuple[Key, Frame]]) -> PackedFrames:
        """Return ``frames`` packed; no frames pack to an empty blob."""
        frames = tuple(frames)
        return cls(zlib.compress(pickle.dumps(frames, protocol=5), 1) if frames else b"")

    def __bool__(self) -> bool:
        """Whether any frames are packed."""
        return bool(self.blob)

    def __iter__(self) -> Iterator[tuple[Key, Frame]]:
        """Decode and yield the packed ``(key, frame)`` pairs."""
        return iter(pickle.loads(zlib.decompress(self.blob)) if self.blob else ())


@dataclass(frozen=True)
class Correspondence:
    """§8.2(i): where the RECORD-time graph landed in the compiled reduced store.

    The reduction re-indexes four times (DCE, canonicalization, CSE, stage fusion), so record-time
    ids address nothing in the shipped IR. Both halves are keyed for a worker that only has the
    reduced bytes.

    Deliberately NOT ``slots=True``: consumers locate ``frames`` by LAYOUT (walking ``__dict__``)
    rather than by name, since the field spelling is only pinned at the m49 freeze.
    """

    #: record node id -> where it landed. Absent for a record id DCE dropped.
    node_map: dict[int, Key]
    #: one frame per key of ``node_map``'s image, in key order. The re-keying is many-to-one, so
    #: §8.2(ii)'s tie-break applies: the LOWEST record id mapping to a key supplies the frame.
    frames: tuple[tuple[Key, Frame], ...]


@dataclass(frozen=True)
class CompiledGraph:
    """A compiled analysis: the reduced canonical IR plus the source names it reads.

    Picklable and self-contained — exactly what ships to an executor worker (no Session, no
    analysis function).
    """

    checkpoint_ignore: ClassVar[tuple[str, ...]] = ("correspondence", "requested")

    ir: bytes
    source_names: tuple[str, ...]
    #: §2.5: registered variation labels that reach no marked output — a DIAGNOSTIC, sorted,
    #: empty when every one does. DCE already prunes the work; this is what stops a systematic
    #: being paid for at build time and quietly never filled.
    unreached_labels: tuple[str, ...] = ()
    #: §8.2(i): the record→reduced correspondence and the per-key user frames. Unconditional.
    correspondence: Correspondence = field(default_factory=lambda: Correspondence({}, ()))
    #: §2.5's shift-after-weight ordering diagnostic: sorted `(factor family, collection)` pairs,
    #: one per ambient weight factor whose cone reaches a collection varied AFTER it was
    #: registered — that factor fills every shift universe with its PRE-shift value. Empty when the
    #: order is sound. Detected at RECORD time (`ambient.shift_form`); neither operand survives to
    #: here, so the compile-time walk the unreached-label diagnostic uses cannot see it.
    shift_after_weight: tuple[tuple[str, str], ...] = ()
    #: the record ids of the Arrays compiled, in the order asked, repeats kept. `aggregate_plan`'s
    #: outputs lead it, so an output's first index here is where `reduce` gets its value (#228).
    requested: tuple[int, ...] = ()

    # unhashable BY DECISION since m49: `correspondence.node_map` is a dict and every consumer
    # wants that shape, so the artifact refuses under its own name rather than through a member.
    __hash__ = None  # type: ignore[assignment]  # object declares a Callable here

    def __getstate__(self) -> dict[str, Any]:
        """Return the pickled state; ``requested`` stays out of it when unset."""
        # so a checkpoint key, which writes it unset, is the key it was before the field existed
        state = dict(self.__dict__)
        if not state.get("requested"):
            state.pop("requested", None)
        return state

    def evaluate(
        self,
        backend: Backend,
        sources: Mapping[str, object],
        *,
        externals: Mapping[str, Callable[..., object]] | None = None,
    ) -> list[object]:
        """Evaluate this graph on ``backend`` over ``sources``."""
        return evaluate_ir(self, backend, sources, externals=externals)


def compile_ir(
    session: Session,
    *outputs: Any,
    optimize: bool = True,
    maximal_fusion: bool = False,
) -> CompiledGraph:
    """Compile the session's recorded graph for the given output arrays.

    Reduction runs once, here — workers receive the already-reduced bytes. An incremental session
    finishes from its maintained canonical view (per-step work already paid at record time).
    The artifact carries EXACTLY the requested outputs, so compiling different
    expressions sequentially from one session never cross-talks. With ``optimize=True`` the IR is
    byte-identical to compiling the same outputs in a fresh session; ``optimize=False`` carries
    the whole record arena with its record ids, so its bytes change with every node the session
    holds.
    """
    refuse_container("graphed.compile_ir", *outputs)
    session._mine(outputs)  # m60: a node id only means something in its own store
    if maximal_fusion and not optimize:
        raise ValueError("maximal_fusion requires optimize=True")
    if optimize and not outputs:
        raise ValueError("compile_ir(optimize=True) needs at least one output Array")
    view = session._compile_view(outputs, optimize=optimize, maximal_fusion=maximal_fusion)
    return _compiled(view, outputs)


def _compile_cone(session: Session, *outputs: Any) -> CompiledGraph:
    """``opt_level=0``'s plan IR.

    The 1:1 cone of ``outputs`` (M6), M4's DCE without the rewrites, keyed and framed
    as :func:`compile_ir`'s optimized branch keys the reduced store.
    """
    refuse_container("graphed.compile_ir", *outputs)
    session._mine(outputs)
    view = session._compile_view(outputs, optimize=False, cone=True)
    return _compiled(view, outputs)


def _compiled(view: _CompileView, outputs: tuple[Any, ...]) -> CompiledGraph:
    node_map = {nid: landed for nid, landed in enumerate(view.landings) if landed is not None}
    reached: set[str] = set()
    for arr in outputs:
        reached |= labels_carried(arr) or frozenset()
    return CompiledGraph(
        ir=view.ir,
        source_names=view.source_names,
        unreached_labels=tuple(sorted(view.registered_labels - reached)),
        requested=tuple(arr.node_id for arr in outputs),
        correspondence=Correspondence(
            node_map=node_map, frames=_frames_by_key(view.provenance, node_map)
        ),
        # per-program, like `unreached_labels` above: the Session's registry accumulates for its
        # lifetime, so a pair ships only when the offending factor's own nodes reach THIS
        # artifact. Without the filter a sound program reports a sibling program's violation.
        shift_after_weight=tuple(
            sorted(
                pair
                for pair, nodes in view.shift_after_weight.items()
                if not nodes.isdisjoint(node_map)
            )
        ),
    )


def _frames_by_key(
    provenance: Mapping[int, Sequence[Provenance]], node_map: dict[int, Key]
) -> tuple[tuple[Key, Frame], ...]:
    """Re-key the recorded ``provenance`` onto §8.2(i)'s keys, in key order.

    Many-to-one: the reducer merges record ids recorded at different user lines onto one key, even
    inside a stage where ``member_index`` cannot separate them. §8.2(ii) binds the tie-break to the
    LOWEST record id, matching the driver-side ``setdefault`` house rule and making the shipped
    frame a function of the graph rather than of dict order.
    """
    chosen: dict[Key, Frame] = {}
    for nid in sorted(node_map):
        if node_map[nid] in chosen:
            continue
        first, *rest = provenance[nid]
        fields = (first.filename, first.lineno, first.function, first.source)
        chosen[node_map[nid]] = (*fields, tuple(rest)) if rest else fields
    return tuple(
        sorted(chosen.items(), key=lambda e: (e[0][0], -1 if e[0][1] is None else e[0][1]))
    )


def _dispatch(
    run: Callable[[], object],
    name: str,
    ins: list[object],
    key: Key,
    on_failure: OnFailure | None,
) -> object:
    """§8.2(iii): one evaluation dispatch, annotated with the reduced address it failed at.

    ``run`` is the call itself — a backend ``eval_stage`` or an External payload's evaluator; both
    are dispatch points in the top-level node loop and both attribute the same way.

    The hook decides what a failure becomes; returning ``None`` re-raises the original untouched,
    which is what a caller with nothing to attribute to gets.
    """
    try:
        return run()
    except Exception as exc:
        replacement = None if on_failure is None else on_failure(key, name, ins, exc)
        if replacement is None:
            raise
        raise replacement from exc


def external_op(node: Mapping[str, Any]) -> str:
    """Return the op an External ``node``'s failure names.

    That is the function a ``map`` declared, else the payload kind: an External has no ``name``.
    """
    fn_name = (node.get("params") or {}).get("fn")
    return f"external:{node['descriptor']['kind']}" if fn_name is None else f"map {fn_name!r}"


def external_key(node: Mapping[str, Any]) -> str:
    """Return the execution-resolution key for an External node.

    Its payload ``content_hash`` PLUS a canonical digest of its ``params``.

    An External's ``descriptor.content_hash`` is over the payload BYTES alone, so several nodes
    that share one payload but differ in HOW it is evaluated — the canonical case being N
    systematic universes off one correctionlib CorrectionSet, distinguished only by
    ``params["systematic"]`` / ``params["args"]`` — collide on that hash. Keying execution by
    ``(content_hash, params)`` gives each its OWN evaluator while leaving the preservation
    ``content_hash`` shared (§A.3.1). Two nodes that agree on both genuinely evaluate identically,
    so sharing one evaluator is correct.
    """
    return evaluator_key(node["descriptor"]["content_hash"], node.get("params") or {})


def node_key(node: Mapping[str, Any]) -> str:
    """Return the key of one External node's own evaluator.

    :func:`external_evaluators <graphed.aggregate.external_evaluators>` wires one where nodes
    sharing an :func:`external_key` hold different evaluators: each checks its own node's claim.
    """
    return f"{external_key(node)}@{node['id']}"


def resolve_external(
    externals: Mapping[str, Callable[..., object]] | None, node: Mapping[str, Any]
) -> Callable[..., object]:
    """Return the evaluator ``externals`` binds to External ``node``.

    Its :func:`node_key`, else its :func:`external_key` (what ``aggregate_plan`` wires, keeping N
    systematic universes off one payload distinct), else its bare ``content_hash`` (a direct
    ``evaluate_ir`` caller's single-payload key, and the frozen attribution contract).
    """
    chash = node["descriptor"]["content_hash"]
    bound = externals or {}
    fn = bound.get(node_key(node)) or bound.get(external_key(node)) or bound.get(chash)
    if fn is None:
        raise _unbound_external(chash)
    return fn


def evaluate_ir(
    compiled: CompiledGraph | bytes,
    backend: Backend,
    sources: Mapping[str, object],
    *,
    externals: Mapping[str, Callable[..., object]] | None = None,
    on_failure: OnFailure | None = None,
    outputs: Sequence[int] | None = None,
    given: Mapping[int, object] | None = None,
    chunked: bool = False,
    partition: Callable[[], graphed.core.Partition] | None = None,
    sinks: Sequence[tuple[Sequence[int], Callable[[list[object]], None]]] = (),
    kept: int | None = None,
) -> list[object]:
    """Evaluate a compiled (reduced) IR.

    One backend dispatch per reduced node, fused stage members inline. ``sources`` binds each
    source name to its data (or a zero-arg loader); ``externals`` binds each External payload's
    evaluator, keyed by :func:`external_key` (preferred, so N systematic universes off one payload
    stay distinct) or by its bare ``content_hash``. Returns the outputs in mark order.

    ``on_failure`` is the attribution hook: it sees the reduced address of the failing
    dispatch — ``(node_id, member_index)``, the member index being ``None`` outside a fused stage —
    and returns the exception to raise instead, or ``None`` to let the original propagate.

    ``outputs`` (reduced node ids) replaces the marked outputs, and ``given`` (``{node id:
    value}``) supplies those nodes' values; either one restricts evaluation to the cone of the
    outputs, cut at the given nodes (a V2 stage evaluates its side of a barrier this way).

    ``chunked`` says the sources are one chunk of a dataset: a row-wise op's arrays of unequal
    length then refuse, since a chunk's length-1 operand broadcasts where the dataset's would not.

    ``partition`` returns the input partition the sources are a chunk of, for an External recorded
    with ``partition=True``; one evaluated without it refuses.

    ``sinks`` are ``(output positions, fn)`` pairs: ``fn`` gets those outputs' values as soon as
    all are computed, as a consumer the evaluation order schedules. ``kept`` returns only the first
    ``kept`` outputs, so an output only sinks read is released after its last sink.
    """
    partition = None if partition is None else cache(partition)  # one resolve however many ask
    blob = compiled.ir if isinstance(compiled, CompiledGraph) else compiled
    store = graphed.core.GraphStore.deserialize(bytes(blob))
    nodes = store.nodes(members=False)  # a stage's members are decoded as it runs
    evaluate = _rows_aligned(backend) if chunked else backend.eval_stage
    wanted = list(store.outputs()) if outputs is None else list(outputs)
    cone = None if outputs is None and given is None else ir_cone(nodes, wanted, stop=given or ())
    # a value is dropped once its last consumer has run, so a task holds only live intermediates
    skipped = (
        set()
        if cone is None
        else {nid for nid in range(len(nodes)) if nid not in cone} | set(given or ())
    )
    returned = wanted if kept is None else wanted[:kept]
    inputs = [() if nid in skipped else nd["inputs"] for nid, nd in enumerate(nodes)]
    inputs += [[wanted[at] for at in at_outputs] for at_outputs, _ in sinks]
    order = _evaluation_order(inputs)
    last = _last_consumers([inputs[nid] for nid in order], keep=set(returned))
    release = {order[at]: done for at, done in last.items()}
    vals: list[object] = [None] * len(nodes)
    stages_left = sum(
        nid < len(nodes) and nodes[nid]["kind"] == "stage" for nid in order if nid not in skipped
    )
    if not stages_left:
        del store
    for nid in order:
        if nid >= len(nodes):
            sinks[nid - len(nodes)][1]([vals[i] for i in inputs[nid]])
            for i in release.get(nid, ()):
                vals[i] = None
            continue
        nd = nodes[nid]
        if nid in skipped:
            vals[nid] = None if given is None else given.get(nid)
            continue
        kind = nd["kind"]
        ins = [vals[i] for i in nd["inputs"]]
        if kind == "source":
            name = nd["name"]
            if name not in sources:
                raise _unbound_source(name)
            # deliberately not routed through _dispatch: a source key carries the union of
            # every label (each cone reaches it), so attributing a load failure would
            # misattribute it to all variations at once
            value = sources[name]
            vals[nid] = value() if callable(value) else value
        elif kind in ("op", "reduction", "exchange", "join"):
            # a boundary is evaluated by its backend reference kernel, as `Session.materialize`
            # does
            name = nd["name"] if kind in ("op", "reduction") else kind
            # a boundary's inputs need not be one row set: `isin`, axis-0 `concatenate`, a join
            run = evaluate if kind == "op" else backend.eval_stage
            call = partial(run, name, ins, nd["params"])
            vals[nid] = _dispatch(call, name, ins, (nid, None), on_failure)
        elif kind == "stage":
            members = store.stage_members(nid)
            stages_left -= 1
            if not stages_left:
                del store  # nothing reads it again
            vals[nid] = _evaluate_stage(evaluate, nid, members, ins, on_failure)
            del members
        elif kind == "external":
            vals[nid] = _evaluate_external(nid, nd, ins, externals, on_failure, partition)
        else:  # pragma: no cover - the codec only emits the kinds above
            raise GraphedError(f"evaluate_ir: unknown node kind {kind!r}")
        del ins
        for i in release.get(nid, ()):
            vals[i] = None
    return [vals[o] for o in returned]


def _rows_aligned(backend: Backend) -> Callable[..., object]:
    """Return ``backend.eval_stage``, refusing inputs that are not one row set."""
    unaligned = getattr(backend, "rows_unaligned", lambda op, params: False)

    def evaluate(op: str, inputs: Sequence[object], params: Mapping[str, object]) -> object:
        lengths = {len(x) for x in inputs if getattr(x, "ndim", 0) > 0}  # type: ignore[arg-type]
        if len(lengths) > 1 and not unaligned(op, params):
            raise ValueError(  # no GraphedError: those skip the attribution to the user's line
                f"{op!r} got arrays of {sorted(lengths)} rows in one chunk: they are different "
                "row sets, so a partitioned run cannot pair them with the dataset's rows"
            )
        return backend.eval_stage(op, inputs, params)

    return evaluate


def _evaluate_stage(
    evaluate: Callable[..., object],
    nid: int,
    members: Sequence[Mapping[str, Any]],
    ins: list[object],
    on_failure: OnFailure | None,
) -> object:
    """Evaluate a fused stage's members inline; return the last member's value."""
    member_inputs = [[i for tag, i in m["inputs"] if tag != "input"] for m in members]
    release_member = _last_consumers(member_inputs, keep={len(members) - 1})
    mvals: list[object] = []
    for index, m in enumerate(members):
        mins = [ins[i] if tag == "input" else mvals[i] for tag, i in m["inputs"]]
        mcall = partial(evaluate, m["name"], mins, m["params"])
        mvals.append(_dispatch(mcall, m["name"], mins, (nid, index), on_failure))
        del mins, mcall
        for i in release_member.get(index, ()):
            mvals[i] = None
    return mvals[-1]


def _evaluate_external(
    nid: int,
    nd: Mapping[str, Any],
    ins: list[object],
    externals: Mapping[str, Callable[..., object]] | None,
    on_failure: OnFailure | None,
    partition: Callable[[], graphed.core.Partition] | None = None,
) -> object:
    """Evaluate an External node with the evaluator ``externals`` binds to it."""
    fn = resolve_external(externals, nd)
    return _dispatch(
        external_call(fn, ins, nd, partition), external_op(nd), ins, (nid, None), on_failure
    )


def external_call(
    fn: Callable[..., object],
    ins: list[object],
    node: Mapping[str, Any],
    partition: Callable[[], graphed.core.Partition] | None,
) -> Callable[[], object]:
    """Return ``fn`` on ``ins`` as a call, handed ``partition=`` for a ``partition=True`` map."""
    if wants_partition(node.get("params") or {}):
        return partial(_with_partition, fn, ins, partition)
    return partial(fn, *ins)


def resolved_partition(
    reader: object, partition: graphed.core.Partition
) -> graphed.core.Partition:
    """Return ``partition`` with its entry range resolved, where ``reader`` can count entries."""
    count = getattr(reader, "num_entries", None)
    if partition.blind_step is None or count is None:
        return partition
    return partition.resolve(count(partition))


def _with_partition(
    fn: Callable[..., object],
    ins: list[object],
    partition: Callable[[], graphed.core.Partition] | None,
) -> object:
    if partition is None:  # raised inside the dispatch, so it points at the recording line
        raise ValueError(
            "this function reads its input partition (partition=True), and this evaluation has "
            "none: only a task over one input partition (aggregate_plan, a write, a repartition's "
            "map side, materialize(partition=)) or a sample of the first partition's entries "
            "(head, materialize(entries=), graphed.debug.trace) has one; materialize() evaluates "
            "whole sources"
        )
    return fn(*ins, partition=partition())


def _last_consumers(inputs: Sequence[Sequence[int]], *, keep: set[int]) -> dict[int, list[int]]:
    """Return ``{consumer: [values it is the last to read]}`` over ``inputs``.

    ``inputs`` holds each consumer's input indices, in evaluation order; the indices in ``keep``
    are left out.
    """
    last: dict[int, int] = {}
    for consumer, used in enumerate(inputs):
        for i in used:
            last[i] = consumer
    out: dict[int, list[int]] = {}
    for i, consumer in last.items():
        if i not in keep:
            out.setdefault(consumer, []).append(i)
    return out


def _evaluation_order(inputs: Sequence[Sequence[int]]) -> list[int]:
    """Return an order of the topological ``inputs``' nodes: the ready node nearest a sink first.

    The IR's own order builds a first-marked output's whole cone before a later output's short
    branch off it runs, so every value that branch reads stays live until the end.
    """
    height = [0] * len(inputs)
    for nid in range(len(inputs) - 1, -1, -1):
        for i in inputs[nid]:
            height[i] = max(height[i], height[nid] + 1)
    sorter = graphlib.TopologicalSorter(dict(enumerate(inputs)))
    sorter.prepare()
    ready: list[tuple[int, int]] = []
    order: list[int] = []
    while sorter.is_active():
        for nid in sorter.get_ready():
            heapq.heappush(ready, (height[nid], nid))
        _, nid = heapq.heappop(ready)
        order.append(nid)
        sorter.done(nid)
    return order


def ir_cone(
    nodes: Sequence[Mapping[str, Any]], roots: Collection[int], stop: Collection[int] = ()
) -> set[int]:
    """Return the node ids ``roots`` depend on, ``roots`` included.

    The walk does not go past a ``stop`` node.
    """
    seen: set[int] = set()
    todo = list(roots)
    while todo:
        nid = todo.pop()
        if nid in seen:
            continue
        seen.add(nid)
        if nid not in stop:
            todo.extend(nodes[nid]["inputs"])
    return seen


def _unbound_source(name: str) -> GraphedError:
    return GraphedError(f"evaluate_ir: no data bound for source {name!r}")


def _unbound_external(chash: str) -> GraphedError:
    return GraphedError(
        f"evaluate_ir: External payload {chash!r} needs an evaluator. `aggregate_plan`"
        " wires these from the recording session; a bare `evaluate_ir` call must pass"
        " externals keyed by `graphed.execute.external_key(node)` or by `content_hash`."
    )


def ir_nodes(compiled: CompiledGraph | bytes) -> list[dict[str, Any]]:
    """Return ``compiled``'s nodes as ``GraphStore.nodes`` gives them, without stage members."""
    blob = compiled.ir if isinstance(compiled, CompiledGraph) else compiled
    return graphed.core.GraphStore.deserialize(bytes(blob)).nodes(members=False)


def refuse_chunk_partials(
    compiled: CompiledGraph | bytes,
    *,
    as_outputs: bool | Collection[int],
    nodes: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Refuse a reduction node's chunk PARTIAL wherever it is not sound.

    A partition-wise driver evaluates ``compiled`` once per chunk, so a reduction node — an axis-0
    slice or index, an ``axis=None`` reduce — yields a chunk PARTIAL. A partial is sound only as a
    plan output the driver's ``combine`` folds; consumed by another node it is silently the wrong
    number (``sum(x[2:8])`` over two chunks). ``as_outputs=True`` refuses partials as outputs as
    well: a writer has no combine, and every row it writes is a row of the dataset. A collection of
    compiled output ids refuses partials at exactly those outputs (a plan's writes). A keyed join
    of one source is refused the same way: a key's matches can sit in other chunks.

    ``nodes`` is ``compiled``'s :func:`ir_nodes`, when the caller already holds them.
    """
    nodes = ir_nodes(compiled) if nodes is None else nodes
    consumed = {i for nd in nodes for i in nd["inputs"]}
    refused = (
        {nd["id"] for nd in nodes if nd["output"]} if as_outputs is True else set(as_outputs or ())
    )
    one_source = sum(nd["kind"] == "source" for nd in nodes) < 2
    for nid, nd in enumerate(nodes):
        if one_source and nd["kind"] == "join" and dict(nd["params"]).get("how") != "positional":
            raise GraphedError(
                "a partitioned run cannot join one source by key: each chunk sees only its own "
                "matches. Read the other side as its own source, or use graphed.materialize"
            )
        if nd["kind"] != "reduction":
            continue
        if nid in consumed:
            raise GraphedError(
                f"{nd['name']!r} reduces the partitioned axis and feeds another node: a "
                "partitioned run evaluates it per chunk, so what follows would see a per-chunk "
                "partial, not the dataset-wide value. Make the reduction the plan's output and "
                "fold it in `combine`"
            )
        if nid in refused:
            raise GraphedError(
                f"{nd['name']!r} reduces the partitioned axis: a partitioned write has no combine"
                " step, so each part would hold a per-chunk partial. Write a row-aligned array and"
                " reduce it afterwards, or peek with `graphed.awkward.head`"
            )
