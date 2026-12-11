"""The build session: records a deferred program into the graphed-core store via a backend.

A `Session` owns one `graphed.core.GraphStore`, the chosen `Backend`, and the side tables mapping
each interned `NodeId` to its `Form` and its concrete inputs (sources / opaque callables) for
evaluation. The recorded graph is backend-independent; only forms and evaluation depend on the
backend.
"""

from __future__ import annotations

import contextvars
import functools
import json
import os
import threading
import types
import warnings
from array import array
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, SupportsFloat, TypeVar, cast

import graphed.core

from .array import Array, attach, handle_of, labels_carried
from .backend import Backend, Form, ParamValue
from .errors import (
    GraphedError,
    GraphedTypeError,
    GraphedWarning,
    OutputTypeError,
    SourceRowsError,
)
from .provenance import Provenance, Site, capture
from .services import Bindable
from .systematics.lineage import merged_rows, rows_of, unify_contexts
from .systematics.points import Point
from .systematics.state import SystematicsState
from .write import PartitionedSource

if TYPE_CHECKING:
    from .preview import Preview
    from .services import ServiceSpec

#: the environment variable a new Session's :attr:`Session.preview` starts from
PREVIEW_ENV = "GRAPHED_PREVIEW"


def _preview_from_env() -> bool | int:
    text = os.environ.get(PREVIEW_ENV, "")
    if text in ("", "0"):
        return False
    if text == "1":
        return True
    if text.isdigit() and int(text) > 0:
        return int(text)
    raise ValueError(f"{PREVIEW_ENV} is unset, 0, 1 or a positive entry count, not {text!r}")


def evaluator_key(content_hash: str, params: Mapping[str, object]) -> str:
    """Return what picks an External's evaluator: its payload hash plus its params."""
    return content_hash + "|" + json.dumps(params, sort_keys=True, separators=(",", ":"))


def _param_key(value: object) -> object:
    """``value`` as the store tells it apart: an index as itself, any other number by its bits."""
    if isinstance(value, int | str) or hasattr(value, "__index__"):
        return value
    return float(cast("SupportsFloat", value)).hex()


def _fn_label(fn: object) -> str:
    return str(getattr(fn, "__name__", repr(fn)))


def _reason(exc: BaseException) -> str:
    """Return ``exc``'s type and the first non-blank line of its message."""
    try:  # the exception's own __str__ is user code too
        line = next((s for s in str(exc).splitlines() if s.strip()), "")
    except Exception:
        line = ""
    return f"{type(exc).__name__}{': ' + line if line else ''}"


def _call_identity(fn: object) -> object:
    """Return what makes two callable objects one call: see `Session._fn_name`'s identity rule."""
    # not isinstance: `__class__` is the callable's to claim
    if type(fn) is types.MethodType:
        return (id(fn.__self__), id(fn.__func__))
    return id(fn)


@dataclass(frozen=True)
class _CompileView:
    """What one compile reads of a Session, taken together under its lock."""

    ir: bytes
    #: per record id, the ``(stage, member)`` key it landed on, else ``None``
    landings: Sequence[tuple[int, int | None] | None]
    source_names: tuple[str, ...]
    provenance: dict[int, tuple[Provenance, ...]]
    registered_labels: frozenset[str]
    shift_after_weight: Mapping[tuple[str, str], frozenset[int]]


def _declares(fn: Callable[..., object]) -> bool:
    """Return whether ``fn`` checks a type its caller declared with ``output_type=``."""
    return isinstance(fn, CheckedExternal) and fn.key == "output_type"


def wants_partition(params: Mapping[str, object]) -> bool:
    """Whether an External's ``params`` ask for its partition: a map's ``partition=True``."""
    # a plugin External's user params may name `partition`; only a map's `fn` marks the request
    return "fn" in params and params.get("partition") is True


@dataclass(frozen=True)
class CheckedExternal:
    """The evaluator of an External that declared its type.

    Its value must have that type, checked by the backend on every call and never cast. Picklable
    when ``fn`` is.
    """

    fn: Callable[..., object]
    #: ``"output_type"`` (a declared element type), ``"array output_type"`` or
    #: ``"scalar output_type"`` (a claimed one, stating its row-ness), or ``"output_dtype"``
    #: (a static leaf dtype)
    key: str
    declared: str
    #: the recording backend's ``check_output_type``
    check: Callable[[object, Sequence[object], str, str], str | None]
    op: str
    provenance: Provenance
    node: str

    def __call__(self, *inputs: object, **keywords: object) -> object:
        """Evaluate, then refuse a value that disagrees with the declared type."""
        value = self.fn(*inputs, **keywords)
        actual = self.check(value, inputs, self.key, self.declared)
        if actual is not None:
            detail = f"{self.node} declares {self.key} {self.declared!r}; its value is {actual!r}"
            raise OutputTypeError(self.op, self.provenance, detail)
        return value

    def bind_services(self, endpoints: Mapping[str, str]) -> CheckedExternal:
        """Return this check around the evaluator with ``endpoints`` bound."""
        return (
            replace(self, fn=self.fn.bind_services(endpoints))
            if isinstance(self.fn, Bindable)
            else self
        )

    def __getattr__(self, name: str) -> Any:
        # the wrapped evaluator's own attributes (a plugin evaluator's `endpoint`) read through;
        # dunders and a half-unpickled instance must not recurse into `fn`
        """Read an attribute through to the wrapped evaluator."""
        if name.startswith("__") or "fn" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["fn"], name)


class Session:
    """A recording session: the interned graph of every array recorded on ``backend``.

    ``with session:`` makes it the Session array-less reads in this context record into, until the
    block exits; see :func:`current_session`.

    >>> import awkward as ak
    >>> import graphed
    >>> from graphed.awkward import AwkwardBackend, from_awkward
    >>> session = graphed.Session(AwkwardBackend())
    >>> x = from_awkward("x", ak.Array([1.0, 2.0, 3.0]), session=session)
    >>> (x * 2).session is session
    True
    """

    def __init__(self, backend: Backend, *, incremental: bool = False) -> None:
        """Record on ``backend``; ``incremental`` reduces the graph as it is recorded."""
        self._store = graphed.core.GraphStore()
        self._backend = backend
        self._forms: dict[int, Form] = {}
        self._sources: dict[int, object] = {}
        self._source_names: dict[int, str] = {}
        # source name -> (form description, data, identity)
        self._slots: dict[str, tuple[object, object, object]] = {}
        self._ops: dict[int, tuple[str, Mapping[str, ParamValue], list[int]]] = {}
        self._externals: dict[int, tuple[Callable[[object], object], list[int]]] = {}
        self._services: dict[str, ServiceSpec] = {}
        # node -> its Site, or (file, line, reads) -> its Site once it has two: an interned node
        # has many, a rerun line one, and the reads keep two callers of one helper line apart
        self._sites: dict[int, Site | dict[tuple[str, int, tuple[Site, ...]], Site]] = {}
        # one object per distinct value that many nodes hold: params (read-only, as nodes share
        # them) by their typed items, so 0.0 and -0.0 or 1 and True stay apart; lines; row sets
        self._params: dict[tuple[tuple[str, type, object], ...], Mapping[str, ParamValue]] = {}
        self._lines_held: dict[Provenance, Provenance] = {}
        self._rows_held: dict[tuple[int, ...], tuple[int, ...]] = {}
        # M10 (plan A.1): with incremental=True the session maintains the reduced view AS THE
        # GRAPH IS BUILT — every record steps an IncrementalReducer whose per-step work is the
        # delta, so compile time never pays a whole-history optimization.
        self._reducer = graphed.core.IncrementalReducer() if incremental else None
        # M11 factorization: the backend may supply its own Array proxy subclass (its idiomatic
        # user surface — e.g. graphed.numpy.NumpyArray's method/property style). The base Array
        # stays backend-idiom-neutral; backends without array_type get it unchanged.
        factory = getattr(backend, "array_type", None)
        self._array_cls: type[Array] = factory() if callable(factory) else Array
        # `reachable_sources`' memo (node_id -> reachable source node_ids)
        self._source_ids_cache: dict[int, frozenset[int]] = {}
        # node -> the row sets it carries: partitioned sources, or the join that matched them, in
        # row order, as appending two either way round holds different rows. A value past its row
        # axis carries none, so it may combine across sources, unlike `reachable_sources`.
        self._row_sources: dict[int, tuple[int, ...]] = {}
        # Session methods hold it around their state access and never across a callback (a backend
        # hook, a loader, an evaluator); code outside this module reads the tables only through
        # methods returning copies. Reentrant: a `vary` transaction holds it around `record_*`.
        self._lock = threading.RLock()
        #: the variation registries `graphed.vary` writes, which the Session never interprets
        self.systematics = SystematicsState(self._lock)
        # m60 integ-m60-O: per-Session identity for an opaque callable. `callable -> (fn, name)`
        # (the object is held, so an id used as a stand-in key cannot be recycled onto a later
        # callable) plus the ONE name space every name handed out lives in, declared or derived.
        self._fn_names: dict[object, tuple[object, str]] = {}
        self._fn_taken: set[str] = set()
        # evaluator key -> the first callable recorded under it and where
        self._fn_held: dict[str, tuple[Callable[..., object], Provenance]] = {}
        # (evaluator key, *input types) -> the form and declaration inferring that function gave
        self._fn_traced: dict[tuple[str, ...], tuple[Form, tuple[str, str] | None] | None] = {}
        # the backend's `op_key` -> what that inference gave, beside the input forms the key's
        # identities name (held, so no id in a key is recycled), and the entry's index
        self._inferred: dict[Hashable, tuple[Any, Sequence[Form], int]] = {}
        # node id -> the index of the memo entry its op's form came from, -1 for none
        self._entries = array("i")
        # a payload's content -> the one object every node recording it shares
        self._payloads: dict[bytes, bytes] = {}
        self._preview: Preview | None = None
        self._preview_spec: bool | int | graphed.core.Partition = False
        self.preview = _preview_from_env()

    @property
    def preview(self) -> bool | int | graphed.core.Partition:
        """What ``repr``, ``print`` and a debugger show a deferred array's values from.

        ``False`` (the default) shows its type only. ``True`` shows its first rows over the first
        1000 entries of the first partition, a positive ``int`` over that many entries, and a
        :class:`~graphed.core.Partition` over that chunk, as :func:`graphed.materialize` reads
        them. Only the text changes: what a program records, and every refusal of a value, stay
        as they are. A new Session starts from the ``GRAPHED_PREVIEW`` environment variable
        (``1``, or an entry count). Setting it drops the values shown so far.

        >>> import awkward as ak
        >>> from graphed import Session
        >>> from graphed.awkward import AwkwardBackend, from_awkward
        >>> session = Session(AwkwardBackend())
        >>> x = from_awkward("x", ak.Array([[1.0, 2.0], [], [3.0]]), session=session)
        >>> session.preview = True
        >>> print(x[x > 1.5])
        graphed.Array<## * var * float64, from 'x'>
          sample, first 1000 entries of 'x' (3 rows): [[2], [], [3]]
        """
        return self._preview_spec

    @preview.setter
    def preview(self, spec: bool | int | graphed.core.Partition) -> None:
        if not (
            spec is True
            or spec is False
            or (type(spec) is int and spec > 0)
            or isinstance(spec, graphed.core.Partition)
        ):
            raise ValueError(
                "Session.preview is False, True, a positive entry count or a Partition, "
                f"not {spec!r}"
            )
        old, self._preview_spec, self._preview = self._preview, spec, None
        if spec is not False:
            from .preview import Preview

            self._preview = Preview(self, spec)
        if old is not None:
            old.close()

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Session:
        """Return this Session: one graph has one Session, so a copy shares what it records."""
        return self

    __copy__ = __deepcopy__

    def __repr__(self) -> str:
        """Show how much this Session has recorded, and on what."""
        counts = f"{self.node_count()} nodes, {len(self.source_ids())} sources"
        return f"<graphed.Session: {counts}, {type(self._backend).__name__}>"

    def __enter__(self) -> Session:
        """Open a scope: array-less reads in this context record here until it exits."""
        _scopes.set((*_scopes.get(), self))
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close this scope; the Session and what it recorded stay usable."""
        stack = _scopes.get()
        if not stack or stack[-1] is not self:
            raise RuntimeError("graphed: Session scopes exited out of order")
        _scopes.set(stack[:-1])

    def _mine(self, arrays: Sequence[Any], located: tuple[str, Provenance] | None = None) -> None:
        """m60 integ-m60-X: refuse an `Array` this Session did not record.

        A node id only means something in its own store, so a foreign `Array` whose id exists here
        would be spliced in as whatever node wears that id — a wrong answer, not an error. The
        `record_*` family passes its `(op, provenance)`, and gets a user-located
        `GraphedTypeError`; the readers pass nothing and get a plain `TypeError`
        (`GraphedTypeError` is not one, which is what separates the two halves).
        """
        if all(a.session is self for a in arrays):
            return
        message = (
            "an input was recorded in a different Session; record every input in one (read the "
            "later ones inside `with array.session:`, or pass the reader session=)"
        )
        if located is None:
            raise TypeError(f"graphed: {message}")
        raise GraphedTypeError(located[0], located[1], message)

    def _fn_name(self, fn: object, name: str | None) -> str:
        """m60 integ-m60-O: the `fn` param an opaque callable is recorded under.

        Every backend derives an External's payload hash from this param, so two DISTINCT
        callables wearing one name would intern to one node and the second one's result would be
        the first one's. Every name handed out — declared through `name=` or derived from
        `__name__` — therefore lives in ONE per-Session name space, and a derived candidate
        advances (`q`, `q#1`, `q#2`, …) until it is one nothing else answers to. An explicit
        `name=` is the caller's own identity declaration: returned untouched (equal names intern,
        which is the point) and entered in that space, so a later derivation cannot land on it.

        A declared `name=` IS the identity, so the callables under it must agree:
        `record_external` refuses one that behaves differently.

        THE IDENTITY RULE: two callable objects share a memo entry only where PYTHON ITSELF
        defines them as the same call — an object whose TYPE is `types.MethodType`, whose call IS
        `__func__(__self__, ...)`, keyed `(id(fn.__self__), id(fn.__func__))`; every other callable
        is its own identity, `id(fn)`. Never `==`/`hash`, which two behaviourally distinct
        callables may declare of themselves; the memo entry holds `fn`, and through it the owner
        and the function, so no id in a key is ever recycled onto a later object.

        Ceiling: any other re-accessed callable — a builtin method, a method-wrapper, a
        `partialmethod` access (a partial with a copied `__self__`) — mints a node per access.
        Losing CSE for those is never a wrong answer; merging two distinct calls is, and every
        widening past Python's own definition of sameness admitted a neighbour.

        Ceiling: under a concurrent build the assignment of ordinals to colliding callables
        follows thread interleaving.
        """
        with self._lock:
            if name is not None:
                self._fn_taken.add(name)
                return name
            key = _call_identity(fn)
            held = self._fn_names.get(key)
            if held is not None:
                return held[1]
            derived = str(getattr(fn, "__name__", "lambda"))
            unique, ordinal = derived, 0
            while unique in self._fn_taken:
                ordinal += 1
                unique = f"{derived}#{ordinal}"
            self._fn_taken.add(unique)
            self._fn_names[key] = (fn, unique)  # holds `fn` (and so its owner): no id is recycled
            return unique

    def _step_reducer(self) -> None:
        if self._reducer is not None:
            self._reducer.step(self._store)

    def _wrap(self, node_id: int, site: Site, inputs: Sequence[Array] = ()) -> Array:
        """Build the frontend proxy for a recorded node, carrying the M48 §2.3e merge.

        This is the propagation CHOKEPOINT: every `Array` in the repo is constructed here, so gak
        functions and module verbs inherit context-handle and variation-label propagation by
        construction. Handles on ONE ancestry chain merge to the most-derived one; divergent
        handles are an error AT THIS OP naming both, which is §2.3e's early detection.
        """
        array = self._array_cls(self, node_id)
        array._site = site
        if inputs:
            labels: frozenset[str] | None = None
            cut = False
            for item in inputs:
                carried = labels_carried(item)
                if carried:
                    labels = carried if labels is None else labels | carried
                cut = cut or item._rows is not None
            attach(array, unify_contexts(*(handle_of(item) for item in inputs)), labels)
            if cut:
                array._rows = merged_rows(*(rows_of(item) for item in inputs))
        return array

    # ---- introspection ---------------------------------------------------------
    @property
    def backend(self) -> Backend:
        """The backend this session records on."""
        return self._backend

    # read-only views of `systematics`, under the names the frozen suites read
    @property
    def _points(self) -> Mapping[str, Point]:
        return self.systematics.points

    @property
    def _points_by_point(self) -> Mapping[Point, str]:
        return self.systematics.point_owners

    def node_count(self) -> int:
        """Return the number of interned nodes."""
        return self._store.node_count()

    def to_dot(self) -> str:
        """Return the graph in Graphviz dot format."""
        return self._store.to_dot()

    def serialized_ir(self, *outputs: Array, optimize: bool = True) -> bytes:
        """Return the recorded analysis as a canonical, versioned durable IR.

        The IR is byte-identical.

        Pass the result ``Array``(s) of the analysis as ``outputs``: the artifact carries EXACTLY
        that output set — outputs are a property of THIS request, not session state. With
        ``optimize=True`` (the default) the graph is reduced by the optimizer (DCE + CSE +
        equality-saturation stage fusion), so the bytes carry the **optimized interned graph** —
        the same content-addressed artifact an executor runs — and are byte-identical to a
        fresh-session serialization of the same outputs, whatever else this Session recorded.
        ``optimize=False`` writes the whole record arena with its record ids, flagging only
        ``outputs``, so its bytes change with every node the Session holds.
        This is the "compile" step for a ``graphed.core.DurablePlan`` deployment:
        record an analysis once, serialize it once, then re-target it at many datasets with
        ``DurablePlan.with_partitions`` / ``for_datasets``.
        """
        self._mine(outputs)
        if optimize and not outputs:
            raise ValueError("serialized_ir(optimize=True) needs at least one output Array")
        return self._compile_view(outputs, optimize=optimize).ir

    def _compile_view(
        self,
        outputs: Sequence[Array],
        *,
        optimize: bool,
        maximal_fusion: bool = False,
        cone: bool = False,
    ) -> _CompileView:
        """Compile ``outputs`` (their 1:1 cone with ``cone``) beside what the artifact reads."""
        ids = [arr.node_id for arr in outputs]
        with self._lock:
            live = self._live(outputs)
            landings: Sequence[tuple[int, int | None] | None]
            if cone:
                graph = self._store.cone(outputs=ids)
                ir, landings = bytes(graph.serialize()), graph.node_map()
            elif not optimize:
                ir = bytes(self._store.serialize(outputs=ids))
                # opt_level=0 is 1:1 (M6): the serialized arena keeps the record ids it was built
                # with
                landings = [(nid, None) for nid in range(self._store.node_count())]
            else:
                # incremental session (M10): finish from the maintained canonical view — one
                # linear pass over the concise form instead of a whole-history optimization.
                reduced = (
                    self._reducer.finalize(
                        self._store, maximal_fusion=maximal_fusion, outputs=ids
                    )[0]
                    if self._reducer is not None
                    else self._store.reduce(maximal_fusion=maximal_fusion, outputs=ids)[0]
                )
                ir, landings = bytes(reduced.serialize()), reduced.node_map()
            return _CompileView(
                ir=ir,
                landings=landings,
                source_names=tuple(self._source_names[nid] for nid in self._sources),
                provenance={
                    nid: self._lines(nid, live)
                    for nid, landed in enumerate(landings)
                    if landed is not None
                },
                registered_labels=self.systematics.registered_labels(),
                shift_after_weight=self.systematics.shift_after_weight,
            )

    def _nodes(self) -> list[dict[str, Any]]:
        """Return the store's node list (a copy)."""
        return self._store.nodes()

    def _reached(self, arrays: Sequence[Array]) -> list[tuple[int, dict[str, Any]]]:
        """Return each node ``arrays`` reach, inputs first, by its id and with its inputs' ids."""
        with self._lock:
            cone = self._store.cone(outputs=[a.node_id for a in arrays])
        nodes = cone.nodes(members=False)
        ids = [0] * len(nodes)
        for nid, landed in enumerate(cone.node_map()):
            if landed is not None:
                ids[landed[0]] = nid
        for nid, node in zip(ids, nodes, strict=True):
            node["id"] = nid
            node["inputs"] = [ids[i] for i in node["inputs"]]
        return list(zip(ids, nodes, strict=True))

    def _external_view(self) -> dict[int, tuple[Any, list[int]]]:
        """Return a copy of the External evaluators by node id."""
        with self._lock:
            return dict(self._externals)

    def form(self, array: Array) -> Form:
        """Return the form of ``array``."""
        self._mine([array])
        with self._lock:
            return self._forms[array.node_id]

    def provenance(self, array: Array) -> Provenance:
        """Return the user source location that recorded ``array``."""
        self._mine([array])
        if array._site is not None:
            return array._site.provenance
        with self._lock:
            return self._sites_of(array.node_id)[0].provenance

    @property
    def _provenance(self) -> dict[int, Provenance]:
        """Each node's first recorded line."""
        with self._lock:
            return {nid: self._sites_of(nid)[0].provenance for nid in self._sites}

    def _sites_of(self, nid: int) -> tuple[Site, ...]:
        held = self._sites[nid]
        return (held,) if isinstance(held, Site) else tuple(held.values())

    def _reading(self, array: Array) -> tuple[Site, ...]:
        # a proxy built from a bare node id stands for all of its node's recordings
        site = array._site
        return self._sites_of(array.node_id) if site is None else (site,)

    def _live(self, outputs: Sequence[Array]) -> set[Site]:
        """Return the recordings ``outputs`` were built from."""
        self._mine(outputs)
        with self._lock:
            live: set[Site] = set()
            pending = [site for array in outputs for site in self._reading(array)]
            while pending:
                site = pending.pop()
                if site not in live:
                    live.add(site)
                    pending.extend(site.reads)
            return live

    def _feeding(self, nid: int, live: Set[Site]) -> list[Site]:
        sites = self._sites_of(nid)
        return [site for site in sites if site in live] or list(sites[:1])

    def _lines(self, nid: int, live: Set[Site]) -> tuple[Provenance, ...]:
        """Return ``nid``'s lines: the first feeding ``live``, then those a frame names.

        A frame names the lines written before that one and the other lines feeding ``live``.
        A later line feeding nothing here is left out, since a plan's bytes carry its frames and
        must not change when the Session records more.
        """
        with self._lock:
            sites = self._sites_of(nid)
            if len(sites) == 1:
                return (sites[0].provenance,)
            feeding = self._feeding(nid, live)
            lines: dict[tuple[str, int], Provenance] = {}
            for site in (feeding[0], *sites[: sites.index(feeding[0])], *feeding[1:]):
                prov = site.provenance
                lines.setdefault((prov.filename, prov.lineno), prov)
            return tuple(lines.values())

    def _proxies(self, nodes: Iterable[int], outputs: Sequence[Array]) -> list[Array]:
        """Return a proxy of each of ``nodes``, fed only by what feeds it in ``outputs``."""
        live = self._live(outputs)
        with self._lock:
            feeding = ((nid, self._feeding(nid, live)) for nid in nodes)
            return [
                self._wrap(nid, Site(sites[0].provenance, tuple(sites))) for nid, sites in feeding
            ]

    def source_ids(self) -> list[int]:
        """Return the node ids of all source nodes (used by projection)."""
        with self._lock:
            return list(self._sources)

    def sources(self) -> dict[int, object]:
        """Return the source nodes' concrete data objects, keyed by node id.

        A public, read-only view — host-reader integrations inspect this instead of reaching into
        session internals.
        """
        with self._lock:
            return dict(self._sources)

    def declare_service(self, spec: ServiceSpec) -> None:
        """Declare a service nodes may name by ``params["service"]``.

        Declaring a name again must repeat the same spec.
        """
        with self._lock:
            held = self._services.setdefault(spec.name, spec)
        if held != spec:
            raise ValueError(f"service {spec.name!r} is already declared as {held}, not {spec}")

    def services(self) -> dict[str, ServiceSpec]:
        """Return the declared services by name (a copy)."""
        with self._lock:
            return dict(self._services)

    def service_for(self, name: str) -> ServiceSpec:
        """Return the declared spec called ``name``.

        An undeclared name is refused naming the declared ones.
        """
        with self._lock:
            spec = self._services.get(name)
            declared = ", ".join(sorted(self._services)) or "none"
        if spec is None:
            raise ValueError(
                f"service {name!r} is not declared on this Session (declared: {declared})"
            )
        return spec

    def reduction_state(self) -> dict[str, int] | None:
        """Incremental-reduction introspection.

        How many nodes the maintained reduced view has consumed (`watermark`), cumulative reducer
        work (`total_work` — equals `watermark`, the incrementality witness), and the canonical
        size. ``None`` for a non-incremental session.
        """
        if self._reducer is None:
            return None
        return {
            "watermark": self._reducer.watermark(),
            "total_work": self._reducer.total_work(),
            "canonical_count": self._reducer.canonical_count(),
        }

    def source_name(self, node_id: int) -> str:
        """Return the name of source node ``node_id``."""
        with self._lock:
            return self._source_names[node_id]

    def form_of(self, node_id: int) -> Form:
        """Return the form of node ``node_id``."""
        with self._lock:
            return self._forms[node_id]

    def recorded_op(
        self, node_id: int
    ) -> tuple[str, Mapping[str, ParamValue], tuple[int, ...]] | None:
        """Return ``(op, params, input ids)`` node ``node_id`` was recorded with, else ``None``.

        ``None`` for a source or an External.
        """
        with self._lock:
            recorded = self._ops.get(node_id)
        return None if recorded is None else (recorded[0], recorded[1], tuple(recorded[2]))

    def reachable_sources(self, node_id: int) -> frozenset[int]:
        """Return the source node ids reachable from node ``node_id``.

        Memoized per node: the IR is append-only and hash-consed, so a node's set never changes,
        and a shared (deep) prefix is walked once however many nodes read it.
        """
        with self._lock:
            return self._reachable_sources(node_id)

    def _reachable_sources(self, node_id: int) -> frozenset[int]:
        cache = self._source_ids_cache
        hit = cache.get(node_id)
        if hit is not None:
            return hit
        # iterative post-order (a deep chain blows the recursion limit): a node is appended only
        # after every input it reaches, so the forward pass reads each input's set resolved
        order: list[int] = []
        seen: set[int] = set()
        stack: list[tuple[int, bool]] = [(node_id, False)]
        while stack:
            current, done = stack.pop()
            if done:
                order.append(current)
                continue
            if current in seen:
                continue
            seen.add(current)
            stack.append((current, True))
            for input_id in self._inputs_of(current):
                if input_id not in cache and input_id not in seen:
                    stack.append((input_id, False))
        for current in order:
            if current in self._sources:
                cache[current] = frozenset((current,))
            else:
                reached: frozenset[int] = frozenset()
                for input_id in self._inputs_of(current):
                    reached |= cache[input_id]
                cache[current] = reached
        return cache[node_id]

    def _inputs_of(self, node_id: int) -> tuple[int, ...]:
        if node_id in self._sources:
            return ()
        if node_id in self._externals:
            return tuple(self._externals[node_id][1])
        return tuple(self._ops[node_id][2])

    def sourcemap(self) -> dict[int, dict[str, object]]:
        """Per-node user-source provenance (file / line / function / sub-expression text).

        ``graphed.preserve.inspect`` renders it so every preserved node maps back to the analysis
        line that created it, without executing anything.
        """
        provenance = self._provenance
        return {
            nid: {
                "filename": p.filename,
                "lineno": p.lineno,
                "function": p.function,
                "source": p.source,
            }
            for nid, p in provenance.items()
        }

    def source_value(self, node_id: int) -> object:
        """Return the concrete data for a source node (resolving a lazy loader).

        Used by debug execution.
        """
        with self._lock:
            value = self._sources[node_id]
        return value() if callable(value) else value

    # ---- builders --------------------------------------------------------------
    def source(
        self,
        name: str,
        *,
        form: Form,
        data: object,
        identity: object = None,
        **params: ParamValue,
    ) -> Array:
        # a name is a slot of one form bound to one data object; the store interns (name, params),
        # so a name reused for other data would silently keep its first binding
        """Record a source called ``name`` of ``form``, bound to ``data``.

        A name already bound here is reused when ``data`` is the held object, or when both
        bindings have an identity and they compare equal; any other data is refused. The
        identity is ``identity``, else ``data.source_identity()`` where ``data`` defines it.
        """
        described = getattr(form, "describe", None)
        key = described() if callable(described) else form
        if identity is None:
            own = getattr(data, "source_identity", None)
            identity = own() if callable(own) else None
        prov = capture()
        fix = "pass name= to name this one, or call graphed.new_session() for a fresh Session"
        with self._lock:
            held = self._slots.setdefault(name, (key, data, identity))
            if held[0] != key:
                raise ValueError(
                    f"source {name!r} is already a slot of another form in this Session; {fix}"
                )
            if held[1] is not data:
                # `==` on the identities only: the data's own `==` may be elementwise (ndarrays)
                if identity is None or held[2] is None or not bool(held[2] == identity):
                    raise ValueError(
                        f"source {name!r} is already bound to other data in this Session; {fix}"
                    )
                data = held[1]
            node_id = self._store.add_source(name, dict(params))
            self._sources.setdefault(node_id, data)
            self._source_names.setdefault(node_id, name)
            # a loader reads a dataset, as `source_value` reads it; in-memory data pairs as numpy's
            read = callable(data) or isinstance(data, PartitionedSource)
            return self._enter(node_id, form, prov, rows=(node_id,) if read else ())

    def record_op(
        self,
        op: str,
        inputs: Sequence[Array],
        params: Mapping[str, ParamValue] | None = None,
        *,
        reduction: bool = False,
        rows_from: Iterable[int] | None = None,
    ) -> Array:
        """Record ``op`` over ``inputs`` and return its array.

        Its inputs' rows pair, so they must be one row set; ``rows_from`` is for an op that pairs
        none, naming the inputs whose rows the result holds.
        """
        params_d: dict[str, ParamValue] = dict(params or {})
        prov = capture()
        self._mine(inputs, (op, prov))
        if rows_from is None:
            self._same_rows(op, prov, inputs)
        ids = [a.node_id for a in inputs]
        ordered = getattr(self._backend, "ordered_operands", None)
        if ordered is not None and ordered(op, self._forms_of(ids)):
            params_d["ordered"] = True  # a param keeps the optimizer's commute rules off this node
        form, entry = self._located_form(op, prov, ids, params_d)
        with self._lock:
            if reduction:
                node_id = self._store.add_reduction(op, ids, params_d)
            else:
                node_id = self._store.add_op(op, ids, params_d)
            if entry >= 0:
                missing = node_id + 1 - len(self._entries)
                if missing > 0:
                    self._entries.extend(array("i", [-1]) * missing)
                self._entries[node_id] = entry
            rows = None if rows_from is None else self._carried([inputs[i] for i in rows_from])
            return self._enter(node_id, form, prov, inputs, op=(op, params_d, ids), rows=rows)

    def _same_rows(self, op: str, prov: Provenance, inputs: Sequence[Array]) -> None:
        """Refuse an op pairing rows of different partitioned sources."""
        if len(inputs) < 2:
            return
        with self._lock:
            carried = {self._row_sources[a.node_id] for a in inputs} - {()}
            if len(carried) < 2:
                return
            names = sorted(
                {
                    self._source_names[nid]
                    for rows in carried
                    for row_set in rows
                    for nid in self._reachable_sources(row_set)
                }
            )
        raise SourceRowsError(
            op,
            prov,
            "an elementwise op needs one partitioned source for its rows, and "
            f"{' and '.join(map(repr, names))} are {len(names)}; match them with "
            "graphed.join(left, right, on=[...]), or how='positional' if they are the same events "
            "in the same order, or run each alone and combine the results with graphed.collate",
        )

    def _carried(self, inputs: Sequence[Array]) -> tuple[int, ...]:
        rows = dict.fromkeys(self._row_sources[a.node_id] for a in inputs)
        return tuple(row_set for sets in rows for row_set in sets)

    def _forms_of(self, ids: Sequence[int]) -> list[Form]:
        with self._lock:
            return [self._forms[nid] for nid in ids]

    def _located_form(
        self, op: str, prov: Provenance, ids: Sequence[int], params: Mapping[str, object]
    ) -> tuple[Form, int]:
        """Return the backend's ``op_form`` and its memo entry (``_memo_entry``).

        Its type or shape error becomes a user-located one.
        """
        forms = self._forms_of(ids)
        try:
            return self._memo_entry(
                op, forms, params, lambda: self._backend.op_form(op, forms, params)
            )
        except GraphedTypeError:
            raise
        except Exception as exc:
            raise GraphedTypeError(op, prov, str(exc)) from exc

    def _memoized(
        self,
        op: str,
        forms: Sequence[Form],
        params: Mapping[str, object],
        infer: Callable[[], R],
    ) -> R:
        """Return ``infer()``, run once per the backend's optional ``op_key`` of the call.

        Universes repeat one inference and share its result object. An inference warning is
        emitted once per distinct key, not per site; a raise is never kept, so every site raises.
        """
        return self._memo_entry(op, forms, params, infer)[0]

    def _memo_entry(
        self,
        op: str,
        forms: Sequence[Form],
        params: Mapping[str, object],
        infer: Callable[[], R],
    ) -> tuple[R, int]:
        """Return ``_memoized``'s value and the index of its memo entry, ``-1`` for none."""
        keyed = getattr(self._backend, "op_key", None)
        key = None if keyed is None else keyed(op, forms, params)
        if key is None:
            return infer(), -1
        with self._lock:
            held = self._inferred.get(key)
        if held is None:
            value = infer()
            with self._lock:
                held = self._inferred.setdefault(key, (value, forms, len(self._inferred)))
        return cast("R", held[0]), held[2]

    def _enter(
        self,
        node_id: int,
        form: Form,
        prov: Provenance,
        inputs: Sequence[Array] = (),
        *,
        op: tuple[str, dict[str, ParamValue], list[int]] | None = None,
        rows: tuple[int, ...] | None = None,
    ) -> Array:
        # the caller holds `_lock` from the store add through here
        self._forms.setdefault(node_id, form)
        if op is not None and node_id not in self._ops:
            name, params, ids = op
            key = tuple((k, type(v), _param_key(v)) for k, v in params.items())
            shared = self._params.get(key)
            if shared is None:
                shared = self._params[key] = types.MappingProxyType(params)
            self._ops[node_id] = (name, shared, ids)
        prov = self._lines_held.setdefault(prov, prov)
        if node_id not in self._row_sources:
            if rows is None:
                rows = self._carried(inputs) if getattr(form, "has_rows", True) else ()
            self._row_sources[node_id] = self._rows_held.setdefault(rows, rows)
        reads = tuple(site for array in inputs for site in self._reading(array))
        key_of = (prov.filename, prov.lineno, reads)
        held = self._sites.get(node_id)
        if held is None:
            site = self._sites[node_id] = Site(prov, reads)
        elif isinstance(held, dict):
            site = held.setdefault(key_of, Site(prov, reads))
        else:
            first = (held.provenance.filename, held.provenance.lineno, held.reads)
            site = held if first == key_of else Site(prov, reads)
            if site is not held:
                self._sites[node_id] = {first: held, key_of: site}
        self._step_reducer()
        return self._wrap(node_id, site, inputs)

    def record_exchange(self, input_array: Array, params: Mapping[str, ParamValue]) -> Array:
        """Record an ``Exchange`` boundary: a pure data-movement repartition of one input.

        Its ``params`` (the scheme map — ``scheme``/``key``/``parts``/``target_bytes``) are its
        structural identity; its output form is the input form (identity on the payload).
        """
        params_d: dict[str, ParamValue] = dict(params)
        prov = capture()
        self._mine([input_array], ("exchange", prov))
        ids = [input_array.node_id]
        form = self._backend.op_form("exchange", self._forms_of(ids), params_d)
        with self._lock:
            node_id = self._store.add_exchange(ids, params_d)
            return self._enter(node_id, form, prov, [input_array], op=("exchange", params_d, ids))

    def record_join(self, left: Array, right: Array, params: Mapping[str, ParamValue]) -> Array:
        """Record a ``Join`` boundary: a two-input co-partitioned relational combine.

        Its ``params`` (``on``/``how``) + its ordered inputs ``[left, right]`` are its structural
        identity; its output form is the backend's ``op_form("join", …)`` (flat record-merge).
        """
        params_d: dict[str, ParamValue] = dict(params)
        prov = capture()
        self._mine([left, right], ("join", prov))
        ids = [left.node_id, right.node_id]
        form, _ = self._located_form("join", prov, ids, params_d)
        with self._lock:
            node_id = self._store.add_join(ids, params_d)
            # a join's rows are its own, so two joins of one pair are two row sets
            rows = (node_id,) if self._carried([left, right]) else ()
            op_entry = ("join", params_d, ids)
            return self._enter(node_id, form, prov, [left, right], op=op_entry, rows=rows)

    def record_external(
        self,
        op: str,
        fn: Callable[..., object],
        inputs: Sequence[Array],
        params: Mapping[str, ParamValue] | None = None,
        *,
        descriptor: graphed.core.PayloadDescriptor | None = None,
        form: Form | None = None,
        output_type: object = None,
        form_params: Mapping[str, object] | None = None,
    ) -> Array:
        """Record an External node.

        By default the BACKEND supplies the payload descriptor and output form (the
        correctionlib/ONNX family); a package recording its OWN External family (e.g. histogram
        fills) passes ``descriptor=`` and ``form=`` explicitly and the backend is not consulted
        at all, so backends stay free of domain content.

        ``output_type=`` declares the per-element type of the External's value. The
        backend's optional ``canonical_output_type`` reduces it to one string, stored as the
        ``output_type`` param (so it is node identity) and honoured by the backend's ``op_form``;
        it is exclusive with ``form=``. The frontend never interprets it.

        ``form_params=`` reach ``op_form`` only, over the stored params: a default that is a
        function of the descriptor (a preserve plugin's ``output_dtype``) types the form without
        changing the node's identity or bytes.

        A recorded type is checked, never cast, when it is a claim or a leaf claim; with a backend
        ``check_output_type`` the evaluator becomes a :class:`CheckedExternal`, and a value of
        another type raises :class:`~graphed.OutputTypeError` at this call's line. A claim is
        ``output_type=``, an inferred ``map`` form, or, with ``form_params`` ``claim=True``,
        ``form=`` or the form ``form_params`` built: its whole type is checked. A leaf claim is
        a ``form_params`` ``output_dtype`` otherwise: only its leaves' dtype is. With none of these
        and ``form_params`` ``infer=True``, the form is inferred as an undeclared ``map``'s is,
        warning where it cannot be. Anything else is a guess, unchecked.
        """
        params_d: dict[str, ParamValue] = dict(params or {})
        prov = capture()
        self._mine(inputs, (op, prov))
        self._same_rows(op, prov, inputs)
        if (descriptor is None) != (form is None):
            raise GraphedTypeError(op, prov, "descriptor= and form= must be given together")
        if wants_partition(params_d):
            self._one_chunk(op, prov, inputs, output_type)
        # user params may carry any key, so op_form sees `output_type` only as declared here
        form_view: dict[str, object] = {k: v for k, v in params_d.items() if k != "output_type"}
        form_view.update(form_params or {})
        claimed = bool((form_params or {}).get("claim"))
        declared_type = None
        if output_type is not None:
            declared_type = self._canonical_output_type(op, prov, output_type, params_d, form)
            params_d["output_type"] = form_view["output_type"] = declared_type
        if descriptor is None:
            descriptor = self._backend.external_payload(op, params_d)
            if descriptor is None:
                raise GraphedTypeError(
                    op, prov, "backend returned no payload descriptor for external op"
                )
        ids = [a.node_id for a in inputs]
        # a plugin External with no stated type is inferred as an undeclared map is (#253)
        guessed = bool((form_params or {}).get("infer")) and not claimed
        guessed = guessed and form_view.get("output_dtype") is None
        undeclared = form is None and (op == "map" or guessed)
        if form is None:
            form, _ = self._located_form(op, prov, ids, form_view)
        check = getattr(self._backend, "check_output_type", None)
        claim = form if claimed else None
        declared = self._declaration(op, prov, declared_type, form_params, claim)
        # after every refusal of the call itself, so a refused function holds no name
        if "fn" in params_d or guessed:
            key = evaluator_key(descriptor.content_hash, params_d)
            if "fn" in params_d:
                fn = self._hold_fn(fn, key, params_d["fn"], prov)
            if undeclared and declared is None:
                form, declared = self._traced_form(fn, key, ids, prov) or (form, None)
        with self._lock:
            node_id = self._store.add_external(descriptor, ids, params_d)
            if declared is not None and check is not None:
                node = f"{op} node {node_id} ({params_d.get('fn', descriptor.kind)!r})"
                fn = CheckedExternal(fn, declared[0], declared[1], check, op, prov, node)
            prior = self._externals.get(node_id)
            if prior is not None and _declares(prior[0]) != _declares(fn):
                # an 'output_type' param and output_type= store the same params, so one node
                # would drop the check
                raise GraphedTypeError(
                    op,
                    prov,
                    "this External is already recorded with its type declared on one call only",
                )
            self._externals.setdefault(node_id, (fn, ids))
            return self._enter(node_id, form, prov, inputs)

    def _one_chunk(
        self, op: str, prov: Provenance, inputs: Sequence[Array], output_type: object
    ) -> None:
        """Refuse a ``partition=True`` External whose rows are not one input chunk's."""
        if output_type is None:
            raise GraphedTypeError(
                op, prov, "partition=True needs output_type=: recording has no partition to trace"
            )
        ids = [a.node_id for a in inputs]
        with self._lock:
            names = sorted(
                {self._source_names[n] for i in ids for n in self._reachable_sources(i)}
            )
            kinds = {node["kind"] for node in self._store.cone(outputs=ids).nodes(members=False)}
        if len(names) > 1:
            raise GraphedTypeError(
                op, prov, f"partition=True reads one source's partition; its inputs read {names}"
            )
        # each of these makes a task's rows other than one input chunk's
        barriers = [
            label
            for kind, label in (
                ("exchange", "a repartition"),
                ("join", "a join"),
                ("reduction", "a reduction"),
            )
            if kind in kinds
        ]
        if barriers:
            raise GraphedTypeError(
                op,
                prov,
                f"partition=True needs rows from one input chunk; its inputs come after "
                f"{' and '.join(barriers)}",
            )

    def _hold_fn(
        self, fn: Callable[..., object], key: str, name: ParamValue, prov: Provenance
    ) -> Callable[..., object]:
        """Return the callable that answers for ``key``, refusing a different ``fn``."""
        with self._lock:
            held, first = self._fn_held.setdefault(key, (fn, prov))
        if _call_identity(held) == _call_identity(fn):
            return held
        # a checkpoint key, so a rerun cell's new lambda still matches, however its lines moved
        from .checkpoint.resume import _key_digest

        try:
            differs = _key_digest(held) != _key_digest(fn)
        except Exception:
            message = (
                f"could not compare {_fn_label(fn)} with {_fn_label(held)} ({first}); "
                "the first one answers for both"
            )
            warnings.warn_explicit(message, GraphedWarning, prov.filename, prov.lineno)
        else:
            if differs:
                raise GraphedError(
                    f"graphed: name={name!r} at {prov} is already used by {_fn_label(held)} "
                    f"({first}); a different function needs a different name"
                )
        return held

    def _traced_form(
        self, fn: Callable[..., object], key: str, ids: Sequence[int], prov: Provenance
    ) -> tuple[Form, tuple[str, str] | None] | None:
        """Return the form an undeclared ``fn`` gives its inputs and its declaration, if inferred.

        The declaration is the backend's canonical ``output_type``, checked on every value as a
        declared one is, keyed by the form's own row-ness; ``None`` where the backend cannot
        declare. This runs the user's function at record time, so
        any failure is a warning, never fatal. One function is inferred once per input type,
        however many universes record it.
        """
        trace = getattr(self._backend, "traced_form", None)
        if trace is None:
            return None
        forms = self._forms_of(ids)
        traced = (key, *(form.describe() for form in forms))
        with self._lock:
            if traced in self._fn_traced:
                return self._fn_traced[traced]
        reason = ""
        inferred: tuple[Form, tuple[str, str] | None] | None = None
        try:
            form: Form | None = trace(fn, forms)
            if form is not None:
                inferred = (form, self._claim(form))
        except Exception as exc:
            # a failure the backend raised from an earlier one names both
            reasons = dict.fromkeys(_reason(e) for e in (exc.__cause__, exc) if e is not None)
            reason = f" ({'; '.join(reasons)})"
        if inferred is None:
            message = f"could not infer the type of {_fn_label(fn)}{reason}; pass output_type="
            warnings.warn_explicit(message, GraphedWarning, prov.filename, prov.lineno)
        with self._lock:
            return self._fn_traced.setdefault(traced, inferred)

    def _canonical_output_type(
        self,
        op: str,
        prov: Provenance,
        spec: object,
        params: Mapping[str, ParamValue],
        form: Form | None,
    ) -> str:
        """Return ``output_type=`` as the backend's canonical string, refusing a conflict."""
        if "output_type" in params:
            raise GraphedTypeError(op, prov, "output_type= collides with an 'output_type' param")
        if form is not None:
            raise GraphedTypeError(op, prov, "output_type= and form= are exclusive")
        return self._canonical(op, prov, spec)

    def _canonical(self, op: str, prov: Provenance, spec: object) -> str:
        """Return the backend's canonical string for type ``spec``, or a user-located error."""
        canonical = getattr(self._backend, "canonical_output_type", None)
        try:
            if canonical is None:
                raise TypeError(f"{type(self._backend).__name__} cannot declare output_type")
            return str(canonical(spec))
        except Exception as exc:  # an unrepresentable declaration -> user-located error
            raise GraphedTypeError(op, prov, str(exc)) from exc

    def _claim(self, form: Form) -> tuple[str, str] | None:
        """Return the check of a claimed ``form``: its canonical type, keyed by its row-ness.

        ``None`` where the backend cannot type forms.
        """
        canonical = getattr(self._backend, "canonical_output_type", None)
        if canonical is None:
            return None
        # unlike a declaration, a form knows whether it has rows
        rows = "array" if getattr(form, "has_rows", True) else "scalar"
        return (f"{rows} output_type", str(canonical(form)))

    def _declaration(
        self,
        op: str,
        prov: Provenance,
        declared_type: str | None,
        form_params: Mapping[str, object] | None,
        claimed: Form | None,
    ) -> tuple[str, str] | None:
        """Return the ``(key, type)`` a :class:`CheckedExternal` checks, else ``None``.

        The declared ``output_type``, else the ``claimed`` form's type, else a ``form_params``
        leaf ``output_dtype``; none without the backend's ``check_output_type``.
        """
        if getattr(self._backend, "check_output_type", None) is None:
            return None
        if declared_type is not None:
            return ("output_type", declared_type)
        dtype = (form_params or {}).get("output_dtype")
        leaf = None
        if getattr(self._backend, "canonical_output_type", None) is not None and dtype is not None:
            # a spelling it cannot build is refused even beside a claim
            leaf = ("output_dtype", self._canonical(op, prov, dtype))
        if claimed is not None:
            try:
                return self._claim(claimed) or leaf
            except TypeError as exc:  # a claim it cannot type, refused at the user's line
                raise GraphedTypeError(op, prov, str(exc)) from exc
        return leaf

    # ---- generic graph walk (shared by materialize + projection) ----------------
    def walk(
        self,
        array: Array,
        *,
        source: Callable[[int], object],
        op: Callable[[int, str, list[object], Mapping[str, ParamValue]], object],
        external: Callable[[int, Callable[..., object], list[object]], object],
        memo: dict[int, object] | None = None,
    ) -> object:
        """Evaluate the graph from ``array`` with caller-supplied handlers for sources, ops.

        And externals. Debug execution evaluates real data; projection evaluates reporting tracers.
        Walks of several outputs that share one ``memo`` evaluate each shared node once.
        """
        self._mine([array])
        cache: dict[int, object] = {} if memo is None else memo
        inputs_of = self._inputs_of

        # explicit-stack post-order: a deeply chained recorded graph (a long selection/systematics
        # chain) would blow Python's recursion limit if this evaluated recursively. Inputs are
        # pushed reversed so the first input resolves first -- left-to-right compute order,
        # matching a depth-first recursion; the cache deduplicates shared sub-DAGs and survives
        # re-visits.
        root = array.node_id
        stack = [root]
        while stack:
            node_id = stack[-1]
            if node_id in cache:
                stack.pop()
                continue
            with self._lock:
                pending = [i for i in inputs_of(node_id) if i not in cache]
                is_source = node_id in self._sources
                external_entry = self._externals.get(node_id)
                op_entry = self._ops.get(node_id)
            if pending:
                stack.extend(reversed(pending))
                continue
            stack.pop()
            # the callbacks run unlocked: they evaluate, and may record into this Session
            if is_source:
                cache[node_id] = source(node_id)
            elif external_entry is not None:
                fn, ids = external_entry
                cache[node_id] = external(node_id, fn, [cache[i] for i in ids])
            else:
                op_name, params, ids = op_entry  # type: ignore[misc]  # neither source nor External
                cache[node_id] = op(node_id, op_name, [cache[i] for i in ids], params)
        return cache[root]

    def materialize(self, array: Array) -> object:
        """``array``'s value, as :func:`graphed.materialize` evaluates it."""
        from .materialization import materialize

        self._mine([array])
        return materialize(array)


#: the open ``with session:`` scopes of this context, innermost last; a tuple per context, so
#: two threads entering one Session never share a push/pop
_scopes: contextvars.ContextVar[tuple[Session, ...]] = contextvars.ContextVar(
    "graphed_session_scopes", default=()
)


@dataclass
class _Defaults:
    """The process-wide default Session and the backend factory of future defaults."""

    session: Session | None = None
    factory: Callable[[], Backend] | None = None
    # guards the two writes; never held across `Session(...)` or a factory call, which may read
    # back
    lock: threading.Lock = field(default_factory=threading.Lock)


# one object and not context variables: every thread and every context sees the default,
# including those started before it existed
_defaults = _Defaults()


def _factory_backend() -> Backend | None:
    factory = _defaults.factory
    return None if factory is None else factory()


def current_session(backend: Backend | None = None) -> Session:
    """Return the Session array-less reads record into: the innermost open scope, else the default.

    With no default yet, one is created on ``backend``, else on the factory set with
    :func:`set_default_backend`, else on ``graphed.awkward.AwkwardBackend()``. ``backend`` is
    used only then: the Session returned may record on another backend.

    >>> import awkward as ak
    >>> import graphed
    >>> from graphed.awkward import from_awkward
    >>> x = from_awkward("x", ak.Array([1.0]))
    >>> x.session is graphed.current_session()
    True
    """
    stack = _scopes.get()
    if stack:
        return stack[-1]
    held = _defaults.session
    if held is not None:
        return held
    made = backend if backend is not None else _factory_backend()
    if made is None:
        try:
            from .awkward import AwkwardBackend
        except ImportError as exc:
            raise ImportError(
                "graphed.current_session(): no backend for a new default Session; install "
                "graphed[awkward], or configure one with graphed.set_default_backend(...)"
            ) from exc
        made = AwkwardBackend()
    session = Session(made)
    with _defaults.lock:
        if _defaults.session is None:
            _defaults.session = session
        return _defaults.session


def new_session(backend: Backend | None = None) -> Session | None:
    """Replace the default Session with a new one on ``backend`` and return it.

    With no ``backend``, on the factory set with :func:`set_default_backend`; with neither, the
    default is cleared, ``None`` is returned, and the next array-less read creates one on its own
    backend. An open ``with`` scope still wins until it exits.

    >>> import graphed
    >>> from graphed.awkward import AwkwardBackend
    >>> s = graphed.new_session(AwkwardBackend())
    >>> s is graphed.current_session()
    True
    """
    made = backend if backend is not None else _factory_backend()
    session = None if made is None else Session(made)
    set_session(session)
    return session


def set_session(default: Session | None, /) -> Session | None:
    """Install ``default`` as the default Session (``None`` clears it); return the previous one.

    The previous one is the restore token: ``prev = set_session(s); ...; set_session(prev)``.
    """
    if default is not None and not isinstance(default, Session):
        raise TypeError(
            f"set_session takes a graphed.Session or None, not {type(default).__name__} "
            "(an array's Session is array.session)"
        )
    with _defaults.lock:
        previous, _defaults.session = _defaults.session, default
    return previous


def set_default_backend(factory: Callable[[], Backend] | None, /) -> Callable[[], Backend] | None:
    """Set the backend factory of future defaults no creator names; return the previous factory.

    Process-wide. It applies to a bare :func:`current_session` and to :func:`new_session` without
    a backend, never to a reader with its own backend, and not to a default that already exists:
    call :func:`new_session` to apply it now. ``None`` clears it.
    """
    with _defaults.lock:
        previous, _defaults.factory = _defaults.factory, factory
    return previous


R = TypeVar("R")


def reader(kind: type[Backend] | None) -> Callable[[Callable[..., R]], Callable[..., R]]:
    """Resolve an array-less reader's ``session=``: the argument, else :func:`current_session`.

    A default made here records on ``kind()``, and a Session whose backend is not a ``kind`` is
    refused at the read (``None``: any). The legacy leading positional Session still works, with a
    ``DeprecationWarning``.

    A backend package decorates each of its source readers with it, as ``@reader(MyBackend)``
    over a function taking ``session: Session | None = None``; the function always receives a
    ``Session``.
    """

    def wrap(fn: Callable[..., R]) -> Callable[..., R]:
        name = fn.__name__

        @functools.wraps(fn)
        def read(*args: Any, **kwargs: Any) -> R:
            if args and isinstance(args[0], Session):
                if "session" in kwargs:
                    raise TypeError(
                        f"{name}: the Session was passed both positionally and as session="
                    )
                warnings.warn(
                    f"{name}(session, ...) is deprecated; pass session= as a keyword",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs["session"], args = args[0], args[1:]
            session = kwargs.get("session")
            if session is None:
                session = current_session(None if kind is None else kind())
            elif not isinstance(session, Session):
                raise TypeError(
                    f"{name}: session= must be a graphed.Session, not {type(session).__name__}; "
                    "'session' is reserved"
                )
            if kind is not None and not isinstance(session.backend, kind):
                wanted = kind.__name__
                raise TypeError(
                    f"{name}: the Session records on {type(session.backend).__name__}, and this "
                    f"reader records on {wanted}; pass session=, call "
                    f"graphed.new_session({wanted}()), or read inside "
                    f"`with graphed.Session({wanted}()):`"
                )
            kwargs["session"] = session
            return fn(*args, **kwargs)

        return read

    return wrap
