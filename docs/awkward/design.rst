How graphed.awkward works
=========================

You have a NanoAOD file with four hundred branches and an analysis that uses six of them. You
want the type errors at the line you wrote, the systematic variations for free, and the run to
read six branches — not four hundred, and not six whole branches when three of them were only
counted.

That is what this page is about: how a deferred ragged analysis is typed, what it reads, what it
fuses, and what each of those buys you.

What your analysis actually reads
---------------------------------

Start with the smallest thing that shows the point — an analysis that counts jets and never
looks at one:

.. code-block:: python

    import awkward as ak
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_awkward, gak, project, project_buffers

    events = ak.Array({"Jet": [[{"pt": 50.0, "eta": 0.1}, {"pt": 30.0, "eta": 2.2}],
                               [],
                               [{"pt": 70.0, "eta": -0.5}]],
                       "MET": [12.0, 35.0, 8.0]})

    s = Session(AwkwardBackend())
    g = from_awkward("events", events, session=s)

    njet = gak.num(g.Jet, axis=1)            # how many jets, not which jets

    print(sorted(project(njet).columns_for("events")))
    print(project_buffers(njet).buffers_for("events"))
    print(ak.Array(s.materialize(njet)).tolist())

Printed output:

.. code-block:: text

    []
    {'Jet': <BufferNeed.OFFSETS: 'offsets'>}
    [2, 0, 1]

``project`` answers at the granularity you are used to: *which columns does this result need?*
Here the answer is **none** — the multiplicity of a jagged column lives in its list
structure, not in any leaf. A column-level reader has to choose between over-reading a leaf it
does not need and reporting an empty set it cannot act on.

``project_buffers`` answers one level finer: inside a ragged column, which *pieces*. ``OFFSETS``
means the list structure alone; ``DATA`` means the leaf values. A reader that understands this
serves ``{'Jet': OFFSETS}`` from a counter branch in a ROOT file or an index column in an
RNTuple, and never touches the payload.

A reader serving several outputs at once asks ``project_buffers_many([out1, out2, ...])``: one
answer for all of them, from one replay per source instead of one per source per output. A
``DATA`` need under a path absorbs an ``OFFSETS`` need on it, so ``{'Jet': OFFSETS}`` from one
output and ``{'Jet.pt': DATA}`` from another merge to ``{'Jet.pt': DATA}``.

The same machinery is what keeps ordinary analyses cheap. In the selection example on
:doc:`index`, the result reports ``Jet.eta`` and ``MET`` and *not* ``Jet.pt``, even though the
code sliced whole ``Jet`` records — record-shaped syntax does not force a record-shaped read.

Both answers are computed by replaying your recorded operations with awkward tracing types
instead of computing values, and reporting what it touched — so no event data is read to work
out what event data is needed. They are also
correct whether or not the graph has been optimized: the replay runs the operations, and a fused
group contains them unchanged.

On a large analysis that replay takes seconds on every run. Set ``GRAPHED_PROJECTION_CACHE`` to
a directory and ``project_buffers_many`` keeps its answer there: a later run of the same analysis
on inputs of the same schema, under the same installed packages, reads it back instead of
replaying. Any edit to a recorded operation, a different input schema, a different package
version, or an edit to any loaded source file that no installed package's ``RECORD`` lists (your
script, an editable install, a helper it imports) replays and keeps a new answer. A program with
no file (a REPL or notebook) keeps nothing. Each entry is a small JSON file of column names, read
as data only, so a directory can be shared.

Why the types are right before a file is opened
-----------------------------------------------

A form here is a real awkward array whose buffers are length-typed placeholders — awkward's
typetracer. ``graphed.awkward`` does not implement type rules of its own; it runs the actual
awkward operation on tracer inputs. ``ak.num`` on a tracer gives a tracer of integer counts, a
jagged boolean ``getitem`` gives a tracer with option-and-list structure, and a four-vector
property derives through ``vector``'s own code. Type inference is awkward's semantics
version-for-version, because it *is* awkward running. When awkward changes, this changes with
it, at no cost to you.

The immediate payoff is that a mistyped expression fails where you wrote it:

.. code-block:: python

    import inspect

    import awkward as ak
    from graphed import GraphedTypeError, Session
    from graphed.awkward import AwkwardBackend, from_awkward, gak

    # gak carries awkward's own signatures, defaults included
    print(inspect.signature(gak.concatenate))
    print(inspect.signature(gak.sort))

    s = Session(AwkwardBackend())
    g = from_awkward("events", ak.Array({"Jet": [[{"pt": 50.0}], []]}), session=s)

    try:
        g.Jet.energy          # no such field - and no file has been opened yet
    except GraphedTypeError as exc:
        print(exc)

Printed output — the third line names the absolute path of the file you ran, shortened here:

.. code-block:: text

    (arrays: 'Sequence[Array]', axis: 'int' = 0) -> 'Array'
    (arr: 'Array', axis: 'int' = -1, *, ascending: 'bool' = True, stable: 'bool' = True) -> 'Array'
    ill-typed op 'field' at /home/you/analysis.py:15: no field named 'energy'

Evaluation is the same code path with real arrays instead of tracers: each recorded operation
name maps to its ``ak.*`` or ufunc call, and the record-side and evaluate-side tables are built
from one set of shared constants, so an operation cannot mean one thing at record time and
another at run time.

Porting an analysis: what maps, what changes
--------------------------------------------

``gak`` carries ``ak``'s function names, and for a parameter the two share it carries ``ak``'s
own default. That matters more than it sounds: ``ak.concatenate`` defaults to ``axis=0``, so
``gak.concatenate`` does too, and for the reducers and the structure functions that agreement is
checked against the installed awkward rather than transcribed by hand — when awkward moves a
default, the check says so. Your muscle memory for what an argument *means* transfers intact.

What does not transfer is argument *position*.

**Optional arguments are keyword-only.** Past the arrays, every parameter is passed by name:
``gak.zip({"pt": pt}, depth_limit=1)``, ``gak.cartesian([a, b], axis=1)``,
``gak.isclose(x, y, rtol=1e-4)``, ``gak.nan_to_num(x, nan=0.0)``. ``ak`` takes those
positionally; here a positional argument in that slot raises ``TypeError`` rather than binding
silently to a neighbouring parameter.

**The statistics functions lead with** ``axis``. ``gak.mean``, ``gak.std``, ``gak.var`` and
``gak.moment`` put ``axis`` where ``ak`` puts ``weight``, and take ``weight=`` and ``ddof=`` by
name — so ``ak.mean(x, w)`` ports to ``gak.mean(x, weight=w)``, never to ``gak.mean(x, w)``.
``gak.softmax`` defaults to ``axis=1``, per event, where ``ak.softmax`` defaults to ``axis=-1``.

**Free functions, not methods.** You hold graphed's deferred ``Array`` — field access,
operators, ufuncs, ``getitem``, and the inner-axis tuple key (``jets.pt[:, :2]``, ``jets[:, 0]``,
``jets.pt[..., 0]``), which records the form eager awkward infers for that key and stays fusible
because the event axis is left whole. A leading ``...`` leaves it whole only while there is an
axis for it to absorb: ``jets.pt[..., 0]`` is a key because ``jets.pt`` is jagged, and the same
key on a flat per-event field is ill-typed at record time, since the ``0`` would land on the event
axis. Field names inside a tuple key select fields as in awkward (``events["Muon", "pt"]``,
``jets[:, "pt"]``) and the rest of the key slices. Everything ragged-specific comes from the module:
``gak.num``, ``gak.flatten``, ``gak.combinations``, ``gak.cartesian``, ``gak.zip``, ``gak.sort``,
``gak.with_name``, ``gak.where``, and the rest of the working set. ``gak.with_field`` wants the
field name every time — ``gak.with_field(jets, jets.pt * 1.05, "pt")`` — where
``ak.with_field`` lets you leave it out.

**Or call** ``ak`` **itself.** An awkward session hands back ``graphed.awkward.AwkwardArray``, an
``Array`` that awkward's own functions recognise: ``ak.sum(x, axis=1)`` records exactly the node
``gak.sum(x, axis=1)`` records, with ``ak``'s positions and names — ``ak.mean(x, w)`` takes ``w``
as the weight — and a ``Varied`` of them dispatches the same way. Options ``gak`` lacks still raise
``TypeError``, and an ``ak`` function with no ``gak`` counterpart, such as ``ak.to_numpy``, raises
``GraphedError``.

**No** ``behavior=`` **per call.** Behaviors belong to the session, not to a call site — see the
next section.

**No** ``highlevel=`` **or** ``attrs=``. Both control how an array is constructed eagerly, and
nothing here is constructed eagerly. They are absent rather than ignored, so a typo is an error
instead of a silent no-op.

**Weights are inputs, not parameters.** ``gak.moment`` and its neighbours take ``weight=`` as
another deferred array, which is what lets a weight be a recorded quantity — varied, reused,
projected — rather than a value baked into the graph. ``gak.corr``, ``gak.covar`` and
``gak.linear_fit`` are the exception: they are unweighted.

Four-vectors and other behaviors
--------------------------------

Register a behavior dict once on the backend and behavior *properties* work through plain
attribute access everywhere downstream. This example and the next one need ``pip install
vector``:

.. code-block:: python

    import awkward as ak
    import vector
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_awkward, gak, project

    vector.register_awkward()

    s = Session(AwkwardBackend(behavior=vector.backends.awkward.behavior))
    g = from_awkward("events", ak.Array({"Jet": [
        [{"pt": 50.0, "eta": 0.1, "phi": 0.3, "mass": 5.0},
         {"pt": 30.0, "eta": 2.2, "phi": -1.1, "mass": 4.0}],
        [{"pt": 70.0, "eta": -0.5, "phi": 2.0, "mass": 6.0}],
    ]}), session=s)

    jets = gak.with_name(g.Jet, "Momentum4D")

    print(ak.to_list(s.materialize(jets.px)))
    print(sorted(project(jets.px).columns_for("events")))
    print(sorted(project(gak.sum(jets.pt, axis=1)).columns_for("events")))

Printed output:

.. code-block:: text

    [[47.7668244562803, 13.60788364276732], [-29.130278558299967]]
    ['Jet.phi', 'Jet.pt']
    ['Jet.pt']

Projection sees straight through the property. ``.px`` of a pt/eta/phi/mass vector is
``pt·cos(phi)``, so it reads ``pt`` and ``phi`` and nothing else; ``.pt`` reads ``pt`` alone.
Four-vector convenience costs you no extra bytes off disk.

Behavior *methods* record the same way, arguments and all:

.. code-block:: python

    class JetArray(vector.backends.awkward.MomentumArray4D):
        def scaled(self, k, *, offset=0.0):
            return self.pt * k + offset

    behavior = dict(vector.backends.awkward.behavior)
    behavior[("*", "Jet")] = JetArray
    s = Session(AwkwardBackend(behavior=behavior))
    jets = gak.with_name(from_awkward("events", ak.Array({"Jet": [
        [{"pt": 50.0, "eta": 0.1, "phi": 0.3, "mass": 5.0},
         {"pt": 30.0, "eta": 2.2, "phi": -1.1, "mass": 4.0}],
        [{"pt": 70.0, "eta": -0.5, "phi": 2.0, "mass": 6.0}],
    ]}), session=s).Jet, "Jet")
    leading = gak.firsts(jets)

    print(jets.deltaR)
    print(ak.to_list(s.materialize(jets.deltaR(leading))))
    print(ak.to_list(s.materialize(jets.scaled(2.0, offset=1.0))))
    print(sorted(project(jets.deltaR(leading)).columns_for("events")))

Printed output:

.. code-block:: text

    BoundMethod('deltaR' of Array(node_id=2))
    [[0.0, 2.5238858928247927], [0.0]]
    [[101.0, 61.0], [141.0]]
    ['Jet.eta', 'Jet.phi', 'Jet.pt']

``jets.deltaR`` is a callable, not an array: the call is what records. Every graphed array among
the arguments becomes a graph input; every other argument must be a JSON-representable constant
(``None``, ``bool``, ``int``, finite ``float``, ``str``, and lists, tuples or dicts of those — numpy
scalars are coerced), so the plan stays IR-canonical with no pickled closure. Constants compare as
JSON: ``scaled(2)`` and ``scaled(2.0)`` are two nodes, a tuple and a list of the same values are
one node, and the method body receives a tuple as a list. A method whose typetracer result is a
tuple of arrays returns a tuple of graphed arrays, and a NESTED tuple comes back with the same
nesting — ``metric, (a, b) = jets.metric_table(others, return_combinations=True)`` — one node per
leaf, numbered depth-first. A Python-scalar result, an eager array, a
callable, a NaN, a dict whose only key is ``"$"`` (the reference marker's shape) or an array from
another ``Session`` among the arguments is refused with ``GraphedTypeError`` at the call, before
any node is recorded. Column projection replays the method on the reporting typetracer, so it
reads exactly what the method reads — here ``pt``, ``eta`` and ``phi``, never ``mass``. A behavior
registered on the backend alone, like ``JetArray`` above, resolves exactly as one registered in
``ak.behavior``, and a plan's workers rebuild the backend with that behavior, so the method runs
in a process pool as it runs here.

A method runs **per partition** and must be row-wise, the same rule ``map_partitions`` has. A
body that consumes the event axis (``self[:1]``, an ``axis=0`` reduction) still records, because
the typetracer has forgotten the outer length, and then answers per partition rather than
globally; only a scalar result is refused.

Behavior dicts hold lambdas, which stdlib pickle cannot carry to a worker process, so
``aggregate_plan``, ``shuffle_plan``, ``join_plan`` and ``to_parquet`` ship the Session backend's
behavior by value, through cloudpickle. An *import reference* ships it by name instead:
``backend="module:factory"``, or ``to_parquet(behavior="vector.backends.awkward:behavior")``. A
behavior cloudpickle cannot copy is refused with a ``TypeError`` when the plan is built, never
dropped silently in the worker.

What a per-event reduction costs, and what a cross-event one does
-----------------------------------------------------------------

Whether a reduction interrupts the flow of work is decided by its axis, not its name. A
reduction over the event axis — ``axis=None`` or ``axis=0`` — crosses partitions, so it becomes a
combine step that a runner performs as a tree over partial results. A reduction over an inner
axis — ``axis=1`` and deeper, per-event work — stays inside one partition and rides along in the
same pass as the arithmetic around it. Scans always ride along.

.. code-block:: python

    import collections

    import awkward as ak
    from graphed import Session, compile_ir
    from graphed.awkward import AwkwardBackend, from_awkward, gak
    from graphed.core import GraphStore

    events = ak.Array({"Jet": [[{"pt": 50.0, "eta": 0.1}, {"pt": 30.0, "eta": 2.2}],
                               [],
                               [{"pt": 70.0, "eta": -0.5}]],
                       "MET": [12.0, 35.0, 8.0]})


    def node_kinds(session, out):
        store = GraphStore.deserialize(bytes(compile_ir(session, out).ir))
        return collections.Counter(n["kind"] for n in store.nodes())


    s = Session(AwkwardBackend())
    g = from_awkward("events", events, session=s)

    jets = g.Jet[abs(g.Jet.eta) < 2.4]
    lead = gak.max(jets.pt, axis=1)                  # per-event: inside the pass
    ht = gak.sum(jets.pt, axis=1)                    # per-event: inside the pass
    njet = gak.num(jets, axis=1)                     # per-event: inside the pass
    per_event = (lead > 40.0) & (ht > 60.0) & (njet >= 1)
    print(node_kinds(s, g.MET[per_event]))

    total = gak.sum(g.MET[per_event], axis=None)     # across every event: a combine step
    print(node_kinds(s, total))
    print(float(s.materialize(total)))

Printed output:

.. code-block:: text

    Counter({'stage': 4, 'source': 1})
    Counter({'stage': 4, 'source': 1, 'reduction': 1})
    20.0

Three reductions, a jagged cut, four comparisons and two boolean combinations, and the compiled
graph is four groups of fused work with nothing to synchronise on. Adding the cross-event sum
adds exactly one combine step. This is why an analysis dense in per-event ``sum``/``max``/``num``
calls — which is to say, every HEP analysis — does not turn into a graph with a boundary every
few lines.

Joining two datasets on run/lumi/event
--------------------------------------

``gak.join`` matches rows across two recorded sources on a shared key, with the relational
semantics of ``pandas.merge``: a probe row with *k* matches on the build side produces *k* output
rows, and ``how`` takes ``inner``, ``left``, ``right`` or ``outer``.

.. code-block:: python

    import awkward as ak
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_awkward, gak

    s = Session(AwkwardBackend())
    events = from_awkward("events", ak.Array([
        {"event": 1, "MET": 12.0}, {"event": 2, "MET": 35.0}, {"event": 3, "MET": 8.0}]), session=s)
    trig = from_awkward("trig", ak.Array([
        {"event": 1, "path": 0}, {"event": 1, "path": 1}, {"event": 3, "path": 2}]), session=s)

    flat = gak.join(events, trig, on=["event"], how="inner")
    print(ak.to_list(s.materialize(gak.without_field(flat, "__joinkey__"))))

    grouped = gak.join(events, trig, on=["event"], how="inner", grouped=True)
    print(ak.to_list(s.materialize(gak.without_field(grouped, "__joinkey__"))))

Printed output:

.. code-block:: text

    [{'event': 1, 'MET': 12.0, 'path': 0}, {'event': 1, 'MET': 12.0, 'path': 1}, {'event': 3, 'MET': 8.0, 'path': 2}]
    [[{'event': 1, 'MET': 12.0, 'path': 0}, {'event': 1, 'MET': 12.0, 'path': 1}], [{'event': 3, 'MET': 8.0, 'path': 2}]]

``grouped=True`` is the ragged convenience the flat form cannot express: one sublist per matching
left-hand row, holding that row's matches. Put your events on the left and a one-to-many table —
trigger paths, generator-level matches — on the right, and you get back the shape you would have
written by hand. It exists only here; a rectilinear backend has nowhere to put the sublists.

The output carries an extra ``__joinkey__`` column: the packed integer the match ran on. Drop it
with ``gak.without_field`` when you are done, as above.

Two sources holding the same events in the same order, as a friend tree does, often share no key.
``how="positional"`` pairs them row by row, with no key column and no rows moved between
partitions. Two datasets read from files are two row sets until a join says how they match: an
elementwise op over them is refused at its line.

.. code-block:: python

    scores = from_awkward("scores", ak.Array([{"bdt": 0.1}, {"bdt": 0.7}, {"bdt": 0.4}]), session=s)
    friends = gak.join(events, scores, how="positional")
    print(ak.to_list(s.materialize(friends.MET * friends.bdt)))

Printed output:

.. code-block:: text

    [1.2000000000000002, 24.5, 3.2]

A differing row count is refused when it runs, so a one-row side never broadcasts. In a plan the
blocks pair one for one, so both sides need the same number of partitions. A join reads each side
whole; select the fields you use first, as in ``events[["MET"]]``.

Underneath, a join packs the key fields into one unsigned 64-bit column, exchanges both sides so
that equal keys land on the same partition, and then matches locally. The exchange route is a
hash of the key's big-endian bytes rather than Python's ``hash()``, so a key lands on the same
destination in every worker process and two runs of the same plan move the same rows the same
way. The moving itself is done with awkward's own primitives: blocks are split, concatenated and
serialized through ``ak.to_buffers``/``ak.from_buffers``, so jaggedness survives the trip across
the network intact rather than being flattened and rebuilt.

``graphed.repartition`` gives you that exchange on its own — by key, by target partition count,
or by target bytes — when you want to reshape partitioning without a join.
``graphed.shuffle_plan`` turns a keyed or counted repartition into a plan any runner can execute.
A target-bytes repartition sizes its destinations from data measured at run time, so it has no
plan: ``graphed-executors``' ``run_repartition_by_size`` runs it.

Corrections and models are recorded, not inlined
------------------------------------------------

Some steps are calls out to something graphed does not look inside: a correctionlib scale
factor, an ONNX model, a histogram fill. Those record as external calls — the runner performs
them, the graph just knows they happen, what goes in, and what comes out.

What makes them reproducible is that an external call is identified by the *content* of its
payload, not by a path on your filesystem:

.. code-block:: python

    import json

    import awkward as ak
    import correctionlib.schemav2 as cs
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_awkward, gak, payloads

    # a two-bin pt scale factor, in correctionlib's own JSON - no graphed format invented
    payload = cs.CorrectionSet(
        schema_version=2,
        corrections=[cs.Correction(
            name="jet_sf",
            version=1,
            inputs=[cs.Variable(name="pt", type="real")],
            output=cs.Variable(name="sf", type="real"),
            data=cs.Binning(nodetype="binning", input="pt", edges=[0.0, 40.0, 1000.0],
                            content=[0.95, 1.05], flow="clamp"),
        )],
    ).model_dump_json(exclude_unset=True).encode()

    s = Session(AwkwardBackend())
    g = from_awkward("events", ak.Array({"Jet": [[{"pt": 50.0}, {"pt": 30.0}], [{"pt": 70.0}]]}), session=s)

    sf = gak.apply_correction(payload, "jet_sf", pt=gak.flatten(g.Jet.pt))
    print(ak.to_list(s.materialize(sf)))

    # reformatting the JSON does not change what the correction IS
    reformatted = json.dumps(json.loads(payload), indent=4).encode()
    print(len(payload), len(reformatted))
    print(payloads.correctionlib_contents_hash(payload)
          == payloads.correctionlib_contents_hash(reformatted))

This example needs ``pip install "graphed[preserve]"`` for ``correctionlib``. Printed output:

.. code-block:: text

    [1.05, 0.95, 1.05]
    248 736
    True

The two payloads differ by 488 bytes and hash the same, because the hash is taken over the
correction set's canonical contents rather than its file bytes. Pretty-print your correction
JSON, or move it to another site, and your cached results and preserved bundles stay valid;
change a bin edge and they do not. ``gak.onnx_inference`` does the same for models, hashing the
weights and the graph structure rather than the ``.onnx`` file.

The payload itself never rides in the graph. The graph carries the hash; the multi-megabyte
correction set or model lives in a content-addressed store, and a run resolves it by hash — and
says so loudly if it cannot.

Keywords name the correction's own inputs, in any order; a string input such as a systematic is
an ordinary keyword: ``gak.apply_correction(cset, "jet_sf", syst="nominal", pt=jets.pt,
eta=jets.eta)``. The payload is in hand when the line is recorded, so a name the set does not hold
or inputs the correction does not take raise :class:`~graphed.errors.GraphedTypeError` at that line,
before any data is read, and a value outside a correction's domain stays a run-time error. A list of
inputs in the correction's order records the same node, and so does the older template spelling,
``apply_correction(cset, "jet_sf", [pt, eta], args=["nominal", "$0", "$1"])``.

The correction is evaluated from the payload bytes through graphed's ``correctionlib`` plugin — in
your own process exactly as in a worker — so a wrapper around ``evaluate`` cannot make one backend
disagree with another, and the in-process call gets the plugin's flat-buffer evaluation rather than
correctionlib's per-call ``ak.transform``. A callable passed as ``evaluator`` without ``args=`` is
the older recording: that callable is the evaluation, and nothing checks the payload. With
``args=`` it is never called.

A correction set keeps its ``corrections`` and its ``compound_corrections`` (a stack such as the JEC
L1L2L3 chain) in separate lists, and a name may appear in both. ``apply_correction`` looks ``name``
up in ``corrections``, then in ``compound_corrections``; ``compound=True`` searches only the
compound list, which is how a compound correction sharing a regular one's name is reached. The flag
is part of the node's identity, so the two are never merged as duplicates. The recorded type is what
the installed correctionlib returns: the broadcast of every array input, so a per-event ``rho`` and a
per-jet ``pt`` record a per-jet result. It is found by running the plugin's call, with a constant
correction, on length-zero arrays of the inputs' types, so the parameters it keeps follow the
installed version.

Declaring what an external call returns
---------------------------------------

An undeclared ``map`` or ``graphed.apply`` runs its callable on tracing types as you record it and
records the type that gives. A callable that cannot be traced, with a ``GraphedWarning``, and any
other undeclared external call record their first input's type. When the value has another type,
say so with ``output_type=``, and the recorded type is that one: a boolean mask indexes as a mask,
and a named record resolves its behavior at build time.

.. code-block:: python

    import awkward as ak
    import numpy as np
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_awkward


    class PhotonArray(ak.Array):
        @property
        def pt2(self):
            return self.pt * 2


    def photons(pt):
        pt = ak.values_astype(pt, "float32")
        return ak.zip({"pt": pt, "eta": pt * 0.01}, with_name="Photon")


    s = Session(AwkwardBackend(behavior={("*", "Photon"): PhotonArray}))
    events = ak.zip({"run": np.array([1, 2, 1], np.uint32),
                     "Jet": ak.zip({"pt": [[30.0, 20.0], [], [40.0]]})}, depth_limit=1)
    ev = from_awkward("events", events, session=s)

    golden = ev.run.map(lambda run: run == 1, name="golden", output_type="bool")
    print(s.form(golden).describe())
    print(ak.to_list(s.materialize(ev.Jet.pt[golden])))

    pho = ev.Jet.pt.map(photons, name="photons",
                        output_type="var * Photon[pt: float32, eta: float32]")
    print(s.form(pho.pt2).describe())
    f32 = ak.types.NumpyType("float32")
    as_object = ak.types.ListType(
        ak.types.RecordType([f32, f32], ["pt", "eta"], parameters={"__record__": "Photon"})
    )
    print(ev.Jet.pt.map(photons, name="photons", output_type=as_object).node_id == pho.node_id)
    half = ev.run.map(lambda r: ak.values_astype(r, "float16"), name="half", output_type=np.float16)
    print(s.form(half).describe())

Printed output:

.. code-block:: text

    ## * bool
    [[30.0, 20.0], [40.0]]
    ## * var * float32
    True
    ## * float16

The type is per element; the outer length is the input's. It may be spelled as an awkward type
string, an ``ak.types.Type``, an ``ak.forms.Form`` or an array's ``.type``, a numpy dtype of any
kind (``"U5"`` is ``string``, a structured dtype is a record, ``("f4", (3,))`` is ``3 *
float32``), or ``bool``, ``int``, ``float`` or ``complex`` (``int`` is ``int64`` everywhere).
Every spelling of one type is one node, recorded under awkward's own type string, and two
declared types are two nodes. A type awkward cannot build — ``"nope"``, ``object``, a non-native byte
order — is refused at your line. ``float16`` is accepted on its own; awkward 2.14's type grammar
cannot read it inside a list or record or with parameters, so ``"var * float16"`` is refused
until an awkward release reads it, with no graphed change needed then. Over a scalar input the declared type must
be a primitive, such as ``"bool"``.

A declaration is checked, never converted. Each time the call runs, its value's type is compared
with the declared one, and a value of another type raises ``graphed.OutputTypeError`` (a
``GraphedTypeError``) at the declaring line. In an aggregate plan it is a ``StageError`` at that line, raised
in a worker process too, instead of a failure at whichever later line first trips over the value.
Continuing the example above:

.. code-block:: python

    from graphed import OutputTypeError

    score = ev.run.map(lambda run: run * 0.5, name="score", output_type="bool")
    try:
        s.materialize(ev.Jet.pt[score])
    except OutputTypeError as err:
        print(err.detail)

Printed output:

.. code-block:: text

    map node 9 ('score') declares output_type 'bool'; its value is 'float64'

The comparison is awkward's type string, exactly: option-ness (``?float64`` is not ``float64``),
regular against var (``2 * float64``, as a 2-D numpy array returns, is not ``var * float64``),
record names and parameters all count. The value is an array when any input is an array (the
recorded form says so too) and a scalar otherwise; a single record (``ev[0]``) and a 0-d numpy array
count as scalars, as inputs and as values. The one allowance is ``unknown``, the type awkward gives a
list that holds no values anywhere in the partition: it fits whatever was declared in its place.
A plugin's ``output_dtype`` (see :doc:`../preserve/design`) is a leaf dtype, so every leaf of the
value must have it. An undeclared call is not checked and costs nothing; a declared one costs
10 to 20 µs per call, measured on 10⁵ and 10⁶-element values.


Reading and writing parquet
---------------------------

``from_parquet`` records a deferred source over a file, directory, glob or list. Its type comes
from the parquet schema — including the record names and node parameters awkward stored in the
file's metadata, so a file awkward wrote types deferred exactly as ``ak.from_parquet`` types it
eagerly and a behavior keyed on a record name resolves on the deferred array. A file written
without awkward's metadata gets what the arrow types alone say. No event data is read either way:
the type comes from awkward's own reader on a zero-row file of the dataset's schema, so recording
a source costs one such round trip, once per source, never per partition.
``to_parquet`` writes one part per partition, running the same plan a cluster would run.

.. code-block:: python

    import tempfile

    import awkward as ak
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_parquet, gak, project_buffers, to_parquet

    with tempfile.TemporaryDirectory() as tmp:
        ak.to_parquet(ak.Array({
            "Jet_pt":  [[50.0, 30.0], [], [70.0]],
            "Jet_eta": [[0.1, 2.2], [], [-0.5]],
            "Jet_phi": [[0.3, -1.1], [], [2.0]],
            "MET":     [12.0, 35.0, 8.0],
        }), f"{tmp}/events.parquet")

        s = Session(AwkwardBackend())
        g = from_parquet("events", f"{tmp}/events.parquet", session=s)

        keep = gak.num(g.Jet_pt[g.Jet_pt > 40.0], axis=1) >= 1
        out = g.MET[keep]

        print(s.form(out).describe())
        print(project_buffers(out).buffers_for("events"))

        parts = to_parquet(out, f"{tmp}/skim")
        print(len(parts))
        print(ak.to_list(ak.from_parquet(parts[0])))

This example needs ``pip install "graphed[awkward,parquet]"``. Printed output:

.. code-block:: text

    ## * float64
    {'Jet_pt': <BufferNeed.DATA: 'data'>, 'MET': <BufferNeed.DATA: 'data'>}
    1
    [{'data': 12.0}, {'data': 8.0}]

``Jet_eta`` and ``Jet_phi`` are on disk and never read. A bare array is written under a single
``data`` column; pass ``column=`` to name it something else, and write a record if you want
named fields.

Four details worth knowing before you point this at a real dataset:

*Planning opens no file unless you ask.* ``from_parquet(steps_per_file=)`` sets how finely each
file is split, for every plan over the source that does not pass its own ``steps_per_file=``. The
split is blind by default (``open_files=False``): no file is opened to plan the work, so the first
task starts without waiting on a scan of the whole dataset, and each task resolves its own
partition when it reads. ``open_files=True`` reads each file's row count when the plan is built,
so every task carries its exact entry range.

*Any partitioned source writes through the same entry point.* ``to_parquet`` dispatches on the
protocol a source implements rather than on the source's type, so a parquet dataset, a ROOT
reader's source, or one you wrote yourself all write through it — without ever running the
source's whole-dataset loader.

*Writing reads more than the final result does.* A write replays every recorded operation,
including the legs of a ``zip`` whose values the final result never used, so the per-task read
list is the union of source fields the graph *mentions*, refined at the leaf level by the buffer
view. The buffer projection answers "what does this result need", which is a smaller question
than "what must exist to replay this graph".

*A source may name the read list itself.* If your source object has a callable
``projected_columns(outputs)``, every driver that builds a partitioned plan — ``to_parquet`` with
and without ``select=``, and ``aggregate_plan`` — calls it once while building, on the machine
that builds, with the output arrays it is about to compile, and ships whatever sequence you return
verbatim (unsorted, undeduped, an empty answer honoured) as the ``columns`` of every
``read_partition`` call. It *replaces* the driver's own column list rather than adding to it,
which is the point: a source that maps the graph's field names onto something else — a flat tree
whose branches are not the record fields your analysis sees — is the one that knows what to read.
The attribute is not a member of the ``PartitionedSource`` protocol, so a source without it
stays a ``PartitionedSource`` and behaves as before.

``compute=False`` returns the plan instead of running it, so you can hand the identical write to
a cluster runner rather than to the in-process one.

``parquet_write`` is the other parquet writer. It writes nothing by itself: it describes a write
that ``aggregate_plan(writes=[...])`` performs in the same pass as the plan's reductions (see "One
pass over the dataset, many outputs" in the frontend design). You choose each part's file name
from its partition, and the part's key-value metadata can hold that chunk's own reductions. Each
part is ``ak.to_arrow_table`` written by ``pyarrow.parquet.write_table``, each given its own
options, so a part can match files another tool writes. ``to_parquet`` keeps awkward's own
``ak.to_parquet`` format and part names.

Reading ROOT files
------------------

ROOT files come in through uproot. ``uproot.graphed("skim.root:Events")`` records a deferred
source over a ``TTree`` the way ``from_parquet`` does over parquet: recording reads metadata
only, and at run time each task reads just the branches your analysis touches. It needs
uproot 5.7.7 or later.
How finely each file is split is decided where the plan is built — ``steps_per_file=`` on
``aggregate_plan`` or ``gh.plan`` — not when you open the file.

ROOT stores each branch in compressed chunks (``TBaskets``). Cut a file into equal entry ranges
and a boundary usually lands inside a basket, so both tasks on either side decompress that whole
basket. ``align_baskets=True`` moves each boundary to the nearest entry where all the branches a
task reads start a new basket, so no basket is decompressed twice:

.. code-block:: python

    import os
    import tempfile

    import numpy as np
    import uproot
    from uproot._graphed import graphed_partitions

    from graphed import aggregate_plan
    from graphed.awkward import gak
    from graphed.core import SequentialRunner

    path = os.path.join(tempfile.mkdtemp(), "skim.root")
    with uproot.recreate(path) as f:
        tree = f.mktree("Events", {"MET_pt": np.float64})
        tree.extend({"MET_pt": np.arange(0.0, 300.0)})       # one TBasket: entries 0-299
        tree.extend({"MET_pt": np.arange(300.0, 1000.0)})    # another: entries 300-999

    even = graphed_partitions(f"{path}:Events", steps_per_file=4)
    aligned = graphed_partitions(f"{path}:Events", steps_per_file=4, align_baskets=True)
    print([(p.entry_start, p.entry_stop) for p in even])
    print([(p.entry_start, p.entry_stop) for p in aligned])

    events = uproot.graphed(f"{path}:Events", align_baskets=True)
    total = gak.sum(events.MET_pt, axis=None)
    plan = aggregate_plan(total, reduce=lambda outs: float(outs[0]),
                          combine=lambda a, b: a + b, empty=lambda: 0.0, steps_per_file=4)
    print(SequentialRunner().run(plan).value)

Printed output:

.. code-block:: text

    [(0, 250), (250, 500), (500, 750), (750, 1000)]
    [(0, 300), (300, 1000)]
    499500.0

Four equal steps cut the second basket three times. Aligned, the only boundary left is the basket
edge at entry 300. There are two ways to ask for it, and they differ in when the boundaries
move:

* ``uproot.graphed(..., align_baskets=True)`` moves them when each task reads its file. The plan
  still has ``steps_per_file`` tasks per file, and the ones whose range collapses read nothing.
* ``graphed_partitions(..., align_baskets=True)``, handed to the plan as ``partitions=``, opens
  every file while you build the plan and drops the empty chunks, so a file with few baskets
  becomes few tasks. That is the listing printed above.

Either way the answer is the same events summed in a different grouping: counts are unchanged,
and a float total can move in its last bits, as it does whenever the partitioning changes.
Alignment is off by default for that reason.

One skim file that holds every systematic universe
--------------------------------------------------

Writing a skim with systematics usually means writing it once per universe. Here it is one file
and one pass: ``to_parquet(record, select=…)`` stores every universe's post-selection data
together, and ``read_varied`` gives them back as ``{label: array}``.

.. code-block:: python

    import tempfile

    import awkward as ak
    import graphed
    import graphed.awkward as ga
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_awkward, gak

    session = Session(AwkwardBackend())
    events = ga.gnano.events(from_awkward("events", ak.Array(
        [{"Jet": [{"pt": 40.0}, {"pt": 12.0}]}, {"Jet": [{"pt": 55.0}]}, {"Jet": [{"pt": 8.0}]}]), session=session))

    jets = events.Jet
    up = gak.with_field(jets, jets.pt * 1.05, "pt")
    down = gak.with_field(jets, jets.pt * 0.95, "pt")
    ctx = graphed.vary(events, "jes", collections={"Jet": {"up": up, "down": down}})
    vjets = ctx.Jet

    evt = gak.any(vjets.pt > 30.0, axis=1)   # event mask - migrates with the shift
    jet = vjets.pt > 25.0                    # per-jet mask

    with tempfile.TemporaryDirectory() as tmp:
        paths = ga.to_parquet(vjets, f"{tmp}/jes_skim", select={0: evt, 1: jet})
        universes = ga.read_varied(paths[0])
        print(list(universes))
        for label, arr in universes.items():
            print(label, ak.to_list(arr.pt))

Printed output:

.. code-block:: text

    ['nominal', 'jes_up', 'jes_down']
    nominal [[40.0], [55.0]]
    jes_up [[42.0], [57.75]]
    jes_down [[38.0], [52.25]]

``select=`` is the selection, given per level: a single row mask, or a mapping keyed by the
record's own depth (``0`` for the event mask) and by ``(field, depth)`` for a cut scoped to one
collection. A mask may be option-typed: a ``None`` entry selects as ak indexing does, giving a
``None`` row or object. ``to_parquet`` still returns an ordinary list of part paths; leave
``select=`` out and you get a plain skim, with none of the extra columns below.

**What the file holds.** One pass over one compiled graph writes: the superset of rows — the OR
over every universe's event mask, so no universe loses a row it selected; the nominal values on
those rows; for each leaf that a variation actually changes, a same-dtype XOR delta against
nominal (or the universe's value as-is, when it changes the leaf's type or the leaf is anything but
a primitive, optional, or once-jagged, which an XOR delta cannot rebuild); each universe's
per-level mask as a bit-packed column (as-is when it is option-typed); and a small JSON manifest
in the parquet key-value metadata naming what each stored column is.

A leaf that is equal in every universe contributes no delta column at all, which is why this is
cheaper than *N* skims rather than merely tidier: only the values a systematic actually moves are
stored twice. Reading is the exact inverse — nominal XOR delta rebuilds a universe's values,
then the masks select its rows and objects — so ``read_varied(path)[label]`` is bit-for-bit the
data that universe would have produced in memory.

Two things are refused rather than guessed. A field-name collision between a nested ``Jet.pt``
and a flat ``Jet_pt`` in the same record is an error, because the on-disk names flatten. And a
variation that changes a field's *multiplicity* — different numbers of objects per universe — is
refused at run time, because a same-shaped XOR delta cannot represent it. Write those universes
as separate skims.

The manifest is serialized with sorted keys and an explicit level order, so the same analysis
produces the same file on every run and on every machine.

Not supported yet
-----------------

- **A handful of parameter tails**: ``zip``'s ``right_broadcast`` and
  ``optiontype_outside_record``, ``broadcast_arrays``' rule controls, ``mergebool`` on
  ``concatenate``/``where``, ``including_unknown`` on the ``*_like`` constructors and
  ``values_astype``, ``nan_to_num``'s ``copy``, ``unzip(how=)``, and the weighted forms of
  ``corr``, ``covar`` and ``linear_fit``. ``inspect.signature(gak.f)`` is the answer for any
  function you are unsure of; it reports what ``gak`` actually accepts.
- **Reading a counter branch with no leaf at all.** An offsets-only need is served today by
  reading one cheap leaf under the path and taking its structure. Correct and already far
  cheaper than reading the payload, but not yet the last possible byte.

See :doc:`improvements` for limitations in the behaviour of what does work.
