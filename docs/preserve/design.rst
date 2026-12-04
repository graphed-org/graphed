How preservation bundles work
=============================

Someone asks you to reproduce a plot from two years ago. Your analysis code has moved on, the
input files were staged off the disk that hosted them, the correction JSON came from a
directory that no longer exists, and the person asking does not have your conda environment.
A preservation bundle is the answer to that request: one directory that carries the analysis,
its inputs and its corrections as data, and hands the histogram back unchanged.

Nothing in it is a new file format. Corrections are correctionlib JSON, models are ONNX or the
framework's own export, histograms follow UHI, and everything is identified by a SHA-256 of its
contents.


Build one and read it back
--------------------------

Save this as ``analysis.py`` — it needs ``pip install "graphed[preserve]"`` and nothing else:

.. code-block:: python

   import json

   import awkward as ak

   from graphed import Session
   from graphed.awkward import AwkwardBackend, from_awkward, gak
   from graphed.preserve import (
       CORRECTIONLIB_PLUGIN,
       build_bundle,
       inspect,
       record_external,
       reproduce,
   )

   # A real correctionlib v2 set: a per-event scale factor binned in jet multiplicity,
   # with one category per systematic.
   SF = {
       "nodetype": "binning",
       "input": "njet",
       "edges": [0.0, 2.0, 4.0, 100.0],
       "content": [0.90, 1.00, 1.10],
       "flow": "clamp",
   }
   CORRECTION = json.dumps(
       {
           "schema_version": 2,
           "corrections": [
               {
                   "name": "event_sf",
                   "version": 1,
                   "inputs": [
                       {"name": "systematic", "type": "string"},
                       {"name": "njet", "type": "real"},
                   ],
                   "output": {"name": "sf", "type": "real"},
                   "data": {
                       "nodetype": "category",
                       "input": "systematic",
                       "content": [{"key": "nominal", "value": SF}],
                   },
               }
           ],
       },
       sort_keys=True,
   ).encode("utf-8")

   events = ak.Array(
       {"Jet": ak.zip({"pt": ak.Array([[40.0, 25.0], [55.0], [30.0, 60.0, 20.0, 45.0]])})}
   )

   s = Session(AwkwardBackend())
   ev = from_awkward("events", events, session=s)
   ht = gak.sum(ev.Jet.pt, axis=1)
   njet = gak.num(ev.Jet, axis=1)
   weight = record_external(
       s, CORRECTIONLIB_PLUGIN, CORRECTION, [njet], params={"name": "event_sf", "systematic": "nominal"}
   )

   HIST = {"name": "ht", "bins": 4, "lo": 0.0, "hi": 200.0}
   payloads = {CORRECTIONLIB_PLUGIN.content_hash(CORRECTION): CORRECTION}
   kwargs = dict(session=s, value=ht, weight=weight, datasets={"events": events},
                 payloads=payloads, histogram=HIST)

   bundle = build_bundle("bundle", **kwargs)
   rebuilt = build_bundle("bundle_again", **kwargs)

   print("same analysis, same fingerprint:", bundle.fingerprint() == rebuilt.fingerprint())
   print("counts:", reproduce(bundle))
   print()
   print(inspect(bundle))

``python analysis.py`` prints::

    same analysis, same fingerprint: True
    counts: [0.  1.9 0.  1.1]

    Preservation Bundle  fingerprint=sha256:caeb3b9fd9234d96dcc0b5817de819edce0bac43144a5e37b8d1ca865547433c
      environment: python 3.13.3; 6 pinned packages
      config: {}   seed: 0
      histogram: {'name': 'ht', 'bins': 4, 'lo': 0.0, 'hi': 200.0}
      graph (IR, opt_level=0):
        n0   source    events         params={} <- []   [analysis.py:52]
        n1   op        field          params={'field': 'Jet'} <- [0]   [analysis.py:53]
        n2   op        field          params={'field': 'pt'} <- [1]   [analysis.py:53]
        n3   op        ak.sum         params={'axis': 1} <- [2]   [analysis.py:53]
        n4   op        ak.num         params={'axis': 1} <- [1]   [analysis.py:54]
        n5   external  external       params={'content_hash': 'sha256:a7b2fc1791b96a22af709e11b4b2d5515f5aef4d696e2449c543aeda4d034b7c', 'framework': 'correctionlib', 'kind': 'correctionlib', 'name': 'event_sf', 'systematic': 'nominal'} <- [4]   [analysis.py:55]
      external payloads (HEP standards, content-addressed):
        n5 correctionlib () sha256:a7b2fc1791b96a22af709e11b4b2d5515f5aef4d696e2449c543aeda4d034b7c
      input datasets:
        events: sha256:cd22b92e153202cc97f5031d4c21cbd4495fd6b4e843d8182955bfd7b523d1b0
      no opaque nodes (every node is durable IR or a content-addressed payload)

Your fingerprint and dataset hash will differ from the ones above — they cover your Python and
package versions and your source filename as well as the analysis — but they are stable across
rebuilds, which is what the first line checks.

Two arguments to ``build_bundle`` are the ones you have to supply, because they cannot be
recovered from a recorded analysis: ``datasets`` maps each source to the array it read, and
``payloads`` maps each correction or model's content hash to its bytes. Everything else — the
graph, the source lines, the environment — comes off the session.

There is a second calling convention. Here the analysis ends in a ``(value, weight, spec)``
triple and the histogram is built at the end; if instead your analysis ends *at* a histogram
fill (the ``graphed-histogram`` path), pass ``value=`` the fill and leave ``weight`` and
``histogram`` out, and ``reproduce`` hands you the histogram itself. Passing one of ``weight``
and ``histogram`` without the other is an error rather than a guess.


What ends up in the directory
-----------------------------

::

    bundle/
      manifest.json     # the bill of materials: names everything, contains nothing heavy
      store/            # every blob, filed under the SHA-256 of its own contents

The manifest lists hashes: the graph's, each dataset's, each correction or model's alongside
its kind and which operation uses it, the source map's, plus the configuration, the seed, and
the environment record. ``Bundle.fingerprint()`` hashes the manifest, giving one identifier for
"exactly this analysis on exactly these inputs".

Filing blobs under a hash of their contents is what makes the bundle checkable rather than
merely tidy. There is no path to go stale, no version string to be wrong, and no way to swap a
correction for a different one without the reference failing to resolve — a substituted or
truncated blob is simply not there under the hash the manifest asks for. It also means the
common case is cheap: two bundles that share a dataset share the bytes.

The graph is stored **unfused**, one entry per operation you wrote. That is not the form a run
wants — it is the form a *reader* wants, and it is why the listing above puts your source line
against every operation. Optimization is the consumer's business: a bundle re-run for real work
reduces the graph first (see below).


Reading an analysis without running it
--------------------------------------

``inspect(bundle)`` produces the listing above from the manifest and source map alone. No
dataset is unpacked, no correction is parsed, no model is loaded. You can run it on a bundle
whose inputs you have no intention of reading, on a machine with none of the ML frameworks
installed, and get a complete account of what the analysis does and what it depends on.

The last line is the one to read first. Most recorded operations are durable data, but a
Python callable you handed in yourself — ``ht.map(lambda a: a)``, say — is not: nothing can
inspect it, hash it meaningfully, or promise it will behave the same in three years. Such an
operation is listed as an **opaque node** and flagged as a preservation risk. It is never
silently dropped and never silently run: you find out at build time, in the listing, not when
the numbers come out different.


Keeping a record of how it ran
------------------------------

A bundle says what the analysis is; a run report (``graphed.debug.RunRecorder``, see
:doc:`../debug/design`) says what one run of it did — the outcome, per-task timings, the
``StageError`` if it failed, and the environment it ran in. ``attach_run_report`` keeps the
report's JSON in the bundle's store and journal, not in the manifest: timings differ on every
run, and the fingerprint must not. Attaching the same report twice keeps one copy, and
``Bundle.run_reports()`` reads them back in the order they were attached.

.. code-block:: python

   import tempfile

   import awkward as ak

   from graphed import Session
   from graphed.awkward import AwkwardBackend, from_awkward
   from graphed.core import Partition, Plan, SequentialRunner, Task
   from graphed.debug import RunRecorder
   from graphed.preserve import Bundle, attach_run_report, build_bundle, inspect

   data = ak.Array({"x": [1.0, 2.0, 3.0]})
   s = Session(AwkwardBackend())
   root = tempfile.mkdtemp()
   events = from_awkward("events", data, session=s)
   bundle = build_bundle(root, session=s, value=events.x * 2, datasets={"events": data})
   before = bundle.fingerprint()

   tasks = [Task(i, Partition("skim.root", "Events", i * 1000, (i + 1) * 1000)) for i in range(2)]
   plan = Plan(process=lambda p, r: 1, combine=lambda a, b: a + b, empty=lambda: 0, tasks=tasks)
   rec = RunRecorder()
   report = rec.report(result=SequentialRunner(monitor=rec).run(plan))
   attach_run_report(bundle, report.to_json())

   reopened = Bundle.open(root)
   print(reopened.fingerprint() == before, [r["outcome"] for r in reopened.run_reports()])
   for line in inspect(reopened).splitlines():
       if line.startswith("      task "):
           print(line.rsplit(" duration=", 1)[0])

::

   True ['completed']
         task 0 partition=skim.root:Events:0-1000 worker=seq state=finished
         task 1 partition=skim.root:Events:1000-2000 worker=seq state=finished

``inspect`` adds a ``run reports:`` section after the risk line, only when the bundle holds
reports: per report a header line (digest, outcome, task counts, wall time, and ``env=same`` or
``env=differs`` against the environment the bundle recorded), its environment digest, the error
of a failed run on one line, and one line per task. It reads nothing but the report blobs, so it
still works with the datasets and payloads removed.


Content identity is not byte identity
-------------------------------------

Now that every correction and model is identified by a hash, the obvious question is *a hash of
what?* Not of the file. Re-export an identical model and you get different bytes almost every
time: zip archives stamp timestamps, Keras invents layer names, JAX embeds MLIR source
locations, correctionlib JSON can be pretty-printed or not. Hash the file and you get a bundle
that reports a change every time someone re-saves, and a cache that never hits.

So each payload kind hashes what is actually content. correctionlib hashes the canonical form
of the correction set, not its formatting:

.. code-block:: python

   import json

   from graphed.preserve import CORRECTIONLIB_PLUGIN, sha256_bytes

   CSET = {
       "schema_version": 2,
       "corrections": [
           {
               "name": "event_sf",
               "version": 1,
               "inputs": [{"name": "njet", "type": "real"}],
               "output": {"name": "sf", "type": "real"},
               "data": {
                   "nodetype": "binning",
                   "input": "njet",
                   "edges": [0.0, 2.0, 4.0, 100.0],
                   "content": [0.90, 1.00, 1.10],
                   "flow": "clamp",
               },
           }
       ],
   }

   compact = json.dumps(CSET, sort_keys=True, separators=(",", ":")).encode("utf-8")
   pretty = json.dumps(CSET, indent=4).encode("utf-8")

   edited = json.loads(compact)
   edited["corrections"][0]["data"]["content"] = [0.91, 1.00, 1.10]
   edited_bytes = json.dumps(edited, sort_keys=True, separators=(",", ":")).encode("utf-8")

   print("same bytes?          ", compact == pretty)
   print("same raw sha256?     ", sha256_bytes(compact) == sha256_bytes(pretty))
   print(
       "same content hash?   ",
       CORRECTIONLIB_PLUGIN.content_hash(compact) == CORRECTIONLIB_PLUGIN.content_hash(pretty),
   )
   print(
       "one number changed?  ",
       CORRECTIONLIB_PLUGIN.content_hash(edited_bytes) == CORRECTIONLIB_PLUGIN.content_hash(compact),
   )

Prints::

    same bytes?           False
    same raw sha256?      False
    same content hash?    True
    one number changed?   False

Reformatting does not move the hash; changing one scale factor does. Every shipped payload kind
follows the same rule, going through the framework's own loader to get at the content:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Kind
     - What the hash covers
   * - ``correctionlib``
     - the correction set's canonical contents
   * - ``onnx_model``
     - the weights plus the graph structure
   * - ``tensorflow_model``
     - a ``.keras`` archive's weights plus its config, with generated layer names stripped
   * - ``pytorch_model``
     - a TorchScript archive's sorted ``state_dict`` plus its code
   * - ``xgboost_model``
     - XGBoost's open JSON (or UBJSON) model, canonicalized
   * - ``jax_export``
     - ``jax.export`` StableHLO with source locations and Python function names stripped, plus the
       input signature
   * - ``triton_model``
     - the served model's identity descriptor — see below
   * - ``histogram``
     - the fill's axes and storage

Same weights and same architecture means the same identity, whoever re-exported it and on
whatever day.

``triton_model`` is the exception worth understanding. A Triton-served model lives on someone
else's machine, so what the bundle preserves is the served model's *identity* — name, version,
input and output names, weight digests — while the connection to the server is environment,
built per worker. The operation names either a declared service (``params["service"]``, bound to
an endpoint per run, see below) or a literal ``params["url"]``. The endpoint's scheme picks the
client — ``http(s)://`` ``tritonclient.http``, ``grpc(s)://`` ``tritonclient.grpc``, TLS on the
``s`` — and a url without a scheme keeps the HTTP client; an importable factory named in
``params["transport"] = "module:attr"`` overrides both. The bundle records what was called. It cannot bottle the server, and if the server is gone,
``reproduce`` says so rather than returning something else.

``sha256_bytes`` is there for the easy case: when the payload bytes already *are* the canonical
content, with no formatting or metadata to normalize away, use it directly.


Services in a bundle
--------------------

An analysis that calls a service declares it on the session (see :doc:`../architecture`), and
the bundle keeps that declaration beside the payloads: ``manifest["services"]`` lists, in name
order, each declared spec an operation in the graph names — the requirement and the recipe for
starting one, never an endpoint. A declared service no operation names is not written, and a
bundle whose graph names none has no ``services`` key at all, so its manifest and fingerprint are
what they were before services existed.

.. code-block:: python

   import json
   import tempfile

   import awkward as ak

   from graphed import Session
   from graphed.awkward import AwkwardBackend, from_awkward
   from graphed.preserve import TRITON_PLUGIN, build_bundle, inspect, record_external
   from graphed.services import Launch, ServiceSpec

   s = Session(AwkwardBackend())
   s.declare_service(
       ServiceSpec(
           "tagger",
           "triton",
           check="grpc:inference.GRPCInferenceService",
           launch=Launch(
               argv=("tritonserver", "--grpc-port={port}", "--model-repository=models"),
               image="/cvmfs/unpacked.cern.ch/registry.hub.docker.com/nvcr.io/tritonserver:25.11",
               resources={"gpus": 1},
           ),
       )
   )
   data = ak.Array({"x": [0.5, 1.5, 2.5]})
   events = from_awkward("events", data, session=s)
   model = json.dumps({"model": "tagger", "version": "1"}).encode()
   score = record_external(
       s, TRITON_PLUGIN, model, [events.x],
       params={"service": "tagger", "model": "tagger", "input_name": "x", "output_name": "y"},
   )
   bundle = build_bundle(
       tempfile.mkdtemp(),
       session=s,
       value=events.x,
       weight=score,
       datasets={"events": data},
       payloads={TRITON_PLUGIN.content_hash(model): model},
       histogram={"name": "x", "bins": 3, "lo": 0.0, "hi": 3.0},
   )
   print([spec["name"] for spec in bundle.manifest["services"]])
   lines = inspect(bundle).splitlines()
   print("\n".join(lines[lines.index("  services:") : lines.index("  services:") + 2]))

::

   ['tagger']
     services:
       tagger kind=triton check=grpc:inference.GRPCInferenceService image=/cvmfs/unpacked.cern.ch/registry.hub.docker.com/nvcr.io/tritonserver:25.11 argv=tritonserver --grpc-port={port} --model-repository=models resources=gpus=1

``inspect`` prints the ``services:`` block after the external payloads: per service its kind,
check, and image and argv with resources, or ``external only`` when there is no recipe. Where a
run reached each service is recorded by the run, not the analysis: a report built with
``RunRecorder.report(..., endpoints={name: endpoint})`` carries them, and ``inspect`` prints an
``endpoints: name → endpoint`` line under that report. Like every run report it lives outside the
manifest, so the fingerprint does not change.


Adding a format the bundle does not know
----------------------------------------

An ``ExternalPlugin`` is what teaches ``graphed.preserve`` one payload
kind. It answers four questions: how to hash the payload's content, how to load it into a
usable object, how to run that object on inputs, and how to release it. Plus one more —
``samples()``, at least two distinct example payloads — which exists so the hash can be checked
before anyone trusts it.

``register_plugin`` runs that check. It hashes your samples in two subprocesses under different
``PYTHONHASHSEED`` values and refuses a hash that comes out differently, which catches anything
built on ``hash()``, ``id()``, the clock, or randomness — the failure mode where a bundle is
fine on your machine and unresolvable on a colleague's. It also refuses a hash that maps two
distinct samples onto one value, which catches a constant or otherwise useless hash. Both
refusals happen at registration; neither can be discovered later by a wrong number.

``record_external(session, plugin, payload, inputs, params=...)`` then records a call to your
payload in an analysis, exactly the way the example above records a correctionlib call. The
node carries your plugin's content hash, so it is preservable rather than opaque. Build time
and reproduce time both go through ``plugin.evaluate`` on the same bytes, which is why the
bundle comes back bit for bit.

graphed cannot see what your ``evaluate`` returns before it runs, so a call that states no type
records the type of one ``evaluate`` on length-zero inputs, as an undeclared ``map`` does, and
checks every value against it. Where ``evaluate`` cannot run on no rows, or gives no awkward
array of a known type there (a numpy array, whose dtype on no values is numpy's default, or a 2-D
output whose width is unknown), the call warns at your line, ``could not infer the type of the
'my_photons' plugin (...); pass output_type=``, and records the first input's type, unchecked. A
plugin whose value is no array, such as the shipped histogram plugin, sets
``ExternalPlugin(array_value=False)``: its calls are neither inferred nor warned about. Declare
the type with ``output_type=`` to skip that call.
It takes the same spellings as ``map``: a type string, a type object, a numpy dtype or a Python
type. The declared type becomes the recorded type, so fields, masks and behaviors work at build
time:

.. code-block:: python

    import awkward as ak
    from graphed import Session
    from graphed.awkward import AwkwardBackend, from_awkward
    from graphed.preserve.externals import ExternalPlugin, record_external, sha256_bytes


    def evaluate(resource, params, inputs):
        pt = ak.values_astype(inputs[0], "float32")
        return ak.zip({"pt": pt, "eta": pt * 0.01}, with_name="Photon")


    PHOTONS = ExternalPlugin(kind="my_photons", content_hash=sha256_bytes, evaluate=evaluate,
                             samples=lambda: [b"v1", b"v2"])

    s = Session(AwkwardBackend())
    ev = from_awkward("events", ak.zip({"Jet": ak.zip({"pt": [[30.0, 20.0], [], [40.0]]})},
                                          depth_limit=1), session=s)
    undeclared = record_external(s, PHOTONS, b"v1", [ev.Jet.pt])
    pho = record_external(s, PHOTONS, b"v1", [ev.Jet.pt],
                          output_type="var * Photon[pt: float32, eta: float32]")
    print(s.form(undeclared).describe())
    print(s.form(pho.eta).describe())
    print(ak.to_list(s.materialize(pho.pt)))

Prints::

    ## * var * Photon[pt: float32, eta: float32]
    ## * var * float32
    [[30.0, 20.0], [], [40.0]]

The declaration is part of the node's identity, and it travels in the bundle. A plugin param
named ``output_type`` stays a plain param, but it records the same node as that declaration, so
recording the call both ways in one session is refused at the second call. A declaration is checked,
never converted: a value of another type raises ``graphed.OutputTypeError`` at the declaring line
when the call runs, in process or in a plan's worker (see "Declaring what an external call
returns" in :doc:`../awkward/design`). ``reproduce`` checks it too, at the declaring line the
bundle's sourcemap keeps: a node declared with ``output_type=`` records it in its manifest entry, and
a node without one is checked against its plugin's ``output_dtype``.

A plugin whose value always has one leaf dtype can say so once, with
``ExternalPlugin(..., output_dtype="float64")``. The recorded type is then the first input's
structure with float64 leaves. The value is a numpy dtype, a dtype name or a Python type, and
every numerical dtype works, ``float16`` included. The shipped correctionlib, ONNX, TensorFlow,
PyTorch, XGBoost, JAX and Triton plugins set ``"float64"``. A call's ``output_type=`` takes
precedence over the default. Unlike ``output_type=``, the default is not a node param, because
the plugin kind is already part of the node's identity, so it leaves the plan bytes unchanged. A
default that is not a single dtype, such as ``"var * float32"``, is refused where the call is
recorded. The default is checked like a declaration: every leaf of ``evaluate``'s value must have
that dtype. The structure is not checked, since the plugin does not declare it.

The shipped correctionlib and ONNX plugins are the templates to copy, and
``registered_kinds()`` lists every kind the registry knows, yours included. The frameworks
themselves are imported only when a payload of that kind is actually hashed or evaluated, so a
plugin you never use costs you no dependency.

The PyTorch plugin feeds row-major matrices; ``params={"order": "F"}`` feeds column-major ones,
the layout a pandas-fed ``torch.FloatTensor(df.to_numpy())`` has. torch's matrix multiply can
round differently by layout, so the order is a recorded param and the two layouts are two nodes.

TorchScript takes no implicit cast, so the plugin feeds the dtype of the model's first parameter,
except one numpy has no dtype for (bfloat16, float8): such a model upcasts inside ``forward``, and
casting first would round the inputs. Those inputs keep their own dtype. ``params={"input_dtype":
"bfloat16"}`` (a torch dtype's own name, not an alias such as ``"float"``) overrides both, and is
a recorded param.

How a call gets replayed
~~~~~~~~~~~~~~~~~~~~~~~~

Real callees have real signatures. A correction takes a systematic name and several kinematic
arrays; a model takes several tensors, positionally or by keyword; a served endpoint takes
several *named* inputs; a fill takes several axes and possibly several weights. That call shape
is preserved with the operation, as ``params["args"]`` and ``params["kwargs"]``, and replay
obeys it exactly:

* positional — ``"args": [["$0", "$1"], ["$2"]]``, where ``$i`` is graph input *i* and an inner
  list is a group that the ML plugins stack into one ``(n_events, k)`` feature matrix;
* keyword — ``"kwargs": {"mask": ["$2"]}``, genuine Python keyword arguments, for callees with
  Python signatures such as PyTorch and JAX;
* named protocol inputs — ``"args": {"kin": ["$0", "$1"], "mask": ["$2"]}``, for ONNX feeds and
  Triton inputs, where the names belong to the wire protocol rather than to Python;
* constants — correctionlib templates may interleave literals with slots
  (``["nominal", "$0", "$1"]``), which is how a systematic gets selected at any argument
  position. Its array inputs pass through natively: numpy in, numpy out; awkward in, awkward
  out, jagged structure intact.
* histogram fills are described structurally instead — how many axes, whether weighted, how
  many weight inputs — and several weight inputs multiply together into one fill weight.

A plugin whose callee cannot honor a shape says so rather than guessing: XGBoost takes exactly
one tabular matrix, and Triton takes only named inputs. Each plugin states the shapes its
callee takes once, as ``ExternalPlugin(template=TemplateRules(...))`` (constants, groups,
keywords, the list and named forms, an exact positional count), and both replay and recording
parse by that statement, so a template replay would refuse is refused at the user's line; a
plugin that takes no template states ``template=None``. Omitting
the template entirely selects the original single-input convention, so bundles written before
templates existed still mean what they meant.

Loading is done once. A ``ResourceCache`` holds each loaded correction set, model, or
connection for the length of a run and reuses it across every call and every operation that
shares the payload, so a model is not re-read per partition, and everything is closed at the
end.


Every systematic universe from one bundle
-----------------------------------------

Hand ``build_bundle`` a varied value or weight and you get one bundle holding every universe,
not one bundle per universe. ``reproduce`` then returns ``{label: counts}``:

.. code-block:: python

   import tempfile
   from pathlib import Path

   import awkward as ak

   from graphed import Session, vary
   from graphed.systematics import labels
   from graphed.awkward import AwkwardBackend, from_awkward, gak
   from graphed.preserve import build_bundle, inspect, reproduce

   events = ak.Array(
       {
           "Jet": ak.zip({"pt": ak.Array([[40.0, 25.0], [55.0], [30.0, 60.0, 20.0, 45.0]])}),
           "genWeight": ak.Array([1.0, 1.0, 1.0]),
       }
   )

   s = Session(AwkwardBackend())
   ev = from_awkward("events", events, session=s)
   ht = gak.sum(ev.Jet.pt, axis=1)
   w = ev.genWeight
   weight = vary(w, "sf", up=w * 1.1, down=w * 0.9)

   HIST = {"name": "ht", "bins": 4, "lo": 0.0, "hi": 200.0}

   with tempfile.TemporaryDirectory() as tmp:
       bundle = build_bundle(
           Path(tmp) / "bundle",
           session=s,
           value=ht,
           weight=weight,
           datasets={"events": events},
           histogram=HIST,
       )
       print("universes recorded:", labels(weight))
       print("universes in the manifest:", sorted(bundle.manifest["analysis"]["variations"]))
       print("listed by inspect without running:", all(x in inspect(bundle) for x in labels(weight)))
       for label, counts in sorted(reproduce(bundle).items()):
           print(f"  {label:<8} {counts}")

Prints::

    universes recorded: ('nominal', 'sf_up', 'sf_down')
    universes in the manifest: ['nominal', 'sf_down', 'sf_up']
    listed by inspect without running: True
      nominal  [0. 2. 0. 1.]
      sf_down  [0.  1.8 0.  0.9]
      sf_up    [0.  2.2 0.  1.1]

Every universe's subgraph is marked as an output, so all of them survive into the bundle, and
the manifest's per-label map is written in sorted order so the manifest bytes — and therefore
the fingerprint — do not depend on the order you declared the variations in. A varied bundle
writes manifest format version 2; an unvaried one keeps version 1 and its single output, so
older bundles read exactly as before. ``inspect`` lists the universes without executing any of
them.


Running it again on new data
----------------------------

``reproduce`` re-runs the preserved analysis on the preserved inputs — that is the
reproducibility guarantee, and it does the plainest possible thing: resolve the graph, bind
each source to its stored dataset, resolve each correction and model through its plugin, and
walk the operations in order. Anything missing raises
:class:`~graphed.preserve.errors.UnresolvedPayloadError` and the run stops.

Re-*targeting* is the more interesting move, and the bundle supports it because the preserved
graph still carries its output marks. Feed that graph back through the optimizer and it reduces
the way a freshly recorded analysis does — duplicate expressions collapse, unused branches
disappear, and the remaining operations fuse into a handful of stages — and then run those
stages over partitions of *new* input through any executor. A preserved analysis is not a
museum piece; it is a program you can point at this year's dataset.


Not supported yet
-----------------

* **The environment is recorded, not rebuilt.** The manifest pins the Python version and the
  versions of graphed and its array/HEP dependencies; ``reproduce`` runs in whatever
  interpreter you start it in. Record a ``container_digest=`` when you build if you want the
  full environment identified, and run inside that container.
* **Only the unfused graph can be reproduced.** Bundles store one entry per operation you
  wrote. Handing ``reproduce`` an already-fused graph raises rather than guessing.
* **Opaque Python callables are flagged, not preserved.** A ``.map(...)`` over your own
  function is listed as a preservation risk. Record it as a plugin-backed operation instead if
  it needs to survive.
* **Operations that call a service do not reproduce.** The bundle carries each service's
  declaration and recipe but no endpoint, and ``reproduce`` takes none: it raises
  :class:`~graphed.preserve.PreserveError` at the first operation that names a service. Run such
  an analysis as a plan instead, with :func:`graphed.services.bind_services` or through a
  ``graphed-executors`` runner that resolves ``Plan.services``.
* **No export to REANA, CAP, Zenodo or RECAST.** The bundle is the substrate those packagings
  would be built from; nothing writes them today.
* **Behavior classes are not carried.** The reproducing interpreter evaluates through a plain
  backend, so analyses meant for preservation should express, for example, a mass calculation
  as an explicit formula rather than relying on a registered behavior.
* **Datasets are embedded, never referenced.** Every input is copied into the store, which is
  what makes the bundle self-contained and also what makes it as large as its inputs.

See :doc:`improvements` for the limits that are most likely to bite in practice.
