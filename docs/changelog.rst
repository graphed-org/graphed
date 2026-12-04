What changed
============

Newest release first. Numbers in parentheses are the pull requests on
`graphed-org/graphed <https://github.com/graphed-org/graphed>`_.

0.0.12
------

Large chunks, lower memory
~~~~~~~~~~~~~~~~~~~~~~~~~~
* Writing parts no longer holds every part of a task in memory: ``aggregate_plan(writes=)`` writes
  each part as soon as its values are computed, so a task holds one part's array at a time; a part
  is written under a per-attempt ``.graphed-staging-*`` directory of its destination and takes its
  final name only once the task, ``reduce`` included, has succeeded (#343).
* Writing parts to xrootd no longer leaves an empty ``.graphed-staging-*`` directory per part, and
  a codec that writes nothing no longer fails its task there: a task removes its staging directory
  entry by entry instead of through the filesystem's recursive ``rm``, which fsspec-xrootd cannot
  apply to a directory, and logs a cleanup failure on the ``graphed.write`` logger instead of
  hiding it (#348).
* Building and running a plan holds less memory: no plan decodes every fused stage's members up
  front. ``GraphStore.nodes(members=False)`` leaves them out, and ``GraphStore.stage_members(id)``
  decodes one stage's. Building an aggregate, join or shuffle plan now decodes its IR once, without
  members. A task decodes each stage's members just before evaluating it and drops them afterwards,
  so neither the driver nor a worker holds every stage's members (#336).
* A task ships its source frames as one compressed ``graphed.execute.PackedFrames`` blob and
  decodes them only when it fails, so a worker that never fails never unpickles them (#336).
* A task holds less memory while it runs: each ready node nearest an output runs first, so a later
  output's short branch off a long chain runs as soon as its input exists and that input is freed
  early; ``evaluate_ir`` used the IR's own order, which kept every such input live to the end of the
  task (#317).
* Recording a graph holds less per node: the store keeps one copy of each node's key (no second
  copy in its intern table, a boxed payload descriptor), compiling runs only dead-code elimination
  under the store lock and copies no arena, and a Session shares each distinct params mapping,
  source line and row set between the nodes that hold it. ``head``, sampled ``materialize`` and
  materialize's chunk-pairing checks walk the cone of their arrays instead of decoding the whole
  graph. The compiled IR is unchanged. A recorded op's params are now a read-only mapping (#341).
* Recording with a large behavior, such as coffea's NanoAOD one, uses far less memory per node:
  ``gak.where`` with a 1372-entry behavior drops from 54.5 KiB to 3.7 KiB per call. A recorded node
  keeps its backend's behavior object rather than the copy awkward merges for each result (#297).
* Recording that grows an option-typed record one field at a time (``x[name] = v`` on a ``var *
  ?record``, as a sort then ``ak.mask`` leaves it) uses far less memory: it no longer keeps a copy
  of every field per recorded node. ``ak.with_field`` re-wraps each field over the same content, and
  recorded forms now share those wrappers. At 1000 fields the retained forms drop from 235 MB to a
  few MB per universe, and the forms and outputs are unchanged (#282).
* A graph that records one correction or model many times holds one copy of its bytes: every node
  that records an equal payload shares them (#326).
* The payloads a Session recorded are released with the Session instead of living for the rest of
  the process (#328).
* A graph that loads one correction file several times holds a single copy of it while it records
  (#332).
* A process that records several analyses no longer keeps earlier ones' correction sets and models
  alive: when a Session is gone, the process-wide content-hash memo and payload-file cache drop its
  payloads (#333).
* Column projection holds less memory: its replay drops each node's reporting typetracer once the
  last node that reads it has replayed, instead of holding one per node for the whole replay (#318).

Faster recording, reduction and projection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* Reduction time grows linearly with graph size, including a wide fan-in (#289). Saturation uses
  egg's simple scheduler, so it takes the same few passes at any size rather than one more per
  doubling, and egg is now 0.11, whose parent lists hold ids rather than a copy of a k-ary node per
  child. Saturation no longer stops at egg's 5 s wall clock, so the reduced IR cannot depend on
  machine speed; it is otherwise unchanged.
* Building a record one field at a time (``rec[name] = value``, ``gak.with_field``) records in time
  close to linear in the number of fields, and column projection replays it the same way: on a
  typetracer, awkward's ``with_field`` now runs over only the fields the call changes, and the
  others are kept as they were. Forms, plans and projections are unchanged. Adding 2000 fields to
  a jagged selection records in 1.2 s instead of 13.7 s (#286).
* Running a graph that builds a record one field at a time is several times faster: adding 2000
  fields to a jagged selection runs in 2.0 s instead of 14.8 s, and to an option-typed one in 1.4 s
  instead of 37.2 s. On real arrays, as on a typetracer (#286), awkward's ``with_field`` runs over
  only the fields the call changes, wherever awkward's call leaves the layers above the record as
  they were; elsewhere awkward's own call runs. Values and types are awkward's (#304).
* Recording many systematic universes is faster and holds less: a Session infers an op's form once
  per distinct (op, parameters, input forms), as its backend's optional ``op_key`` names them, and
  every node of that key shares the one form. An inference warning is emitted once per key, not per
  site (#324).
* ``AwkwardBackend.op_key`` keys a form by its structure, a wide inferred record by identity, and
  the behavior registries by size: registering a behavior partway through a recording is seen, while
  replacing a registered entry is not supported (#324).
* Column projection of a graph with many systematic universes is several times faster, with the same
  result: it evaluates one node per Session memo entry and replays what that node touched on the
  entry's other nodes (#330).
* Recording arithmetic and ``filter`` on an array class whose ``__getattr__`` answers ``_`` names,
  such as coffea's, no longer pays an attribute lookup and its error message at every op: an operand
  is told from a universe container by its class (#322).
* ``graphed.head`` is faster on a large graph: it projects a source's columns once per call instead
  of on every widening round (#319).
* ``graphed.head`` reads at least 32 entries in its first round, staying within each source's first
  partition until that partition runs short (#319).

A second run skips the projection replay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* A second run of the same analysis skips the projection replay when ``GRAPHED_PROJECTION_CACHE``
  names a directory: ``graphed.awkward.project_buffers_many`` keeps its answer there under a key of
  the outputs' recorded graph, the forms of their sources and Externals, the behaviors, the
  installed distributions and the contents of every loaded source file no distribution's
  ``RECORD`` lists, so any change to those replays. A REPL or notebook keeps nothing; an unreadable
  or corrupt entry replays; entries are plain JSON written whole. A ``StageError`` raised on a
  column the read left out names ``GRAPHED_PROJECTION_CACHE`` (#345).

Resuming survives an edit that changes nothing computed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* Editing a comment no longer re-runs every task of a ``run_resumable`` run: a rebuilt plan whose
  process differs only in the source lines it ships reuses every journaled task. Each task is
  journaled and dead-lettered under the key ``resumable`` gives it, under its own salt, instead of
  ``DurablePlan.task_id``. ``DurablePlan.task_id`` is unchanged. Journals written by earlier
  versions are not reused: the first resume after upgrading recomputes every task once. A plan
  ``resumable`` refuses (an already-resumable process, ``services`` whose process does not declare
  ``checkpointable``, a process or ``codec`` that cannot be keyed) is refused with ``TypeError``
  before any store I/O (#338).
* Editing a comment no longer recomputes every block of a ``run_shuffle_resumable`` join or shuffle:
  a rebuilt plan whose stages differ only in the source lines they ship (or another zlib build)
  reuses every block. Each block is journaled under the key ``resumable`` gives it, under its own
  salt. Journals written by earlier versions are not reused: the first resume after upgrading
  recomputes every block once. It now refuses, with ``TypeError`` before any store I/O, a plan whose
  stages ``resumable`` refuses to key (#339).
* A value built with ``ak.concatenate`` now hashes and writes as the same bytes in every process, so
  checkpoints, resumable task keys, replay-input captures, bundle datasets, shuffle blocks and a
  varied write's record types match from one run to the next. ``ak.concatenate`` returns an array's
  parameters in ``PYTHONHASHSEED`` order (scikit-hep/awkward#4570 proposes the fix upstream), and
  each of these encoders now writes form parameters in key order (#238).
* Checkpoint and resume now work with a store on xrootd: ``run_resumable`` and ``resumable``
  into a ``root://`` store write, reuse and read back every task and dead letter. A blob counts as
  missing only once a listing confirms it, since fsspec-xrootd reports a missing path as a plain
  ``OSError``; where ``pipe_file`` is missing, a blob or record is written under ``.tmp/`` and
  renamed into place, so a reader never sees it half written; reads pass the ``start``/``end``
  fsspec-xrootd requires (#350).

``reduce`` gets one value per output it was asked for
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* ``aggregate_plan``'s ``reduce`` (and ``join_plan``'s, and so a collated plan's) receives one
  value per output passed, in the order passed, at every ``opt_level``. Outputs that compile to one
  node, such as the same Array twice or ``x + y`` beside ``y + x``, are evaluated once and the
  value repeated; before, ``reduce`` got one value for them and could not tell which positions
  merged (#228). ``CompiledGraph.requested`` holds the asked-for outputs' ids in order, and a
  hook that reads values by position reads them at an output's first index there.
  graphed-histogram before 0.0.9 reads fills at compiled positions: where outputs merge, its
  plans now raise, naming the upgrade, instead of reading the wrong fills. Use
  ``graphed-histogram>=0.0.9`` with this release.

Event contexts
~~~~~~~~~~~~~~
* An event context takes item assignment: ``events["sel_jets"] = jets`` adds a collection and
  ``events["Muon"] = events.Muon[mask]`` replaces one, with an array or a ``Varied`` computed from
  that context, which keeps its universes. ``gak.with_field(events, value, name)`` returns a new
  context carrying it. A value from another Session or another context, or carrying a family the
  context has not registered, is refused with the spelling that works, and any other ``gak``
  function handed a context raises ``GraphedTypeError`` instead of ``AttributeError: _site``
  (#221).
* A field list read through an event context, ``events[["Jet", "MET"]]``, reads the collections
  the context holds: a ``graphed.vary(..., collections=...)`` shift is varied in its universes
  instead of silently nominal, and an assigned name is found (#222).
* ``events[name, field] = value`` (or a longer field path) on an event context assigns collection
  ``name`` with that field replaced, as ``events[name] = gak.with_field(events[name], value,
  field)`` does, instead of refusing; plain and varied values work alike (#229).
* ``x[field] = varied`` on an unvaried deferred array makes ``x`` the container of universes, as
  ``x = gak.with_field(x, varied, field)`` does, instead of refusing; a field path works the same.
  Only ``x`` changes: a ``Varied`` or event context built from it keeps its own proxy, for a plain
  value too, which used to move them (#227).
* ``graphed.nominal``, ``graphed.universe`` and ``graphed.member_of`` on a ``Varied`` return a
  proxy of its member, not the member object itself, so assigning a field into the universe they
  return (``n = graphed.nominal(v); n["f"] = x``) no longer changes the container (#231). Two
  reads of one universe are two objects of one node: compare them by ``.node_id``, not ``is``.
  ``Varied.apply`` hands its function the same kind of proxy.
* An event context's ``fields``, ``dir()`` and ``gak.fields`` list the names assigned on it, after
  the record's own fields and in assignment order, a replaced name keeping its place, as awkward
  lists them; derived, projected, varied and ``with_field`` contexts do the same (#237).
* A call fanned out over ``Varied`` operands keeps their event context wherever the operands sit:
  ``ak.zip({"pt": jets.pt, "eta": jets.eta})`` over varied fields can be assigned back into the
  events (``events["sel"] = ...``), as its labels and tags already followed the nested operands
  (#264).
* ``graphed.systematics.weight(ctx)`` returns a proxy of the registry's ambient weight, so
  assigning a field into it, or into one of its universes, no longer changes what later reads
  return (#299). An event context's ``universe``/``nominal`` stays one projected context: a
  collection assigned into it is seen by later reads of that universe and by nothing else, now
  stated in ``universe``'s docstring.

Models and corrections
~~~~~~~~~~~~~~~~~~~~~~
* A JAX payload's content hash no longer depends on Python function names, the exported one's or a
  nested ``jax.jit`` function's: the same computation exported from a renamed function or a lambda
  is one payload (#225). JAX content hashes change with this release, so a saved plan with a JAX
  ``External`` recorded by an earlier graphed fails a bundle export's payload-integrity check;
  record it again.
* An XGBoost booster that stores feature names evaluates inside a graph, as it
  predicts eagerly, instead of failing with "data did not contain feature names" (#232).
* An XGBoost call whose feature count differs from the model's raises ``PreserveError``;
  too few columns used to predict silently, reading the absent ones as missing (#232).
* An XGBoost or JAX External on a partition with zero rows gives zero rows of the model's output
  type instead of failing: XGBoost predicted shape ``(0, 0)`` for an empty matrix, and a
  ``jax.export`` batch dimension refuses zero rows, so JAX answers from the export's output shape
  (#241).
* A model External whose model returns several outputs gives its first output, one value per
  event, in the JAX, PyTorch and TensorFlow plugins, as ONNX already did. Before, JAX and
  TensorFlow stacked the outputs into a leading axis (one row per output instead of per event)
  and PyTorch raised ``AttributeError``. An output that is a dict, or whose first output is
  itself a tuple, raises ``PreserveError`` naming it, instead of a numpy conversion error (#244).
* A PyTorch model whose output or weights are bfloat16 or float8 runs; numpy has neither dtype, so
  the output is cast to float64 before conversion and the content hash reads the weights' raw
  bytes (unchanged for every other dtype) (#246).

* A type declared downstream of ``gak.apply_correction`` or a model External no longer refuses the
  executed value over a leaf parameter such as NanoAOD's ``typename``: the recorded type carries
  none of an input's leaf parameters, matching the value computed. List-level parameters every input
  shares are kept, as the value keeps them (#248).
* A PyTorch model whose weights are bfloat16 or float8 gets its inputs in their own dtype, not
  rounded to the weights' dtype: numpy has neither, and such a model upcasts inside ``forward``.
  A weight dtype numpy has is still the input dtype, as TorchScript needs. ``params={"input_dtype":
  "<torch dtype>"}`` names the input dtype outright, and is part of the node. A bfloat16 or float8
  model whose ``forward`` takes its weights' dtype as is now raises torch's dtype mismatch until
  it declares ``input_dtype`` (#252).
* A preserve plugin's ``record_external`` with no ``output_type=``, ``output_dtype`` or stated
  shape records the type of one ``evaluate`` on length-zero inputs, as an undeclared
  ``graphed.apply`` does, and checks every value against it; before, it recorded the first input's
  type and checked nothing. Where ``evaluate`` cannot run on no rows, or gives no array of a known
  type there, the call warns at your line, ``could not infer the type of the '<kind>' plugin
  (...); pass output_type=``, and keeps the first input's type unchecked. A plugin whose value
  is no array, such as the histogram plugin, sets ``ExternalPlugin(array_value=False)`` and is
  neither inferred nor warned about (#253).
* Two Externals with one payload and the same params, recorded on inputs of different shapes (a
  correction on flattened and on jagged jets), no longer raise ``OutputTypeError``: each checks its
  value against its own type claim. A plan ships their shared payload once (#308).
* A correction evaluated by correctionlib main (after cms-nanoAOD/correctionlib#357) is no longer
  refused with ``OutputTypeError``: its recorded type is the one the installed correctionlib gives
  its inputs, found by calling the correction plugin on their typetracers. A ``systematic=`` call on
  an option-typed input is no longer refused either. A correction over inputs it cannot take (a
  string array), or whose value's type depends on the inputs' length (a jagged ``systematic=``
  input, an ``(n, 1)`` array beside an ``(n,)`` one), is refused at the recording line rather than
  when it runs. A plugin's ``value_form`` states its value's type this way (#310).
* A correction call's constant whose kind its input's declared type rejects (an ``int`` or
  ``bool`` for a ``real`` input, a ``float`` for an ``int``, anything but a ``str`` for a
  ``string``, including a ``systematic=`` call on a correction whose first input is not a
  string) is refused with ``GraphedTypeError`` at the recording line, as correctionlib refuses
  it; it used to fail when the node ran (#311).
* An array from another backend, such as ``graphed.numpy``, passed to ``gak.apply_correction``,
  ``onnx_inference``, ``unzip``, ``fields``, ``to_parquet``, or any ``gak`` function along a
  negative axis (``sort``, ``sum(axis=-1)``) is now refused with a ``GraphedTypeError`` at the
  user's line naming the awkward backend, instead of an internal ``AttributeError`` (#354).
* A string constant that starts with ``$``, such as a correctionlib category key, can now be
  passed through a call template: ``"$$up"`` is the constant ``"$up"``, and an unescaped
  ``"$up"`` is refused at the user's line naming the escape instead of failing with ``invalid
  literal for int()``. A keyword input to ``gak.apply_correction`` passes it as written
  (``syst="$up"``). A slot is ``$`` then decimal digits, so ``"$1_0"`` or ``"$ 1"`` no longer
  select an input. Recorded plans are unchanged (#355).
* A ``gak.onnx_inference`` call with ``kwargs=`` now runs on every backend: replay feeds the
  keyword entries as the model's named inputs, so it no longer fails out of process with "this
  plugin's callee does not take keyword arguments". A keyword that names no model input, or an
  input fed both positionally and by keyword, is refused at the user's line. Recorded plans are
  unchanged (#357).
* A model or correction call whose ``args=``/``kwargs=`` template the plugin cannot replay is now
  refused at the user's line when it is recorded, instead of recording and failing when the plan
  runs out of process: keyword feeds, constants or positional inputs to Triton; keyword feeds,
  constants, named feeds or more than one matrix to XGBoost; constants or named feeds to
  TensorFlow, PyTorch and JAX; a Keras call with keywords alone; constants or more positional
  entries than the model has inputs to ONNX; and any template on a histogram fill, which ignored
  it. Each ``ExternalPlugin`` states the templates it takes as ``template=TemplateRules(...)``,
  which replay and recording both read. Accepted plans record unchanged (#358).

A function awkward cannot trace needs no ``output_type=``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.apply``/``map`` no longer needs ``output_type=`` for a function the typetracer cannot
  trace (numpy on ``ak.to_numpy``, a numba kernel, a model): its type comes from one call on
  length-zero arrays of its inputs' forms. A function that fails on empty input, or returns an
  ``unknown``-typed empty result, still warns, and the warning names both failures (#245).

An inferred type is checked like a declared one
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* A value whose type differs from the inferred one raises ``StageError`` (cause
  ``OutputTypeError``) at the recording line, a function that reduces to a scalar included. Before, a wrongly inferred type passed silently and
  mislabelled everything downstream. A type that depends on the data, such as a dtype that widens
  with content, is one such case: declare it with ``output_type=`` (#245).

A complex output is refused, not truncated
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* A model External whose output is complex, from any plugin, or a PyTorch output with no float64
  cast (quantized, bit or sub-byte), raises ``PreserveError`` naming its dtype, as does a PyTorch
  model with a quantized weight, whose raw bytes omit its scale. A complex output used to be cast
  to float64, silently dropping the imaginary part, with only a numpy ``ComplexWarning`` (#246).

A model External records the row shape its payload states
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* A built-in model External (ONNX, XGBoost, JAX, TensorFlow, PyTorch, Triton, and
  ``gak.onnx_inference``) records one ``float64`` value per event, with no option, or
  ``k * float64`` when the model's output is ``k`` wide. It used to record its inputs'
  structure, so an option-typed input recorded ``?float64``, and a multi-class or multi-output
  model recorded ``float64`` (#250).
* The width comes from what the content hash already parses. For XGBoost that is the objective
  and ``num_class`` or ``num_target``; for ONNX, the first output's static dims; for JAX, the
  export's first output aval; for TensorFlow, a single-output model's ``output_shape``. Record
  time is unchanged. A model whose payload states no width (PyTorch, Triton, a symbolic ONNX
  dim) records one value per event and checks only its leaves' dtype, as before.

A built-in plugin's value is checked against its whole recorded type
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* When a model states its width, a value that disagrees with the recorded type raises
  ``StageError`` (cause ``OutputTypeError``) at the recording line. So do a correction's value
  and a caller's ``form=`` in ``Session.record_external``. Before, only the leaf dtype was
  checked, and a wrong structure passed silently. A user plugin's ``output_dtype`` is still a
  leaf check, and a plugin that declares neither stays unchecked (#250).

XGBoost UBJSON models and model paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The XGBoost plugin takes a UBJSON model (``Booster.save_model("m.ubj")``, the default of
``Booster.save_raw``) as well as JSON and gzipped JSON. A booster saved as ``.ubj`` and as
``.json`` has the same content hash: a UBJSON float32 reads as the shortest decimal that
round-trips it, which is what XGBoost's JSON writer prints. A payload in none of the three
formats is refused by name. ``record_external`` takes a model file path as the payload as well as
its bytes. A path is read once per (path, mtime, size) and records the same node as its bytes,
as the gak ONNX and correction builders already do.

ak.* on deferred arrays takes awkward's keywords at their defaults
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Every ``gak`` function, and the ``ak.*`` call that dispatches to it, now takes each defaulted
  keyword of its ``ak`` function that it lacked, at ak's default: ``behavior=None``,
  ``attrs=None``, ``highlevel=True``, and others such as ``ak.zip``'s ``right_broadcast`` and
  ``ak.where``'s ``mergebool``. Code that forwards them, like ``vector.zip``, now runs deferred. A
  non-default value raises ``GraphedTypeError`` naming the keyword, where it used to raise
  ``TypeError`` (#256).
* A ``behavior=`` mapping is accepted when the session already applies every entry, from the
  backend's ``AwkwardBackend(behavior=...)`` or from awkward's registry. Otherwise it is refused
  with what to do: register it with awkward (``vector.register_awkward()``) or pass it to
  ``AwkwardBackend``. The backend, not the call, owns behavior.

PyTorch input layout
~~~~~~~~~~~~~~~~~~~~

The PyTorch plugin takes ``params={"order": "F"}`` to feed the model a column-major input matrix,
the strides a pandas-fed ``torch.FloatTensor(df.to_numpy())`` has. torch keeps numpy's strides and
its matrix multiply rounds by layout, so this reproduces such an evaluation bit for bit. The order
is a recorded param, so the two layouts are two nodes; the row-major default (no ``order``) is
unchanged.

An event context can be masked, and ``.mask[...]`` works on deferred arrays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``ak.mask(events, condition)``, ``gak.mask(events, condition)`` and
  ``events.mask[condition]`` return a context with the same rows and registrations. Each of its
  reads comes back masked, as ``ak.mask`` on the event record gives it. Item assignment,
  filtering, ``graphed.vary`` and writes keep working on it. A ``Varied`` condition masks each
  universe by its own condition (#259).
* ``x.mask[condition]`` on a deferred array (or a container of universes) is
  ``ak.mask(x, condition)``, as on an awkward array. A record field named ``mask`` stays a field,
  on an array and on a context.

A per-chunk function may return a string or bytes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.apply``/``map`` whose function returns a Python ``str`` or ``bytes`` per chunk (a JSON
  summary for ``PartWrite`` metadata, say) is typed as a scalar string or bytes, inferred from its
  length-zero call or declared as ``output_type="scalar string"``/``"scalar bytes"``. Any
  ``"scalar <type>"`` declaration names a primitive dtype, string or bytes (#260).
* An input of a regular dimension whose size is unknown at record time gets no length-zero call,
  since a size-0 stand-in would infer the wrong size; the warning says so (#260).

A scalar among a gak function's array operands broadcasts as in awkward
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``ak.zip``, ``ak.cartesian``, ``ak.broadcast_arrays`` and ``ak.concatenate`` (inner axis) take a
  Python or numpy scalar in any operand position, as ``ak.where`` and ``ak.with_field`` already
  did: ``ak.zip({"px": px, "mass": 0})`` gives the type eager awkward gives. Before, they raised
  ``AttributeError``. ``ak.concatenate`` along the row axis, and ``ak.corr``/``covar``/
  ``linear_fit``/``mask`` (which awkward refuses a scalar), raise ``GraphedTypeError`` naming the
  operand (#262).

Arithmetic on records matches eager awkward to the last bit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* A plan's value of a binary op over a named record or list, such as vector's ``a + b``, now equals
  eager awkward to the last bit: the op is recorded with an ``ordered`` param, so the optimizer no
  longer swaps its operands or merges it with ``b + a``, whose behavior overload need not be bitwise
  commutative. Numeric twins still merge. A backend says which ops these are through an optional
  ``ordered_operands(op, inputs)`` (#263).

A deferred awkward array answers ``.layout``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``a.layout`` is the typetracer layout of the recorded type, as dask-awkward answers it, so
  ``vector.awk(vector.zip({...}))`` on deferred fields works and materializes as eager does. Every
  value read off the layout (``len``, ``to_list``, ``np.asarray``, iteration, a leaf element) raises
  or gives awkward's unknown marker. A ``Varied`` answers the layout its universes share and
  refuses by name when their forms differ (#267).

An ``output_type`` may name a regular size unknown at record time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.apply``/``map`` accept the type ``gak.to_regular`` records, ``## * float64``, as an
  ``output_type``, as a type object or a string. The unknown size fits each chunk's own size;
  everything else in the declaration is still compared, and a known size stays strict (#270).
* awkward also prints an unknown *length* as ``##``, so ``output_type=x.typestr`` now declares an
  extra regular dimension; pass ``x.type.content`` instead (#270).

A value cut by a context's mask is in that context's rows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``events[cut]["name"] = f(x[cut])``, where ``x`` and the row mask ``cut`` are read through
  ``events``, assigns the value as it is instead of cutting it a second time: in either order of
  the two cuts, for a ``Varied`` value or mask, and under a second cut on top (#280).
* A 1-d mask is taken as a row mask only for that assignment, so a mask over a flattened array
  changes nothing else. A value cut by a different mask is re-indexed by the context's mask, as
  before.
* ``events[cut]`` derived again after an assignment on ``events`` holds the same rows as the
  first ``events[cut]``, so values read through either combine.
* A derived context records a collection's cut only when that collection is read.

Other changes
~~~~~~~~~~~~~
* The README opens with a quick look: a ROOT file in through ``uproot.graphed``, a filled
  ``hist.Hist`` out of ``graphed.materialize(h)``. It needs uproot 5.7.7, hist 2.12 and
  graphed-histogram 0.0.8 or later (#217).
* ``graphed.apply(fn, x, output_type=...)`` with a lambda or closure ``fn`` runs on a process
  pool; the declared-type check no longer stops ``fn`` from being shipped by value (#218).
* ``str()``, ``print()``, ``"%s" %`` and f-strings or ``format()`` without a spec describe a
  deferred value (an array, a whole-array reduction such as ``gak.sum(x)``, a single record such
  as ``events[0]``, or a ``Varied`` of them) as its ``repr()`` does. A format spec
  (``f"{x:.3f}"``, ``format(x, "d")``) asks for the calculated value and raises
  ``DeferredTypeError`` at the user's line, as ``float()`` and ``"%f" %`` do; on an array it used
  to raise a plain ``TypeError`` (#219, #313).
* ``graphed.materialize`` no longer returns wrong rows past the first partition for an op whose
  operands pair chunk by chunk (a coffea cross-reference): it evaluates such an op partition by
  partition. A backend declares these ops with ``rows_unaligned(op, params)``, replacing
  ``AwkwardBackend.unaligned_ops``, so it can exempt one behavior method (a coffea cross-reference's
  ``_apply_global_index``) rather than every ``method`` op. An ``entries=`` or ``head()`` sample
  spanning partitions refuses such an op, and so does ``materialize`` when it sits downstream of a
  reduction, exchange or join, where it returned a wrong whole-dataset value (#233).
* A declared ``output_type=`` that lists parameters or record fields in another order than the value
  no longer fails the run-time check: types are compared as awkward compares them, not by the
  printed string, and every parameter still counts (#236).
* ``x["a", "b"]`` on a deferred awkward array, a ``Varied`` or an event context reads the nested
  field ``x["a"]["b"]``, as awkward does. A tuple key's field names select fields and its other
  members slice: ``x[:, "a"]`` and ``x["a", :, 0]`` equal eager awkward, while a member that
  consumes the partitioned axis (``x["a", 0]``) keeps the existing axis-0 refusal. A field list
  followed by a field name (``x[["a", "d"], "b"]``) is refused by name (#257).
* ``graphed.apply(fn, ..., partition=True)`` and ``Array.map(fn, partition=True)`` call ``fn`` with
  ``partition=``, the ``Partition`` (``uri``, ``tree``, resolved entry range) of the chunk each
  task runs on, on every runner, so a per-file constant can be read from the file's path. The
  request is part of the node's identity. It needs ``output_type=``; inputs read from several
  sources, or past a repartition, a join or a whole-dataset reduction, are refused at the call,
  and a whole-source ``materialize()`` refuses one at the recording line, while
  ``materialize(partition=)`` and ``graphed.debug.run``/``replay`` hand it the partition (#285).
* ``graphed.head``, ``graphed.materialize(entries=)`` and ``graphed.debug.trace`` hand a
  ``partition=True`` function the partition they read: the first partition, cut to the entries
  read. They used to give it none, so anything downstream of such a function raised. First
  entries that span several partitions are refused, as they are for an op that pairs its operands
  chunk by chunk (#306).
* ``gak.nan_to_num(x, nan=-0.0)`` (and ``np.nan_to_num`` on a deferred awkward array) fills NaNs with
  ``-0.0`` as ``ak.nan_to_num`` does; the negative zero was dropped as the default and filled
  ``+0.0`` (#342).

Also in this release: the frozen m26 JAX content-hash test builds its control from a function
defined on other source lines, since jax 0.12.1 serializes a plain re-export to the same bytes
and failed the control on every pull request (#224).

0.0.11
------

An uncaught StageError reads on its own
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* The ``format_traceback`` view is now an exception note on every ``StageError``, so an uncaught
  error ends with your source line and ``-->``, on every runner, after a process boundary too.
* ``input_forms`` holds type strings (``50000 * float32``) on the plan path, not class names.
* A failing ``.map(fn, name="calib")`` reports ``op`` as ``map 'calib'`` on the plan path and in
  ``graphed.debug.run``, ``trace`` and ``replay``, which said ``external``.
* ``StageError.raised_at`` and the view name the line that raised inside your function.
* ``StageError.partition`` on the plan path, before any join or repartition, is a readable label
  from the new ``graphed.core.chunk_label``, with a blind partition's real entries where the source
  can count them (an optional ``num_entries(partition)`` on a ``PartitionedSource``) and its size
  otherwise. After one it names the destination, ``dest N``.
* A failure in ``graphed.materialize(x, partition=)``, ``graphed.debug.run(..., partition=)`` or
  ``graphed.debug.replay(plan, key).steps()`` names the chunk as the plan's task does.
* New ``graphed.WorkerLostError``, a ``StageError`` for a worker that died, with no source frame.

Inspecting a recording
~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.read_columns(x)`` takes one array or a list and returns ``{source_name: columns}``,
  across several sources; ``columns`` is ``None`` where every column is read. The two-argument
  ``read_columns(arrays, source_nid)`` now ignores an array that never reaches that source, which
  used to widen the answer to ``None``.
* ``graphed.explain`` covers systematics only, so it is now ``graphed.explain_variations``.
  ``graphed.explain`` still works and raises a ``DeprecationWarning``.
* A misspelled attribute says what is missing and offers a close name:
  ``no field named 'ptt' in Muon (did you mean 'pt'?)``, from ``ev.Muon.ptt`` and ``ev["ptt"]``
  alike (#177). Reading ``.form`` points at ``.typestr``.
  A coffea collection now gives this message rather than a bare ``AttributeError: ptt``.

Arrays say what they are
~~~~~~~~~~~~~~~~~~~~~~~~

* A deferred array's repr shows its type and the sources it reads,
  ``graphed.Array<## * var * float64, from 'Events'>``, cut at 120 characters of type text.
* ``dir(array)`` lists its fields and its behavior's properties and methods, so they tab-complete.
  A backend joins by defining ``attribute_names(form)``.
* ``repr(session)`` shows its node and source counts and its backend.
* A record (``events[0]``) answers ``.fields``, ``.typestr`` and the rest of awkward's introspection
  as an array does, instead of recording them as field reads.

A flat systematic is a number
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.vary(1.0, "lumi", up=1.025, down=0.975)`` returns a factor to multiply into a weight,
  in place of a ``gak.ones_like`` dummy. It holds no Session, and adds its own universes with no
  joints: ``nominal, lumi_up, lumi_down`` (#180).
* The ``would fan out`` guard names the families that multiplied, the factor idiom and
  ``composes_as_union=True``. A number member on an array target points at the factor.

``run_resumable`` takes what ``resumable`` takes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``run_resumable``, ``run_shuffle_resumable`` and ``resumable`` each accept a directory as a ``str``
or an ``os.PathLike``, an fsspec URL with ``storage_options=``, or a ``Store`` or ``FsspecStore``.
Anything else raises a ``TypeError`` naming ``Store`` (#182).

A smaller top level
~~~~~~~~~~~~~~~~~~~

* ``graphed.__all__`` now lists the user verbs only. The verbs that read a variation back
  (``labels``, ``universe``, ``nominal``, ``weight``, ``points``, ``variations``,
  ``explain_variations``, ``Kind``, …) live in ``graphed.systematics``; the provenance toggles
  (``set_enabled``, ``is_enabled``, ``capture``, ``Provenance``) in ``graphed.provenance``; the
  projection types in ``graphed.projection``; ``Backend``, ``Form`` and ``ParamValue`` in
  ``graphed.backend``. The old top-level names still work and raise a ``DeprecationWarning``
  naming the new path.
* ``dir()`` of ``graphed``, ``graphed.numpy``, ``graphed.core``, ``graphed.awkward``,
  ``graphed.debug`` and ``graphed.checkpoint`` lists their public names only.
* ``graphed.new_session()`` returns the Session it installs (``None`` when it clears the default).

Docstrings for users
~~~~~~~~~~~~~~~~~~~~

* Public docstrings no longer cite internal plan, milestone or requirement ids, and the main entry
  points (``Session``, ``materialize``, ``aggregate_plan``, ``vary``, ``join``, ``from_parquet``,
  ``graphed.debug.run``, …) carry a runnable example.
* ``graphed.vary(array, ..., collections=...)`` on an Array now says to wrap the read in
  ``gnano.events``.

A shorter first analysis
~~~~~~~~~~~~~~~~~~~~~~~~

* The README, the docs landing page and the quickstart lead with the default Session and
  ``graphed.materialize``; ``compile_ir``/``evaluate_ir`` move to an advanced section. The
  awkward design page no longer says ``uproot.graphed`` is unreleased (it needs uproot 5.7.7) or
  that ``ak.*`` calls on a deferred array are unsupported.
* ``gak.mean``, ``gak.std``, ``gak.var`` and ``gak.moment`` refuse an array in awkward's
  positional weight slot with the keyword spelling:
  ``gak.mean takes weight by keyword: gak.mean(x, axis=1, weight=w)``.

Small samples, and one evaluation path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.head(x, n)`` returns the first ``n`` rows of ``x``, reading the used columns of the
  first entries and widening until ``n`` rows survive its cuts, on any partitioned or in-memory
  source. Rows downstream of a reduction still read the whole dataset, as they depend on it.
* ``graphed.materialize(x, entries=N)`` evaluates over each source's first ``N`` input events, and
  ``graphed.materialize(x, partition=plan.tasks[3].partition)`` over one chunk, as a task runs it.
* ``Session.materialize`` now is ``graphed.materialize``: it reads only the used columns, as
  ``gak.head``, ``gak.sample`` and ``gak.to_list`` then do, and **a failing operation raises a
  ``StageError``** at the recording line in place of the bare backend error. Code catching the
  original type around it needs ``StageError`` and its ``cause_type``; an External's
  ``OutputTypeError`` arrives this way too. ``pack_key``'s overflow is also a ``ValueError``:
  ``graphed.errors.PackKeyError`` is both.
* ``graphed.debug.run(partition=)`` selects a ``Partition``. It was only a label and always read the
  whole source, so a string now raises ``TypeError``; pass ``label=`` to name the data in a failure.
* ``Partition.first(n)`` caps a partition at its first ``n`` entries, resolved when it is read. A
  capped range is exact, so ``is_blind`` is false and a reader that moves blind ranges leaves it.
* A parquet partition reads only the row groups its entries lie in, not the whole file.

One rule at the deferred/eager boundary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **ak.to_list(x) on a deferred array now refuses.** It evaluated the whole dataset silently;
  call ``ak.to_list(graphed.materialize(x))``. Nothing evaluates implicitly now.
  ``gak.to_list`` still evaluates and is deprecated, with the same pointer.
* Every conversion to eager values refuses at your line and names ``graphed.materialize`` and
  ``graphed.head``: ``ak.to_numpy``, ``ak.Array``, ``np.asarray``, ``np.histogram``, ``.tolist()``,
  ``.to_list()``, ``.to_numpy()``, ``.show()``, ``float()``, ``int()``, ``len()``, ``list()``,
  and so ``plt.hist`` and an eager ``hist.Hist.fill``. ``bool(x)`` keeps its ``where`` advice.
* ``len()``, ``float()``, ``int()``, ``iter()`` and an eager operand raise
  ``graphed.errors.DeferredTypeError``, which is a ``GraphedTypeError`` and a ``TypeError``.
* ``ak.<fn>`` with no deferred form now raises ``GraphedTypeError`` at your line in place of a bare
  ``GraphedError``.
* Combining a deferred array with an eager array or list (``x * np.ones(n)``) names
  ``from_awkward`` and ``graphed.materialize``. Numpy scalars stay operands.
* ``x.compute()`` says to use ``graphed.materialize``. A real field named ``compute`` still reads.
* An attribute of a whole-array scalar (``gak.sum(x, axis=None).shape``) raises at your line. It
  recorded a field of the tracer, and ``.nplike`` then failed at run time.

Replay any plan, and find the cut that emptied your data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.debug.replay(plan, task)`` needs no outputs: it steps through the operations the plan
  runs, each at your line, for an ``aggregate_plan``, ``gh.plan`` or ``Histogram.plan`` plan, in any
  interpreter. Passing the plan's outputs still replays your ops as written. Its second parameter is
  now named ``task``, not ``key``.
* ``graphed.debug.trace(x, entries=N)`` prints one row per recorded line, with the rows going in
  and out of it, and marks the first line that empties the data.
* A task that failed because its rows did not line up now fails the same way in ``replay`` and
  ``gd.run(partition=)``, which broadcast them and returned a value.
* A plan with a ``repartition`` or a positional join now replays, where its exchange or join step
  raised, and ``reproduce`` runs them in a bundle the same way.

``gak.apply_correction`` takes keywords and checks the payload as you record
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``gak.apply_correction(cset, "jet_sf", syst="nominal", pt=jets.pt, eta=jets.eta)`` maps keywords
onto the correction's named inputs and records the same node as ``args=["nominal", "$0", "$1"]``.
A name the set does not hold, listing the names it does, and inputs the correction does not take
raise ``GraphedTypeError`` at that line; they used to surface as a ``StageError`` after data was
read. ``evaluator`` is optional, and ``payload`` and ``name`` are positional-only, so an input may
carry either name. A path payload is read once, not on every call, so nodes share one copy of a
correction set or ONNX model. The older ``evaluator``-only recording is unchanged (#170).

``record_external`` with the correctionlib plugin refuses the same mistakes at its recording line.
``ExternalPlugin.check_params`` now receives ``(params, payload, n_inputs)``, so a custom plugin's
hook must take all three. A call that would record an input and never read it now raises: a call
template (``args=``, ``kwargs=``) that leaves an input unread, from ``record_external``,
``gak.apply_correction`` and ``gak.onnx_inference`` alike, and a legacy correctionlib
``systematic=`` or ONNX call without a template given more than one input. A malformed template
raises at the recording line too, and an input from another Session is reported before any of
these (#181).

Two datasets in one Session no longer pair their rows by accident
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An elementwise op over two reads of different data ran and paired unrelated events, and a one-event
source broadcast over the other (#193). It now raises ``graphed.errors.SourceRowsError``, a located
``GraphedTypeError`` that is also a ``TypeError``, at the line that wrote it, naming both sources.
A fill, a mask, a weight and an External refuse the same way, as does appending two sources in
different orders on either side of an op. Scalars such as ``gak.sum(tt.w)`` and ``np.histogram``
counts still combine across sources, ``gak.concatenate`` along the rows still appends,
``gak.cartesian`` along the rows still crosses, ``np.isin`` and ``np.searchsorted`` still read the
other source as a set, and in-memory arrays still pair as numpy arrays do.

To say how two sources match:

* ``graphed.join(a, b, on=["run", "luminosityBlock", "event"])`` matches by key. A key field may
  now exceed 2\ :sup:`20`; ``graphed.shuffle.pack_key`` called directly still refuses it.
* ``graphed.join(a, b, how="positional")`` is new: row i pairs with row i, for friend trees holding
  the same events in the same order with no key column. ``join_plan`` runs it a block at a time, so
  both sides need the same number of partitions; a differing row count is refused when it runs.
  ``on=`` is now optional on ``graphed.join`` and ``gak.join``.

A join reads each side whole unless you select fields first, as in ``graphed.join(a[["x"]],
b[["y"]], how="positional")``.

``graphed.aggregate_plan``, and so ``h.plan()`` and ``gh.plan()``, now run over a join, keyed or
positional, with several outputs. The plan is the join's, stage by stage, so it runs on
``SequentialRunner`` and ``SubmitRunner``, and takes no ``partitions=``, ``store=``, ``writes=``,
``read_by=`` or ``opt_level=0``; it cannot be collated. ``graphed.join_plan`` takes several outputs
with ``reduce``, ``combine`` and ``empty``. A keyed join of one source, which ran per chunk and lost
its matches across chunks, is refused by every partitioned plan and write. ``aggregate_plan`` is
annotated ``Plan[Any] | DurablePlanV2``: code that reads ``plan.tasks`` or ``plan.process`` narrows
with ``isinstance(plan, graphed.core.Plan)``. ``graphed.debug.replay`` and
``graphed.raise_on_floating_point`` refuse a join's plan.

``SequentialRunner`` stands in for the pooled runners
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``with SequentialRunner() as runner:`` works, and it gains ``submit``, ``close`` and
``max_in_flight``, so swapping a runner to debug changes only the line that builds it; the pool's
sizing arguments do not carry over. ``submit`` runs the plan before it returns a finished
``concurrent.futures.Future``, which holds the result or the failure, so a paused ``control`` blocks
the call and a cancel sent after it lands on the next run.

Chunking by events
~~~~~~~~~~~~~~~~~~

* ``aggregate_plan(events_per_task=N)`` cuts each file into tasks of ``N`` entries, on any source
  with ``num_entries(partition)`` and on any that reports concrete ranges. A source that cannot
  count refuses it; passing ``steps_per_file=`` or ``partitions=`` too is a ``TypeError``. A
  blind source opens each file on the driver to count it.

A run can go on past bad chunks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``runner.run(plan, skip_failed=10)`` gives up only after 10 failed chunks: ``res.value`` merges
  the chunks that succeeded, ``res.failed`` lists the rest as JSON-ready ``FailedChunk`` records
  holding the checkpoint dead-letter descriptor, and the run warns with the count. One failure past
  the budget raises ``TooManyFailedChunksError``, which lists them.
* ``StopCondition(max_errors=N)`` is that same budget, on every runner; it used to do nothing.
* Under ``skip_failed``, each lost-worker rerun costs one from the budget, a repeat blame
  included, so dask blaming a dead worker again on a chunk already left out no longer ends the run
  with budget left. Worker losses alone past the budget raise ``TooManyFailedChunksError`` without
  one more full rerun.
* A ``skip_failed`` rerun no longer holds on to the lost worker's error, so it no longer keeps
  the failed attempt's futures alive or ships that error to the workers.

Shuffle destinations follow the reader's steps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* A shuffle or join planned without ``steps_per_file=`` now routes to as many destinations as its
  sources' own ``steps_per_file`` (the larger side's, for a join), as an explicit
  ``steps_per_file=`` did; it routed to one. Results are unchanged, but a checkpoint store from
  such a plan recomputes (#209).

Plans returned wrong values for row-axis operations, and now refuse them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**If an analysis used one of these forms in a plan, a write or a histogram fill, on 0.0.10 or
earlier, re-check its results.** Each chunk computed the operation over its own rows, with no error,
so the concatenated result differed from the same operation over the whole dataset. A single-chunk
run, and ``graphed.materialize`` of an Array, were correct.

* ``ak`` functions along the row axis: ``axis=0``, ``axis=None`` where the function takes it, and a
  negative axis that reaches the rows, so the default ``axis=-1`` on a flat column is one of these.
  That covers ``sort``, ``argsort``, ``argmin``, ``argmax``, ``local_index``, ``pad_none``,
  ``softmax``, ``firsts``, ``combinations``, ``argcombinations``, ``cartesian``, ``argcartesian``,
  ``concatenate``, ``num`` and the ``sum`` family, ``corr``, ``covar`` and ``linear_fit``.
* ``ak.run_lengths`` of a flat column, and ``ak.unflatten`` along the rows by an integer other than
  1.
* A subscript or ``filter`` with a flat integer key, ``a[i]``, which picked rows by their position
  in each chunk. A mask and a jagged integer key, such as ``x[ak.argsort(x)]``, work per row and
  are unchanged.
* numpy: ``cumsum``, ``cumprod``, ``nancumsum`` and ``nancumprod`` over axis ``None`` or 0, ``diff``
  along axis 0, ``concatenate`` with a negative axis that means axis 0, ``isin``, ``searchsorted``,
  and ``take`` at every axis.
* Arrays of different row sets in one operation, such as ``a - a[a == 4]``. A chunk holding exactly
  one such row broadcast it; a partitioned run now raises a ``StageError`` at that line.

These now record as reductions, so a plan refuses them where they feed another node or a write, as
it refuses ``x.sum()`` feeding anything. To keep the operation, evaluate over the whole dataset with
``graphed.materialize``, or use the inner-axis form when that is what was meant. Recording, plans
and checkpoint keys are unchanged for every other form, so a default-axis analysis on jagged columns
resumes as before.

As a plan's direct output a reduction still reaches your ``reduce`` once per chunk, for ``combine``
to fold: that is correct for a sum and yours to get right for anything else.

``map`` refuses a reused name and records the type its function returns
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**If an analysis gave one** ``name=`` **to two different functions on 0.0.10 or earlier, re-check its
results.** One function answered for both, with no error, even over different inputs (#143). Such a
call now raises ``GraphedError`` naming the first function and its line. The check compares what a
checkpoint key compares, so re-running a definition, as a notebook cell does, gives the same node,
while a closure that captures a different value, or a copy under another function name, is a
different function. When two functions cannot be
compared, a ``GraphedWarning`` says so and the first one answers for both. This covers ``map``,
``graphed.apply`` and ``apply_gufunc``.

On the awkward backend, ``map`` and ``graphed.apply`` without ``output_type=`` now run your function
on a typetracer at the line that records it, and record the type it returns, so
``ev.Jet_pt.map(lambda pt: ak.num(pt, axis=1))`` is ``## * int64`` and ``gak.sum`` of it with
``axis=1`` refuses there. **Your function therefore also runs as you record it,** on metadata, once
for each input type: pass ``output_type=`` to skip that. If it fails on a typetracer, or returns anything else, a
``GraphedWarning`` says so and the input's type is recorded as before. The inferred type is not part
of the node's identity. Nodes, and their checkpoint keys, are unchanged; a later operation can
record differently, or refuse, where the input's type was the wrong one to use.

The error arrow stays on a line that feeds the output
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Writing one expression twice records one node, and the arrow used to land on the first line that
wrote it, even an unused one, so deleting that line "moved" the error (#136). A failure now points
at a line that reaches the output and names the lines written before it, and any others feeding
the output: each is in ``err.user_frame.also``, and ``format_traceback`` prints ``(same expression
also written at analysis.py:6: ...)``. A line that runs again, as a re-run notebook cell does,
counts once. ``Session.provenance`` answers for the array you pass it. Recording and checkpoint keys
are unchanged, and a plan's bytes are unless a line it names repeats an expression.

A progress bar
~~~~~~~~~~~~~~

* ``graphed.debug.ProgressBar`` is a monitor that ticks once per finished task and closes when the
  run ends, however it ends: ``ProcessPoolExecutor(workers=4, monitor=ProgressBar()).run(plan)``.
  It uses ``tqdm`` when that is installed and a plain text line otherwise. A staged plan, such as
  a join's, emits no task events, so its bar shows no tasks (#185).
* ``graphed.core.MonitorBase`` has no-op defaults: subclass it and override what you need. It adds
  ``on_run_start(n_tasks)`` and ``on_run_end()``, which a runner calls on any monitor that has them.
* A monitor without ``worker_profiler_factory``, or one whose factory raises, no longer ends a run.
  The guard is the new ``graphed.core.worker_profiler_factory``; ``graphed-executors`` uses it too.

Division by zero stops a run if you ask, and a worker's warnings reach the driver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.raise_on_floating_point(plan)`` makes a division by zero, an overflow or an invalid
  value raise a ``StageError`` at the recording line, naming the chunk, on any runner. Task keys
  do not change (#190).
* A warning raised in a worker process is issued on the driver, once per message per run, naming
  the first chunk that raised it. ``warnings.catch_warnings(record=True)`` around ``run`` catches
  it. In a worker process, ``RuntimeWarning`` is now shown every time rather than once per location,
  so that a worker that outlives a run warns again on the next.
* Every plan from ``aggregate_plan`` now has a ``finalize``, and its ``combine`` is a wrapper.
* A worker keeps its warnings once its runner calls ``graphed.core.worker_warnings.enter_worker``
  with the driver's ``process_id()``. A plan unpickled in a fresh interpreter now warns there as
  usual and leaves ``warnings.showwarning`` and the filters alone (#197).

``graphed.materialize`` evaluates anything deferred
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.materialize`` now evaluates a :class:`~graphed.write.PartWrite` (to its part paths), a
  plan of any kind (to ``run(plan).value``, so ``to_parquet(..., compute=False)`` writes; a V1
  ``DurablePlan`` through the new ``DurablePlan.to_plan``), and any object whose class defines
  ``__graphed_pieces__`` returning :class:`graphed.PlanPieces`, as a deferred histogram does,
  beside Arrays and in any nesting of them. A ``Varied`` becomes ``{label: value}``; it used to
  come back unevaluated. Other items still pass through. One Session's results share one read of
  each source, of the columns they use together, and evaluate each node once unless it is
  downstream of a reduction beside a piece that is not: the pass computes everything before the
  reduction, and the rest evaluates over the concatenated chunks. ``aggregate_plan``'s new
  ``read_by=`` sets the Arrays a plan's read covers.
* A deferred result downstream of a reduction, such as a histogram of ``local_index(x, axis=0)``,
  evaluates over the whole dataset under ``graphed.materialize``, where a plan refuses it.
* ``Session.materialize`` loses ``memo=``, which only ``graphed.materialize`` used.
* A failing operation under ``graphed.materialize`` raises a ``StageError`` at the line that
  recorded it, as a plan does, instead of the bare backend error.
* ``graphed.materialize`` over several files of a source that leaves unread columns as placeholders
  (``uproot.graphed``, coffea) no longer raises ``should never have been encountered``: the
  awkward backend's ``concat`` joins what was read and keeps the unread fields, unread.

A plan says what it does, and saves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``repr(plan)`` is one line, in place of the raw IR bytes::

    Plan: 20 tasks over 1 file (dimuon.root:Events), reads 5 columns

It reads no data. A ``process`` adds to it with a ``summary()`` method, and a ``reduce`` names its
outputs with ``output_summaries()``. ``plan.save(path)`` and ``Plan.load(path)`` carry a plan to a
later session on the same install. The file is a pickle, so load only plans you trust. A graphed
version other than the one that wrote it refuses it with a clear error; the versions of other
packages are not checked. It is a transport for submitting and coming back: the durable form of an
analysis stays its IR and ``graphed.preserve``. A join's plan, a ``DurablePlanV2``, has
neither the summary nor ``save``.

Whole-dataset sums need no ``reduce``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``aggregate_plan`` takes ``reduce``, ``combine`` and ``empty`` together or not at all. Without them,
each output must be an ``axis=None`` ``sum``, ``count``, ``count_nonzero``, ``any``, ``all``, ``min``
or ``max``, and ``run(plan).value`` is its value, or a tuple for several::

    plan = graphed.aggregate_plan(gak.sum(os_mask), gak.sum(ev.MET_pt > 50))
    n_os, n_met = runner.run(plan).value

``min`` and ``max`` skip a chunk with no rows, and NaN wins as it does in ``ak.max``. A float sum's
bits are fixed by the runner family and the partition count, so a pool's can differ from
``SequentialRunner``'s in the last places. A per-event output, ``mean``, ``var``, ``std`` and any
other reduction refuse, naming the output, as do ``writes=`` without a ``reduce``.

Fixes
~~~~~

* When a function given to ``map`` without ``output_type=`` raises while its type is inferred, the
  warning names the error, so a field typo inside the function, ``could not infer the type of
  <lambda> (AttributeError: no field named 'ptt')``, shows at the recording line instead of when
  the plan runs (#199).
* Reading an awkward array no longer changes the checkpoint key of a plan that holds it. Awkward
  fills an unset ``attrs`` with ``{}`` when something reads it, which ``repr`` and ``ak.zip`` do,
  and before awkward 2.14 so did slicing, so a resume could recompute everything. An empty or
  all-transient ``attrs`` now keys as unset, and keys of arrays nothing has read do not move. A
  checkpoint written under a filled ``attrs`` recomputes once.
* ``aggregate_plan`` over two sources of one Session names them in its refusal and, when plans can
  split them, points to ``graphed.collate`` (#165).
* The checkpoint guide says ``run_resumable`` and ``run_shuffle_resumable`` keep results separate
  from ``resumable``'s, and the warning that no task was reused names that cause (#191).
* A behavior-carrying plan resumes across processes. The Session backend's behavior ships, and keys,
  in an order independent of how it was built: a behavior assembled from sets (coffea's NanoEvents)
  gave every process its own ``resumable`` and ``run_shuffle_resumable`` keys and shuffle plan
  bytes, so a restart recomputed everything. Entries that differ only in a type keep
  their relative order, which picks a ufunc overload. ``to_parquet(behavior=)`` gets the same order
  from a dict or an import reference, so a dict that does not pickle is refused at the call. A
  behavior-less Session's plan keeps its bytes and its keys.
* The key change means a checkpoint of a behavior-carrying plan written by 0.0.10 recomputes once
  on resume, after ``accept_environment=True`` accepts the upgrade; results are unchanged.
* ``resumable``, ``run_resumable`` and ``run_shuffle_resumable`` log a warning on
  ``graphed.checkpoint`` when a run reuses no task from a store that holds results for its
  partitions. Those keys differ from this run's, which was silent; another analysis of the same
  partitions in one store warns too.
* ``to_parquet(select=)`` with a record and masks over two sources raises an "exactly one source"
  ``TypeError`` at the call, instead of a bare unpack ``ValueError``.
* ``copy.deepcopy`` of a recorded ``Array``, a ``Varied``, or anything holding one works, which
  raised ``cannot pickle 'builtins.GraphStore' object``. The copy shares its Session, event
  context and recorded lines; ``copy.copy`` and ``copy.deepcopy`` of a Session or a context
  return it.
* ``graphed.debug.ProgressBar`` counts each task once when a run reruns it: a lost-worker retry or
  a ``skip_failed`` rerun no longer leaves the bar short of its total (#203). A rerun repeats a
  task's events from ``SUBMITTED`` on inside the same run, so a monitor that counts tasks counts
  ``event.key``.
* The dashboard's overall progress bar counts each task once in the current run: a lost-worker
  retry or a ``skip_failed`` rerun no longer grows its total (#207). ``NetworkMonitor`` forwards
  the run's start and end, so a new run starts the bar afresh and a finished or cancelled run shows
  nothing in flight. ``DashboardServer.snapshot()["stats"]`` still counts events; its ``inflight``
  matches the bar.

0.0.10
------

A current Session for reads with no array input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.current_session()`` returns the innermost ``with session:`` scope, else a process-wide
  default Session created on first use; ``graphed.new_session(backend)`` and
  ``graphed.set_session(s)`` replace the default, and ``graphed.set_default_backend(factory)``
  chooses the backend of defaults no caller names. Scopes follow Python's context rules; the
  default is visible from every thread.
* Every reader with no array input — ``graphed.awkward``'s ``from_awkward`` and ``from_parquet``,
  ``graphed.numpy``'s ``from_array``, ``from_record``, ``zeros``, ``ones``, ``full``, ``empty``,
  ``arange``, ``linspace``, ``from_parquet`` and ``default_rng``, and
  ``graphed.parquet.deferred_source`` — takes ``session=`` as an optional keyword and otherwise
  records into ``current_session()``. A Session on a backend the reader cannot record on is
  refused at the read. The leading positional Session still works and raises a
  ``DeprecationWarning``; pass ``session=`` instead.
* ``Session.source`` reuses a taken name's binding when the new data is the same source: the same
  object, or an equal ``source_identity()`` (or ``identity=``). A re-run ``from_parquet`` with the
  same files, columns, ``steps_per_file`` and ``open_files`` returns its node; other data under
  the name is refused, and both refusals name ``name=`` and ``graphed.new_session()``. The numpy
  creators and ``default_rng`` draws bind their content name atomically, so two threads creating
  one content no longer race into a refusal.
* A creator's or draw's content name renders array arguments exactly (dtype, shape and every
  value): ``full`` fills and ``default_rng`` parameters that ``repr`` rounded or elided alike no
  longer share one source.
* ``set_session`` refuses anything that is not a Session or ``None``, naming its type.
* Session methods lock their state, so threads may record into and compile one Session at once;
  compiling while another thread recorded raised ``dictionary changed size during iteration``.
* The cross-Session refusals of ``join``, ``gak.join``, ``apply``, ``apply_gufunc``,
  ``aggregate_plan`` and the recording guard name the ``with`` scope that records both sides in
  one Session.

Several datasets in one Session
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``aggregate_plan``, ``shuffle_plan``, ``join_plan``, the awkward and numpy ``to_parquet`` and
  the varied write count only the sources their outputs read, so one Session can record several
  datasets (a reader's ``session=``) and join them (#103).
* ``Session.source`` refuses a name reused with another form or another data object: the second
  binding was silently dropped, so ``from_awkward(s, "x", B)`` after ``from_awkward(s, "x", A)``
  evaluated ``A`` (#103).
* ``graphed.materialize(arrays)`` evaluates Arrays from any number of Sessions in this process,
  alone or nested in lists, tuples and dicts, as ``dask.compute`` takes them. It reads only the
  source columns those Arrays use, as a plan over them would. A plan over several Sessions is
  ``graphed.collate``, which ``aggregate_plan``'s refusal now names (#103).

Random draws
~~~~~~~~~~~~

* A ``default_rng`` draw is named by its whole call (sampler, shape and parameters): equal
  generators gave ``normal(3, loc=100.0)`` the name of an earlier ``normal(3)``, which silently
  returned the first draw's values (#115).

Interrupts stop a resumable run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``run_resumable`` lets a ``KeyboardInterrupt`` or ``SystemExit`` raised inside a task stop the
  run: it recorded them as dead letters and carried on with the next partition (#111).

A plan finalizes its value on the driver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``Plan.finalize`` (and ``DurablePlan.finalize`` / ``DurablePlanV2.finalize``, an ``OpSpec``)
  turns a run's value into its final form once, on the driver, after the last combine — also for
  an empty, stopped, cancelled or resumed run. ``SequentialRunner``, ``graphed.checkpoint``'s
  ``run_resumable`` and ``resumable`` apply it; ``aggregate_plan(finalize=)`` sets it and
  ``collate`` applies each plan's to its own name. A runner of its own returns
  ``graphed.core.finalize_result(plan, result)``. A durable plan without one keeps its bytes.

A plan's workers keep the Session backend's behavior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``aggregate_plan``, ``shuffle_plan``, ``join_plan`` and the awkward ``to_parquet`` build the
  workers' backend with the Session backend's behavior, shipped by value: workers built a bare
  ``AwkwardBackend()``, so a behavior method only that backend registered (a ``with_name`` record
  built in the graph) raised ``AttributeError`` in workers while it worked on the driver. Arrays
  the tasks return carry the shipped behavior back, lambdas included. A behavior cloudpickle
  cannot copy is refused with a ``TypeError`` when the plan is built. A behavior-less Session's
  plan keeps its bytes (#123).
* A behavior is pickled once per process however many plans ship it, and an op's operand that
  already carries the backend's behavior object is not wrapped again, so plan builds and runs on a
  behavior-carrying Session (coffea's NanoEvents) cost what they did before #123 (#128).
* A behavior property or method evaluated while recording runs on a new wrapper of the Session's
  stored typetracer: one that assigned into its ``self`` or attrs (coffea's ``__systematics__``)
  rewrote the stored form, so a re-read of that source or a re-recorded op returned the changed
  form (#134).

A reader's ``steps_per_file`` and ``open_files`` partition its plans
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``from_parquet(steps_per_file=, open_files=)`` (awkward and numpy) were validated and dropped.
  They are now the source's default partitioning: ``aggregate_plan``, ``shuffle_plan``,
  ``join_plan`` and the ``to_parquet`` writers split each file into the reader's
  ``steps_per_file`` unless given their own, whose default is now ``None``. Both are source params,
  so reads that differ in them record different IR. ``open_files=True`` reads each file's row
  count when the plan is built, for exact entry ranges; its default is now ``False``, the blind
  partitions every read already planned (#109).
* A file, or an in-memory write, with fewer rows than ``steps_per_file`` is split into its
  distinct non-empty entry ranges (one empty range for an empty input): equal empty ranges named
  one part, so the writers refused or overwrote them (#109).

Exceptions are named ``…Error``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* PEP 8 names: ``StoreUnavailableError``, ``EnvironmentChangedError`` (``graphed.checkpoint``),
  ``UnboundServiceError`` (``graphed.services``) and ``UnresolvedPayloadError``
  (``graphed.preserve``). The first three keep their old names as aliases.

Backend seams are public
~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.session.reader`` (the decorator that resolves a source reader's ``session=``) and
  ``graphed.array.scalar_params`` (a scalar operand's recorded value and dtype) lose their leading
  underscore, so a backend outside ``graphed`` builds on them without reaching a private name
  (#126).

Fixes
~~~~~

* ``GraphStore.reduce`` on an already-reduced store keeps every stage: two stages with the same
  number of members were merged into one and an output was dropped. Two ``External`` nodes whose
  descriptors differ only by a ``|`` in a field, or by ``preprocessing_ref="-"`` against none,
  stay apart too (#104).
* The optimized IR (``serialized_ir``, ``compile_ir``) no longer depends on the order the Session
  recorded a shared sub-expression: recording ``x > 1`` before ``(x * 2)[x > 1]`` gave other
  bytes than a fresh Session. The ``opt_level=0`` cone gets the same order. The docs now say the
  fresh-Session byte identity is for the optimized IR. ``optimize=False`` writes the whole record
  arena, so its bytes change with everything the Session holds (#105).
* A commutative op (``a + b``, ``a * b``, ``a & b``, …) takes its operands in an order fixed by
  their structure, in incremental and one-shot Sessions alike. An incremental Session no longer
  serializes ``a + b`` as ``b + a`` because another output recorded ``b + a`` first (#117).
* Those two orderings change the optimized IR bytes against 0.0.9 for some programs, so a 0.0.9
  checkpoint of such a program recomputes on resume under 0.0.10; results are unchanged
  (#105, #117).
* An error raised inside installed code (``ak.from_iter``, a histogram fill, a correction
  evaluation) names your analysis line when the interpreter reaches that code through a layered
  environment, such as ``uv run --with`` over a project venv. It named the library's line, because
  only the interpreter's own ``site-packages`` counted as installed (#127).
* The dashboard drops a profile payload that decodes to JSON but not to a count tree. It raised
  out of the server's ingest handler, closing the worker's connection, and could leave the merged
  flamegraph half-updated (#130).

The systematics internals, reorganized
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.systematics`` is split by owner, and its imports run one way: a Session's variation
  registries are one ``Session.systematics`` object, an event context's ambient weight is one
  record that ``graphed.systematics.ambient`` alone builds, and a value's context stamping lives
  in ``graphed.systematics.handles``. What ``vary``, the readers and the plans produce is
  unchanged (#113).
* ``graphed.vary`` on a Session shared between threads is atomic: a failing ``vary`` in one
  thread rolled back the registry to its own snapshot, erasing a ``vary`` another thread had
  minted meanwhile, and ``graphed.explain`` could raise while another thread minted (#113).
* ``Session.reachable_sources(node_id)`` and ``Session.recorded_op(node_id)`` answer which sources
  a node reads and what op recorded it.
* ``graphed.write.sources_read`` refuses outputs from more than one Session with a
  ``TypeError``; it answered with the first output's Session's sources alone.
* ``graphed.systematics.registration.vary`` is ``graphed.systematics.verb.vary``;
  ``graphed.vary`` and ``graphed.systematics.vary`` are unchanged. The compatibility modules
  (``graphed.vary``, ``graphed.varied``, ``graphed.accessors``, ``graphed.context`` and the rest)
  keep every public name and stop re-exporting private ones.
* Long modules and functions across ``graphed`` are split by concern, and function-level imports
  move to module level. Public names are unchanged:
  ``graphed.materialize`` now lives in ``graphed.materialization`` and the service spec in
  ``graphed.core.services``, and ``graphed`` and ``graphed.services`` re-export them (#131).

0.0.9
-----

Fixes
~~~~~

* ``gak.apply_correction`` takes ``compound=True`` to apply an entry of the set's
  ``compound_corrections``: a compound correction that shares its name with a regular one
  evaluated the regular one. The flag is part of the node's identity; a regular correction's node
  and plan bytes are unchanged. Without the flag a regular correction still wins and a
  compound-only name still falls back to ``compound_corrections`` (#96).
* ``gak.apply_correction`` with ``args=``, and an External recorded through a preserve plugin,
  record the broadcast of their array inputs' types instead of the first input's: a flat argument
  before a jagged one recorded a flat result, so ``gak.sum``/``gak.num``/``gak.flatten`` at
  ``axis=1`` on it raised ``GraphedTypeError`` (#97).
* ``PartWrite`` takes ``storage_options``, given to the fsspec filesystem its part directory is
  created on; that filesystem was built from the URL alone, so a destination needing options to
  connect (S3 with a custom endpoint, sftp) failed before its codec ran. A write without them ships
  as before, so its plan's bytes do not change (uproot5#1758).

0.0.8
-----

Field assignment on deferred awkward arrays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``AwkwardArray`` and ``AwkwardVaried`` take ak's field assignment, ``events["Photon"] = photons``
  and ``events["Photon", "pt"] = pt``, recorded as ``with_field`` and rebinding only that proxy.
  A key that is not a field name or a tuple of them raises ``GraphedTypeError``, as does assigning a
  ``Varied`` value into a plain array (rebind with ``gak.with_field`` instead) (#80).
* ``gak.with_field`` (and so field assignment) takes a scalar value, which awkward broadcasts in the
  scalar's own dtype (``np.float32(0.5)`` stays ``float32``); it raised ``AttributeError``. Any other
  value (``None``, a complex or datetime scalar, a list or concrete array) raises ``GraphedTypeError``.
  A varied ``to_parquet`` of a record holding such a field writes it (it raised ``IndexError``), with
  no delta column when the scalar is the same in every universe (#80).

Less time and memory per plan and task
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``project_buffers_many`` replays a sub-graph its outputs share once instead of once per output, so
  planning many outputs over common selections no longer costs the shared graph once per output.
  ``Session.walk`` takes a ``memo`` that walks of several outputs share (#81).
* ``gak.apply_correction`` called again with the same payload object no longer re-digests it, and
  its ``float64`` output type is parsed once per process: recording a 14 MB correction set drops
  from about 10 ms to 0.5 ms per call (#86).
* A task drops each intermediate value once the last step that reads it has run, inside a fused
  stage as well as between nodes, instead of holding every value until the task returns: a
  whole-file task's peak memory no longer grows with the length of the analysis (#90).

Fixes
~~~~~

* An op recorded or refused inside installed third-party code (``ak.from_iter``, a ``boost_histogram``
  or ``hist`` fill, a correctionlib ``evaluate``) names the analysis line that called it, not the
  library's file: provenance skips frames in site-packages, unless every frame outside graphed is
  there, as for an analysis installed non-editable (#92).
* ``gak.values_astype``, ``zeros_like``, ``ones_like`` and ``full_like`` take a dtype as numpy reads
  one (``np.float64``, ``float``, ``np.dtype(...)``), not only its name (#83).
* ``gak.cartesian``/``argcartesian`` (and ``ak.cartesian`` on a deferred array) take a dict of named
  slots, nesting by key, as awkward does (#83).
* numpy functions that are not ufuncs (``np.clip``, ``np.where``, ``np.nan_to_num``, ...) record on a
  deferred awkward array or ``Varied`` the way ``ak.Array`` answers them; one awkward implements but
  ``gak`` lacks (``np.round``) is refused naming the missing ``ak`` function (#83).
* ``hasattr``/``getattr(x, name, default)`` on a deferred array report a missing field as absent: the
  ``GraphedTypeError`` it raises is also an ``AttributeError`` (#83).
* A ``Varied`` answers a form attribute (``.fields``, ``.ndim``, ...) with the value, not another
  ``Varied``, and refuses one its universes disagree on (#83).
* A scalar operand keeps its type, as eagerly: a numpy scalar in ``gak.where``/``fill_none``
  (``where(m, x_float32, np.float32(1))`` stays ``float32``), an integer ``initial`` of a reducer
  (it crashed on an integer array) or ``full_like`` value, a numpy scalar or 0-d array passed to a
  behavior method, and any scalar in the numpy backend's ``np.where``/``np.clip``/``full_like``
  (``np.where(m, x_int32, 0)`` stays ``int32``). Scalars of different dtypes no longer share one
  node (#83).
* A leaf that is equal in every universe no longer gets an all-zero delta column per universe when
  it reaches the written record through ``without_field``, a field selection (``rec[["x", "y"]]``),
  or a field projection (a sibling of ``rec["Jet", "w"] = w``), as under ``with_name`` and
  ``with_parameter`` since 0.0.7 (#80).
* A plan whose ``graphed.apply``/``map`` functions, ``reduce``, ``combine`` or ``empty`` are lambdas,
  closures, partials of them or ``__main__`` functions runs on process and remote runners: the plan
  pickles each such function through cloudpickle (by value unless importable), and task keys are
  unchanged. A backend given to ``aggregate_plan(backend="module:factory")`` gives its behavior to
  the arrays it evaluates, and to what ``reduce``, ``combine`` and ``empty`` return, as that import
  ref, so a partial carrying it (vector's behaviors hold lambdas) pickles too, also after an op or a
  combine over several arrays (#82).
* ``graphed.preserve.record_external`` on a ``Varied`` input records one External per universe, as
  ``graphed.apply`` does; it raised ``AttributeError`` (#85).
* An ML plugin's (n, k) output keeps one row of k per event, as ``ak.from_numpy`` gives it; it was
  flattened to n·k values. An (n,) or (n, 1) output is still one value per event. Declare the row
  with ``output_type="k * float64"`` (#85).
* ML plugin inputs keep their dtype: torch and onnxruntime models are fed the dtype the model
  declares (a float64 model runs in float64, bit-equal to calling it), xgboost, keras and jax
  convert as they do when called directly, and Triton requests stay FP32 (#85).
* A gzipped JSON payload (correctionlib's ``.json.gz``, an xgboost or Triton JSON) hashes, loads and
  evaluates as its plain twin; its content hash raised ``UnicodeDecodeError`` (#85).
* A preservation bundle holds a histogram fill with scalar constants (``h.fill(x, 1.5,
  weight=[w, 2.0])``, graphed-histogram's constant fills): the histogram plugin rebuilds the
  fill's content hash and evaluator with its constants, so ``build_bundle`` no longer reports a
  hash mismatch and ``reproduce`` replays the fill (#89).
* A varied ``to_parquet`` whose ``select=`` mask is option-typed (``gak.mask(e.m > 100, e.n > 0)``)
  selects as ak indexing does: a ``None`` row reads back from ``read_varied`` as a ``None`` record in
  every universe whose mask holds it, and a ``None`` object as ``None``, with the leaves' own types.
  It raised ``ValueError`` at a level-1 mask and dropped the row at level 0, making the leaves
  optional (#91).


0.0.7
-----

A deferred array has no truth value
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``if x:``, ``bool(x)``, ``np.asarray(x)`` and ``np.array(x)`` on a deferred ``graphed.Array`` or
  ``Varied`` raise ``GraphedTypeError`` at the calling line. They answered ``True`` and a 0-d object
  array, so an ``if`` on a deferred condition always ran its body and ``np.where`` on an
  awkward-backed condition took one branch for every row. Select elementwise with
  ``np.where`` (numpy) or ``ak.where``/``gak.where`` (awkward) or ``&``/``|``/``~``, or
  ``materialize`` first.

``ak.*`` on deferred awkward arrays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.awkward.AwkwardArray`` (and ``AwkwardVaried`` for its ``Varied`` containers) answers
  awkward's ``__awkward_function__`` hook: ``ak.<fn>(x)`` records exactly what ``gak.<fn>`` records,
  binding ``ak``'s own argument positions and names. ``AwkwardBackend`` sessions return it; a
  backend subclass can return its own subclass of it from ``array_type``. ``ak`` functions with no
  ``gak`` counterpart raise ``GraphedError``.

Resuming any plan from a store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.checkpoint.resumable(plan, store, *, storage_options=None, codec=None, salt="",
  accept_environment=False)`` returns a plan (a runtime ``Plan``, a ``DurablePlan`` as a runtime
  ``Plan``, or a ``DurablePlanV2``) whose process records each finished task under ``store`` and
  decodes the ones it already holds, so any fixed-task runner resumes. ``check_resumable(plan)``
  runs its refusals without I/O. Workers raise ``StoreUnavailable`` for a store they cannot reach.
* A store keeps an environment record per ``salt`` (installed distributions and the interpreter's
  cache tag); a run in another environment raises ``EnvironmentChanged`` unless
  ``accept_environment=True``. ``run_resumable`` and ``run_shuffle_resumable`` check it too and take
  ``accept_environment=``. ``Store`` and ``FsspecStore`` gain ``record_environment``, and
  ``completed()`` sets those records aside on its ``environments`` attribute.
* ``run_resumable`` folds each partial into the result as it is produced, in task order, instead of
  holding every partial until the end; values are unchanged bit for bit.

Writes to an fsspec URL
~~~~~~~~~~~~~~~~~~~~~~~

* A write destination containing ``://`` (``root://``, ``s3://``, ``memory://``, ...) is an fsspec
  URL: ``aggregate_plan(writes=...)`` with ``parquet_write``, ``graphed.awkward.to_parquet``
  (``select=`` too) and ``graphed.numpy.to_parquet`` write each part, and its parent directory, on
  that URL's filesystem instead of creating a local ``root:`` tree or failing in pyarrow. A part is
  ``destination`` with the trailing slashes after its ``://`` dropped, then ``/`` and the name, on
  every OS. A URL needs ``graphed[checkpoint]`` (an ``ImportError`` names it) plus the protocol's
  fsspec driver; ``parquet_write`` and the numpy writer import no fsspec for a local destination.
  ``graphed.write`` gains ``is_url``, ``join_part``, ``part_fs``, ``prepare_part`` and ``url_fs``.
* A leading ``dir::`` on a write destination or a ``FsspecStore`` URL roots at the wrapped URL,
  with a ``UserWarning`` to pass that URL instead, and the store's storage options reach the
  wrapped filesystem. A ``dir::`` store written by an
  earlier release sits at the wrapped path repeated under itself and is not found at the new root.

Services an analysis calls
~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.services.ServiceSpec`` (with an optional ``Launch`` recipe) declares a service an
  analysis calls: ``Session.declare_service``, ``Session.services()``, ``Session.service_for``. An
  External names one through ``params["service"]``; an undeclared name is refused at record time.
* ``Plan.services`` and ``DurablePlan.services`` carry the specs the recording names
  (``aggregate_plan(services=...)`` adds names no node carries), and so does the awkward
  ``to_parquet`` write plan. ``DurablePlan.to_bytes`` writes the key only when non-empty, so a plan
  without services keeps its bytes.
* ``graphed.services.bind_services(plan, {name: "scheme://host:port"})`` binds run endpoints into a
  plan's process without changing the recording; ``split_endpoint`` checks the form (``tcp``,
  ``http``, ``https``, ``grpc``, ``grpcs``). A part bound earlier keeps its endpoint.
* ``SequentialRunner`` refuses a plan with an unbound service before its first task:
  ``graphed.services.require_bound(plan)`` raises ``UnboundService`` naming every missing service
  (``.names``), so a collated plan writes no parts first. A plan without services skips the check.
  A runner with its own task loop must make the same call before its first task.
* A ``reduce`` that calls a service must give itself a ``bind_services`` hook that raises
  ``UnboundService`` when the endpoints lack its name and it holds none, as an External does; the
  check then names it too. A reduce without such a hook is not checked.
* ``graphed.services.resolve_services(plan, value)`` resolves a run's value through the parts
  ``bind_services`` reaches: a process or ``reduce`` with a ``resolve_services`` hook
  (``graphed.services.Resolvable``) returns the resolved value, and ``collate`` hands each plan's
  process its own entry. A part without the hook keeps its value.
* A Triton External names ``service=`` or a literal ``url=``, not both. The endpoint's scheme picks
  ``tritonclient.http`` or ``tritonclient.grpc`` (TLS on ``https``/``grpcs``); a url without a
  scheme keeps the HTTP client and ``params["transport"]`` still overrides. The ``ml`` extra
  installs ``tritonclient[grpc,http]``.
* The per-process External resource cache keys on the endpoint and the params ``load`` reads
  (``ExternalPlugin.load_params``), so a correction set is still loaded once across systematics.
* Preservation bundles list the referenced specs in ``manifest["services"]`` (absent when there are
  none) and ``inspect()`` prints them. ``RunReport.endpoints`` records where a run reached each
  service, outside the fingerprint; ``reproduce`` refuses an External that calls a service.

Join and repartition plans run their recording
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``join_plan`` and ``shuffle_plan`` build stages that evaluate the recorded graph: each
  ``map_write`` task reads its partition and evaluates up to the join or exchange, each gather
  task joins or concatenates its destination and runs what was recorded after it. Before, the
  stages were block kernels that no runner could run, and operations after a join were dropped.
  ``shuffle_plan`` now ends in a one-task ``reduce`` stage that folds the destinations; the
  plans' bytes and task ids change with their stages.
* ``join_plan(reduce=, combine=, empty=)`` (all or none) folds the per-destination values as
  ``aggregate_plan`` folds partitions; without them the plan's value is one output per
  destination. Each ``map_write`` stage reads the source of the matching join input, so the left
  side stays on the left whatever order the sources were registered in.
* ``SequentialRunner().run`` takes a ``DurablePlanV2`` and returns ``plan.value`` of its last
  stage (``DurablePlanV2.value``); a cancel returns ``value=None``. ``run_shuffle_resumable`` runs
  builder output too. ``graphed.shuffle.split``/``pick`` read and slice a map-write payload.
* ``DurablePlanV2.services`` carries the services a join or repartition plan's operations call
  (``services=`` adds names), written only when non-empty, outside the task ids.
  ``bind_services``, ``require_bound`` and ``resolve_services`` take a ``DurablePlanV2``; binding
  sets ``OpSpec.live`` and changes neither the bytes nor any task id.
* ``evaluate_ir`` evaluates ``exchange`` and ``join`` nodes through the backend, as
  ``Session.materialize`` does, and takes ``outputs=``/``given=`` to evaluate one side of a
  barrier.
* A per-destination awkward join has the whole join's type, also where one side has no rows.
* The builders refuse, when the plan is built, a ``target_bytes=`` repartition (run it with
  ``run_repartition_by_size``), an operation after the join or exchange that reads a source
  directly, a reduction a node consumes on either side of the barrier (and an unfolded one at a
  ``join_plan`` output), and ``gak.join(grouped=True)`` with ``how="right"`` or ``"outer"``.
* An operation that fails in a join or repartition plan raises a ``StageError`` at its recording
  line, as in an aggregate plan.
* ``graphed.shuffle.partition_block`` is removed: no stage routes blocks outside the recorded
  graph any more.

Declared output types for external calls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``Array.map``, ``graphed.apply`` and ``Session.record_external`` take ``output_type=``, the type
  of each element of the call's value, and record that type instead of the first input's (awkward)
  or ``vector[object]`` (numpy). A boolean mask declared ``"bool"`` indexes as a mask at build
  time, and a declared named record resolves its behavior. awkward takes type strings, type
  objects, forms, numpy dtypes and Python types; numpy takes dtypes of every kind and Python
  types; every numerical dtype works on both, except that awkward 2.14's type grammar refuses
  ``float16`` inside a list or record or with parameters. The declaration is a node
  param, so it is identity; an undeclared call records the same bytes as 0.0.6 (#57).
* ``graphed.preserve.externals.record_external`` takes ``output_type=`` too, so a plugin
  External such as a golden-JSON lumi mask records ``bool`` and indexes as a mask (#57).
* ``ExternalPlugin.output_dtype`` declares a plugin's static leaf dtype. The seven float64
  built-in plugins (correctionlib, ONNX, TensorFlow, PyTorch, XGBoost, JAX, Triton) and
  ``gak.apply_correction(..., args=)`` now record float64 leaves instead of their first input's
  dtype. Their plan bytes are unchanged.
* ``gak.apply_correction`` and ``gak.onnx_inference`` with ``args=`` refuse an input from another
  ``Session`` with a ``GraphedTypeError`` at the call, not a plain ``TypeError``.
* A numpy ``gufunc`` External refuses ``output_type=``: its signature and ``output_dtype=`` type it.
* A declared type is checked against the value each time the call runs, never cast. A value of
  another type raises ``graphed.OutputTypeError``, a ``GraphedTypeError``, at the declaring line;
  an aggregate plan raises a ``StageError`` there, from a worker process too, and a bundle's
  ``reproduce`` raises it too. The value is an array when any input is. awkward compares the exact type
  string, letting ``unknown`` (a list with no values) fit anything; numpy compares the dtype, the
  trailing shape a subarray declares and the leading axis. A plugin's ``output_dtype``, and
  ``gak.apply_correction``'s float64, are checked leaf by leaf. Undeclared calls are not checked.

One plan for every output
~~~~~~~~~~~~~~~~~~~~~~~~~

* ``aggregate_plan(writes=[...])`` writes one part per task beside the plan's reductions, from the
  same read and evaluation. ``reduce`` receives the outputs' values as before, then one part path
  per write. A write is a ``graphed.write.PartWrite``: the array, a destination, a ``name`` for
  each task's partition, the backend's codec, and ``metadata`` whose array values are that part's
  own reductions. Colliding part names, a reduction as a written array, and ``store=`` with writes
  are refused when the plan is built.
* ``graphed.collate({name: plan})`` joins plans over different graphs and sources, data and MC
  say, into one plan whose value is ``{name: value}``. Each task runs its own plan's graph, and
  the runner tree-reduces all the tasks together. A part two of its plans would both write, from
  ``writes=`` or ``to_parquet``, is refused when it is built; ``graphed.debug.replay`` refuses a
  plan with writes. Its ``Plan.services`` is the union of its plans' services and
  ``bind_services`` binds every plan's process; a service name two plans declare differently is
  refused.
* ``graphed.awkward.parquet_write`` writes parquet parts through ``ak.to_arrow_table`` and
  ``pyarrow.parquet.write_table`` with options for each, and per-part key-value metadata that
  replaces the schema's.
* ``aggregate_plan(opt_level=0)`` ships the 1:1 cone of the plan's outputs, written arrays and
  metadata arrays (``GraphStore.cone(outputs=)``) instead of the optimized graph, so ``reduce``
  receives one value per distinct output where ``1``, the default, may merge equal ones; any other
  level is refused. Its ``StageError`` reports the level, and ``graphed.debug.replay`` recompiles at
  the plan's level and reduces one value per output of the plan's IR, as the run does.
* ``refuse_chunk_partials(as_outputs=)`` also accepts the compiled output ids to refuse.
* ``gak.num(x, axis=0)`` records a reduction, so a per-chunk count can no longer feed another node
  silently; as a plan output it folds like any other reduction.

Fixes
~~~~~

* ``NetworkMonitor`` no longer drops an event emitted just as its sender wakes with no connection
  open, typically a worker's first event. The sender drains its buffer before deciding to connect, so
  a per-worker monitor in a spawned process ships that event before the process exits.
* A variation-aware ``to_parquet(..., select=)`` no longer corrupts a universe whose leaf type
  differs from nominal's (``float32`` vs ``float64``, ``int`` vs ``float``, option vs not):
  ``read_varied`` gave it nominal's type, with its bits reinterpreted. That universe's value is now
  stored as-is (manifest representation ``"base"``); a primitive or once-jagged leaf that keeps
  nominal's type still stores an XOR delta, and those files are unchanged. A file holding a ``"base"`` column also carries a manifest
  marker that makes ``read_varied`` from graphed 0.0.6 raise ``GraphedError`` instead of returning
  nominal's values for that universe.
* ``read_varied`` no longer crashes on a flat option leaf holding ``None``, and a universe whose
  ``None`` rows differ from nominal's reads back with its own ``None`` rows (a jagged leaf also took
  nominal's). The XOR delta is masked where the label is ``None``.
* A varied regular-list or optional-list leaf keeps its type through ``read_varied`` (it came back
  ``var``, or without its option), and a leaf that ``zip`` broadcasts into a collection, or that a
  universe turns from jagged to flat, no longer crashes the write. Such leaves, and ``datetime64[s]``
  leaves (which parquet stores as ``[ms]``), are stored as-is.
* ``read_varied`` restores each universe's parameters (``__doc__`` and the like) on leaves stored as
  an XOR delta, and the top record's own parameters (``with_name``, ``__doc__``) for every universe,
  nominal included; both came back without them. The manifest records a universe's form when its
  type, parameters included, differs from nominal's, and nominal's when its top record has
  parameters; other files are unchanged.
* A variation-aware ``to_parquet(..., select=)`` no longer raises ``IndexError`` on a record whose
  fields are reached through a nested collection, such as ``gak.with_field(events, varied, "m")``.
* Under a ``with_name`` or ``with_parameter`` record, a leaf that is equal in every universe no
  longer gets an all-zero delta column per universe.

0.0.6
-----

A checkpoint store contract
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.checkpoint.CheckpointStore`` is the runtime-checkable protocol that
  ``run_resumable`` and ``run_shuffle_resumable`` take: ``put``, ``get``, ``record_done``,
  ``completed``, ``record_dead`` and ``dead_letters``. ``Store`` meets it unchanged on disk.
* ``Store.get`` returns ``None`` for a blob whose bytes do not hash to its name, and the next
  ``put`` rewrites it, so resume recomputes a corrupted partial instead of failing to decode it.
* Concurrent ``Store.put`` of the same bytes from threads of one process no longer fails with
  ``FileNotFoundError`` on a shared temp file.
* ``graphed.checkpoint.FsspecStore(url, node=None, **storage_options)`` is a checkpoint store at
  an fsspec URL, so workers on different machines can share one store and a run resumes anywhere
  given the URL. Results keep ``Store``'s names and bytes, and each journal or dead-letter record
  is its own object holding ``Store``'s line. It needs the ``[checkpoint]`` extra, which now
  installs ``fsspec``; ``import graphed.checkpoint`` still does not load it.
* ``FsspecStore`` reads listings fresh (``use_listings_cache`` is always off) so that on S3 an
  instance sees records another process wrote after it first listed the store. Its tests run on
  ``s3://`` against a moto server as well as on ``memory://`` and ``file://``.
* ``Store`` writes its journal with ``\n`` line endings on Windows too, so a local store and one
  at a URL hold the same records; journals already written with ``\r\n`` still replay (#48).

Pause, resume and cancel a run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed.core.RunControl`` pauses, resumes or cancels a run from any thread, and
  ``SequentialRunner(control=...)`` honours it. A cancel lets running tasks finish and returns the
  fold of the tasks that completed, with ``stopped=StopReason.CANCELLED``; a run never cancelled
  is unchanged (#49).
* ``Dashboard(control=True)`` puts pause, resume and cancel buttons on the page, and
  ``dash.attach(runner)`` wires them to the runner. For a remote run,
  ``NetworkMonitor(url, control=ctl)`` receives the commands over the connection it sends events
  on (#49).

Cheaper to watch
~~~~~~~~~~~~~~~~

* ``NetworkMonitor(lean=True)`` asks workers for one event per task with no partition label, and
  ``per_worker=True`` lets each worker process send its events straight to the dashboard instead
  of through the driver. The sender now batches events into one message per batch (#50).
* With no monitor attached, ``SequentialRunner`` builds no task events at all (#50).

A record of each run
~~~~~~~~~~~~~~~~~~~~

* ``graphed.debug.RunRecorder`` records a run's task events, and ``report()`` folds them into a
  ``RunReport``: the outcome, each task's partition, worker, state, duration and error, the
  ``StageError`` the run raised, and the environment digest. It round-trips through JSON (#51).
* ``graphed.preserve.attach_run_report`` keeps a report in a preservation bundle without changing
  the bundle's fingerprint; ``Bundle.run_reports()`` reads them back and ``inspect()`` lists them
  (#51).

Replay one task
~~~~~~~~~~~~~~~

* ``aggregate_plan(store=...)`` keeps each task's input chunk and partial result in a checkpoint
  store (a directory or an fsspec URL), and ``graphed.debug.replay(plan, key, *outputs)`` re-runs
  that task on your machine one operation at a time: ``.steps()`` walks it, ``.value`` is the
  replayed partial, ``.diff()`` compares it with what the run recorded, and a failing step raises
  the run's own ``StageError`` at your line (#52).
* ``graphed.debug.lower`` and ``run`` handle a whole-array reduction such as
  ``gak.sum(x, axis=None)`` (#52).
* A capture made from a projected ROOT read keeps the chunk as read: the buffers the read skipped
  reload as unread placeholders and a behavior holding lambdas survives, so ``aggregate_plan(store=...)``
  over uproot or coffea input no longer fails while recording (#55).

Failures at your line
~~~~~~~~~~~~~~~~~~~~~

* A worker failure at any framed key, labelled or not, is raised as a ``StageError`` pointing at
  your analysis line; an unvaried program reports ``variation == ""`` (#47).

Wheels
~~~~~~

* Wheels for Windows on ARM64 (``win_arm64``) ship with each release, and CI runs the suite on
  ``windows-11-arm`` (#46).


0.0.5
-----

Deferred arrays answer their own metadata, and a plan projects all its outputs in one replay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two findings from reviewing coffea's graphed mode against the upstream mains.

* ``arr.fields``, ``arr.ndim``, ``arr.type``, ``arr.typestr``, ``arr.is_tuple`` and
  ``arr.positional_axis`` on an awkward-backed deferred array are answered at once from the
  record-time typetracer instead of being recorded as a ``field`` op — ``"pt" in arr.fields`` is a
  bool and ``arr.ndim == 2`` compares, with nothing added to the graph. The metadata a typetracer
  cannot answer (``nbytes``, ``layout``, ``mask``, ``attrs``, ``behavior``, ``named_axis``) raises
  ``AttributeError`` naming what to do instead. A record field or a behavior that defines the same
  name still wins (graphed-org/graphed#42).
* ``graphed.awkward.project_buffers_many(arrays)`` projects several outputs of one session with a
  single reporting typetracer per source, where calling ``project_buffers`` per output replayed the
  whole mapped form each time (about 27 ms per output on NanoAOD). The answer applies the module's
  covering rule across outputs: ``DATA`` on a path absorbs ``OFFSETS`` on it. ``project_buffers``
  is unchanged (graphed-org/graphed#43).
* Wheels for CPython 3.15: the ``cp311-abi3`` wheel is smoke-tested on 3.15 and a dedicated
  free-threaded ``cp315t`` wheel is built, on PyO3 0.29 and maturin 1.14+.


0.0.4
-----

Partition-wise drivers are sound
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A plan and a writer evaluate the compiled IR once per chunk. What per-chunk replay cannot compute
is now refused where the plan is built, and what it needs is shipped with the task
(graphed-org/graphed#38).

* A reduction on the partitioned axis — ``x[2:8]``, ``x[0]``, ``gak.sum(x)`` — inside a
  partitioned plan is a per-chunk partial. ``aggregate_plan`` refuses one that feeds another node
  (``gak.sum(x[2:8])`` summed a partial per chunk), and both ``to_parquet`` writers refuse one as
  their output (each part held its own chunk's slice). An output reduction that the plan's
  ``combine`` folds is unchanged. ``graphed.refuse_chunk_partials(compiled, as_outputs=...)`` is
  the check, for a writer of your own.
* ``to_parquet`` wires the session's External evaluators into its write tasks, as
  ``aggregate_plan`` always did, and projects through an opaque node conservatively instead of
  refusing it — ``graphed.apply(f, x)`` writes. ``graphed.aggregate.external_evaluators(session,
  compiled)`` is that wiring, public for other writers.
* ``graphed.write.file_bases`` refuses an input listed twice: a worker derives its part index from
  the partition alone, so two partitions of one file and step wrote the same part path twice.


0.0.3
-----

A library can record into graphed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The headline of this release: the hooks a package needs to hand its users deferred arrays the way
it hands them dask ones — what wrapping graphed in coffea's NanoEvents, fastjet's
``ClusterSequence`` and uproot's form mappings turned up. :doc:`frontend/design` has a section on
wrapping graphed in a library of your own.

* ``graphed.provenance.register_internal("mylib")`` takes a library's frames out of the search for
  the analyst's line, so a recorded op — and the error a worker raises for it — points at the code
  that called the library rather than into it (#34).
* ``graphed.expand`` is public: the mapping that runs a verb answering one array once per
  universe of a varied operand, and passes an unvaried call straight through (#34).
* A source may declare its own read list with ``projected_columns(outputs)``. A form-mapped source
  — a NanoAOD schema over a flat tree — has field names that are not file columns; its answer
  ships to the workers verbatim, and a source without the hook reads exactly what it read before
  (#32).
* A node recorded with ``record_external(descriptor=, form=)`` types what follows it in column
  projection by the form it declared, not by its first input — jets out of particles (#32).

Awkward idioms the frontend used to refuse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``array[:, :2]``, ``a[:, 0]``, ``a[..., 0]`` and ``a[:, None, :]``: a tuple key that leaves the
  partitioned axis whole records, fuses like any per-row op and gives a partitioned run the same
  answer as an unpartitioned one. A key that would cut that axis is refused where you wrote it,
  naming the chained spelling (``a[1:3][:, 0]``) (#33).
* A numpy scalar operand keeps its dtype and its exact value: ``mask * np.uint64(1 << bit)``
  records ``uint64``, as awkward computes it, where it recorded ``float64`` (#33).
* A behavior method may return a nested tuple of arrays —
  ``metric_table(..., return_combinations=True)`` — and you get the same nesting back (#33).
* ``from_parquet`` keeps the record names and parameters awkward wrote into the file, so a
  behavior keyed on a record name resolves on the deferred array (#34).

Two silent wrong answers, now refused or fixed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **A Session refuses an array it did not record.** Asking one Session to read, materialize or
  compile an array recorded in another used to answer with that Session's *own* node of the same
  id — another analysis's result, without a word. Every entry now raises, recording nothing (#34).
* **Two different un-named callables no longer share a node.** ``x.map(lambda v: v * 2)`` and
  ``x.map(lambda v: v * 100)`` were both named ``<lambda>`` and interned to one node, so the second
  returned the first's result. A second distinct callable of a name now records as ``name#1``; the
  same bound method asked for twice is still one node, and a program whose callables have distinct
  names records the same bytes as before. ``name=`` stays your own declaration of identity (#34).

Packaging and documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* The MIT ``LICENSE`` file ships in the repository and in the sdist (#31).
* :doc:`architecture` says what is true of an opaque callable: it travels by value in the durable
  plan only — on a process pool it must be importable, so define it at module level (#34).

0.0.2
-----

Systematics are an axis of the graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The headline of this release. You declare a variation once and every histogram downstream comes
back for every universe, out of one read of the data — instead of running the analysis again per
systematic. :doc:`frontend/design` is the grammar and :doc:`notebooks/systematics-tour` walks it
one declaration at a time.

* ``graphed.vary`` shifts an array, a whole collection on an event context, or the event weight —
  and the selection, the ``max`` and the fill downstream of it are written once (#3, #4).
* ``graphed.labels``, ``universe``, ``nominal``, ``variations`` and ``member_of`` read the result
  back per universe, and a preservation bundle holds every universe in one directory (#5).
  ``graphed.variations`` reports each tag's kind as a ``graphed.Kind`` flag, so a nuisance that is
  both a weight and a shift reports both rather than a third word (#24).
* ``graphed.awkward.to_parquet(record, dest, select=...)`` writes a varied skim — every universe
  in one file — and ``read_varied`` reads each one back bit-for-bit (#7).
* A label **names a point** in nuisance space. ``points=`` declares a universe that differs on
  more than one axis, and a label resolves to its own member first (#12).
* **A scale factor evaluated on shifted objects now gets its joint universes.** A b-tag weight
  computed over jet-energy-shifted jets used to lose the cross term silently; it now fans out over
  the nuisance it read. ``composes_as_union=True`` collapses back to the one-at-a-time datacard
  union and ``max_universes=`` is a loud guard on a runaway grid (#14, #25).
* A collection that is a *function* of a varied one — Type-1 MET of the varied jets — moves in
  lockstep: pass the varied collection itself where the shift form wants a tag map (#23).
* Variation tags may be numbers: ``{+2.5: pt * 1.1, -2.5: pt * 0.9}`` mints ``jes_25em1`` and
  ``jes_m25em1``, and ``2.5`` and ``"2.5"`` are one tag rather than two universes (#19, #26).
* **A second family on a scale factor you already registered no longer squares it.** The weight
  form reads its ``nominal`` to decide what is being varied: naming a live factor joins that
  factor, naming a composition you read back replaces it at that family's labels, anything else is
  a new factor. ``graphed.explain(ctx)`` prints, one line per item, how each family entered, what
  the weight is made of here and where every universe came from (#28).
* The unified surface is spelled ``points=`` and its error is ``PointError`` (#15).
* Fan-out is fast enough to use at analysis scale: recording no longer reads the whole Python
  stack per operation, and the event weight composes lazily — 128 weight families cost 635
  multiply nodes instead of 16,637 (#16, #20). ``graphed.weight`` on a projected universe stays
  the bare member for the life of the session (#21).

Joining rows across partitions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``graphed.join`` and ``graphed.awkward.gak.join`` match rows by key across partitions, with
``join_plan`` for the plan-level form; ``repartition`` already redistributed them. An exchange is a
stage boundary, and the route is decided from the plan rather than at run time, so every worker
agrees on it and two runs of the same plan move the blocks the same way: workers exchange directly
where the runner can address them, through your submit node where it cannot. ``join`` follows
``pandas.merge`` rather than SQL on missing keys — two rows whose key is null on *both* sides are
paired — which :doc:`awkward/improvements` spells out.

Behavior methods take arguments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``a.deltaR(b)`` and ``jets.scaled(2.0, offset=1.0)`` record, arguments and all, so a Δ-quantity is
written the way you write it in awkward instead of spelled out as a property-safe formula. Array
arguments become graph inputs; everything else has to be a JSON constant, which keeps the plan
durable. Column projection replays the method, so it reads exactly the fields the body touches
(#22).

Corrections and models reach a worker
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A plan reading a ``correctionlib`` correction or an ONNX model used to die the moment it left the
main process, which meant the central "hundreds of histograms with systematics" path could not run
on a pool, a checkpoint, or any out-of-process runner. Those calls now travel (#13), a correction
upstream of a histogram fill is wired into the plan and the universes off one correction set no
longer collide on one evaluator (#9), and an in-process correction takes the same flat-buffer path
the executor does (#18).

Wheels that install on more Linux machines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

0.0.1's Linux wheels needed glibc 2.34, so importing ``graphed`` on an EL8 / Rocky 8 cluster failed
with ``version 'GLIBC_2.30' not found``. Linux wheels are now built against glibc 2.28 (#6), and
musl builds ship alongside them, so Alpine-based images get a binary wheel too (#8).

Documentation
~~~~~~~~~~~~~

* Every page is written for someone porting an analysis rather than for someone who built the
  package, and :doc:`quickstart` is a new on-ramp: a parquet dataset through a selection, a
  systematic and a histogram in one program (#10, #11).
* :doc:`notebooks/systematics-tour` is an executed notebook — every label set, point and yield
  under a cell is what the code printed (#29).
* The Read the Docs build installs the package it documents, so the published API reference is
  generated from real code (#1).

Also in this release: the merge queue runs the same checks a pull request does (#17), and the test
tree is type-checked along with the package (#27).

0.0.1
-----

The first release: the recording frontend, the compiled core that reduces your analysis as you
build it, the awkward and numpy backends, projection down to the buffers a column actually needs,
source-mapped errors from inside a worker, the live run dashboard, content-addressed checkpoints,
preservation bundles, and ``repartition`` for moving rows between partitions. ``graphed-executors``
and ``graphed-histogram`` shipped their first releases alongside it.
