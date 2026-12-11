API reference
=============

These pages are generated from the installed package, so they always match the code you are
running. This page groups them by what you are trying to do. Follow a module link for its full
contents.

If you are writing an analysis, ``graphed.awkward`` is where nearly all of your time goes:
``gak`` is the working surface. ``graphed.core`` is mostly internal — you reach into it for the
plan and partition types when you drive a runner yourself.

Record and run
--------------

The recording surface. ``Session`` owns the recording and ``Array`` is the proxy you manipulate;
``compile_ir`` and ``evaluate_ir`` turn a recording into something a worker evaluates, and
``aggregate_plan`` builds the task graph that computes several outputs in one pass over the
data, part writes included (``graphed.write.PartWrite``), and ``collate`` joins plans over different
graphs into one. ``aggregate_plan(opt_level=0)`` ships the outputs' unoptimized cone, one node per
recorded operation, instead of the optimized graph. ``materialize`` evaluates anything deferred
(Arrays, part writes, plans, deferred histograms, or any nesting of them) from any number of
Sessions in this process, with no executor, reading only the source columns they use; a class
joins it by defining ``__graphed_pieces__`` to return ``PlanPieces``. ``materialize(entries=N)`` and
``materialize(partition=)`` evaluate a small sample, and ``head`` peeks at a result's first rows;
with ``Session.preview`` on (or ``GRAPHED_PREVIEW=1``), ``print``, a debugger and Jupyter show a
deferred array's first rows beside its type, recording nothing (see :doc:`debug/index`). One
Session can record several sources (a reader's ``session=``); a plan reads only the ones its outputs
reach. An op pairing rows of two partitioned sources raises ``graphed.errors.SourceRowsError``: say
how they match with ``join``, keyed or ``how="positional"``, and ``aggregate_plan`` over the join
runs its stages.
``current_session`` is the Session a read with no array input records into: the innermost
``with session:`` scope, else a default made on first use; ``new_session``, ``set_session`` and
``set_default_backend`` replace the default or choose its backend.
``vary`` declares a systematic variation; ``graphed.systematics`` reads the results back:
``labels`` / ``nominal`` / ``universe`` / ``variations`` (each tag's ``Kind``, a flag, beside its
ordering), ``weight``, ``points`` and ``explain_variations``. ``join``, ``repartition``,
``join_plan`` and ``shuffle_plan`` move rows between partitions; ``read_columns`` and
``graphed.systematics.impact_by_label`` tell you what a recording will actually read off disk, and
``graphed.projection`` holds the types they answer with.
``graphed.provenance.set_enabled`` turns source-line capture off and on.
A backend package implements ``graphed.backend.Backend``, builds its readers on
``graphed.session.reader``, which resolves ``session=``, and records a scalar operand's value and
dtype with ``graphed.array.scalar_params``.
The names that left the top level in 0.0.11 still resolve there, with a ``DeprecationWarning``
naming their new home.

.. autosummary::
   :toctree: generated
   :recursive:

   graphed

Ragged analysis
---------------

The backend HEP analyses live on. ``gak`` mirrors ``ak.*`` name for name and signature for
signature; ``gnano.events`` wraps a record as an event context so ``vary`` can shift a whole
collection; ``from_awkward`` and ``from_parquet`` are the sources, and ``to_parquet`` and ``parquet_write`` the writers; ``project`` and
``project_buffers`` show which columns and which pieces of them a recording needs.

.. autosummary::
   :toctree: generated
   :recursive:

   graphed.awkward

Flat arrays
-----------

Deferred numpy, for rectilinear data: your ``np.*`` idiom records instead of computing.
``from_array``, the constructors (``zeros``, ``arange``, ``linspace``, …), ``apply_gufunc``, and
``default_rng`` for randomness that stays reproducible across runs.

.. autosummary::
   :toctree: generated
   :recursive:

   graphed.numpy

Debugging a run
---------------

``StageError`` is what you catch: it carries the operation, the input shapes, the partition and
your source frame, and it survives the trip back from a worker process. ``format_traceback``
renders it with an arrow at your line. ``lower`` gives you the unfused, one-operation-at-a-time
view of a recording. ``Dashboard`` streams a live run; ``ProgressBar`` shows one in a terminal or
notebook; ``RunRecorder`` keeps a report of one. ``replay`` re-runs one task of a finished or failed
run on your machine, step by step, and diffs it against what the run recorded. ``trace`` prints how
many rows each line keeps of a sample and marks the one that empties it.

.. autosummary::
   :toctree: generated
   :recursive:

   graphed.debug

Resuming and preserving
-----------------------

``Store`` and ``run_resumable`` (``run_shuffle_resumable`` for a run containing an exchange)
restart a killed job without redoing finished work; ``FsspecStore`` is the same store at a URL
(``s3://``, ``file://`` or another fsspec filesystem) that several machines can share;
``RetryN`` and friends decide what to do with a partition that keeps failing, and a
dead-letter queue holds what is left.
``build_bundle``, ``inspect`` and ``reproduce`` are the export side: a directory someone else
can run, or read without running; ``attach_run_report`` keeps a run's report beside it.
``register_plugin`` adds your own payload kind.

.. autosummary::
   :toctree: generated
   :recursive:

   graphed.checkpoint
   graphed.preserve

Plans, partitions and contracts
-------------------------------

The types you touch when you drive a runner yourself or save a compiled analysis: ``Plan``,
``Task``, ``Partition``, ``SequentialRunner``, the ``Executor`` and ``Monitor`` protocols,
``MonitorBase`` for a monitor that overrides only what it needs,
``RunControl`` for pausing and cancelling a run, and
``DurablePlan`` with ``with_partitions`` / ``for_dataset`` / ``for_datasets`` for re-aiming one
compiled analysis at many datasets. The rest of this module is the compiled optimizer.

.. autosummary::
   :toctree: generated
   :recursive:

   graphed.core
