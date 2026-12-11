graphed.debug
=============

Your analysis died on worker 47 of a batch job. What you get back is not a wall of framework
internals from another process — it is an exception on your machine that names the operation
that failed, the chunk of data that tripped it, the types that went in, and the line of your
analysis that wrote it.

The rest of the package is for everything around that error:

.. code-block:: python

   import numpy as np
   import graphed.debug as gd
   from graphed import Session
   from graphed.numpy import NumpyBackend, from_array

   s = Session(NumpyBackend())
   pt = from_array("pt", np.arange(4.0), session=s)
   leading = pt.map(lambda a: a[100], name="leading")

   try:
       gd.run(s, leading, opt_level=1, label="skim@0:4")
   except gd.StageError as err:
       print(err.user_frame.source)      # the line you wrote
       print(err.cause_type, "|", err.partition)

Which prints::

   pt.map(lambda a: a[100], name='leading')
   IndexError | skim@0:4

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - You want to
     - Reach for
   * - know which line, which chunk of data and which input types a failure came from
     - ``StageError``, and ``format_traceback`` to print it
   * - step through the values, one operation at a time, to see where they first go wrong
     - ``opt_level=0`` in ``run`` and ``lower``
   * - re-run the one task that failed, on your own machine, with the input it actually read
     - ``replay``
   * - find the line whose cut removes every event
     - ``trace``
   * - watch a long run in your browser, and pause, resume or cancel it there
     - ``Dashboard`` (``control=True`` adds the buttons)
   * - keep a record of how a run went — timings, failures, environment — next to the analysis
     - ``RunRecorder``, then ``graphed.preserve.attach_run_report``

:doc:`design` walks through each of these with a program you can run.

Seeing values while you write an analysis
-----------------------------------------

A deferred array has no values until it runs, so ``print(x)`` shows its type. Turn on a
Session's preview and ``print``, ``repr``, a debugger's ``p x`` and its locals pane, and a Jupyter
cell's output also show the first rows of ``x``, computed from a small sample of the data:

.. code-block:: python

   events.session.preview = True        # or run with GRAPHED_PREVIEW=1 set
   print(events.Jet.pt[events.Jet.pt > 30])

.. code-block:: text

   graphed.Array<## * var * float32[parameters={"__doc__": "pt", "typename": "float[]"}], from 'Events'>
     sample, first 1000 entries of 'Events' (1000 rows): [[63.5, 33.2, 32.8], [60.2, 55.7, 44.4, 43.5], ..., [...], [108, 96.6, 53.8]]

The second line names the sample, the number of rows the value has over it, and the first five
of them, as the backend prints them. A Session made while ``GRAPHED_PREVIEW`` is set starts with
the preview on, so a coffea or other reader's Session needs no code change. ``GRAPHED_PREVIEW=1``
(or ``session.preview = True``) samples the first 1000 entries of each source's first partition;
an entry count (``GRAPHED_PREVIEW=200``) samples that many; ``session.preview =
plan.tasks[3].partition`` samples that one chunk, to see the values of the chunk that failed.
Setting ``session.preview`` again, ``False`` included, drops the values shown so far.

Only the text changes. Looking records nothing, so the program you write with the preview on is
the program that runs with it off, and everything that needs a value still refuses it: ``if
x:``, ``len(x)``, ``float(x)``, iterating, ``np.asarray(x)``, ``x.tolist()`` and mixing ``x`` with
an eager array. Take values yourself with ``graphed.head(x)`` or ``graphed.materialize(x,
entries=N)``.

What the line can say:

* ``past a reduction: over these 1000 entries, not the dataset`` — the value depends on a sum,
  mean, join or other whole-dataset step, which the sample computed over its own entries only.
  ``graphed.materialize(x)`` gives the dataset's value. A sample that holds every entry, such as
  an in-memory array shorter than it, has the dataset's value and says nothing.
* an error, such as ``StageError in op 'div' at analysis.py:22 ...: ValueError: cannot broadcast
  nested list`` — evaluating ``x`` on the sample failed, at that line; ``repr`` itself never
  raises.
* ``not shown: reads every column of 'Events'`` — the value needs every column of a source, such as
  the whole ``events`` record, which costs seconds to read; ``graphed.head(x)`` reads it anyway.
  On a ``graphed.awkward.from_parquet`` source, a cut of the whole record and every field taken
  from it, such as ``events[mask]`` and ``events[mask].Jet.pt``, are not shown either
  (`#369 <https://github.com/graphed-org/graphed/issues/369>`__); take the field first,
  ``events.Jet.pt[mask]``, and it is. Sources from ``uproot.graphed`` and coffea are not affected.
  ``not shown: reads 'x' whole`` names a source that is not read in partitions.

A Varied array shows its nominal universe and names how to see another.

Cost: the first look at a value reads the columns it uses from the sample and evaluates it, in
the calling thread; on a local NanoAOD file the first look at a Session opens the file (about
0.3 s) and each later new value takes about 0.04 s. The 256 values shown most recently are kept:
showing one again reads nothing, and a value computed from one reuses it. The first open of a
remote file has not been measured. Ctrl-C stops a slow look.

Limits:

* Correction, model and service calls run on the sample as :func:`graphed.materialize` runs them,
  a service called over the network included, once per value shown. The function given to
  ``map``/``apply`` runs at the first look at each value that uses it, side effects included.
* A plain number taken from a sample, such as ``float(graphed.head(x)[0])``, records as an
  ordinary constant: the preview never hands values to your code, but ``head`` and ``materialize``
  do.
* Values are kept until ``session.preview`` is set again: a file rewritten on disk, or an
  in-memory array changed in place, shows its old values. A failure is kept the same way, so a
  read that failed once, such as a file briefly unreachable, shows its error until then.
* With the preview on, an error message that quotes a deferred array quotes its value line too.
* A function given to ``map`` that starts a thread which prints a deferred array waits forever:
  the look running that function holds the lock the thread's look needs.
* Leave ``GRAPHED_PREVIEW`` unset in CI and doctests: printed output changes with it.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   design
   improvements

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
