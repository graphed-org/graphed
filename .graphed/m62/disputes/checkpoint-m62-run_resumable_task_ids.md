# Test Dispute — m62 URL-store suites pin `run_resumable`'s journal ids to `DurablePlan.task_id`

**Filed by:** drive-hdna-mem (implementer, graphed#338), 2026-12-02.
**Status:** RESOLVED — owner ruled 2026-12-02: "the refreezes are authorized since these findings are based on real runs with actual data." Correction applied by drive-hdna-mem under that authorization (graphed#338); re-frozen as `freeze-m62-fixup3` on the PR's merge commit into main.

## The test

Three assertions in `tests/frozen/checkpoint/m62/url/` (the `s3/` suite re-collects them):

| member | pin |
|---|---|
| `test_remote_resume.py::test_kill_then_resume_equals_uninterrupted[file,memory]` | `set(completed()) == {plan.task_id(p) ...}` |
| `test_remote_crossprocess.py::test_other_process_resumes_from_the_url_alone` | `set(done) == {plan.task_id(p) ...}` |
| `test_store_determinism.py::test_plan_bytes_and_task_ids_do_not_depend_on_the_store[file,memory]` | `task_ids = {plan.task_id(p) ...}` |

The correction adds `run_resumable_ids(plan)` to `m62_url_helpers.py` and compares against it.

## The clause they contradict

graphed#338: `run_resumable` keyed each task by `DurablePlan.task_id`, which hashes the process's
cloudpickle bytes, frames and source line numbers included. Moving a comment in the user's analysis
changed every key and a resumed run recomputed everything; `resumable` and `run_shuffle_resumable`
already key by the process as a worker runs it, less what `checkpoint_ignore` names. The fix keys
`run_resumable`'s journal and dead letters by `resumable`'s key under the runner's own salt
(`_task_ids(plan, codec, "run_resumable")`); `DurablePlan.task_id` itself is unchanged and still
pinned by `core/m8`, `core/m39`, `core/m40` and `preserve/m68`.

## Proposed correction (applied, non-weakening)

Each pin compares against the key `run_resumable` journals under,
`_task_ids(plan, PickleCodec(), "run_resumable")` (private, as `_SimulatedInterrupt` already is in these
suites), instead of `plan.task_id(p)`. Every other assertion is unchanged. Against the pre-fix runner the
corrected pins fail (7 of the url/local members), so they still discriminate which key the store holds.
