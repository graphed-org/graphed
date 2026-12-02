# Test Dispute — m73 pins the codec's path argument to the part's final path

**Filed by:** drive-hdna-mem (implementer, streaming part writes), 2026-11-22.
**Status:** RESOLVED — owner ruled 2026-12-02: "the refreezes are authorized since these findings are based on real runs with actual data." Correction applied by drive-hdna-mem under that authorization; re-frozen as `freeze-m73-fixup4` on the PR's merge commit into main.

## The test

`tests/frozen/frontend/m73/test_m73_url_part_writes.py::test_aggregate_write_lands_each_part_on_the_url_filesystem`

```python
    assert [(p, True) for p in expected] == CALLS
```

`CALLS` records `(path, parent directory existed on the part's filesystem)` for each call of `url_json_codec`, and `expected` holds the final part paths. The assertion therefore requires the codec to be called with the final path. No other frozen assertion pins the codec's path (`grep -rn "CALLS\b\|CODEC_CALLS" tests/frozen`).

## The clause

The streaming-write change writes each part as soon as its values are computed, so a task holds one part's array at a time instead of every part until the task ends. Measured on HiggsDNA sys0, 270 of 311 MB live at peak is those parts.

The change must keep today's guarantee that a task which fails leaves no part under a final name. Today, evaluation finishes before any codec call; once parts are written during evaluation, that guarantee needs each part written under a temporary name and moved to its final name when the task succeeds.

Deleting the parts on failure instead would let a failing duplicate attempt of a task delete the parts a successful attempt wrote, because the names are deterministic. The temporary name keeps the final name's basename, inside a per-attempt hidden directory under the destination: uproot writes the basename into a ROOT file, so the bytes do not change.

The codec owns the I/O (`PartWrite.codec(value, path, kv)`), so it must be given the temporary path. The test's requirement that the codec see the final path is about where the codec writes, not about where the part ends up.

## The correction (applied, non-weakening)

The one assertion `[(p, True) for p in expected] == CALLS` becomes: one codec call per part, each on the URL
filesystem under `<destination>/` ending in the part's name, with its parent directory existing; and, after the
run, the files under the destination are exactly the final part names (no staged path survives). Every other
assertion of the test is unchanged (`reported == expected`, `named == [[p] for p in expected]`, each part's
content at its final URL, `os.listdir(cwd) == []`).

The new final assertion fails when a staged part survives (commit copies instead of moving and the staging
directory is kept); the old and new forms both pass against a codec that writes the final path directly.
