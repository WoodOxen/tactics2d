# Selecting Tactics2D tests

Start with one question for every case, including every parameter row. **What
specific wrong result would this catch that the other cases would miss?**

| Decision | Criterion | Example |
|---|---|---|
| Keep | Protect a public result, physical invariant, failure mode or previously observed defect. | A verified vehicle accepts its first observation and keeps its history after a rejected transition. |
| Keep separate | A format, algorithm, sign, endpoint, data type or dependency changes the expected behavior. | Left and right turns, a missing boundary and a zero-length boundary. |
| Combine | The same input and action already produce the object needed for the checks. | Validate topology and speed limits on the same converted map. |
| Reduce | Extra values exercise the same behavior and carry no distinct risk. | Use one scalar camera range plus an asymmetric range. Keep a threshold case on each relevant side. |
| Replace or remove | A case only prints, draws, times, accepts opposite outcomes or catches every exception. | Check the actual state or exported pixels. Keep manual illustrations in examples. |

Use the smallest deterministic fixture that reproduces the behavior. Prefer
public inputs and observations. Compare physical quantities in their documented
units, with an independent reference and justified tolerance. Demonstrate that
a regression test fails on the broken version. A missing optional dependency
can skip its own integration check. Exercise the missing-dependency error
explicitly when that error is part of the interface.

When a test file covers one package or module, keep its spelling and word order.
For example, tests for `graph_search.py` belong in `test_graph_search.py`.

Use a short `test_` name that identifies the behavior and the condition that
distinguishes it. Put input variants in pytest parameter IDs and explain
non-obvious fixtures or expected values next to the assertions. If a name
lists unrelated outcomes, check whether they need separate tests.

## What to run

From the Tactics2D checkout, use explicit paths to avoid traversing data links.

| Scope | Command |
|---|---|
| Edited subsystem | `python -m pytest tests/test_participant.py -q` |
| Core workflows and critical regressions | `python -m pytest tests -q -m smoke` |
| Fast local checks | `python -m pytest tests -q -m "not (private_data or integration or slow)"` |
| All public data and synthetic cases | `python -m pytest tests -q -m "not private_data"` |
| Full suite, including available assets | `python -m pytest tests -q -rs --durations=20` |
| Full suite in two processes | `python .github/scripts/run_module_tests.py` |

[Test Docs](../.github/workflows/test_docs.yml) builds the site and checks the
bilingual scenario pages independently of [Test Modules](../.github/workflows/test_modules.yml).
Both workflows run on pull requests and can be started manually.

Test Modules requires an authorized test matrix. For reviewed forks, the
[checker](../.github/scripts/check_fork_result.js) from the PR base commit
verifies the isolated job for the same label event in place of the matrix.

Full matrix jobs cache and verify the model files listed in
[`prepare_behavior_assets.py`](../.github/scripts/prepare_behavior_assets.py).
Run `python .github/scripts/prepare_behavior_assets.py` to check local files.
Add `--download` to fetch them from Hugging Face before the check.

The matrix schedules each OS and Python version independently. All four macOS
versions can request runners at once. Each full job runs two pytest processes.
The first runs the dataset parser, parser scenarios, map converter
and map parser together. The second process discovers the rest of `tests/`,
including new modules. Either process can fail the job. Set `OPENBLAS_NUM_THREADS`,
`OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 1 for comparable local runs. Add
`--cov` to merge both groups into `coverage.xml`, as on Ubuntu.

Keep the full DLP read and the time window in the same process so they can
share a parser. Only large DLP and LevelX cases use `bulk_recording`. It raises
the first garbage collection threshold during each case and restores it at teardown.
Check both elapsed and CPU time when rebalancing groups. Compare identical
coverage options and sample sets, and check the union of collected test IDs.

Reserve `smoke` for a small representative set of deterministic, local checks.
Include a case when a broken behavior would invalidate a common workflow and
the current set would miss it. Use tiny inputs without private data, external
services, training weights or an interactive display. Keep further variations
in the subsystem suite. A smoke run does not replace checking the edited module.

Use `integration` for real format conversions and cross-component workflows,
`private_data` for private samples, and `slow` for substantial work that can be
omitted during local iteration. Tags can overlap. Register markers in
[`pytest.ini`](pytest.ini). The default run selects every test. Use
`-o log_cli=true` to follow live logs. See the [sample setup](../README.md#4-running-tests)
for full CI requirements.

## Reviewing a cleanup

Compare runs with the same dependencies, sample files and hardware. Inspect
skips, slow cases and both line and branch coverage of the affected modules.
Use `python -m pytest tests --cov=tactics2d --cov-branch --cov-report=term-missing`
to locate gaps. Review lost paths individually. Retain the smallest useful
regression for a distinct risk, even if another case executes the same lines.
Record which behavior replaces each removed group. Avoid test-count targets
and loops that hide independently failing examples.
