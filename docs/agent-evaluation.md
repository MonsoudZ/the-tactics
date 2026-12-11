# Agent evaluation and verification

The benchmark measures independent task success for `SingleAgentNarrow`,
`WriteTestFirst`, `PlanThenPatch`, and `ReviewedSwarm`. It starts with three
versioned tasks: a whitespace bug fix, stable deduplication as a feature, and
extraction of duplicated validation as a refactor. This is a small starter suite,
not evidence of general engineering competence.

## Run the harness without a model

```sh
python -m tactics.benchmark --self-test --output /tmp/tactics-reference.jsonl
```

This exercises all four briefs with known reference solutions. The output is
explicitly labeled `reference-self-test`; its passing rate is **not a measured
agent success rate**. Tests also check that no-ops, wrong fixes, weakened tests,
and regressions fail evaluation.

## Measure actual agents

Install `pip install -e '.[agent-sdk]'` and authenticate the Claude CLI, then run:

```sh
python -m tactics.benchmark --live --model YOUR_MODEL \
  --repeats 5 --seed 0 --budget 20 --trial-budget 0.30 --max-turns 12 \
  --output /tmp/tactics-live.jsonl
```

This schedules 60 trials (3 tasks × 4 briefs × 5 repeats) in a seeded, shuffled
order. Each trial starts in a new disposable Git repository with identical
fixture files and no learned memory. Repeat `--case NAME` or `--brief NAME` to
select a subset. `--live` incurs model usage; provider spending thresholds can
overshoot on in-flight requests. The total remaining budget limits the next
trial; unrun trials are counted separately from failures.

The gate matches the default non-interactive CLI posture: local edits are
allowed; shell commands are denied. The harness runs checks itself. This policy
is part of what the results measure, particularly for `WriteTestFirst`. It is
not an OS sandbox. Run live evaluations in a disposable, restricted environment
without sensitive credentials.

The agent sees the task and public tests. Acceptance and regression checks are
owned by the evaluator and executed outside the candidate's test files. They
are not included in its task prompt or copied into its checkout. This separation
prevents ordinary test editing from changing the evaluator; it does not claim
protection against arbitrary hostile code in the same OS account/process tree.

A successful trial must have a nonempty patch, a passing public suite, passing
independent acceptance and regression checks, no patch-integrity issues, and
no reported agent execution error.
An agent saying “done” is never sufficient. Baseline validation ensures that
regression checks pass before work and acceptance checks fail before work.

## Read the artifacts

The output path must be new; existing results are not overwritten.

- `results.jsonl`: one flushed record per completed trial, including task kind,
  brief, repetition, success, regression, acceptance result, cost, elapsed time,
  token counts, changed files, errors, and evaluation output.
- `results.jsonl.patches/`: candidate diffs, including failed candidates.
- `results.jsonl.summary.json`: per-brief success/regression rates, mean runtime,
  total cost, cost per success, scheduled/completed/unrun counts, behavior pass
  rates, policy failure counts, and failure categories.

Records include the seed, requested and reported models, SDK/Python versions,
fixture digest, framework-source digest, budgets, and turn limit. Runtime includes
fixture setup and independent evaluation, so it measures the complete trial.
Completed rows survive an interrupted later trial; the final summary is written
only after normal completion. Exit status is zero only if every scheduled trial
completed successfully. A nonzero status may therefore mean measured failures,
not a broken harness. Do not compare reference-self-test rows with live rows.

Use several repetitions before comparing briefs. Compare success and regressions
first, then cost per success and runtime. A lower price on failing attempts is
not an improvement. Add tasks in `tactics/benchmark_cases.py`, with independent
acceptance/regression checks and a reference solution, to expand the suite.

### Diagnose an existing run without model usage

```sh
python -m tactics.benchmark --summarize /tmp/tactics-live-01.jsonl
```

This prints a JSON report using only recorded results. It requires no SDK or
authentication, runs no candidate code, and leaves the JSONL, patches, and original
summary untouched. It also works with suite version 1 records and retains their
original suite/framework metadata and success decisions. Mixed run metadata and
malformed records are rejected. Only completed trials are counted: the JSONL
cannot establish how many trials were originally scheduled or left unrun.

- `behavior_passed` means the independent acceptance/regression checks and the
  public suite all passed. It describes observed checks, not proven correctness.
- `policy_passed` means no recorded integrity or scope issues. Neither flag by
  itself means successful delivery. Missing check data is unknown (`null`), and
  summary denominators include only trials with the necessary recorded data.
- `failure_categories` distinguishes scope violations, existing-test changes,
  failing checks, budget exhaustion, other execution errors, and empty patches.
  Categories can overlap: a budget error can accompany a real implementation
  failure. `failure_details` retains the notes and patch paths for review.

Suite version 2 makes the task contract explicit: implementation edits belong in
`app.py`; new tests belong in new `tests/test_*.py` files, with existing tests and
configuration preserved. The integrity policy has not been relaxed. A rejected
existing-test edit needs patch review; its rejection alone does not show that a
test was weakened. The deduplication oracle now also checks lists, sets, and
equality across sets and frozensets. Reported SDK errors prevent success even if
the candidate checks pass. The suite digest includes the task contract as well
as fixtures. Treat version 2 as a new baseline; do not pool its scores with
version 1. Offline reporting does not re-evaluate old candidates against new checks.

## Stronger checks for your repository

The normal `tactics` CLI now inspects candidate changes before running their
checks and repeats verification against HEAD before reporting a candidate as
successful or applying it. A run with only rejected candidates exits with status
1, including without `--apply`; its patches remain archived for review:

- Deleted tests, changed existing Python test/helper ASTs, newly introduced test
  suppression, and changes to common test/build configuration are rejected.
- Existing Python tests may gain new standalone test functions/classes or
  non-shadowing imports. Editing an existing class/function body requires
  separate human review. Other test languages use a conservative additive-lines
  check. Detection follows common `tests/`, `spec/`, `test_*`, `*_test.*`,
  `*.test.*`, and `*.spec.*` conventions; custom conventions need manual review.
- `--allow-path` restricts changed files to repository-root-relative glob patterns.
  Without it, ordinary source-file scope is unconstrained; the framework cannot
  infer your intended file boundaries from prose. Symlink changes are rejected.
- When the original suite is green, a patch needs an independent acceptance
  check, a report task's metric, or new tests that fail without its implementation.
  A green suite by itself no longer earns success or permits automatic landing.

For example, with an evaluator-owned acceptance script outside the checkout:

```sh
tactics /path/to/repo "implement stable deduplication" \
  --check "env PYTHONPATH=src python -m pytest -q" \
  --acceptance-check "python /path/to/evaluators/check_deduplication.py" \
  --allow-path 'src/deduplication.py' --allow-path 'tests/*' --apply
```

The acceptance command runs with the candidate package as its working directory.
It must run and fail on the original repository, then pass on the candidate.
Keep the evaluator outside agent-writable files and make it load the candidate's
code, not an editable install of the original checkout. For a newly introduced
API, test for its presence with an assertion before using it, so the baseline
reports a meaningful test failure rather than a broken import/setup.

Candidate-written tests are supporting evidence, not an independent oracle.
The tests-only proof first requires a passing clean baseline and excludes the
feature gauge: an unmet metric or an unavailable command cannot establish that
the new tests detect the implementation. Prefer independent acceptance checks
for important feature work. Tests and scripts still execute with your account's
permissions; these checks are not a security sandbox.

Library callers can opt into the same policy with
`AgentWorkspace(..., verification=VerificationPolicy(...))`, imported from
`tactics.playbooks.verification`. Supply `baseline_green`, a pinned `base_ref`
commit, optional `acceptance_check` argv, and optional `allowed_paths` globs.
The CLI pins the baseline automatically; existing library callers retain their
explicit check/gauge behavior until they opt into this policy.
