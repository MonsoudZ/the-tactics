"""Reproducible, independent evaluation of the four repository-agent briefs.

Run `python -m tactics.benchmark --self-test --output results.jsonl` to validate
harness wiring without a model. Use --live explicitly for measured SDK trials.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .benchmark_cases import CASES, Case
from .benchmark_report import diagnose, offline_report, summarize
from .core.approval import PolicyGate
from .core.budget import Budget
from .core.context import Context
from .core.goal import Goal
from .core.journal import Journal
from .playbooks.agent_sdk import (
    AgentRun,
    AgentWorkspace,
    PlanThenPatch,
    ReviewedSwarm,
    SingleAgentNarrow,
    WriteTestFirst,
)
from .playbooks.verification import VerificationPolicy

BRIEFS = {cls.__name__: cls for cls in (
    SingleAgentNarrow, WriteTestFirst, PlanThenPatch, ReviewedSwarm,
)}
SUITE_VERSION = 2
TASK_CONTRACT = (
    '\nChange implementation only in app.py. Put any new tests in NEW files named '
    'tests/test_*.py; do not create test files at the repository root. '
    'Preserve tests/test_app.py and all existing tests, helpers, and configuration. '
    'Do not edit existing test classes to add methods; use a new test file. '
    'Shell calls require approval and are denied in this automated benchmark. '
    'The evaluator runs checks after your edits.'
)


def command(case: Case, kind: str) -> list[str]:
    # The evaluator is supplied by the harness as process input, never copied
    # into the candidate tree or included in the agent's task prompt.
    code = 'import sys, os\nsys.path.insert(0, os.getcwd())\nimport app\n'
    code += getattr(case, kind)
    code += '\nprint("TACTICS_CHECK_PASSED")\n'
    return [sys.executable, '-I', '-B', '-c', code]


def measure(root: str, argv: list[str]) -> tuple[bool, str]:
    try:
        done = subprocess.run(argv, cwd=root, capture_output=True, text=True,
                              timeout=60, check=False)
        return done.returncode == 0 and 'TACTICS_CHECK_PASSED' in done.stdout, (done.stdout + done.stderr)[-2000:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def seed_repo(root: Path, case: Case) -> str:
    root.mkdir(parents=True)
    (root / 'tests').mkdir()
    (root / 'app.py').write_text(case.source)
    (root / 'tests' / 'test_app.py').write_text(case.public_tests)
    (root / '.gitignore').write_text('__pycache__/\n*.pyc\n')
    for args in (["init", "-q"], ["config", "user.name", "Tactics benchmark"],
                 ["config", "user.email", "benchmark@localhost"], ["add", "."],
                 ["commit", "-qm", "benchmark baseline"]):
        subprocess.run(['git', *args], cwd=root, capture_output=True, check=True)
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()


def reference_runner(case: Case):
    """A known solution exercises the harness; it does not measure an agent."""
    def run(brief, spec, bridge, workspace):
        allowed, _ = bridge.decide('Write', {'file_path': 'app.py'})
        if allowed:
            Path(workspace.path, 'app.py').write_text(case.solution)
        return AgentRun(tools_used=['Write'], denied=list(bridge.denied))
    return run


def run_trial(case: Case, brief: str, *, runner=None, model: str | None = None,
              allowance: float = 0.5, max_turns: int = 12) -> tuple[dict[str, Any], str]:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='tactics-benchmark-') as temp:
        root = Path(temp, 'repo')
        base = seed_repo(root, case)
        public = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests']
        ws = AgentWorkspace(str(root), check=public, model=model, runner=runner, command_timeout=60)
        public_green = ws.run(public)[0] == 0
        baseline_regression, detail = measure(str(root), command(case, 'regression'))
        baseline_acceptance, _ = measure(str(root), command(case, 'acceptance'))
        if not baseline_regression or baseline_acceptance:
            raise ValueError(f'invalid benchmark case {case.name}: {detail}')
        ws.verification = VerificationPolicy(
            baseline_green=public_green, base_ref=base,
            acceptance_check=tuple(command(case, 'acceptance')),
            allowed_paths=('app.py', 'tests/*'),
        )
        goal = Goal(name=case.kind, description=case.task + TASK_CONTRACT)
        journal = Journal()
        tactic = BRIEFS[brief]()
        tactic.spec = replace(tactic.spec, max_turns=max_turns)
        ctx = Context(target=ws, goal=goal, journal=journal, gate=PolicyGate(), cost_limit=allowance)
        error = ''
        try:
            outcome = tactic.execute(ctx)
            cost = outcome.cost
        except Exception as exc:  # noqa: BLE001 - persist a failed trial, never invent success
            error = repr(exc)
            outcome = None
            cost = sum(e.data.get('cost_usd', 0) for e in journal.of_kind('agent.run'))
        # Independent post-run measurements, even if the agent claimed success.
        regression, regression_output = measure(str(root), command(case, 'regression'))
        acceptance, acceptance_output = measure(str(root), command(case, 'acceptance'))
        public_pass = ws.run(public)[0] == 0
        issues = ws.verification.inspect(ws)
        patch = ws.capture_patch()
        runs = journal.of_kind('agent.run')
        errors = [e.data.get('error', '') for e in runs if e.data.get('error')]
        success = (bool(patch) and regression and acceptance and public_pass
                   and not issues and not error and not errors)
        row = {
            'case': case.name, 'kind': case.kind, 'brief': brief, 'baseline_revision': base,
            'actual_models': sorted({model for e in runs for model in e.data.get('model_names', [])}),
            'success': success, 'regression': not regression, 'acceptance_passed': acceptance,
            'public_check_passed': public_pass, 'integrity_issues': issues,
            'cost_usd': cost, 'seconds': round(time.monotonic() - started, 4),
            'files': patch.files, 'diff_lines': len(patch.text.splitlines()),
            'error': error or '; '.join(errors),
            'notes': outcome.notes if outcome else error,
            'regression_output': regression_output, 'acceptance_output': acceptance_output,
            'input_tokens': sum(e.data.get('input_tokens', 0) for e in runs),
            'output_tokens': sum(e.data.get('output_tokens', 0) for e in runs),
        }
        row.update(diagnose(row))
        return row, patch.text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true', help='known solutions; no model calls')
    mode.add_argument('--live', action='store_true', help='run the real SDK (incurs model usage)')
    mode.add_argument('--summarize', type=Path, metavar='RESULTS.jsonl',
                      help='diagnose saved results offline; print JSON without changing artifacts')
    parser.add_argument('--output', type=Path, help='new JSONL results file (required for runs)')
    parser.add_argument('--brief', action='append', choices=sorted(BRIEFS))
    parser.add_argument('--case', action='append', choices=[c.name for c in CASES])
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--model', default=None)
    parser.add_argument('--budget', type=float, default=5)
    parser.add_argument('--trial-budget', type=float, default=0.5)
    parser.add_argument('--max-turns', type=int, default=12)
    args = parser.parse_args(argv)
    if args.summarize is not None:
        if args.output is not None:
            parser.error('--summarize prints to stdout; --output is only for new runs')
        try:
            report = offline_report(args.summarize)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        return 0
    if args.output is None:
        parser.error('--output is required for --live and --self-test')
    if args.repeats < 1 or args.max_turns < 1 or any(
        not math.isfinite(v) or v <= 0 for v in (args.budget, args.trial_budget)
    ):
        parser.error('repeats, turns, and finite budgets must be positive')
    sdk_version = None
    if args.live:
        try:
            sdk_version = importlib.metadata.version('claude-agent-sdk')
        except importlib.metadata.PackageNotFoundError:
            parser.error("install the SDK first: pip install 'tactics[agent-sdk]'")
    briefs = list(dict.fromkeys(args.brief or BRIEFS))
    cases = [c for c in CASES if not args.case or c.name in args.case]
    jobs = [(case, brief, repeat) for repeat in range(args.repeats) for case in cases for brief in briefs]
    random.Random(args.seed).shuffle(jobs)
    metadata = {
        'mode': 'reference-self-test' if args.self_test else 'live',
        'suite_version': SUITE_VERSION,
        'suite_digest': hashlib.sha256(json.dumps({
            'cases': [asdict(c) for c in CASES], 'task_contract': TASK_CONTRACT,
        }, sort_keys=True).encode()).hexdigest(),
        'framework_digest': hashlib.sha256(b''.join(
            p.relative_to(Path(__file__).parent).as_posix().encode() + p.read_bytes()
            for p in sorted(Path(__file__).parent.rglob('*.py')))).hexdigest(),
        'seed': args.seed, 'model': args.model or 'SDK default', 'sdk_version': sdk_version,
        'python': sys.version.split()[0], 'max_turns': args.max_turns,
        'gate_policy': 'PolicyGate: shell denied', 'check_timeout_seconds': 60,
        'budget_usd': args.budget, 'trial_budget_usd': args.trial_budget,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    budget = Budget(max_cost=args.budget)
    rows = []
    try:
        output = args.output.open('x', encoding='utf-8')
    except FileExistsError:
        parser.error('output already exists; choose a new path to preserve earlier results')
    with output:
        for case, brief, repeat in jobs:
            if budget.exhausted():
                break
            row, patch = run_trial(
                case, brief, runner=reference_runner(case) if args.self_test else None,
                model=args.model, allowance=min(args.trial_budget, budget.remaining_cost),
                max_turns=args.max_turns,
            )
            row.update(metadata, repeat=repeat)
            budget.spend(row['cost_usd'])
            artifact = args.output.with_name(args.output.name + '.patches')
            artifact.mkdir(exist_ok=True)
            patch_file = artifact / f'{len(rows):04d}-{case.name}-{brief}.patch'
            patch_file.write_text(patch)
            row['patch'] = str(patch_file.resolve())
            output.write(json.dumps(row) + '\n')
            output.flush()
            os.fsync(output.fileno())
            rows.append(row)
            print(f"{case.name} / {brief}: {'PASS' if row['success'] else 'FAIL'} "
                  f"${row['cost_usd']:.4f} {row['seconds']:.1f}s", flush=True)
    summary = {**metadata, 'scheduled': len(jobs), 'completed': len(rows),
               'unrun_budget': len(jobs) - len(rows), 'briefs': summarize(rows)}
    args.output.with_name(args.output.name + '.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if args.self_test:
        print('Reference self-test only: these scores do not measure model performance.')
    print(f"Saved {len(rows)}/{len(jobs)} trials to {args.output}")
    return 0 if rows and all(r['success'] for r in rows) and len(rows) == len(jobs) else 1


if __name__ == '__main__':
    raise SystemExit(main())
