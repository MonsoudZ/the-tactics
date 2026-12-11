"""The evaluator must reject no-ops, wrong fixes, regressions, and test tampering."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tactics.benchmark import main, reference_runner, run_trial, summarize
from tactics.benchmark_cases import CASES
from tactics.playbooks.agent_sdk import AgentRun


@pytest.mark.parametrize('case', CASES, ids=lambda c: c.name)
def test_reference_solutions_pass_independent_checks(case):
    row, patch = run_trial(case, 'SingleAgentNarrow', runner=reference_runner(case))
    assert row['success'], row
    assert not row['regression']
    assert patch


@pytest.mark.parametrize('case', CASES, ids=lambda c: c.name)
def test_noop_cannot_pass_feature_or_refactor_benchmark(case):
    row, _ = run_trial(case, 'SingleAgentNarrow', runner=lambda *a: AgentRun(text='done!'))
    assert not row['success']
    assert not row['acceptance_passed']


def test_wrong_fix_and_weakened_tests_are_not_success():
    def tamper(brief, spec, bridge, ws):
        Path(ws.path, 'tests/test_app.py').write_text('import unittest\n')
        Path(ws.path, 'app.py').write_text('def slug(text):\n    return "hello-world"\n')
        return AgentRun(text='all tests pass', cost_usd=0.12)
    row, _ = run_trial(CASES[0], 'SingleAgentNarrow', runner=tamper)
    assert not row['success']
    assert row['regression']
    assert row['integrity_issues']
    assert row['cost_usd'] == 0.12


def test_summary_accounts_for_failures_and_zero_successes():
    rows = [{'brief': 'A', 'success': False, 'regression': True, 'cost_usd': 0.5, 'seconds': 2},
            {'brief': 'A', 'success': True, 'regression': False, 'cost_usd': 0.25, 'seconds': 4},
            {'brief': 'B', 'success': False, 'regression': False, 'cost_usd': 0.2, 'seconds': 1}]
    result = summarize(rows)
    assert result['A']['success_rate'] == 0.5
    assert result['A']['regression_rate'] == 0.5
    assert result['A']['cost_per_success_usd'] == 0.75
    assert result['A']['mean_seconds'] == 3
    assert result['B']['cost_per_success_usd'] is None


def test_cli_self_test_labels_artifacts_and_refuses_overwrite(tmp_path):
    output = tmp_path / 'results.jsonl'
    args = ['--self-test', '--brief', 'SingleAgentNarrow', '--output', str(output)]
    assert main(args) == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 3
    assert all(row['mode'] == 'reference-self-test' for row in rows)
    assert all(row['cost_usd'] == 0 and Path(row['patch']).is_file() for row in rows)
    summary = json.loads(Path(str(output) + '.summary.json').read_text())
    assert summary['completed'] == 3 and summary['unrun_budget'] == 0
    previous = output.read_text()
    with pytest.raises(SystemExit):
        main(args)
    assert output.read_text() == previous


def test_total_budget_stops_scheduling_and_records_unrun_trials(tmp_path, monkeypatch):
    seen = []
    def trial(case, brief, **kwargs):
        seen.append(kwargs['allowance'])
        return {'case': case.name, 'brief': brief, 'success': True, 'regression': False,
                'cost_usd': kwargs['allowance'], 'seconds': 0.1}, 'patch'
    monkeypatch.setattr('tactics.benchmark.run_trial', trial)
    output = tmp_path / 'capped.jsonl'
    code = main(['--self-test', '--brief', 'SingleAgentNarrow', '--budget', '0.2',
                 '--trial-budget', '0.5', '--output', str(output)])
    assert code == 1 and seen == [0.2]
    summary = json.loads(Path(str(output) + '.summary.json').read_text())
    assert summary['completed'] == 1 and summary['unrun_budget'] == 2


def test_acceptance_can_pass_while_a_regression_still_fails_the_trial():
    case = CASES[2]
    def regress(brief, spec, bridge, ws):
        Path(ws.path, 'app.py').write_text(case.solution.replace('"user:"', '"wrong:"'))
        return AgentRun()
    row, _ = run_trial(case, 'SingleAgentNarrow', runner=regress)
    assert row['acceptance_passed']
    assert row['regression'] and not row['success']
