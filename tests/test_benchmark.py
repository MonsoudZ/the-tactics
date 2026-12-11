"""The evaluator must reject no-ops, wrong fixes, regressions, and test tampering."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tactics.benchmark import BRIEFS, TASK_CONTRACT, main, reference_runner, run_trial, summarize
from tactics.benchmark_cases import CASES
from tactics.benchmark_report import diagnose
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
    assert result['B']['behavior_success_rate'] is None
    assert result['B']['policy_evaluated'] == 0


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


@pytest.mark.parametrize('brief_name', BRIEFS)
def test_all_briefs_receive_file_contract_and_accept_new_test_files(brief_name):
    case = CASES[0]
    def runner(brief, spec, bridge, ws):
        assert TASK_CONTRACT in brief
        Path(ws.path, 'app.py').write_text(case.solution)
        Path(ws.path, 'tests/test_extra.py').write_text(
            'import unittest\nfrom app import slug\n'
            'class ExtraTests(unittest.TestCase):\n'
            '    def test_tabs(self):\n'
            '        self.assertEqual(slug("a\\tb"), "a-b")\n')
        return AgentRun()
    row, _ = run_trial(case, brief_name, runner=runner)
    assert row['success'], row
    assert row['behavior_passed'] and row['policy_passed']


def test_correct_implementation_with_root_test_is_still_rejected():
    case = CASES[2]
    def runner(brief, spec, bridge, ws):
        Path(ws.path, 'app.py').write_text(case.solution)
        Path(ws.path, 'test_clean_name.py').write_text('from app import _clean_name\n')
        return AgentRun()
    row, _ = run_trial(case, 'SingleAgentNarrow', runner=runner)
    assert row['behavior_passed']
    assert not row['success'] and not row['policy_passed']
    assert row['failure_categories'] == ['scope_violation']
    report = summarize([row])['SingleAgentNarrow']
    assert report['success_rate'] == 0
    assert report['behavior_success_rate'] == 1
    assert report['policy_failures'] == 1


@pytest.mark.parametrize('unsupported', ['list', 'set'])
def test_unique_oracle_rejects_partial_unhashable_support(unsupported):
    case = CASES[1]
    def runner(brief, spec, bridge, ws):
        Path(ws.path, 'app.py').write_text(case.solution.replace(
            '    for value in values:\n',
            f'    for value in values:\n        if isinstance(value, {unsupported}):\n'
            '            hash(value)\n'))
        return AgentRun()
    row, _ = run_trial(case, 'SingleAgentNarrow', runner=runner)
    assert row['public_check_passed'] and not row['regression']
    assert not row['acceptance_passed'] and not row['success']
    assert row['failure_categories'] == ['acceptance_failed']


def test_sdk_error_after_correct_patch_remains_failed_delivery():
    case = CASES[0]
    def runner(brief, spec, bridge, ws):
        Path(ws.path, 'app.py').write_text(case.solution)
        return AgentRun(error='Reached maximum budget ($0.3)', cost_usd=0.3)
    row, _ = run_trial(case, 'SingleAgentNarrow', runner=runner)
    assert not row['success']
    assert row['behavior_passed'] and row['policy_passed']
    assert row['failure_categories'] == ['budget_exhausted']


def test_failure_categories_preserve_overlapping_causes():
    row = {'acceptance_passed': True, 'public_check_passed': False, 'regression': False,
           'integrity_issues': ['existing test or helper changed: tests/test_app.py'],
           'error': "ResultError('Reached maximum budget ($0.3)')"}
    assert diagnose(row) == {
        'behavior_passed': False, 'policy_passed': False,
        'failure_categories': ['budget_exhausted', 'existing_test_changed', 'public_check_failed'],
    }


def saved_row(**updates):
    return {'case': 'stable-unique', 'brief': 'ReviewedSwarm', 'success': False,
            'regression': False, 'cost_usd': 0.3, 'seconds': 20,
            'acceptance_passed': True, 'public_check_passed': False,
            'integrity_issues': [], 'error': 'Reached maximum budget ($0.3)',
            'mode': 'live', 'suite_version': 1, 'suite_digest': 'old-suite',
            'framework_digest': 'old-framework', 'actual_models': ['example-model'],
            **updates}


def test_offline_report_preserves_v1_results_without_sdk_or_candidate_execution(
    tmp_path, monkeypatch, capsys,
):
    def forbidden(*args, **kwargs):
        pytest.fail('offline summary must not invoke SDK discovery or execute trials')
    monkeypatch.setattr('tactics.benchmark.run_trial', forbidden)
    monkeypatch.setattr('tactics.benchmark.importlib.metadata.version', forbidden)
    source = tmp_path / 'live.jsonl'
    source.write_text(json.dumps(saved_row()) + '\n')
    sidecar = Path(str(source) + '.summary.json')
    sidecar.write_text('original summary')
    before = source.read_bytes()
    assert main(['--summarize', str(source)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['suite_version'] == 1 and report['suite_digest'] == 'old-suite'
    assert report['framework_digest'] == 'old-framework' and report['mode'] == 'live'
    assert report['completed'] == 1 and 'scheduled' not in report
    assert report['briefs']['ReviewedSwarm']['successes'] == 0
    assert report['failure_details'][0]['actual_models'] == ['example-model']
    assert report['failure_details'][0]['failure_categories'] == [
        'budget_exhausted', 'public_check_failed']
    assert source.read_bytes() == before and sidecar.read_text() == 'original summary'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['live.jsonl', 'live.jsonl.summary.json']


@pytest.mark.parametrize('contents', [
    '', '{incomplete', '[]', json.dumps(saved_row(success='false')),
    json.dumps(saved_row(cost_usd=float('nan'))), json.dumps(saved_row(integrity_issues='bad')),
    json.dumps(saved_row()) + '\n' + json.dumps(saved_row(suite_version=2)),
])
def test_offline_report_rejects_invalid_or_mixed_records(tmp_path, capsys, contents):
    source = tmp_path / 'bad.jsonl'
    source.write_text(contents)
    with pytest.raises(SystemExit) as exc:
        main(['--summarize', str(source)])
    assert exc.value.code == 2
    assert 'error:' in capsys.readouterr().err
    assert source.read_text() == contents
