"""Real repositories: green checks cannot conceal weakened tests or unrelated edits."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tactics import AutoApprove
from tactics.cli import main
from tactics.playbooks.agent_sdk import AgentRun, AgentWorkspace, land_best_patch
from tactics.playbooks.verification import VerificationPolicy, preserves_tests


def repo(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    (root / 'tests').mkdir()
    (root / 'app.py').write_text('def value():\n    return 1\n')
    (root / 'tests/test_app.py').write_text('from app import value\n\ndef test_value():\n    assert value() == 1\n')
    (root / '.gitignore').write_text('__pycache__/\n.pytest_cache/\n')
    for args in (['init', '-q'], ['config', 'user.name', 't'], ['config', 'user.email', 't@t'],
                 ['add', '.'], ['commit', '-qm', 'base']):
        subprocess.run(['git', *args], cwd=root, check=True, capture_output=True)
    return root


def workspace(root, **kwargs):
    base = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    return AgentWorkspace(str(root), isolate=True, check=[sys.executable, '-m', 'pytest', '-q'],
                          verification=VerificationPolicy(base_ref=base, **kwargs))


@pytest.mark.parametrize('body', [
    None,
    'def test_value():\n    assert True\n',
    'from app import value\n\ndef test_value():\n    return\n    assert value() == 1\n',
    'import pytest\nfrom app import value\n\n@pytest.mark.skip\ndef test_value():\n    assert value() == 1\n',
])
def test_test_weakening_is_rejected_even_if_check_would_pass(tmp_path, body):
    root = repo(tmp_path)
    ws = workspace(root, baseline_green=False)
    path = root / 'tests/test_app.py'
    if body is None:
        path.unlink()
    else:
        path.write_text(body)
    ok, detail = ws.verify()
    assert not ok and 'verification rejected' in detail


def test_added_tests_can_reuse_local_variable_names():
    before = 'def test_one():\n    result = 1\n    assert result == 1\n'
    after = before + '\ndef test_two():\n    result = 2\n    assert result == 2\n'
    assert preserves_tests(before, after, python=True)
    assert not preserves_tests(before, before + '\ntest_one = lambda: None\n', python=True)


def test_configuration_changes_are_rejected_before_execution(tmp_path):
    root = repo(tmp_path)
    (root / 'pytest.ini').write_text('[pytest]\naddopts = --ignore=tests\n')
    ws = workspace(root, baseline_green=False)
    ok, detail = ws.verify()
    assert not ok and 'configuration changed' in detail


def test_unexpected_files_and_symlinks_fail_scope(tmp_path):
    root = repo(tmp_path)
    ws = workspace(root, baseline_green=False, allowed_paths=('app.py', 'tests/*'))
    (root / 'unrelated.txt').write_text('noise')
    assert 'outside allowed paths' in ws.verify()[1]
    (root / 'unrelated.txt').unlink()
    (root / 'app.py').unlink()
    (root / 'app.py').symlink_to(tmp_path / 'outside.py')
    assert 'path escape' in ws.verify()[1]


def test_green_baseline_rejects_unused_code_and_vacuous_test(tmp_path):
    root = repo(tmp_path)
    ws = workspace(root, baseline_green=True)
    try:
        (root / 'app.py').write_text('def value():\n    return 1\n\ndef unused():\n    return 2\n')
        (root / 'tests/test_new.py').write_text('def test_nothing():\n    assert 1 == 1\n')
        ok, detail = ws.verify()
        assert not ok and 'no behavior evidence' in detail
    finally:
        ws.cleanup()


def test_new_behavior_proves_itself_without_independent_check(tmp_path):
    root = repo(tmp_path)
    ws = workspace(root, baseline_green=True)
    try:
        (root / 'app.py').write_text('def value():\n    return 1\n\ndef feature():\n    return 2\n')
        (root / 'tests/test_new.py').write_text('def test_feature():\n    from app import feature\n    assert feature() == 2\n')
        ok, detail = ws.verify()
        assert ok, detail
    finally:
        ws.cleanup()


def test_acceptance_runs_again_on_landing_and_blocks_wrong_patch(tmp_path):
    root = repo(tmp_path)
    accept = (sys.executable, '-c', 'from app import feature; assert feature() == 2')
    ws = workspace(root, baseline_green=True, acceptance_check=accept)
    try:
        child = ws.session()
        Path(child.path, 'app.py').write_text('def value():\n    return 1\n\ndef feature():\n    return 3\n')
        ws.release(child)
        result = land_best_patch(ws, gate=AutoApprove())
        assert not result.success
        assert 'feature' not in (root / 'app.py').read_text()
    finally:
        ws.cleanup()


def test_pinned_baseline_detects_committed_test_weakening(tmp_path):
    root = repo(tmp_path)
    ws = workspace(root, baseline_green=False)
    (root / 'tests/test_app.py').write_text('def test_value():\n    assert True\n')
    subprocess.run(['git', 'commit', '-am', 'tamper'], cwd=root, check=True, capture_output=True)
    assert 'existing test' in ws.verify()[1]


def test_cli_wires_acceptance_scope_and_evidence(tmp_path):
    root = repo(tmp_path)
    # Baseline acceptance must fail in a test assertion, rather than fail to load.
    acceptance = f'{sys.executable} -c "import app; assert getattr(app, \'feature\', lambda: 0)() == 2"'
    def run(brief, spec, bridge, ws):
        Path(ws.path, 'app.py').write_text('def value():\n    return 1\n\ndef feature():\n    return 2\n')
        return AgentRun()
    code = main([str(root), 'add feature', '--check', f'{sys.executable} -m pytest -q',
                 '--acceptance-check', acceptance, '--allow-path', 'app.py',
                 '--no-learn', '--no-persist', '--apply', '--yes'], runner=run)
    assert code == 0
    assert 'def feature' in (root / 'app.py').read_text()


def test_green_suite_with_no_behavior_evidence_cannot_be_applied(tmp_path):
    root = repo(tmp_path)
    def run(brief, spec, bridge, ws):
        with Path(ws.path, 'app.py').open('a') as stream:
            stream.write('\ndef unused():\n    return 2\n')
        return AgentRun()
    code = main([str(root), 'add feature', '--check', f'{sys.executable} -m pytest -q',
                 '--no-learn', '--no-persist', '--apply', '--yes'], runner=run)
    assert code == 1
    assert 'unused' not in (root / 'app.py').read_text()


def test_already_passing_acceptance_is_rejected_before_any_agent_runs(tmp_path, capsys):
    root = repo(tmp_path)
    calls = []
    code = main([str(root), 'task', '--check', 'true', '--acceptance-check', 'true',
                 '--no-learn', '--no-persist'], runner=lambda *args: calls.append(args))
    assert code == 2 and not calls
    assert 'must run and fail on the baseline' in capsys.readouterr().err


def test_javascript_test_removal_is_recognized(tmp_path):
    root = repo(tmp_path)
    path = root / 'app.test.js'
    path.write_text('test("value", () => expect(value()).toBe(1));\n')
    subprocess.run(['git', 'add', '.'], cwd=root, check=True, capture_output=True)
    subprocess.run(['git', 'commit', '-qm', 'js test'], cwd=root, check=True, capture_output=True)
    ws = workspace(root, baseline_green=False)
    path.write_text('test("value", () => expect(true).toBe(true));\n')
    assert 'existing test' in ws.verify()[1]


def test_rejected_candidate_returns_failure_without_apply(tmp_path, capsys):
    root = repo(tmp_path)
    def run(brief, spec, bridge, ws):
        with Path(ws.path, 'app.py').open('a') as stream:
            stream.write('\ndef unrelated():\n    return 2\n')
        return AgentRun()
    code = main([str(root), 'implement feature', '--check', f'{sys.executable} -m pytest -q',
                 '--no-learn', '--no-persist', '--yes'], runner=run)
    assert code == 1
    output = capsys.readouterr().out
    assert 'no candidate passed verification' in output
    assert 're-run with --apply' not in output
    assert 'def unrelated' not in (root / 'app.py').read_text()
