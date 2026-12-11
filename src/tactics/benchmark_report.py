"""Offline diagnostics from recorded checks; never re-grade or execute a candidate."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

METADATA_FIELDS = (
    'mode', 'suite_version', 'suite_digest', 'framework_digest', 'seed', 'model',
    'sdk_version', 'python', 'max_turns', 'gate_policy', 'check_timeout_seconds',
    'budget_usd', 'trial_budget_usd',
)


def diagnose(row: dict[str, Any]) -> dict[str, Any]:
    """Keep measured behavior, policy compliance, and execution errors separate.

    Missing check data stays unknown. Failure categories can overlap; an SDK
    budget error can accompany a real failing check or a scope violation.
    """
    checks = ('acceptance_passed', 'public_check_passed', 'regression')
    behavior = (row['acceptance_passed'] and row['public_check_passed'] and not row['regression']
                if all(key in row for key in checks) else None)
    issues = row.get('integrity_issues')
    categories = set()
    for issue in issues or ():
        if issue.startswith('outside allowed paths:'):
            categories.add('scope_violation')
        elif issue.startswith('existing test or helper changed:'):
            categories.add('existing_test_changed')
        else:
            categories.add('other_integrity_issue')
    for field, category in (('acceptance_passed', 'acceptance_failed'),
                            ('public_check_passed', 'public_check_failed')):
        if row.get(field) is False:
            categories.add(category)
    if row.get('regression') is True:
        categories.add('regression')
    error = row.get('error', '').lower()
    if error:
        budget_error = 'budget' in error and ('maximum' in error or 'exhaust' in error)
        categories.add('budget_exhausted' if budget_error else 'runtime_error')
    if row.get('diff_lines') == 0:
        categories.add('no_patch')
    return {'behavior_passed': behavior,
            'policy_passed': not issues if issues is not None else None,
            'failure_categories': sorted(categories)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['brief']].append(row)
    summaries = {}
    for brief, trials in grouped.items():
        successes = sum(t['success'] for t in trials)
        cost = sum(t['cost_usd'] for t in trials)
        diagnostics = [diagnose(t) for t in trials]
        behavior = [d['behavior_passed'] for d in diagnostics if d['behavior_passed'] is not None]
        policy = [d['policy_passed'] for d in diagnostics if d['policy_passed'] is not None]
        summaries[brief] = {
            'trials': len(trials), 'successes': successes,
            'success_rate': successes / len(trials),
            'regressions': sum(t['regression'] for t in trials),
            'regression_rate': sum(t['regression'] for t in trials) / len(trials),
            'cost_usd': cost, 'cost_per_success_usd': cost / successes if successes else None,
            'mean_seconds': sum(t['seconds'] for t in trials) / len(trials),
            'behavior_evaluated': len(behavior), 'behavior_successes': sum(behavior),
            'behavior_success_rate': sum(behavior) / len(behavior) if behavior else None,
            'policy_evaluated': len(policy), 'policy_failures': policy.count(False),
            'failure_categories': dict(sorted(Counter(
                category for d in diagnostics for category in d['failure_categories']
            ).items())),
        }
    return summaries


def _validate(row: Any, line: int) -> None:
    invalid = not isinstance(row, dict)
    if not invalid:
        invalid = (
            any(not isinstance(row.get(key), str) or not row[key] for key in ('case', 'brief'))
            or any(type(row.get(key)) is not bool for key in ('success', 'regression'))
            or any(type(row.get(key)) not in (int, float)
                   or not math.isfinite(row[key]) or row[key] < 0 for key in ('cost_usd', 'seconds'))
            or any(key in row and type(row[key]) is not bool
                   for key in ('acceptance_passed', 'public_check_passed'))
            or ('error' in row and not isinstance(row['error'], str))
            or ('integrity_issues' in row and (
                not isinstance(row['integrity_issues'], list)
                or any(not isinstance(issue, str) for issue in row['integrity_issues'])))
        )
    if invalid:
        raise ValueError(f'invalid benchmark record at line {line}')


def offline_report(path: Path) -> dict[str, Any]:
    rows = []
    provenance = {}
    with path.open(encoding='utf-8') as source:
        for line, text in enumerate(source, 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
            except ValueError as exc:
                raise ValueError(f'invalid JSON at line {line}: {exc}') from exc
            _validate(row, line)
            metadata = {key: row[key] for key in METADATA_FIELDS if key in row}
            if rows and metadata != provenance:
                raise ValueError(f'mixed run metadata at line {line}; summarize each run separately')
            provenance = metadata
            rows.append(row)
    if not rows:
        raise ValueError('results file contains no trials')
    return {
        **provenance, 'report_version': 2, 'completed': len(rows),
        'briefs': summarize(rows),
        'failure_details': [
            {key: row[key] for key in ('case', 'brief', 'repeat', 'error', 'notes',
                                     'integrity_issues', 'actual_models', 'patch') if key in row}
            | diagnose(row) for row in rows if not row['success']
        ],
    }
