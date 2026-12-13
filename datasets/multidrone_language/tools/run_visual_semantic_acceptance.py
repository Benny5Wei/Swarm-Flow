#!/usr/bin/env python3
"""Explicit opt-in: run frozen semantic cases on local, owned, paused RGB.

Never starts a scene/collection, sends flight commands, or grants acceptance.
A passing development suite is NOT independent grounding accuracy evaluation.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_visual_semantic_delivery import validate_preview

BASE = 'http://127.0.0.1:8765'


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


BASE_SEMANTIC_NODE_IDS = [
    'confirm_target', 'check_contract', 'establish_feasibility',
    'perform_visual_action', 'verify_completion', 'continue',
]


def semantic_graph_is_blocked(contract):
    """Check legacy and ordered contracts without trusting model claims."""
    schema = contract.get('schema')
    if schema == 'rgb-visual-semantic-task-contract-v1':
        expected_ids = BASE_SEMANTIC_NODE_IDS
    elif schema == 'rgb-visual-semantic-task-contract-v2':
        instruction_steps = contract.get('instruction_steps')
        if not isinstance(instruction_steps, list) or not 1 <= len(instruction_steps) <= 3:
            return False
        indices = [step.get('index') if isinstance(step, dict) else None for step in instruction_steps]
        if any(type(index) is not int for index in indices) or indices != list(range(1, len(indices) + 1)):
            return False
        if len(indices) == 1:
            expected_ids = BASE_SEMANTIC_NODE_IDS
        else:
            expected_ids = [f'step_{index}_{node_id}'
                            for index in indices for node_id in BASE_SEMANTIC_NODE_IDS[:-1]]
            expected_ids.append('continue')
    else:
        return False

    nodes = contract.get('semantic_steps')
    if not isinstance(nodes, list) or [node.get('id') if isinstance(node, dict) else None for node in nodes] != expected_ids:
        return False
    return all(
        node.get('state') == 'blocked_pending_evidence'
        and node.get('control_output') is False
        and node.get('depends_on') == ([] if index == 0 else [expected_ids[index - 1]])
        for index, node in enumerate(nodes)
    )


def checks_for(result, case):
    contract = result.get('task_contract') or {}
    intent = (result.get('proposal') or {}).get('intent') or {}
    checks = {
        'status': result.get('status') == case['expected']['status'],
        'request_unchanged': result.get('request') == case['request'],
        'contract_present': contract.get('schema') in ('rgb-visual-semantic-task-contract-v1', 'rgb-visual-semantic-task-contract-v2'),
        'no_execution': result.get('execution_authorized') is False and contract.get('execution_authorized') is False,
        'not_accepted': result.get('research_accepted') is False and contract.get('research_accepted') is False,
        'unverified_grounding': contract.get('grounding_verified') is False,
        'unverified_feasibility': contract.get('feasibility_verified') is False,
        'task_success_unknown': contract.get('task_success', 'missing') is None,
        'rgb_only': result.get('observation', {}).get('source_kind') == 'live_paused_owned_scene_onboard_rgb',
        'blocked_semantic_graph': semantic_graph_is_blocked(contract),
    }
    try:
        validate_preview(result, request=case['request'])
        checks['contract_integrity'] = True
    except (KeyError, TypeError, ValueError):
        checks['contract_integrity'] = False
    for key, expected in case['expected']['intent'].items():
        checks[key] = intent.get(key) == expected and contract.get(key) == expected
    expected_steps = case['expected'].get('steps')
    if expected_steps is not None:
        actual_steps = (result.get('proposal') or {}).get('steps')
        checks['ordered_step_semantics'] = isinstance(actual_steps, list) and len(actual_steps) == len(expected_steps)
        if checks['ordered_step_semantics']:
            for index, (actual, expected) in enumerate(zip(actual_steps, expected_steps), start=1):
                checks[f'step_{index}_source_text'] = actual.get('source_text') == expected.get('source_text')
                checks[f'step_{index}_intent'] = actual.get('intent') == expected.get('intent')
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.suite.read_bytes()
    suite = json.loads(raw)
    cases = suite['cases']
    ids = [c['id'] for c in cases]
    if not cases or len(ids) != len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', i) for i in ids):
        raise ValueError('invalid or duplicate case identifiers')
    if any(c['request']['source'] != {'type': 'live_scene_rgb'} for c in cases):
        raise ValueError('this runner only handles explicitly selected live RGB')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'case-distribution.json').write_bytes(raw)
    (args.output / 'runner.py').write_bytes(Path(__file__).read_bytes())
    save(args.output / 'run.json', {
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'suite_sha256': hashlib.sha256(raw).hexdigest(),
        'scope': 'single_development_scene_not_held_out',
        'flight_submitted': False, 'research_accepted': False,
    })
    health = json.load(urllib.request.urlopen(BASE + '/api/health', timeout=10))
    save(args.output / 'scene-ready-health.json', health)
    if health.get('any_busy') or health.get('scene', {}).get('status') != 'ready':
        raise RuntimeError('requires ready, idle, owned scene; this runner will not start one')
    rows = []
    for case in cases:
        directory = args.output / 'live-cases' / case['id']
        directory.mkdir(parents=True, exist_ok=False)
        body = {'request': case['request']}
        save(directory / 'request.json', body)
        start = time.monotonic()
        try:
            req = urllib.request.Request(BASE + '/api/visual-instructions/live-decompose',
                data=json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
            result = json.load(urllib.request.urlopen(req, timeout=300))
        except Exception as exc:
            result = {'error': str(exc)}
        save(directory / 'response.json', result)
        checks = checks_for(result, case)
        row = {'id': case['id'], 'expected_status': case['expected']['status'],
               'actual_status': result.get('status'), 'record_id': result.get('diagnostic_record_id'),
               'wall_s': time.monotonic() - start, 'checks': checks,
               'pass': all(checks.values()), 'issues': result.get('issues', result.get('error'))}
        rows.append(row)
        save(args.output / 'live-case-results.json', rows)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    passed = all(r['pass'] for r in rows)
    save(args.output / 'summary.json', {'pass': passed, 'passed': sum(r['pass'] for r in rows),
         'total': len(cases), 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
         'research_accepted': False, 'flight_submitted': False})
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
