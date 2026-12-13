#!/usr/bin/env python3
"""Independent RGB evidence audit and optional static-observation task replay.

Engineering checks only, never a research acceptance certificate. Safety uses
recorded collector gates; task success is re-evaluated from original RGB/state.
No UE, control RPC, depth loading, or scene-truth detector input is involved.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'service'))
from visual_rgb import audit_rgb_artifacts, sha256, write_json
from rgb_visual_task import evaluate_episode, full_flight_safety_pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True,
                        help='New external directory; existing paths are never overwritten')
    args = parser.parse_args()
    root, out = args.episode.resolve(), args.output.resolve()
    if out.exists() or out == root or root in out.parents:
        parser.error('--output must be a new directory outside the source episode')
    out.mkdir(parents=True, exist_ok=False)
    result = {
        'schema': 'independent-rgb-episode-check-v1',
        'source_episode': str(root),
        'artifact_audit': audit_rgb_artifacts(root),
        'research_accepted': False,
        'scope': 'artifact_integrity_only',
        'task': None,
        'errors': [],
        'source_evidence_sha256': {},
    }
    if result['artifact_audit']['pass']:
        try:
            session = json.loads((root / 'config/visual/session.json').read_text())
            task_required = session.get('task_request_sha256') is not None
            instruction = root / 'instruction.json'
            req = json.loads(instruction.read_text()) if instruction.is_file() else {}
            if task_required and 'visual_task' not in req:
                raise ValueError('frozen task contract exists but source instruction/task is missing')
            if 'visual_task' in req:
                result['scope'] = 'rgb_task_redetection_with_recorded_collector_safety_gates'
                plan = json.loads((root / 'config/resolved-execution-plan.json').read_text())
                quality = json.loads((root / 'quality_report.json').read_text())
                safety = full_flight_safety_pass(quality.get('checks'), req)
                result['task'] = evaluate_episode(root, req, plan, safety_pass=safety,
                                                  output_dir=out / 'task')
            for rel in ('instruction.json', 'config/resolved-execution-plan.json',
                        'config/visual/session.json', 'config/visual/task-request.json',
                        'quality_report.json', 'trajectory/all_drones.csv'):
                if (root / rel).is_file():
                    result['source_evidence_sha256'][rel] = sha256(root / rel)
        except Exception as exc:
            result['errors'].append(f'{type(exc).__name__}: {exc}')
    result['pass'] = (result['artifact_audit']['pass'] and not result['errors'] and
                      (result['task'] is None or result['task']['task_success'] is True))
    write_json(out / 'report.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
