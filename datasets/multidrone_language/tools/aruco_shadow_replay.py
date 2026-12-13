#!/usr/bin/env python3
"""Run native OpenCV ArUco grounding over a real static RGB-D package.

This command writes diagnostics only. It does not alter packets, infer scene
truth, certify calibration, or expose a control output.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'service'))
from rgbd import RGBDError, sha256, write_json  # noqa: E402
from rgbd_validation import load_packet, policy_observation  # noqa: E402
from visual_shadow import (ArucoStaticMarkerDetector, run_shadow,
                           source_identity_from_packet)  # noqa: E402


def packet_paths(package):
    root = package / 'episode/policy/rgbd'
    if not root.is_dir() or root.is_symlink():
        raise RGBDError(f'RGB-D archive is missing or is a symlink: {root}')
    paths = sorted((path for path in root.iterdir()
                    if path.is_dir() and re.fullmatch(r'[0-9]{8}', path.name)),
                   key=lambda path: path.name)
    if not paths:
        raise RGBDError('RGB-D archive contains no packet directories')
    return paths


def summarize_records(records):
    observations = [item for record in records
                    for item in record['vehicle_status'].values()]
    attempt_count = len(observations)
    single_candidate_count = sum(item.get('candidate_count') == 1
                                 for item in observations)
    grounded_count = sum(item.get('status') == 'observed'
                         for item in observations)
    status_counts = Counter(item.get('status', 'missing') for item in observations)
    return {
        'camera_frame_attempt_count': attempt_count,
        'rgb': {
            'single_candidate_count': single_candidate_count,
            'single_candidate_fraction': (single_candidate_count / attempt_count
                                          if attempt_count else None),
            'every_camera_frame_has_exactly_one_candidate': (
                attempt_count > 0 and single_candidate_count == attempt_count),
        },
        'rgbd_grounding': {
            'observed_count': grounded_count,
            'observed_fraction': grounded_count / attempt_count if attempt_count else None,
            'every_camera_frame_grounded': attempt_count > 0 and grounded_count == attempt_count,
        },
        'grounding_status_counts': dict(sorted(status_counts.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path,
                        help='immutable visual-static-capture package directory')
    parser.add_argument('--binary', required=True, type=Path,
                        help='compiled native aruco_marker_detector executable')
    parser.add_argument('--output-root', required=True, type=Path,
                        help='new/no-overwrite shadow diagnostics directory')
    parser.add_argument('--report', required=True, type=Path,
                        help='new/no-overwrite replay report path')
    parser.add_argument('--target-id', type=int, default=0,
                        help='public fiducial ID to ground (default: 0)')
    parser.add_argument('--instruction', default='locate fiducial marker id 0',
                        help='public text recorded with the detector contract')
    args = parser.parse_args()
    package = args.package.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    try:
        if not package.is_dir() or package.is_symlink():
            raise RGBDError('package must be an existing non-symlink directory')
        if report_path.exists() or report_path.is_symlink():
            raise RGBDError('replay report exists; refusing overwrite')
        if output_root.exists() or output_root.is_symlink():
            raise RGBDError('shadow output root exists; refusing overwrite')
        scene_path = package / 'scene_manifest.json'
        scene = json.loads(scene_path.read_text(encoding='utf-8'))
        targets = scene.get('fiducial_targets')
        if not isinstance(targets, list) or not any(item.get('fiducial_id') == args.target_id for item in targets):
            raise RGBDError(f'scene manifest does not declare target fiducial ID {args.target_id}')
        detector = ArucoStaticMarkerDetector(args.binary, target_id=args.target_id)
        output_root.mkdir(parents=True, exist_ok=False)
        records = []
        for packet_path in packet_paths(package):
            data, _ = load_packet(packet_path)
            cutoff = max(stamp for item in data['vehicles'].values()
                         for stamp in item['timestamps_ns'].values())
            observation = policy_observation(packet_path, cutoff_ns=cutoff,
                                             instruction=args.instruction)
            record = run_shadow(
                observation,
                detector,
                output_root=output_root,
                packet_manifest_sha256=sha256(packet_path / 'packet.json'),
                source_identity=source_identity_from_packet(data),
                min_confidence=0.5,
                min_valid_fraction=0.8,
            )
            records.append({
                'capture_id': packet_path.name,
                'source_packet_manifest_sha256': sha256(packet_path / 'packet.json'),
                'vehicle_status': {
                    name: {
                        'status': item['status'],
                        'candidate_count': item['candidate_count'],
                        'detections': item['detections'],
                        'depth_valid_fraction': item.get('diagnostic_depth_valid_fraction'),
                        'rgb_depth_delta_ns': item['rgb_depth_delta_ns'],
                    }
                    for name, item in sorted(record['vehicles'].items())
                },
            })
        summary = summarize_records(records)
        report = {
            'schema': 'aruco-static-shadow-replay-v2',
            'status': 'complete',
            'package': str(package),
            'capture_set_id': scene.get('capture_set_id'),
            'scene_manifest_sha256': sha256(scene_path),
            'target_fiducial_id': args.target_id,
            'instruction': args.instruction,
            'detector': detector.identity(),
            'captures': records,
            'summary': summary,
            'rgbd_registration_verified': False,
            'physical_registration_verified': False,
            'research_ready': False,
            'execution_enabled': False,
            'control_output': None,
            'scope': 'native OpenCV ArUco RGB-D shadow diagnostics only; no calibration or flight acceptance',
        }
        write_json(report_path, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (RGBDError, ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({'status': 'rejected', 'error': str(exc),
                          'physical_registration_verified': False,
                          'research_ready': False, 'execution_enabled': False},
                         ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
