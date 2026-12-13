#!/usr/bin/env python3
"""Offline verification of a dedicated ComputerVision static RGB-D capture set."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'service'))
from rgbd import RGBDError, write_json
from visual_static_capture import StaticCaptureError, _canonical_sha256, analyze_static_capture_set
from visual_shadow import ArucoStaticMarkerDetector, GreenStaticMarkerDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path,
                        help='explicit immutable episode/policy/rgbd archive root')
    parser.add_argument('--manifest', type=Path,
                        help='explicit static-capture provenance, calibration and detection assertions')
    parser.add_argument('--report', type=Path,
                        help='new report path; existing reports are never overwritten')
    parser.add_argument('--detector', required=True, choices=('green-marker', 'aruco-native'),
                        help='explicit detector implementation; must match the frozen identity hash in the manifest')
    parser.add_argument('--aruco-binary', type=Path,
                        help='required native OpenCV ArUco helper when --detector=aruco-native')
    parser.add_argument('--aruco-target-id', type=int,
                        help='optional exact marker ID filter for the ArUco detector')
    parser.add_argument('--print-detector-identity', action='store_true',
                        help='print canonical detector identity and hash, without analyzing a capture set')
    args = parser.parse_args()
    try:
        if args.detector == 'aruco-native':
            if args.aruco_binary is None:
                raise StaticCaptureError('--aruco-binary is required for --detector=aruco-native')
            detector = ArucoStaticMarkerDetector(args.aruco_binary, target_id=args.aruco_target_id)
        else:
            if args.aruco_binary is not None or args.aruco_target_id is not None:
                raise StaticCaptureError('ArUco options require --detector=aruco-native')
            detector = GreenStaticMarkerDetector()
        if args.print_detector_identity:
            identity = detector.identity()
            print(json.dumps({'detector': identity,
                              'detector_identity_sha256': _canonical_sha256(identity)},
                             ensure_ascii=False, indent=2))
            return 0
        if args.archive is None or args.manifest is None or args.report is None:
            raise StaticCaptureError('--archive, --manifest, and --report are required for capture analysis')
        if args.report.exists() or args.report.is_symlink():
            raise StaticCaptureError('report exists; refusing overwrite')
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        report = analyze_static_capture_set(args.archive, manifest, detector=detector)
        write_json(args.report, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['detection_assertions_pass'] and report['rgbd_numeric_assertions_pass'] else 2
    except (StaticCaptureError, RGBDError, ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({'status': 'rejected', 'error': str(exc),
                          'physical_registration_verified': False,
                          'research_ready': False, 'execution_enabled': False},
                         ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
