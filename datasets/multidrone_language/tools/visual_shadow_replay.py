#!/usr/bin/env python3
"""Run deterministic static-marker vision on one integrity-checked RGB-D packet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'service'))
from rgbd import RGBDError, sha256
from rgbd_validation import load_packet, policy_observation
from visual_shadow import GreenStaticMarkerDetector, run_shadow, source_identity_from_packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', required=True, type=Path,
                        help='one immutable eight-digit directory inside an RGB-D archive')
    parser.add_argument('--instruction', required=True,
                        help='public task text passed with RGB only to the detector')
    parser.add_argument('--output-root', required=True, type=Path,
                        help='new/no-overwrite shadow output directory')
    parser.add_argument('--min-confidence', type=float, default=0.35)
    parser.add_argument('--min-valid-fraction', type=float, default=0.8)
    args = parser.parse_args()
    try:
        data, _ = load_packet(args.packet)
        cutoff = max(stamp for item in data['vehicles'].values()
                     for stamp in item['timestamps_ns'].values())
        observation = policy_observation(args.packet, cutoff_ns=cutoff,
                                         instruction=args.instruction)
        result = run_shadow(
            observation,
            GreenStaticMarkerDetector(),
            output_root=args.output_root,
            packet_manifest_sha256=sha256(args.packet / 'packet.json'),
            source_identity=source_identity_from_packet(data),
            min_confidence=args.min_confidence,
            min_valid_fraction=args.min_valid_fraction,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RGBDError, ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({'pass': False, 'error': str(exc), 'execution_enabled': False},
                         ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
