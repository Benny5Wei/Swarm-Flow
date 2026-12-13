#!/usr/bin/env python3
"""Create read-only safety reports for recorded Gate-C PositionCommand logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarmcv.expert.swarm_formation.trajectory_safety import (
    TrajectoryAuditLimits,
    audit_episode,
    summarize_batch,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--episode-dir", type=Path)
    source.add_argument("--batch-dir", type=Path)
    parser.add_argument("--output", type=Path, help="single-episode report path")
    parser.add_argument("--output-dir", type=Path, help="new batch audit directory")
    parser.add_argument("--max-receive-latency", type=float, default=0.25)
    parser.add_argument("--max-command-gap", type=float, default=0.05)
    parser.add_argument("--max-speed", type=float, default=3.0)
    parser.add_argument("--max-acceleration", type=float, default=6.0)
    parser.add_argument("--max-position-step", type=float, default=0.10)
    parser.add_argument("--max-velocity-step", type=float, default=0.20)
    parser.add_argument("--min-separation", type=float, default=1.5)
    parser.add_argument("--separation-sample-period", type=float, default=0.01)
    parser.add_argument("--expected-formation-side", type=float, default=2.5)
    parser.add_argument("--terminal-center-tolerance", type=float, default=0.25)
    parser.add_argument("--terminal-side-tolerance", type=float, default=0.25)
    parser.add_argument("--terminal-speed-max", type=float, default=0.10)
    return parser


def _limits(args: argparse.Namespace) -> TrajectoryAuditLimits:
    return TrajectoryAuditLimits(
        max_receive_latency_s=args.max_receive_latency,
        max_command_gap_s=args.max_command_gap,
        max_speed_mps=args.max_speed,
        max_acceleration_mps2=args.max_acceleration,
        max_position_step_m=args.max_position_step,
        max_velocity_step_mps=args.max_velocity_step,
        min_inter_uav_separation_m=args.min_separation,
        separation_sample_period_s=args.separation_sample_period,
        expected_formation_side_m=args.expected_formation_side,
        terminal_center_tolerance_m=args.terminal_center_tolerance,
        terminal_side_tolerance_m=args.terminal_side_tolerance,
        terminal_speed_max_mps=args.terminal_speed_max,
    )


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    limits = _limits(args)

    if args.episode_dir is not None:
        if args.output is None or args.output_dir is not None:
            parser.error("--episode-dir requires --output and does not accept --output-dir")
        report = audit_episode(args.episode_dir, limits)
        _write(args.output, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        raise SystemExit(0 if report["status"] == "passed" else 1)

    if args.output_dir is None or args.output is not None:
        parser.error("--batch-dir requires --output-dir and does not accept --output")
    episode_dirs: List[Path] = sorted(
        path for path in args.batch_dir.glob("episode-*") if path.is_dir()
    )
    if not episode_dirs:
        parser.error("--batch-dir contains no episode-* directories")
    reports = []
    for episode_dir in episode_dirs:
        report = audit_episode(episode_dir, limits)
        reports.append(report)
        _write(args.output_dir / episode_dir.name / "trajectory_safety_report.json", report)
    aggregate = summarize_batch(args.batch_dir, reports, limits)
    _write(args.output_dir / "trajectory_safety_repeatability.json", aggregate)
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    raise SystemExit(0 if aggregate["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
