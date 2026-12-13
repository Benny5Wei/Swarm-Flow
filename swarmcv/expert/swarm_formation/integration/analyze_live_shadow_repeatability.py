#!/usr/bin/env python3
"""Aggregate repeated Gate-C planner-only shadow episodes.

Every episode must independently pass transport/readiness/goal-dispatch,
produce zero first-trajectory failures, preserve both AirSim process IDs, and
pass the existing real-LiDAR avoidance analysis.  This script performs no
AirSim or ROS calls and never publishes commands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Dict, Iterable, List


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def read_key_values(path: Path) -> Dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def numeric_summary(values: Iterable[float]) -> dict:
    items = list(values)
    if not items:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": min(items),
        "max": max(items),
        "mean": statistics.fmean(items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    episodes: List[dict] = []
    waits_by_drone = {str(index): [] for index in range(3)}
    drone2_clearances = []
    drone2_increases = []
    drone2_detours = []
    drone2_floor_clearances = []

    for episode_path in args.episodes:
        episode_path = episode_path.resolve()
        result = read_json(episode_path / "result.json")
        avoidance = read_json(episode_path / "avoidance_analysis.json")
        transport = read_json(episode_path / "transport-readiness.json")
        readiness = read_json(episode_path / "shadow/live-readiness.json")
        staged = read_json(episode_path / "shadow/staged-goal.json")
        safety = read_key_values(episode_path / "safety-after.txt")

        checks = {
            "episode_status_passed": result.get("status") == "passed",
            "all_requested_frames_received": (
                result.get("frames_received") == result.get("frames_sent")
                and result.get("frames_received") == result.get("full_observation_frames_recorded")
            ),
            "transport_readiness_passed": transport.get("status") == "passed",
            "ros_readiness_passed": readiness.get("status") == "passed",
            "staged_goal_dispatch_passed": staged.get("status") == "passed",
            "zero_first_trajectory_failures": result.get("planner_first_trajectory_failure_count") == 0,
            "avoidance_analysis_passed": avoidance.get("status") == "passed",
            "all_three_obstacle_clearances_passed": (
                avoidance.get("all_three_planned_paths_meet_clearance_threshold") is True
            ),
            "all_three_virtual_floor_clearances_passed": (
                avoidance.get("all_three_planned_paths_meet_virtual_floor_clearance") is True
            ),
            "all_three_finite_commands": avoidance.get("all_three_drones_emitted_finite_commands") is True,
            "docker_network_none": result.get("docker_network_mode") == "none",
            "commands_not_forwarded": result.get("planner_commands_forwarded_to_airsim") is False,
            "collection_pid_unchanged": safety.get("existing_collection_same_pid") == "true",
            "isolated_pid_unchanged": safety.get("isolated_instance_same_pid") == "true",
        }

        waits = result.get("first_trajectory_wait_s_by_drone", {})
        for index in range(3):
            value = waits.get(str(index))
            if isinstance(value, (int, float)):
                waits_by_drone[str(index)].append(float(value))

        drone2 = avoidance.get("drone_analysis", {}).get("2", {})
        for destination, key in (
            (drone2_clearances, "planned_polyline_minimum_distance_to_inferred_surface_m"),
            (drone2_increases, "clearance_increase_over_direct_segment_m"),
            (drone2_detours, "maximum_planned_deviation_from_direct_segment_m"),
            (drone2_floor_clearances, "virtual_floor_clearance_m"),
        ):
            value = drone2.get(key)
            if isinstance(value, (int, float)):
                destination.append(float(value))

        episodes.append({
            "path": str(episode_path),
            "status": "passed" if all(checks.values()) else "failed",
            "checks": checks,
            "frames_received": result.get("frames_received"),
            "first_trajectory_failure_count": result.get("planner_first_trajectory_failure_count"),
            "first_trajectory_wait_s_by_drone": waits,
            "drone_2_planned_clearance_m": drone2.get(
                "planned_polyline_minimum_distance_to_inferred_surface_m"
            ),
            "drone_2_clearance_increase_m": drone2.get("clearance_increase_over_direct_segment_m"),
            "drone_2_maximum_detour_m": drone2.get("maximum_planned_deviation_from_direct_segment_m"),
            "drone_2_virtual_floor_clearance_m": drone2.get("virtual_floor_clearance_m"),
        })

    passed_count = sum(item["status"] == "passed" for item in episodes)
    aggregate = {
        "status": "passed" if passed_count == len(episodes) else "failed",
        "kind": "gate_c_live_shadow_repeatability",
        "episode_count": len(episodes),
        "passed_episode_count": passed_count,
        "zero_first_trajectory_failure_episode_count": sum(
            item["first_trajectory_failure_count"] == 0 for item in episodes
        ),
        "first_trajectory_wait_s_by_drone": {
            key: numeric_summary(values) for key, values in waits_by_drone.items()
        },
        "drone_2_planned_clearance_m": numeric_summary(drone2_clearances),
        "drone_2_clearance_increase_m": numeric_summary(drone2_increases),
        "drone_2_maximum_detour_m": numeric_summary(drone2_detours),
        "drone_2_virtual_floor_clearance_m": numeric_summary(drone2_floor_clearances),
        "episodes": episodes,
        "planner_commands_forwarded_to_airsim": False,
        "scope": "repeatability of planner-only shadow evidence; no PositionCommand was executed by AirSim",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    if aggregate["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
