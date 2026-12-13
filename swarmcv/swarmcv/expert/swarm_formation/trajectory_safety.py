"""Offline safety audit for recorded Swarm-Formation PositionCommand streams.

The audit is deliberately read-only.  It consumes append-only shadow logs and
returns evidence about timestamps, dynamics, bounds, terminal formation, and
pairwise separation.  It has no AirSim or ROS dependency and cannot forward a
planner command.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
EXPECTED_VEHICLE_IDS = ("Drone1", "Drone2", "Drone3")


@dataclass(frozen=True)
class TrajectoryAuditLimits:
    """Conservative Gate-C limits for recorded, unexecuted references."""

    max_receive_latency_s: float = 0.25
    max_command_gap_s: float = 0.05
    max_speed_mps: float = 3.0
    max_acceleration_mps2: float = 6.0
    max_position_step_m: float = 0.10
    max_velocity_step_mps: float = 0.20
    min_inter_uav_separation_m: float = 1.5
    separation_sample_period_s: float = 0.01
    enu_min_m: Vec3 = (-100.0, -100.0, -5.0)
    enu_max_m: Vec3 = (100.0, 100.0, 30.0)
    expected_formation_side_m: float = 2.5
    terminal_center_tolerance_m: float = 0.25
    terminal_side_tolerance_m: float = 0.25
    terminal_speed_max_mps: float = 0.10

    def __post_init__(self) -> None:
        positive = (
            self.max_receive_latency_s,
            self.max_command_gap_s,
            self.max_speed_mps,
            self.max_acceleration_mps2,
            self.max_position_step_m,
            self.max_velocity_step_mps,
            self.min_inter_uav_separation_m,
            self.separation_sample_period_s,
            self.expected_formation_side_m,
            self.terminal_center_tolerance_m,
            self.terminal_side_tolerance_m,
            self.terminal_speed_max_mps,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("trajectory audit limits must be positive and finite")
        if len(self.enu_min_m) != 3 or len(self.enu_max_m) != 3:
            raise ValueError("ENU bounds must contain exactly three values")
        if not all(math.isfinite(value) for value in self.enu_min_m + self.enu_max_m):
            raise ValueError("ENU bounds must be finite")
        if any(low >= high for low, high in zip(self.enu_min_m, self.enu_max_m)):
            raise ValueError("each ENU minimum must be below its maximum")


@dataclass(frozen=True)
class CommandSample:
    vehicle_id: str
    header_stamp_s: float
    received_ros_time_s: float
    position_enu_m: Vec3
    velocity_enu_mps: Vec3
    acceleration_enu_mps2: Vec3
    yaw_enu_rad: float
    trajectory_id: int
    trajectory_flag: int


def _norm(value: Sequence[float]) -> float:
    return math.sqrt(sum(float(component) ** 2 for component in value))


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))


def _finite_float(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("%s is not finite" % label)
    return result


def _vec3(value: Any, label: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("%s must contain exactly three values" % label)
    result = tuple(_finite_float(component, label) for component in value)
    return result  # type: ignore[return-value]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("%s must contain a JSON object" % path)
    return value


def _read_command_log(path: Path, expected_vehicle_id: str) -> Tuple[List[CommandSample], List[str], Optional[str]]:
    samples: List[CommandSample] = []
    errors: List[str] = []
    if not path.is_file():
        return samples, ["missing command log: %s" % path], None
    digest = _sha256(path)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record is not a JSON object")
            if row.get("record_type") != "raw_ros_position_command_enu":
                raise ValueError("unexpected record_type")
            if row.get("finite") is not True:
                raise ValueError("finite flag is not true")
            if row.get("frame_id") != "world":
                raise ValueError("frame_id is not world")
            vehicle_id = str(row.get("vehicle_id", ""))
            if vehicle_id != expected_vehicle_id:
                raise ValueError("vehicle_id %r does not match %r" % (vehicle_id, expected_vehicle_id))
            sample = CommandSample(
                vehicle_id=vehicle_id,
                header_stamp_s=_finite_float(row.get("header_stamp_s"), "header_stamp_s"),
                received_ros_time_s=_finite_float(row.get("received_ros_time_s"), "received_ros_time_s"),
                position_enu_m=_vec3(row.get("position_enu_m"), "position_enu_m"),
                velocity_enu_mps=_vec3(row.get("velocity_enu_mps"), "velocity_enu_mps"),
                acceleration_enu_mps2=_vec3(row.get("acceleration_enu_mps2"), "acceleration_enu_mps2"),
                yaw_enu_rad=_finite_float(row.get("yaw_enu_rad"), "yaw_enu_rad"),
                trajectory_id=int(row.get("trajectory_id")),
                trajectory_flag=int(row.get("trajectory_flag")),
            )
            samples.append(sample)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append("line %d: %s" % (line_number, exc))
    return samples, errors, digest


def _max_with_index(values: Sequence[float]) -> Tuple[Optional[float], Optional[int]]:
    if not values:
        return None, None
    index = max(range(len(values)), key=lambda item: values[item])
    return values[index], index


def _audit_stream(samples: Sequence[CommandSample], errors: Sequence[str], limits: TrajectoryAuditLimits) -> Dict[str, Any]:
    if not samples:
        checks = {
            "records_present": False,
            "records_parseable_and_finite": not errors,
            "timestamps_strictly_increasing": False,
            "command_gaps_within_limit": False,
            "receive_latency_within_limit": False,
            "speed_within_limit": False,
            "acceleration_within_limit": False,
            "position_steps_within_limit": False,
            "velocity_steps_within_limit": False,
            "positions_within_bounds": False,
        }
        return {"status": "failed", "checks": checks, "parse_errors": list(errors), "record_count": 0}

    timestamps = [sample.header_stamp_s for sample in samples]
    gaps = [right - left for left, right in zip(timestamps, timestamps[1:])]
    latencies = [sample.received_ros_time_s - sample.header_stamp_s for sample in samples]
    speeds = [_norm(sample.velocity_enu_mps) for sample in samples]
    accelerations = [_norm(sample.acceleration_enu_mps2) for sample in samples]
    position_steps = [
        _distance(left.position_enu_m, right.position_enu_m)
        for left, right in zip(samples, samples[1:])
    ]
    velocity_steps = [
        _distance(left.velocity_enu_mps, right.velocity_enu_mps)
        for left, right in zip(samples, samples[1:])
    ]
    bounds_violations = [
        index
        for index, sample in enumerate(samples)
        if any(
            value < low or value > high
            for value, low, high in zip(sample.position_enu_m, limits.enu_min_m, limits.enu_max_m)
        )
    ]

    maximum_gap, maximum_gap_index = _max_with_index(gaps)
    maximum_latency, maximum_latency_index = _max_with_index(latencies)
    maximum_speed, maximum_speed_index = _max_with_index(speeds)
    maximum_acceleration, maximum_acceleration_index = _max_with_index(accelerations)
    maximum_position_step, maximum_position_step_index = _max_with_index(position_steps)
    maximum_velocity_step, maximum_velocity_step_index = _max_with_index(velocity_steps)

    checks = {
        "records_present": len(samples) >= 2,
        "records_parseable_and_finite": not errors,
        "timestamps_strictly_increasing": all(gap > 0.0 for gap in gaps),
        "command_gaps_within_limit": bool(gaps) and all(0.0 < gap <= limits.max_command_gap_s for gap in gaps),
        "receive_latency_within_limit": all(0.0 <= value <= limits.max_receive_latency_s for value in latencies),
        "speed_within_limit": all(value <= limits.max_speed_mps for value in speeds),
        "acceleration_within_limit": all(value <= limits.max_acceleration_mps2 for value in accelerations),
        "position_steps_within_limit": all(value <= limits.max_position_step_m for value in position_steps),
        "velocity_steps_within_limit": all(value <= limits.max_velocity_step_mps for value in velocity_steps),
        "positions_within_bounds": not bounds_violations,
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "parse_errors": list(errors),
        "record_count": len(samples),
        "trajectory_id_count": len(set(sample.trajectory_id for sample in samples)),
        "trajectory_ids": sorted(set(sample.trajectory_id for sample in samples)),
        "first_header_stamp_s": timestamps[0],
        "last_header_stamp_s": timestamps[-1],
        "duration_s": timestamps[-1] - timestamps[0],
        "minimum_command_gap_s": min(gaps) if gaps else None,
        "maximum_command_gap_s": maximum_gap,
        "maximum_command_gap_after_record_index": maximum_gap_index,
        "minimum_receive_latency_s": min(latencies),
        "maximum_receive_latency_s": maximum_latency,
        "maximum_receive_latency_record_index": maximum_latency_index,
        "maximum_speed_mps": maximum_speed,
        "maximum_speed_record_index": maximum_speed_index,
        "maximum_acceleration_mps2": maximum_acceleration,
        "maximum_acceleration_record_index": maximum_acceleration_index,
        "maximum_position_step_m": maximum_position_step,
        "maximum_position_step_after_record_index": maximum_position_step_index,
        "maximum_velocity_step_mps": maximum_velocity_step,
        "maximum_velocity_step_after_record_index": maximum_velocity_step_index,
        "bounds_violation_count": len(bounds_violations),
        "first_bounds_violation_record_index": bounds_violations[0] if bounds_violations else None,
        "terminal_position_enu_m": list(samples[-1].position_enu_m),
        "terminal_velocity_enu_mps": list(samples[-1].velocity_enu_mps),
        "terminal_speed_mps": speeds[-1],
    }


def _interpolate(samples: Sequence[CommandSample], timestamps: Sequence[float], timestamp: float) -> Vec3:
    index = bisect_left(timestamps, timestamp)
    if index <= 0:
        return samples[0].position_enu_m
    if index >= len(samples):
        return samples[-1].position_enu_m
    if timestamps[index] == timestamp:
        return samples[index].position_enu_m
    left = samples[index - 1]
    right = samples[index]
    span = right.header_stamp_s - left.header_stamp_s
    fraction = (timestamp - left.header_stamp_s) / span
    return tuple(
        left.position_enu_m[axis] + fraction * (right.position_enu_m[axis] - left.position_enu_m[axis])
        for axis in range(3)
    )  # type: ignore[return-value]


def _pairwise_separation(samples_by_drone: Mapping[str, Sequence[CommandSample]], limits: TrajectoryAuditLimits) -> Dict[str, Any]:
    if any(not samples_by_drone.get(str(index)) for index in range(3)):
        return {
            "status": "failed",
            "failure_reason": "one or more command streams are empty",
            "pairs": {},
        }
    timestamps_by_drone = {
        key: [sample.header_stamp_s for sample in value]
        for key, value in samples_by_drone.items()
    }
    # Audit the union of all three command timelines. Before a drone emits its
    # first command it is conservatively treated as holding its first recorded
    # position; after its last command it holds the terminal position. This
    # models a hypothetical immediate-execution schedule without hiding the
    # staged-start interval where only predecessors have begun moving.
    audit_start = min(values[0] for values in timestamps_by_drone.values())
    audit_end = max(values[-1] for values in timestamps_by_drone.values())

    period = limits.separation_sample_period_s
    sample_count = int(math.floor((audit_end - audit_start) / period)) + 1
    audit_times = [audit_start + index * period for index in range(sample_count)]
    if audit_times[-1] < audit_end:
        audit_times.append(audit_end)

    pairs: Dict[str, Any] = {}
    all_safe = True
    for left_index, right_index in ((0, 1), (0, 2), (1, 2)):
        left_key = str(left_index)
        right_key = str(right_index)
        minimum = float("inf")
        minimum_time: Optional[float] = None
        minimum_left_position: Optional[Vec3] = None
        minimum_right_position: Optional[Vec3] = None
        first_separation: Optional[float] = None
        last_separation: Optional[float] = None
        violation_times: List[float] = []
        for timestamp in audit_times:
            left_position = _interpolate(
                samples_by_drone[left_key], timestamps_by_drone[left_key], timestamp
            )
            right_position = _interpolate(
                samples_by_drone[right_key], timestamps_by_drone[right_key], timestamp
            )
            separation = _distance(left_position, right_position)
            if first_separation is None:
                first_separation = separation
            last_separation = separation
            if separation < minimum:
                minimum = separation
                minimum_time = timestamp
                minimum_left_position = left_position
                minimum_right_position = right_position
            if separation < limits.min_inter_uav_separation_m:
                violation_times.append(timestamp)
        safe = not violation_times
        all_safe = all_safe and safe
        pair_key = "%s-%s" % (EXPECTED_VEHICLE_IDS[left_index], EXPECTED_VEHICLE_IDS[right_index])
        pairs[pair_key] = {
            "status": "passed" if safe else "failed",
            "minimum_separation_m": minimum,
            "minimum_separation_wall_time_s": minimum_time,
            "minimum_separation_time_from_audit_start_s": (
                minimum_time - audit_start if minimum_time is not None else None
            ),
            "positions_enu_m_at_minimum": {
                EXPECTED_VEHICLE_IDS[left_index]: list(minimum_left_position) if minimum_left_position else None,
                EXPECTED_VEHICLE_IDS[right_index]: list(minimum_right_position) if minimum_right_position else None,
            },
            "separation_at_audit_start_m": first_separation,
            "separation_at_audit_end_m": last_separation,
            "threshold_m": limits.min_inter_uav_separation_m,
            "sample_count": len(audit_times),
            "violation_sample_count": len(violation_times),
            "approximate_violation_duration_s": len(violation_times) * period,
            "first_violation_wall_time_s": violation_times[0] if violation_times else None,
            "last_violation_wall_time_s": violation_times[-1] if violation_times else None,
        }
    return {
        "status": "passed" if all_safe else "failed",
        "coordinate_frame": "world_enu",
        "alignment": (
            "absolute PositionCommand header timestamps with linear interpolation; "
            "hold first position before each stream and terminal position after it"
        ),
        "sample_period_s": period,
        "audit_time_start_s": audit_start,
        "audit_time_end_s": audit_end,
        "audit_time_duration_s": audit_end - audit_start,
        "pairs": pairs,
    }


def _terminal_formation(
    samples_by_drone: Mapping[str, Sequence[CommandSample]],
    goal_center_enu_m: Optional[Vec3],
    limits: TrajectoryAuditLimits,
) -> Dict[str, Any]:
    if goal_center_enu_m is None or any(not samples_by_drone.get(str(index)) for index in range(3)):
        return {
            "status": "failed",
            "checks": {
                "goal_center_available": goal_center_enu_m is not None,
                "all_terminal_commands_available": all(samples_by_drone.get(str(index)) for index in range(3)),
                "terminal_center_within_tolerance": False,
                "terminal_side_lengths_within_tolerance": False,
                "terminal_speeds_within_limit": False,
            },
        }
    positions = [samples_by_drone[str(index)][-1].position_enu_m for index in range(3)]
    speeds = [_norm(samples_by_drone[str(index)][-1].velocity_enu_mps) for index in range(3)]
    center = tuple(sum(position[axis] for position in positions) / 3.0 for axis in range(3))
    center_error = _distance(center, goal_center_enu_m)
    pair_distances = {
        "Drone1-Drone2": _distance(positions[0], positions[1]),
        "Drone1-Drone3": _distance(positions[0], positions[2]),
        "Drone2-Drone3": _distance(positions[1], positions[2]),
    }
    checks = {
        "goal_center_available": True,
        "all_terminal_commands_available": True,
        "terminal_center_within_tolerance": center_error <= limits.terminal_center_tolerance_m,
        "terminal_side_lengths_within_tolerance": all(
            abs(value - limits.expected_formation_side_m) <= limits.terminal_side_tolerance_m
            for value in pair_distances.values()
        ),
        "terminal_speeds_within_limit": all(value <= limits.terminal_speed_max_mps for value in speeds),
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "goal_center_enu_m": list(goal_center_enu_m),
        "terminal_center_enu_m": list(center),
        "terminal_center_error_m": center_error,
        "terminal_positions_enu_m_by_drone": {
            str(index): list(position) for index, position in enumerate(positions)
        },
        "terminal_speed_mps_by_drone": {
            str(index): speed for index, speed in enumerate(speeds)
        },
        "terminal_pair_distance_m": pair_distances,
        "expected_formation_side_m": limits.expected_formation_side_m,
    }


def audit_episode(episode_dir: Path, limits: Optional[TrajectoryAuditLimits] = None) -> Dict[str, Any]:
    """Audit one episode without writing to or mutating the episode directory."""
    limits = limits or TrajectoryAuditLimits()
    episode_dir = Path(episode_dir).resolve()
    metadata_path = episode_dir / "episode.json"
    metadata: Mapping[str, Any] = {}
    metadata_error: Optional[str] = None
    metadata_sha256: Optional[str] = None
    if metadata_path.is_file():
        try:
            metadata = _read_json(metadata_path)
            metadata_sha256 = _sha256(metadata_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            metadata_error = str(exc)
    else:
        metadata_error = "missing episode metadata: %s" % metadata_path

    streams: Dict[str, List[CommandSample]] = {}
    drone_reports: Dict[str, Any] = {}
    source_files: Dict[str, Any] = {}
    for index, expected_vehicle_id in enumerate(EXPECTED_VEHICLE_IDS):
        key = str(index)
        path = episode_dir / "shadow" / ("drone_%d_position_commands.jsonl" % index)
        samples, errors, digest = _read_command_log(path, expected_vehicle_id)
        streams[key] = samples
        drone_reports[key] = {
            "vehicle_id": expected_vehicle_id,
            **_audit_stream(samples, errors, limits),
        }
        source_files[key] = {"path": str(path), "sha256": digest}

    goal_center: Optional[Vec3] = None
    try:
        goal_center = _vec3(metadata.get("goal_center_enu_m"), "goal_center_enu_m")
    except (TypeError, ValueError):
        goal_center = None

    pairwise = _pairwise_separation(streams, limits)
    terminal = _terminal_formation(streams, goal_center, limits)
    checks = {
        "episode_metadata_parseable": metadata_error is None,
        "live_read_only_shadow_mode": metadata.get("mode") == "live_isolated_airsim_read_only_shadow",
        "real_nonsynthetic_input": metadata.get("synthetic_odom_or_cloud") is False,
        "docker_network_none": metadata.get("docker_network_mode") == "none",
        "planner_commands_not_forwarded_to_airsim": metadata.get("planner_commands_forwarded_to_airsim") is False,
        "all_command_streams_passed": all(report["status"] == "passed" for report in drone_reports.values()),
        "inter_vehicle_separation_passed": pairwise.get("status") == "passed",
        "terminal_formation_passed": terminal.get("status") == "passed",
    }
    failure_reasons = [name for name, passed in checks.items() if not passed]
    for key, report in drone_reports.items():
        for name, passed in report.get("checks", {}).items():
            if not passed:
                failure_reasons.append("drone_%s:%s" % (key, name))
    for pair, report in pairwise.get("pairs", {}).items():
        if report.get("status") != "passed":
            failure_reasons.append("inter_vehicle_separation:%s" % pair)
    for name, passed in terminal.get("checks", {}).items():
        if not passed:
            failure_reasons.append("terminal:%s" % name)

    return {
        "status": "passed" if all(checks.values()) else "failed",
        "kind": "planner_only_shadow_trajectory_safety_audit",
        "scope": "offline audit of recorded PositionCommand references; no command was executed by AirSim",
        "episode": str(episode_dir),
        "source_episode_metadata": {
            "path": str(metadata_path),
            "sha256": metadata_sha256,
            "error": metadata_error,
        },
        "source_command_files": source_files,
        "limits": asdict(limits),
        "checks": checks,
        "failure_reasons": failure_reasons,
        "drone_analysis": drone_reports,
        "pairwise_separation": pairwise,
        "terminal_formation": terminal,
        "planner_commands_forwarded_to_airsim": False,
        "note": (
            "A passing report would approve only offline shadow analysis. It is not permission "
            "to forward PositionCommand to AirSim or to start Gate D."
        ),
    }


def summarize_batch(batch_dir: Path, episode_reports: Sequence[Mapping[str, Any]], limits: TrajectoryAuditLimits) -> Dict[str, Any]:
    pair_minima: Dict[str, List[float]] = {}
    episodes: List[Dict[str, Any]] = []
    for report in episode_reports:
        pair_summary: Dict[str, Any] = {}
        for pair, pair_report in report.get("pairwise_separation", {}).get("pairs", {}).items():
            value = pair_report.get("minimum_separation_m")
            pair_summary[pair] = {
                "status": pair_report.get("status"),
                "minimum_separation_m": value,
                "approximate_violation_duration_s": pair_report.get("approximate_violation_duration_s"),
            }
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                pair_minima.setdefault(pair, []).append(float(value))
        episodes.append({
            "episode": report.get("episode"),
            "status": report.get("status"),
            "failure_reasons": report.get("failure_reasons", []),
            "pairwise_separation": pair_summary,
            "maximum_speed_mps_by_drone": {
                key: value.get("maximum_speed_mps")
                for key, value in report.get("drone_analysis", {}).items()
            },
            "maximum_acceleration_mps2_by_drone": {
                key: value.get("maximum_acceleration_mps2")
                for key, value in report.get("drone_analysis", {}).items()
            },
            "terminal_center_error_m": report.get("terminal_formation", {}).get("terminal_center_error_m"),
        })
    passed_count = sum(report.get("status") == "passed" for report in episode_reports)
    return {
        "status": "passed" if episode_reports and passed_count == len(episode_reports) else "failed",
        "kind": "planner_only_shadow_trajectory_safety_repeatability",
        "scope": "offline audit only; no PositionCommand was executed by AirSim",
        "source_batch": str(Path(batch_dir).resolve()),
        "episode_count": len(episode_reports),
        "passed_episode_count": passed_count,
        "limits": asdict(limits),
        "pairwise_minimum_separation_m": {
            pair: {"min": min(values), "max": max(values), "mean": sum(values) / len(values)}
            for pair, values in pair_minima.items()
        },
        "episodes": episodes,
        "planner_commands_forwarded_to_airsim": False,
        "note": (
            "This report adds dynamics, timing, terminal-formation, and interpolated inter-vehicle "
            "separation gates. It does not revise or delete the source episode evidence."
        ),
    }
