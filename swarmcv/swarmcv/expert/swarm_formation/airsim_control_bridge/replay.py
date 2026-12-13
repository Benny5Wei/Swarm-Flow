"""Replay recorded Gate-C evidence through the non-deliverable Gate-D0 path."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..trajectory_safety import TrajectoryAuditLimits, audit_episode as audit_trajectory
from .audit_sink import AuditOnlySink
from .command_protocol import CommandProtocolError, PlannerCommand
from .safety_supervisor import ObservationState, SafetyLimits, SafetySupervisor

EXPECTED_COMMAND_VEHICLES = ("Drone1", "Drone2", "Drone3")
OBSERVATION_TO_COMMAND = {
    "ShadowDrone1": "Drone1",
    "ShadowDrone2": "Drone2",
    "ShadowDrone3": "Drone3",
}


def _read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("%s must contain a JSON object" % path)
    return value


def _load_commands(episode: Path) -> Tuple[List[PlannerCommand], List[str]]:
    commands: List[PlannerCommand] = []
    errors: List[str] = []
    for index, expected_vehicle in enumerate(EXPECTED_COMMAND_VEHICLES):
        path = episode / "shadow" / ("drone_%d_position_commands.jsonl" % index)
        if not path.is_file():
            errors.append("missing command log: %s" % path)
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise CommandProtocolError("record is not an object")
                command = PlannerCommand.from_record(row)
                if command.vehicle_id != expected_vehicle:
                    raise CommandProtocolError(
                        "vehicle_id %s does not match %s" % (command.vehicle_id, expected_vehicle)
                    )
                commands.append(command)
            except (json.JSONDecodeError, CommandProtocolError, TypeError, ValueError) as exc:
                errors.append("%s:%d: %s" % (path, line_number, exc))
    commands.sort(key=lambda command: (command.header_stamp_s, command.vehicle_id))
    return commands, errors


def _load_observations(episode: Path) -> Tuple[List[float], List[Dict[str, ObservationState]], List[str]]:
    path = episode / "observation_frames.jsonl"
    timestamps: List[float] = []
    frames: List[Dict[str, ObservationState]] = []
    errors: List[str] = []
    if not path.is_file():
        return timestamps, frames, ["missing observation log: %s" % path]
    previous_sequence: Optional[int] = None
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record is not an object")
            if row.get("message_type") != "observation":
                raise ValueError("unexpected observation message_type")
            if row.get("forwarded_to_airsim") is not False:
                raise ValueError("source observation was marked as forwarded")
            sequence = int(row.get("sequence"))
            if previous_sequence is not None and sequence != previous_sequence + 1:
                raise ValueError("observation sequence is not contiguous")
            previous_sequence = sequence
            host_timestamp_s = int(row.get("host_timestamp_ns")) / 1e9
            vehicle_states: Dict[str, ObservationState] = {}
            for vehicle in row.get("vehicles", []):
                if not isinstance(vehicle, dict):
                    raise ValueError("vehicle observation is not an object")
                state = ObservationState.from_record(vehicle, host_timestamp_s)
                command_name = OBSERVATION_TO_COMMAND.get(state.vehicle_id)
                if command_name is None:
                    raise ValueError("unexpected observation vehicle_id: %s" % state.vehicle_id)
                vehicle_states[command_name] = ObservationState(
                    vehicle_id=command_name,
                    host_timestamp_s=state.host_timestamp_s,
                    position_enu_m=state.position_enu_m,
                    collision=state.collision,
                    collision_object=state.collision_object,
                )
            if set(vehicle_states) != set(EXPECTED_COMMAND_VEHICLES):
                raise ValueError("frame does not contain the expected three vehicles")
            if timestamps and host_timestamp_s <= timestamps[-1]:
                raise ValueError("host observation timestamps are not strictly increasing")
            timestamps.append(host_timestamp_s)
            frames.append(vehicle_states)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            errors.append("%s:%d: %s" % (path, line_number, exc))
    return timestamps, frames, errors


def _load_episode_prerequisites(episode: Path) -> Dict[str, Any]:
    metadata_error: Optional[str] = None
    avoidance_error: Optional[str] = None
    try:
        metadata = _read_json(episode / "episode.json")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        metadata = {}
        metadata_error = str(exc)
    try:
        avoidance = _read_json(episode / "avoidance_analysis.json")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        avoidance = {}
        avoidance_error = str(exc)
    checks = {
        "episode_metadata_parseable": metadata_error is None,
        "live_read_only_shadow_mode": metadata.get("mode") == "live_isolated_airsim_read_only_shadow",
        "planner_commands_not_forwarded": metadata.get("planner_commands_forwarded_to_airsim") is False,
        "real_nonsynthetic_observations": metadata.get("synthetic_odom_or_cloud") is False,
        "docker_network_none": metadata.get("docker_network_mode") == "none",
        "avoidance_analysis_parseable": avoidance_error is None,
        "avoidance_analysis_passed": avoidance.get("status") == "passed",
    }
    return {
        "checks": checks,
        "metadata_error": metadata_error,
        "avoidance_error": avoidance_error,
        "metadata_status": metadata.get("status"),
        "avoidance_status": avoidance.get("status"),
    }


def audit_episode(
    episode_dir: Path,
    output_dir: Optional[Path] = None,
    limits: Optional[SafetyLimits] = None,
) -> Dict[str, Any]:
    episode = Path(episode_dir).resolve()
    supervisor = SafetySupervisor(limits)
    commands, command_errors = _load_commands(episode)
    observation_times, observation_frames, observation_errors = _load_observations(episode)
    prerequisites = _load_episode_prerequisites(episode)
    trajectory_report = audit_trajectory(episode, TrajectoryAuditLimits(
        max_receive_latency_s=supervisor.limits.max_command_age_s,
        max_speed_mps=supervisor.limits.max_speed_mps,
        max_acceleration_mps2=supervisor.limits.max_acceleration_mps2,
        max_position_step_m=supervisor.limits.max_position_step_m,
        max_velocity_step_mps=supervisor.limits.max_velocity_step_mps,
        min_inter_uav_separation_m=supervisor.limits.min_inter_uav_separation_m,
        enu_min_m=supervisor.limits.enu_min_m,
        enu_max_m=supervisor.limits.enu_max_m,
    ))

    initial_positions: Dict[str, Sequence[float]] = {}
    if observation_frames:
        initial_positions = {
            vehicle: state.position_enu_m for vehicle, state in observation_frames[0].items()
        }
    latest_planner_positions: Dict[str, Sequence[float]] = dict(initial_positions)
    previous_commands: Dict[str, PlannerCommand] = {}
    decision_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    intrinsic_reason_counts: Counter[str] = Counter()
    rejected_examples: List[Dict[str, Any]] = []
    evaluated_with_fresh_observation = 0
    commands_after_observation_end = 0

    sink: Optional[AuditOnlySink] = None
    sink_context: Optional[AuditOnlySink] = None
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        sink_context = AuditOnlySink(output_dir / "actuation_intents.jsonl")
        sink = sink_context.__enter__()
    try:
        for command in commands:
            observation: Optional[ObservationState] = None
            if observation_times:
                frame_index = bisect_right(observation_times, command.header_stamp_s) - 1
                if frame_index >= 0:
                    observation = observation_frames[frame_index].get(command.vehicle_id)
                if command.header_stamp_s > observation_times[-1]:
                    commands_after_observation_end += 1
            peer_positions = {
                vehicle: position
                for vehicle, position in latest_planner_positions.items()
                if vehicle != command.vehicle_id
            }
            decision = supervisor.evaluate(
                command,
                observation,
                peer_positions,
                previous_commands.get(command.vehicle_id),
            )
            decision_counts[decision.decision] += 1
            if decision.checks.get("observation_fresh"):
                evaluated_with_fresh_observation += 1
            for reason in decision.reasons:
                reason_counts[reason] += 1
                if reason not in (
                    "observation_available",
                    "observation_age_nonnegative",
                    "observation_fresh",
                ):
                    intrinsic_reason_counts[reason] += 1
            if decision.decision == "REJECT" and len(rejected_examples) < 50:
                rejected_examples.append({
                    "vehicle_id": command.vehicle_id,
                    "header_stamp_s": command.header_stamp_s,
                    "position_enu_m": list(command.position_enu_m),
                    "reasons": list(decision.reasons),
                    "metrics": dict(decision.metrics),
                })
            intent = command.to_audit_intent().to_dict()
            if sink is not None:
                sink.write({
                    **intent,
                    "source_position_enu_m": list(command.position_enu_m),
                    "safety_decision": decision.to_dict(),
                    "forwarded_to_airsim": False,
                })
            # Maintain the time-aligned planner reference, not a simulated vehicle state.
            latest_planner_positions[command.vehicle_id] = command.position_enu_m
            previous_commands[command.vehicle_id] = command
    finally:
        if sink_context is not None:
            sink_context.__exit__(None, None, None)

    source_errors = command_errors + observation_errors
    total = len(commands)
    fresh_coverage_ratio = evaluated_with_fresh_observation / total if total else 0.0
    checks = {
        "source_records_parseable": not source_errors,
        "commands_present": total > 0,
        "observations_present": bool(observation_frames),
        "fresh_observation_coverage_at_least_75_percent": fresh_coverage_ratio >= 0.75,
        "no_intrinsic_command_rejections": not intrinsic_reason_counts,
        "trajectory_safety_passed": trajectory_report.get("status") == "passed",
        "episode_prerequisites_passed": all(prerequisites["checks"].values()),
        "all_intents_audit_only": True,
        "planner_commands_not_forwarded_to_airsim": True,
    }
    status = "passed" if all(checks.values()) else "failed"
    report: Dict[str, Any] = {
        "status": status,
        "kind": "gate_d0_audit_only_command_replay",
        "scope": (
            "offline conversion and fail-closed supervision of recorded planner references; "
            "no AirSim client or actuator sink is present"
        ),
        "episode": str(episode),
        "limits": supervisor.limits.__dict__,
        "checks": checks,
        "source_errors": source_errors,
        "prerequisites": prerequisites,
        "trajectory_safety_status": trajectory_report.get("status"),
        "trajectory_safety_failure_reasons": trajectory_report.get("failure_reasons", []),
        "command_count": total,
        "observation_frame_count": len(observation_frames),
        "fresh_observation_command_count": evaluated_with_fresh_observation,
        "fresh_observation_coverage_ratio": fresh_coverage_ratio,
        "commands_after_observation_end": commands_after_observation_end,
        "decision_counts": dict(decision_counts),
        "rejection_reason_counts": dict(reason_counts),
        "intrinsic_rejection_reason_counts": dict(intrinsic_reason_counts),
        "rejected_examples": rejected_examples,
        "delivery_mode": "audit_only",
        "forwarded_to_airsim": False,
        "gate_d_closed_loop_authorized": False,
        "note": (
            "A passing Gate-D0 replay validates only the non-deliverable conversion and supervisor path. "
            "It does not authorize a live AirSim command, arm, takeoff, or closed-loop experiment."
        ),
    }
    if output_dir is not None:
        (Path(output_dir) / "gate_d0_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report
