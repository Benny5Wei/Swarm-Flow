#!/usr/bin/env python3
"""Import a passed SwarmCV Gate-D3 run as a self-contained expert trace.

The importer intentionally does not insert the episode into the UI staging/runs
store: that store requires four real 1080p videos.  Instead it creates a
separately typed expert telemetry episode and a catalog entry.  This prevents a
video-less trace from being mistaken for a standard video training sample while
still making the real flight, planner, supervisor and AirSim state available to
dataset tooling.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Iterable, Mapping, Sequence

VEHICLES = ("ShadowDrone1", "ShadowDrone2", "ShadowDrone3")
FIXTURE_CENTER_NED_M = (0.8, 7.0, -0.6)
FIXTURE_COLLISION_ENVELOPE_RADIUS_M = 1.80
ID_RE = re.compile(r"EXPERT_SWARM_D3_[0-9]{8}T[0-9]{6}Z\Z")
RUN_RE = re.compile(r"gate-d3-live-([0-9]{8}T[0-9]{6}Z)\Z")


class ImportErrorDetail(RuntimeError):
    """A source run is incomplete, unsafe, or does not match the D3 contract."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            count += 1
    return count


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportErrorDetail(f"cannot read JSON {path}: {exc}") from exc


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("row is not an object")
                rows.append(row)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ImportErrorDetail(f"cannot read JSONL {path}: {exc}") from exc
    if not rows:
        raise ImportErrorDetail(f"empty JSONL: {path}")
    return rows


def distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))


def fixture_clearance(position: Sequence[float]) -> float:
    return math.hypot(float(position[0]) - FIXTURE_CENTER_NED_M[0], float(position[1]) - FIXTURE_CENTER_NED_M[1]) - FIXTURE_COLLISION_ENVELOPE_RADIUS_M


def phase_for(sequence: int, start_sequence: int, end_sequence: int) -> str:
    if sequence < start_sequence:
        return "preflight"
    if sequence <= end_sequence:
        return "active_flight"
    return "cleanup"


def group_actual_states(rows: Sequence[Mapping[str, Any]], vehicles: Sequence[str]) -> list[dict[str, Any]]:
    expected = set(vehicles)
    pending: dict[str, Mapping[str, Any]] = {}
    groups: list[dict[str, Any]] = []
    for row in rows:
        vehicle = str(row.get("vehicle", ""))
        if vehicle not in expected:
            continue
        if vehicle in pending:
            pending = {}
        pending[vehicle] = row
        if set(pending) == expected:
            pairs: dict[str, float] = {}
            for index, left in enumerate(vehicles):
                for right in vehicles[index + 1 :]:
                    pairs[f"{left}--{right}"] = distance(
                        pending[left]["position_world_ned_m"], pending[right]["position_world_ned_m"]
                    )
            groups.append({
                "group_index": len(groups),
                "sequence_first": min(int(item["sequence"]) for item in pending.values()),
                "sequence_last": max(int(item["sequence"]) for item in pending.values()),
                "host_unix_ns": max(int(item["host_unix_ns"]) for item in pending.values()),
                "pair_distance_m": pairs,
                "minimum_pair_distance_m": min(pairs.values()),
                "position_world_ned_m_by_vehicle": {
                    vehicle_name: list(pending[vehicle_name]["position_world_ned_m"])
                    for vehicle_name in vehicles
                },
            })
            pending = {}
    return groups


def validate_report(report: Mapping[str, Any]) -> None:
    required_truth = {
        "closed_loop": True,
        "collision_free": True,
        "inter_uav_avoidance_verified_from_actual_state": True,
        "static_obstacle_avoidance_verified_from_actual_state": True,
    }
    if report.get("gate") != "D3" or report.get("status") != "passed":
        raise ImportErrorDetail("only a passed Gate-D3 run can be imported")
    for key, expected in required_truth.items():
        if report.get(key) is not expected:
            raise ImportErrorDetail(f"report does not prove {key}")
    if tuple(report.get("vehicles", ())) != VEHICLES:
        raise ImportErrorDetail("unexpected D3 vehicle list")
    minimum_separation = float(report.get("minimum_actual_inter_uav_separation_m", 0.0))
    limit = float(report.get("limits", {}).get("min_inter_uav_separation_m", math.inf))
    if not math.isfinite(minimum_separation) or minimum_separation < limit:
        raise ImportErrorDetail("reported actual inter-UAV separation violates the safety limit")
    clearances = report.get("minimum_actual_fixture_clearance_m_by_vehicle", {})
    if set(clearances) != set(VEHICLES) or min(float(value) for value in clearances.values()) < 0.30:
        raise ImportErrorDetail("reported actual obstacle clearance is incomplete or unsafe")


def action_rows(sent_commands: Sequence[Mapping[str, Any]], start_ns: int) -> Iterable[dict[str, Any]]:
    for action_index, event in enumerate(sent_commands):
        for vehicle in event["vehicles"]:
            approved = event["approved"][vehicle]
            yield {
                "action_index": action_index,
                "source_event_sequence": int(event["sequence"]),
                "relative_time_s": (int(event["host_unix_ns"]) - start_ns) / 1e9,
                "vehicle": vehicle,
                "action_type": "moveByVelocityAsync",
                "duration_s": float(event["duration_s"]),
                "requested_velocity_local_ned_mps": list(event["requested"][vehicle]["velocity_local_ned_mps"]),
                "approved_velocity_local_ned_mps": list(approved["command"]["velocity_local_ned_mps"]),
                "approved_yaw_rate_deg_s": float(approved["command"]["yaw_rate_deg_s"]),
                "speed_limited": bool(approved["speed_limited"]),
                "acceleration_limited": bool(approved["acceleration_limited"]),
                "yaw_rate_limited": bool(approved["yaw_rate_limited"]),
                "target_world_ned_m": list(event["targets_world_ned_m"][vehicle]),
                "forwarded_to_airsim": bool(event["forwarded_to_airsim"]),
            }


def write_trajectory(path: Path, rows: Sequence[Mapping[str, Any]], start_ns: int, start_sequence: int, end_sequence: int) -> int:
    fields = [
        "sequence", "relative_time_s", "host_unix_ns", "airsim_timestamp_ns", "phase", "vehicle",
        "x_world_ned_m", "y_world_ned_m", "z_world_ned_m", "x_local_ned_m", "y_local_ned_m", "z_local_ned_m",
        "vx_local_ned_mps", "vy_local_ned_mps", "vz_local_ned_mps", "landed_state", "collision",
        "collision_object", "horizontal_lidar_clearance_m", "lidar_point_count",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            world = row["position_world_ned_m"]
            local = row["position_local_ned_m"]
            velocity = row["velocity_local_ned_mps"]
            sequence = int(row["sequence"])
            writer.writerow({
                "sequence": sequence,
                "relative_time_s": f"{(int(row['host_unix_ns']) - start_ns) / 1e9:.9f}",
                "host_unix_ns": int(row["host_unix_ns"]),
                "airsim_timestamp_ns": int(row["timestamp"]),
                "phase": phase_for(sequence, start_sequence, end_sequence),
                "vehicle": row["vehicle"],
                "x_world_ned_m": world[0], "y_world_ned_m": world[1], "z_world_ned_m": world[2],
                "x_local_ned_m": local[0], "y_local_ned_m": local[1], "z_local_ned_m": local[2],
                "vx_local_ned_mps": velocity[0], "vy_local_ned_mps": velocity[1], "vz_local_ned_mps": velocity[2],
                "landed_state": int(row["landed_state"]), "collision": str(bool(row["collision"])).lower(),
                "collision_object": row["collision_object"],
                "horizontal_lidar_clearance_m": row["horizontal_lidar_clearance_m"],
                "lidar_point_count": int(row["lidar_point_count"]),
            })
    return len(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksums(root: Path) -> int:
    files = sorted(path for path in root.rglob("*") if path.is_file() and path.name != "checksums.sha256")
    with (root / "checksums.sha256").open("x", encoding="ascii") as handle:
        for path in files:
            handle.write(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}\n")
    return len(files)


def update_catalog(output_root: Path) -> None:
    episodes = []
    for manifest_path in sorted(output_root.glob("EXPERT_SWARM_D3_*/manifest.json")):
        manifest = load_json(manifest_path)
        episodes.append({
            "id": manifest["id"],
            "path": manifest_path.parent.name,
            "status": manifest["status"],
            "created_at_utc": manifest["created_at_utc"],
            "source_type": manifest["source_type"],
            "expert_trace_ready": manifest["expert_trace_ready"],
            "eligible_for_standard_video_approve": manifest["eligible_for_standard_video_approve"],
            "minimum_actual_inter_uav_separation_m": manifest["metrics"]["minimum_actual_inter_uav_separation_m"],
            "minimum_actual_fixture_clearance_m": manifest["metrics"]["minimum_actual_fixture_clearance_m"],
        })
    dump_json(output_root / "catalog.json", {"schema_version": "1.0", "generated_at_utc": utc_now(), "episodes": episodes})


def import_episode(source_run: Path, output_root: Path, episode_id: str | None = None) -> Path:
    source_run = source_run.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    report_path = source_run / "gate_d3_report.json"
    events_path = source_run / "flight_events.jsonl"
    report = load_json(report_path)
    validate_report(report)
    events = load_jsonl(events_path)

    if episode_id is None:
        match = RUN_RE.fullmatch(source_run.name)
        if not match:
            raise ImportErrorDetail("source directory name must be gate-d3-live-YYYYMMDDTHHMMSSZ or --episode-id must be supplied")
        episode_id = f"EXPERT_SWARM_D3_{match.group(1)}"
    if not ID_RE.fullmatch(episode_id):
        raise ImportErrorDetail("invalid expert episode id")

    by_event: dict[str, list[dict[str, Any]]] = {}
    for row in events:
        by_event.setdefault(str(row.get("event", "")), []).append(row)
    required_events = {
        "group_paths_loaded", "actual_state", "supervisor_approved_group_command", "airsim_group_commands_sent",
        "vehicle_control_acquired", "takeoff_completed", "land_completed", "disarmed", "api_control_released",
    }
    missing = sorted(name for name in required_events if not by_event.get(name))
    if missing:
        raise ImportErrorDetail("missing required flight events: " + ", ".join(missing))
    if by_event.get("flight_failed"):
        raise ImportErrorDetail("source event log contains flight_failed")
    for lifecycle in ("vehicle_control_acquired", "takeoff_completed", "land_completed", "disarmed", "api_control_released"):
        names = {row.get("vehicle") for row in by_event[lifecycle]}
        if names != set(VEHICLES):
            raise ImportErrorDetail(f"incomplete lifecycle event {lifecycle}")

    start_event = by_event["group_paths_loaded"][0]
    requested_hovers = [row for row in by_event.get("emergency_hover", []) if row.get("reason") == "requested_hover"]
    if not requested_hovers:
        raise ImportErrorDetail("missing successful-flight requested_hover boundary")
    start_sequence = int(start_event["sequence"])
    end_sequence = int(requested_hovers[0]["sequence"])
    start_ns = int(start_event["host_unix_ns"])
    end_ns = int(requested_hovers[0]["host_unix_ns"])

    actual = by_event["actual_state"]
    active_actual = [row for row in actual if start_sequence <= int(row["sequence"]) <= end_sequence]
    if not active_actual:
        raise ImportErrorDetail("no actual AirSim state in active flight interval")
    active_collisions = [row for row in active_actual if row.get("collision")]
    if active_collisions:
        raise ImportErrorDetail(f"active flight contains {len(active_collisions)} collision states")
    groups = group_actual_states(active_actual, VEHICLES)
    if not groups:
        raise ImportErrorDetail("could not reconstruct any three-vehicle actual-state group")
    recomputed_min_separation = min(float(row["minimum_pair_distance_m"]) for row in groups)
    clearance_rows = [{
        "sequence": int(row["sequence"]),
        "host_unix_ns": int(row["host_unix_ns"]),
        "relative_time_s": (int(row["host_unix_ns"]) - start_ns) / 1e9,
        "phase": phase_for(int(row["sequence"]), start_sequence, end_sequence),
        "vehicle": row["vehicle"],
        "position_world_ned_m": list(row["position_world_ned_m"]),
        "fixture_center_world_ned_m": list(FIXTURE_CENTER_NED_M),
        "fixture_collision_envelope_radius_m": FIXTURE_COLLISION_ENVELOPE_RADIUS_M,
        "fixture_clearance_m": fixture_clearance(row["position_world_ned_m"]),
    } for row in actual]
    active_clearances = [row for row in clearance_rows if row["phase"] == "active_flight"]
    recomputed_min_clearance = min(float(row["fixture_clearance_m"]) for row in active_clearances)
    limits = report["limits"]
    checks = {
        "source_gate_d3_passed": True,
        "closed_loop_actual_state_present": len(active_actual) > 0,
        "active_flight_collision_free": not active_collisions,
        "actual_inter_uav_separation_above_limit": recomputed_min_separation >= float(limits["min_inter_uav_separation_m"]),
        "actual_fixture_clearance_above_0_30m": recomputed_min_clearance >= 0.30,
        "all_three_vehicle_lifecycles_complete": True,
        "planner_supervisor_sent_state_layers_present": all(by_event[name] for name in (
            "supervisor_approved_group_command", "airsim_group_commands_sent", "actual_state"
        )),
    }
    if not all(checks.values()):
        raise ImportErrorDetail("independent expert trace quality checks failed")

    source_planner = Path(str(report["source_episode"])).expanduser().resolve() / "shadow"
    planner_files = [source_planner / f"drone_{index}_position_commands.jsonl" for index in range(3)]
    if any(not path.is_file() or path.stat().st_size == 0 for path in planner_files):
        raise ImportErrorDetail("one or more source planner reference files are missing")

    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / episode_id
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing expert episode: {destination}")
    staging = Path(tempfile.mkdtemp(prefix=f".{episode_id}-import-", dir=output_root))
    try:
        (staging / "source").mkdir()
        shutil.copy2(report_path, staging / "source" / report_path.name)
        shutil.copy2(events_path, staging / "source" / events_path.name)
        planner_dir = staging / "planner_reference"
        planner_dir.mkdir()
        for path in planner_files:
            shutil.copy2(path, planner_dir / path.name)

        write_jsonl(staging / "actual_airsim_state.jsonl", actual)
        write_jsonl(staging / "supervisor_decisions.jsonl", by_event["supervisor_approved_group_command"])
        write_jsonl(staging / "sent_airsim_commands.jsonl", by_event["airsim_group_commands_sent"])
        write_jsonl(staging / "actions.jsonl", action_rows(by_event["airsim_group_commands_sent"], start_ns))
        write_jsonl(staging / "inter_uav_distance.jsonl", groups)
        write_jsonl(staging / "obstacle_clearance.jsonl", clearance_rows)
        write_jsonl(staging / "collision_info.jsonl", ({
            "sequence": int(row["sequence"]), "host_unix_ns": int(row["host_unix_ns"]),
            "phase": phase_for(int(row["sequence"]), start_sequence, end_sequence),
            "vehicle": row["vehicle"], "has_collided": bool(row["collision"]),
            "object_name": row["collision_object"],
        } for row in actual))
        write_jsonl(staging / "lidar" / "summary.jsonl", ({
            "sequence": int(row["sequence"]), "host_unix_ns": int(row["host_unix_ns"]),
            "phase": phase_for(int(row["sequence"]), start_sequence, end_sequence),
            "vehicle": row["vehicle"], "sensor_name": "ShadowLidar",
            "point_count": int(row["lidar_point_count"]),
            "horizontal_clearance_m": float(row["horizontal_lidar_clearance_m"]),
            "raw_point_cloud_available": False,
        } for row in actual))
        trajectory_count = write_trajectory(staging / "trajectory" / "all_drones.csv", actual, start_ns, start_sequence, end_sequence)

        instruction = {
            "language": "zh-CN",
            "instruction": "三架无人机保持编队飞行，绕开 SwarmCV_Test_Pillar 静态障碍，并持续保持安全机间距后到达目标编队位置。",
            "task_type": "three_uav_formation_static_obstacle_and_inter_uav_avoidance",
            "vehicles": list(VEHICLES),
        }
        dump_json(staging / "instruction.json", instruction)
        execution_plan = {
            "schema_version": "1.0",
            "endpoint": report["endpoint"],
            "environment": "AirSim Blocks isolated instance",
            "simulator": "Cosys-AirSim / SimpleFlight",
            "vehicles": list(VEHICLES),
            "coordinate_frame": "common world NED; planner source is ROS world ENU",
            "lidar_name": "ShadowLidar",
            "fixture": {
                "name": "SwarmCV_Test_Pillar", "center_world_ned_m": list(FIXTURE_CENTER_NED_M),
                "measured_collision_envelope_radius_m": FIXTURE_COLLISION_ENVELOPE_RADIUS_M,
            },
            "planner": report["planner"],
            "supervisor_safety_augmentation": report["supervisor_safety_augmentation"],
            "limits": limits,
            "active_flight_event_sequence": [start_sequence, end_sequence],
            "source_run": str(source_run),
        }
        dump_json(staging / "config" / "resolved-execution-plan.json", execution_plan)

        metrics = {
            "active_flight_duration_s": (end_ns - start_ns) / 1e9,
            "actual_state_rows": len(actual),
            "active_actual_state_rows": len(active_actual),
            "reconstructed_actual_state_group_rows": len(groups),
            "trajectory_rows": trajectory_count,
            "supervisor_decision_rows": len(by_event["supervisor_approved_group_command"]),
            "sent_group_command_rows": len(by_event["airsim_group_commands_sent"]),
            "minimum_actual_inter_uav_separation_m": recomputed_min_separation,
            "minimum_actual_fixture_clearance_m": recomputed_min_clearance,
            "minimum_actual_fixture_clearance_m_by_vehicle": report["minimum_actual_fixture_clearance_m_by_vehicle"],
            "goal_error_m_by_vehicle": report["goal_error_m_by_vehicle"],
        }
        quality = {
            "schema_version": "1.0",
            "quality_profile": "swarmcv_expert_telemetry_v1",
            "generated_at_utc": utc_now(),
            "expert_trace_pass": True,
            "standard_video_training_sample_pass": False,
            "eligible_for_standard_video_approve": False,
            "reason_not_standard_video_sample": "isolated AirSim used -nullrhi; simGetImages timed out and no RGB/overview video was fabricated",
            "checks": checks,
            "metrics": metrics,
            "limitations": {
                "rgb_capture_available": False,
                "overview_video_available": False,
                "raw_lidar_point_cloud_available": False,
                "lidar_summary_available": True,
                "planner_reference_available": True,
                "actual_closed_loop_state_available": True,
            },
        }
        dump_json(staging / "quality_report.json", quality)
        safety = {
            "schema_version": "1.0", "status": "passed", "gate": "D3",
            "evidence_basis": "actual AirSim state plus append-only host actuator audit",
            "static_obstacle_avoidance_verified": True,
            "inter_uav_avoidance_verified": True,
            "collision_free_during_active_flight": True,
            "metrics": metrics,
            "limits": limits,
            "planner_reference_was_modified_by_supervisor": True,
            "supervisor_safety_augmentation": report["supervisor_safety_augmentation"],
        }
        dump_json(staging / "safety_report.json", safety)
        episode = {
            "schema_version": "1.0", "id": episode_id,
            "task": instruction["task_type"], "instruction": instruction["instruction"],
            "source_type": "real_isolated_airsim_closed_loop", "vehicles": list(VEHICLES),
            "active_flight_started_at_unix_ns": start_ns, "active_flight_ended_at_unix_ns": end_ns,
            "metrics": metrics,
        }
        dump_json(staging / "episode.json", episode)
        manifest = {
            "schema_version": "1.0", "id": episode_id, "status": "completed",
            "created_at_utc": utc_now(), "collection_class": "expert_telemetry",
            "source_type": "real_isolated_airsim_closed_loop",
            "environment": "AirSim Blocks isolated instance", "simulator": "Cosys-AirSim / SimpleFlight",
            "endpoint": report["endpoint"], "expert_trace_ready": True,
            "eligible_for_standard_video_approve": False,
            "quality_profile": "swarmcv_expert_telemetry_v1", "quality_pass": True,
            "instruction": instruction["instruction"], "vehicles": list(VEHICLES),
            "source_run": str(source_run), "metrics": metrics,
            "artifacts": {
                "episode": "episode.json", "instruction": "instruction.json",
                "execution_plan": "config/resolved-execution-plan.json",
                "planner_reference": "planner_reference/", "supervisor_decisions": "supervisor_decisions.jsonl",
                "sent_airsim_commands": "sent_airsim_commands.jsonl", "actions": "actions.jsonl",
                "actual_airsim_state": "actual_airsim_state.jsonl", "trajectory": "trajectory/all_drones.csv",
                "lidar_summary": "lidar/summary.jsonl", "collision_info": "collision_info.jsonl",
                "inter_uav_distance": "inter_uav_distance.jsonl", "obstacle_clearance": "obstacle_clearance.jsonl",
                "safety_report": "safety_report.json", "quality_report": "quality_report.json",
                "source_audit": "source/flight_events.jsonl",
            },
        }
        dump_json(staging / "manifest.json", manifest)
        (staging / "images").mkdir()
        (staging / "images" / "README.md").write_text(
            "# RGB availability\n\nThis source run used AirSim `-nullrhi`. Read-only `simGetImages` calls timed out, so no RGB frames or synthetic placeholders are included.\n",
            encoding="utf-8",
        )
        (staging / "lidar" / "README.md").write_text(
            "# LiDAR availability\n\n`summary.jsonl` contains the real per-state `ShadowLidar` point count and horizontal clearance. The original D3 recorder did not persist raw point arrays.\n",
            encoding="utf-8",
        )
        (staging / "README.md").write_text(
            "# SwarmCV Gate-D3 expert episode\n\n"
            "This is a real closed-loop isolated-AirSim telemetry expert trace. It is cataloged for planner/supervisor imitation, trajectory learning, safety evaluation and replay. "
            "It is deliberately **not** inserted into the standard UI video approval store because that store requires three 1080p FPV videos plus an overview video.\n\n"
            "The trace separates upstream planner references, supervisor decisions, commands actually sent to AirSim and actual AirSim state.\n",
            encoding="utf-8",
        )
        write_checksums(staging)
        os.rename(staging, destination)
        staging = None  # type: ignore[assignment]
        update_catalog(output_root)
        return destination
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True, help="passed swarmcv/runs/gate-d3-live-* directory")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "expert_episodes")
    parser.add_argument("--episode-id", help="optional deterministic EXPERT_SWARM_D3_YYYYMMDDTHHMMSSZ id")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    destination = import_episode(args.source_run, args.output_root, args.episode_id)
    print(json.dumps({"status": "completed", "episode": str(destination)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
