"""Telemetry contracts shared by the CoFly-S L2 evaluators."""

import math
from itertools import chain, combinations, permutations


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, size):
    return isinstance(value, (list, tuple)) and len(value) == size and all(map(_finite, value))


def _camera_error(camera, stamp):
    if not isinstance(camera, dict):
        return "camera_missing"
    if not all(
        _vector(value, len(value)) if isinstance(value, (list, tuple)) else _finite(value)
        for value in camera.values()
    ):
        return "non_finite_telemetry"
    q = camera.get("quaternion_xyzw")
    size = camera.get("size_px")
    if not (
        _vector(camera.get("position_world_ned_m"), 3)
        and _vector(q, 4) and abs(math.hypot(*q) - 1) < 0.01
        and _vector(size, 2) and min(size) > 0
        and 0 < camera.get("hfov_deg", 0) < 180
        and stamp is not None and camera.get("simulation_timestamp_ns") == stamp
    ):
        return "invalid_camera"
    return None


def telemetry_error(frames, *, require_camera=False, compact=False):
    """Validate observed state before geometry, role assignment or time integration."""
    pos, vel = ("pos_ned_m", "vel_ned_mps") if compact else ("position_world_ned_m", "velocity_world_ned_mps")
    missing_collision = False
    for idx, frame in enumerate(frames):
        if not isinstance(frame, dict):
            return f"invalid_frame_{idx}"
        agents = frame.get("agents")
        if not isinstance(agents, dict) or not agents or agents.keys() != frames[0]["agents"].keys():
            return f"invalid_agents_frame_{idx}"
        if not all(_finite(frame[k]) for k in ("frame", "t_s", "time_s", "t", "timestamp_ns", "simulation_timestamp_ns") if k in frame):
            return f"non_finite_telemetry_frame_{idx}"
        for state in agents.values():
            if not isinstance(state, dict):
                return f"invalid_agent_frame_{idx}"
            if not (
                _vector(state.get(pos), 3) and _vector(state.get(vel), 3)
                and ((compact and "quaternion_xyzw" not in state) or _vector(state.get("quaternion_xyzw"), 4))
                and (not compact or _finite(state.get("yaw_deg")))
                and all(_finite(state[k]) for k in ("yaw_deg", "command_yaw_deg", "cam_pitch_deg", "cam_yaw_deg") if k in state)
                and all(_vector(state[k], 3) for k in (
                    "cam_pos_ned_m", "cam_rot_deg", "position_ue_cm",
                    "reference_world_ned_m", "command_velocity_world_ned_mps",
                ) if k in state)
            ):
                return f"non_finite_telemetry_frame_{idx}"
            if require_camera or "camera" in state:
                reason = _camera_error(state.get("camera"), frame.get("simulation_timestamp_ns"))
                if reason:
                    return f"{reason}_frame_{idx}"
            hits = [state[k] for k in ("collision", "hit") if k in state]
            if any(hit is True for hit in hits):
                return f"collision_frame_{idx}"
            missing_collision |= not hits or any(type(hit) is not bool for hit in hits)

        if idx == 0 and any(math.dist(a[pos], b[pos]) < 2.0 for a, b in combinations(agents.values(), 2)):
            return "initial_separation_below_2m"
    if missing_collision:
        return "collision_telemetry_missing"
    return None


def invalid_telemetry(frames, reason):
    result = {"success": False, "invalid_reason": reason, "checks": {"telemetry": False}}
    if reason.startswith("collision_frame_"):
        idx = int(reason.rsplit("_", 1)[1])
        result["collisions"] = [
            name for name, state in frames[idx]["agents"].items()
            if state.get("collision") or state.get("hit")
        ]
        result["checks"] = {"collision_free": False, "airborne_collision_free": False}
    elif reason == "collision_telemetry_missing":
        result["checks"]["collision_free"] = False
    return result


def start_pose_errors(agents, slots):
    """Minimize worst start displacement, breaking ties by heading error."""
    poses = []
    for agent in agents.values():
        x, y, z, w = agent["quaternion_xyzw"]
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        poses.append((agent["position_world_ned_m"], yaw))

    def errors(order):
        return (
            max(math.dist(p, slot["world_ned_m"]) for (p, _), slot in zip(poses, order)),
            max(abs((yaw - slot["yaw_deg"] + 180) % 360 - 180) for (_, yaw), slot in zip(poses, order)),
        )

    return min(map(errors, permutations(slot["start"] for slot in slots.values())))


def dropout_events(record):
    events = []
    for event in [record.get("dropout_event"), *record.get("events", [])]:
        if not isinstance(event, dict):
            continue
        kind = event.get("event_type", event.get("type"))
        if kind == "logical_node_dropout":
            normalized = dict(event, event_type=kind, agent=event.get("agent", event.get("drone")))
            normalized.pop("type", None)
            normalized.pop("drone", None)
            if normalized not in events:
                events.append(normalized)
    return events


def attach_dropout_event(payload):
    """Accept a top-level environment event for frame-based evaluators."""
    if isinstance(payload, list):
        return payload
    frames = payload["frames"]
    events = dropout_events(payload)
    if not events or any(dropout_events(frame) for frame in frames):
        return frames
    frames = list(frames)
    for event in events:
        idx = event.get("frame")
        if idx is None and "t_s" in event and frames:
            idx = min(range(len(frames)), key=lambda j: abs(frames[j]["t_s"] - event["t_s"]))
        if isinstance(idx, int) and 0 <= idx < len(frames):
            frames[idx] = dict(frames[idx], events=[*frames[idx].get("events", []), event])
    return frames


def target_report(trajectory, frames, target):
    """Score explicit target reports independently of flight and view checks."""
    ids = []
    records = [trajectory] if isinstance(trajectory, dict) else []
    for record in chain(records, frames):
        for key in ("radio", "report", "reports", "events"):
            items = record.get(key, [])
            for item in items if isinstance(items, list) else [items]:
                if isinstance(item, dict) and "target_id" in item:
                    ids.append(item["target_id"])
    return {"reported_target_ids": ids, "target_id_correct": all(i == target for i in ids) if ids else None}


def check_motion(frames, criteria):
    """Reject discontinuities before any hold timer can credit the interval."""
    for idx in range(1, len(frames)):
        prev, frame = frames[idx - 1], frames[idx]
        if "t_s" not in frame or "t_s" not in prev:
            return f"missing_timestamp_frame_{idx}"
        dt = frame["t_s"] - prev["t_s"]
        if not 0 < dt <= criteria["max_sample_gap_s"]:
            return f"sampling_gap_frame_{idx}"
        for name, state in frame["agents"].items():
            start = prev["agents"][name]["position_world_ned_m"]
            end = state["position_world_ned_m"]
            vel = state["velocity_world_ned_mps"]
            projected = [p + dt * v for p, v in zip(start, vel)]
            if (
                math.hypot(*vel) > criteria["max_transit_speed_mps"]
                or math.dist(projected, end) > criteria["max_step_error_m"]
            ):
                return f"discontinuous_motion_frame_{idx}"
    return None


def transit_speed_metrics(frames, start, end, axis, criteria):
    """Measure axial speed and displacement over every rolling transit window."""
    if start is None or end is None or end <= start:
        return {"passed": False}
    times = [frames[i]["t_s"] for i in range(start, end + 1)]
    window = criteria["progress_window_s"]
    min_progress = math.inf
    peak_accel = max_cv = longest_stall = 0.0
    for name in frames[start]["agents"]:
        speeds, positions = [], []
        left = 0
        stall_start = None
        for j, time in enumerate(times):
            state = frames[start + j]["agents"][name]
            speeds.append(sum(a * v for a, v in zip(axis, state["velocity_world_ned_mps"])))
            positions.append(sum(a * p for a, p in zip(axis, state["position_world_ned_m"])))
            if j == 0:
                continue
            dt = time - times[j - 1]
            if dt <= 0:
                return {"passed": False}
            peak_accel = max(peak_accel, abs(speeds[j] - speeds[j - 1]) / dt)
            if abs(speeds[j]) <= criteria["stall_speed_mps"]:
                if stall_start is None:
                    stall_start = times[j - 1]
                longest_stall = max(longest_stall, time - stall_start)
            else:
                stall_start = None
            while left + 1 < j and time - times[left + 1] >= window:
                left += 1
            span = time - times[left]
            if span >= window or j == len(times) - 1:
                min_progress = min(min_progress, (positions[j] - positions[left]) / span)

        mean = sum(speeds) / len(speeds)
        if mean <= 0:
            return {"passed": False}
        max_cv = max(max_cv, math.sqrt(sum((v - mean) ** 2 for v in speeds) / len(speeds)) / mean)
    return {
        "min_forward_progress_mps": min_progress,
        "max_speed_cv": max_cv,
        "peak_acceleration_mps2": peak_accel,
        "longest_hover_s": longest_stall,
        "passed": (
            min_progress >= criteria["min_forward_progress_mps"]
            and max_cv <= criteria["max_transit_speed_cv"]
            and peak_accel <= criteria["max_transit_acceleration_mps2"]
            and longest_stall <= criteria["max_transit_hover_s"]
        ),
    }
