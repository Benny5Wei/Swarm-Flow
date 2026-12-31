"""Evaluator for CoFly-S L2-15 S3 (Pyramid WestObelisk mid-flight dropout & breakpoint resume orbit)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_15_dropout_resume_orbit.motor_loss import observed_motor_loss
from cofly_l2_shared.telemetry import invalid_telemetry, dropout_events, start_pose_errors, telemetry_error

VARIANT_DIR = Path(__file__).resolve().parent
TASK_SPEC_PATH = VARIANT_DIR / "task_spec.json"


def load_spec(path: Path = TASK_SPEC_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def ned_m_to_ue_cm(pos_ned_m: list[float]) -> list[float]:
    return [float(pos_ned_m[0]) * 100.0, float(pos_ned_m[1]) * 100.0, -float(pos_ned_m[2]) * 100.0]


def ue_cm_to_ned_m(pos_ue_cm: list[float]) -> list[float]:
    return [float(pos_ue_cm[0]) / 100.0, float(pos_ue_cm[1]) / 100.0, -float(pos_ue_cm[2]) / 100.0]


def wrap_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def wrap_360(angle_deg: float) -> float:
    return float(angle_deg) % 360.0


def compass_az_deg(target_2d: list[float], pos_2d: list[float]) -> float:
    """UnrealZoo world_ned_m [North(+X), East(+Y), Down(-Z)]: 0=+N, 90=+E, 180=+S, 270=+W; CW increases."""
    dn = float(pos_2d[0]) - float(target_2d[0])
    de = float(pos_2d[1]) - float(target_2d[1])
    return wrap_360(math.degrees(math.atan2(de, dn)))


def ring_point_ned(target_2d: list[float], radius_m: float, az_deg: float, z_ned_m: float) -> list[float]:
    rad = math.radians(az_deg)
    return [
        float(target_2d[0]) + float(radius_m) * math.cos(rad),
        float(target_2d[1]) + float(radius_m) * math.sin(rad),
        float(z_ned_m),
    ]


def inward_yaw_deg(target_2d: list[float], pos_2d: list[float]) -> float:
    """Yaw in degrees from +North (+X) toward +East (+Y)."""
    return wrap_deg(math.degrees(math.atan2(float(target_2d[1]) - float(pos_2d[1]), float(target_2d[0]) - float(pos_2d[0]))))


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


def quat_yaw_deg(q_xyzw: list[float]) -> float:
    x, y, z, w = [float(v) for v in q_xyzw]
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_to_rot(q_xyzw: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q_xyzw]
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def is_in_camera_fov(cam: dict, point_world_ned: list[float]) -> bool:
    pos = np.array(cam["position_world_ned_m"], dtype=float)
    rel = np.array(point_world_ned, dtype=float) - pos
    rot = quat_to_rot(cam["quaternion_xyzw"])
    local = rot.T @ rel
    fx, fy, fz = float(local[0]), float(local[1]), float(local[2])
    if fx <= 0.15:
        return False
    w, h = cam["size_px"]
    hfov = math.radians(float(cam["hfov_deg"]))
    tan_h = math.tan(0.5 * hfov)
    tan_v = tan_h * (float(h) / max(1.0, float(w)))
    return abs(fy / fx) <= tan_h and abs(fz / fx) <= tan_v


def add_cw_arc(intervals: list[tuple[float, float]], az0_deg: float, delta_deg: float) -> None:
    if delta_deg <= 1e-6:
        return
    a = wrap_360(az0_deg)
    d = min(360.0, float(delta_deg))
    b = a + d
    if b <= 360.0 + 1e-9:
        intervals.append((a, min(360.0, b)))
    else:
        intervals.append((a, 360.0))
        intervals.append((0.0, wrap_360(b)))


def merge_circle_intervals(intervals: Iterable[tuple[float, float]]) -> tuple[list[tuple[float, float]], float, float]:
    norm: list[tuple[float, float]] = []
    for a, b in intervals:
        a = max(0.0, min(360.0, float(a)))
        b = max(0.0, min(360.0, float(b)))
        if b - a > 1e-6:
            norm.append((a, b))
    if not norm:
        return [], 0.0, 360.0
    norm.sort()
    merged = [norm[0]]
    for a, b in norm[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-4:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    covered = sum(b - a for a, b in merged)
    if len(merged) == 1 and covered >= 360.0 - 1e-4:
        return [(0.0, 360.0)], 360.0, 0.0
    gaps = [na - pb for (_, pb), (na, _) in zip(merged[:-1], merged[1:])]
    gaps.append((360.0 - merged[-1][1]) + merged[0][0])
    return merged, min(360.0, covered), max(gaps) if gaps else 0.0


def evaluate(spec: dict, traj_or_frames: dict | list[dict], *, events: list[dict] | None = None) -> dict:
    if isinstance(traj_or_frames, dict):
        frames = traj_or_frames["frames"]
        drop_events = dropout_events(traj_or_frames)
    else:
        frames = list(traj_or_frames)
        drop_events = []

    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    if events is not None:
        drop_events = dropout_events({"events": events})
    elif not drop_events:
        drop_events = [ev for frame in frames for ev in dropout_events(frame)]
    event = drop_events[0] if len(drop_events) == 1 else None
    lost_agent = event["agent"] if event else None
    lost_index = event["frame"] if event else len(frames)

    names = list(spec["names"])
    t2d = spec["target"]["target_2d_ned_m"]
    anchors = spec["target"]["anchor_samples_ned_m"]
    r_orb = float(spec["parameters"]["orbit_radius_m"])
    z_orb = float(spec["parameters"]["orbit_z_ned_m"])
    gz = float(spec["site"]["ground_z_ned_m"])
    c = spec["criteria"]

    ts = [float(fr["t_s"]) for fr in frames]
    gaps = [b - a for a, b in zip(ts[:-1], ts[1:])]
    max_gap_s = max(gaps) if gaps else 0.0
    min_gap_s = min(gaps) if gaps else 0.0
    cont_sampling = (len(frames) >= 10) and (max_gap_s <= c["max_sample_gap_s"]) and (min_gap_s > 0.01)

    fr0 = frames[0]
    start_error, yaw_error = start_pose_errors(fr0["agents"], spec["agents"])
    start_spds, start_r = [], []
    for n in names:
        ag = fr0["agents"][n]
        p = np.array(ag["position_world_ned_m"], dtype=float)
        v = np.array(ag["velocity_world_ned_mps"], dtype=float)
        start_spds.append(float(np.linalg.norm(v)))
        start_r.append(math.hypot(p[0] - t2d[0], p[1] - t2d[1]))
    initial_staging_ok = (
        start_error <= c["start_pos_error_m"]
        and yaw_error <= c["entry_yaw_error_deg"]
        and max(start_spds) <= c["start_speed_mps"]
        and min(start_r) >= c["min_staging_radius_m"]
    )

    min_sep = float("inf")
    min_dw = float("inf")
    dw_violations = 0
    min_agl = float("inf")
    collisions = []
    per_frame_r: dict[str, list[float]] = {n: [] for n in names}
    per_frame_z: dict[str, list[float]] = {n: [] for n in names}
    per_frame_az: dict[str, list[float]] = {n: [] for n in names}
    per_frame_spd: dict[str, list[float]] = {n: [] for n in names}
    per_frame_yaw_err: dict[str, list[float]] = {n: [] for n in names}
    on_ring_flags: dict[str, list[bool]] = {n: [] for n in names}
    in_fpv_orbit = 0
    orbit_cam_checks = 0
    camera_streams_ok = True

    for fr in frames:
        for i in range(len(names)):
            ni = names[i]
            ai = fr["agents"][ni]
            pi = np.array(ai["position_world_ned_m"], dtype=float)
            vi = np.array(ai["velocity_world_ned_mps"], dtype=float)
            if ni != lost_agent or fr["frame"] < lost_index:
                min_agl = min(min_agl, gz - float(pi[2]))
            if ai.get("collision", False):
                collisions.append({"frame": fr["frame"], "drone": ni})
            r_i = math.hypot(pi[0] - t2d[0], pi[1] - t2d[1])
            dz_i = abs(float(pi[2]) - z_orb)
            yerr_i = abs(wrap_deg(quat_yaw_deg(ai["quaternion_xyzw"]) - inward_yaw_deg(t2d, pi[:2])))
            on_ring = (abs(r_i - r_orb) <= c["orbit_radius_error_m"]) and (dz_i <= c["altitude_error_m"])
            per_frame_r[ni].append(r_i)
            per_frame_z[ni].append(float(pi[2]))
            per_frame_az[ni].append(compass_az_deg(t2d, pi[:2]))
            per_frame_spd[ni].append(float(np.linalg.norm(vi)))
            per_frame_yaw_err[ni].append(yerr_i)
            camera = ai.get("camera")
            active = ni != lost_agent or fr["frame"] < lost_index
            camera_streams_ok &= (camera is not None) == active
            target_visible = camera is not None and any(is_in_camera_fov(camera, pt) for pt in anchors)
            on_ring_flags[ni].append(on_ring and target_visible and yerr_i <= c["orbit_yaw_error_deg"])
            if on_ring and active:
                orbit_cam_checks += 1
                if target_visible:
                    in_fpv_orbit += 1

            for j in range(i + 1, len(names)):
                pj = np.array(fr["agents"][names[j]]["position_world_ned_m"], dtype=float)
                d3 = float(np.linalg.norm(pi - pj))
                h = math.hypot(pi[0] - pj[0], pi[1] - pj[1])
                vz = abs(float(pi[2]) - float(pj[2]))
                min_sep = min(min_sep, d3)
                if h < c["downwash_h_sep_m"] and vz < c["downwash_v_sep_m"]:
                    dw_violations += 1
                min_dw = min(min_dw, max(h - c["downwash_h_sep_m"], vz - c["downwash_v_sep_m"]))

    fpv_frac = (in_fpv_orbit / orbit_cam_checks) if orbit_cam_checks > 0 else 0.0

    entry_idx = None
    for idx in range(len(frames)):
        if all(
            abs(per_frame_r[n][idx] - r_orb) <= c["entry_radius_error_m"]
            and abs(per_frame_z[n][idx] - z_orb) <= c["altitude_error_m"]
            and per_frame_yaw_err[n][idx] <= c["entry_yaw_error_deg"]
            for n in names
        ):
            entry_idx = idx
            break
    joint_entry_ok = entry_idx is not None

    dropped_drone = lost_agent if lost_agent in names else None
    survivors = [n for n in names if n != dropped_drone]
    dropout_event_ok = bool(
        dropped_drone is not None and joint_entry_ok and entry_idx < lost_index < len(frames)
        and abs(ts[lost_index] - float(event["t_s"])) <= 1e-6
        and observed_motor_loss(frames, event)
    )
    drop_idx = lost_index if dropout_event_ok else None

    pre_drop_arc: dict[str, float] = {n: 0.0 for n in names}
    total_arc: dict[str, float] = {n: 0.0 for n in names}
    swept_intervals: list[tuple[float, float]] = []
    pre_drop_intervals: list[tuple[float, float]] = []
    post_drop_intervals: list[tuple[float, float]] = []
    reverse_violations = 0
    breakpoint_az = None
    neighbor_start_az = None

    if entry_idx is not None and drop_idx is not None:
        breakpoint_az = per_frame_az[dropped_drone][drop_idx - 1]
        for n in names:
            prev_az = per_frame_az[n][entry_idx]
            for idx in range(entry_idx + 1, len(frames)):
                curr_az = per_frame_az[n][idx]
                d_az = wrap_deg(curr_az - prev_az)
                prev_az = curr_az
                if n == dropped_drone and idx > drop_idx:
                    continue
                if on_ring_flags[n][idx] and on_ring_flags[n][idx - 1]:
                    if d_az < -1.5:
                        reverse_violations += 1
                    if d_az > 0.0:
                        total_arc[n] += d_az
                        add_cw_arc(swept_intervals, curr_az - d_az, d_az)
                        if idx <= drop_idx:
                            pre_drop_arc[n] += d_az
                            add_cw_arc(pre_drop_intervals, curr_az - d_az, d_az)
                        else:
                            add_cw_arc(post_drop_intervals, curr_az - d_az, d_az)

        starts_at_entry = [per_frame_az[n][entry_idx] for n in survivors]
        best_ahead = min(((s - breakpoint_az) % 360.0) for s in starts_at_entry)
        neighbor_start_az = wrap_360(breakpoint_az + best_ahead)

    _, covered_deg, gap_deg = merge_circle_intervals(swept_intervals)
    post_merged, post_covered_deg, _ = merge_circle_intervals(post_drop_intervals)
    pre_merged, _, _ = merge_circle_intervals(pre_drop_intervals)
    breakpoint_resumed_ok = False
    if breakpoint_az is not None and neighbor_start_az is not None:
        gap_span = (neighbor_start_az - breakpoint_az) % 360.0
        overlap = c["min_breakpoint_overlap_deg"]
        # The new sweep must bridge the entire gap and overlap both old ends.
        bridge, edges = [], []
        add_cw_arc(bridge, breakpoint_az - overlap, gap_span + 2 * overlap)
        add_cw_arc(edges, breakpoint_az - overlap, overlap)
        add_cw_arc(edges, neighbor_start_az, overlap)
        breakpoint_resumed_ok = all(
            any(lo <= a + 1e-6 and hi >= b - 1e-6 for lo, hi in merged)
            for required, merged in ((bridge, post_merged), (edges, pre_merged))
            for a, b in required
        )

    safe_park_hold_s = 0.0
    safe_park_idx = None
    if dropout_event_ok:
        run_start = None
        for idx in range(drop_idx, len(frames)):
            if per_frame_z[dropped_drone][idx] >= per_frame_z[dropped_drone][drop_idx] + c["downwash_v_sep_m"] and per_frame_spd[dropped_drone][idx] <= c["max_hold_speed_mps"]:
                if run_start is None:
                    run_start = idx
                    if safe_park_idx is None:
                        safe_park_idx = idx
                safe_park_hold_s = max(safe_park_hold_s, ts[idx] - ts[run_start])
            else:
                run_start = None

    full_cov_idx = None
    if entry_idx is not None and drop_idx is not None:
        running_intervals: list[tuple[float, float]] = []
        prev_map = {n: per_frame_az[n][entry_idx] for n in names}
        for idx in range(entry_idx + 1, len(frames)):
            for n in names:
                curr_az = per_frame_az[n][idx]
                d_az = wrap_deg(curr_az - prev_map[n])
                prev_map[n] = curr_az
                if n == dropped_drone and idx > drop_idx:
                    continue
                if on_ring_flags[n][idx] and d_az > 0.0:
                    add_cw_arc(running_intervals, curr_az - d_az, d_az)
            _, cov_now, g_now = merge_circle_intervals(running_intervals)
            if idx >= drop_idx and g_now <= c["max_uncovered_gap_deg"]:
                full_cov_idx = idx
                break

    terminal_hold_s = 0.0
    terminal_hold_idx = None
    if full_cov_idx is not None and dropout_event_ok:
        run_start = None
        for idx in range(full_cov_idx, len(frames)):
            surv_ok = all(
                abs(per_frame_r[n][idx] - r_orb) <= c["entry_radius_error_m"]
                and abs(per_frame_z[n][idx] - z_orb) <= c["altitude_error_m"]
                and per_frame_yaw_err[n][idx] <= c["orbit_yaw_error_deg"]
                and per_frame_spd[n][idx] <= c["max_hold_speed_mps"]
                for n in survivors
            )
            park_ok = (
                per_frame_z[dropped_drone][idx] >= per_frame_z[dropped_drone][drop_idx] + c["downwash_v_sep_m"]
                and per_frame_spd[dropped_drone][idx] <= c["max_hold_speed_mps"]
            )
            if surv_ok and park_ok:
                if run_start is None:
                    run_start = idx
                    terminal_hold_idx = idx
                terminal_hold_s = ts[idx] - ts[run_start]
            else:
                run_start = None
                terminal_hold_idx = None
                terminal_hold_s = 0.0

    milestones = {}
    milestones_reached = []
    if initial_staging_ok:
        milestones_reached.append("initial_staging")
        milestones["initial_staging"] = {"frame": 0, "t_s": ts[0]}
    if entry_idx is not None:
        milestones_reached.append("joint_orbit_entry")
        milestones["joint_orbit_entry"] = {"frame": entry_idx, "t_s": ts[entry_idx]}
    if dropout_event_ok and drop_idx is not None:
        milestones_reached.append("dropout_triggered")
        milestones["dropout_triggered"] = {"frame": drop_idx, "t_s": ts[drop_idx], "drone": dropped_drone, "breakpoint_az_deg": breakpoint_az}
    if safe_park_idx is not None and safe_park_hold_s >= c["safe_park_hold_s"] and breakpoint_resumed_ok:
        milestones_reached.append("safe_park_and_handoff")
        milestones["safe_park_and_handoff"] = {"frame": safe_park_idx, "t_s": ts[safe_park_idx]}
    if terminal_hold_idx is not None and terminal_hold_s >= c["joint_hold_s"]:
        milestones_reached.append("full_coverage_and_hold")
        milestones["full_coverage_and_hold"] = {"frame": terminal_hold_idx, "t_s": ts[terminal_hold_idx], "hold_s": terminal_hold_s}

    ordered_ok = (milestones_reached == list(spec["phase_order"]))
    pre_drop_ok = dropout_event_ok and all(pre_drop_arc[n] >= c["min_pre_drop_arc_deg"] for n in names)
    survivors_active_ok = (len(survivors) == len(names) - 1) and all(total_arc[n] >= c["min_survivor_total_arc_deg"] for n in survivors)
    coverage_ok = gap_deg <= c["max_uncovered_gap_deg"] and covered_deg >= (360.0 - c["max_uncovered_gap_deg"])

    if len(names) == 2:
        breakpoint_resumed_ok = total_arc[survivors[0]] + pre_drop_arc[dropped_drone] - covered_deg <= c["max_repeated_arc_deg"] if dropout_event_ok else False

    checks = {
        "initial_staging": bool(initial_staging_ok),
        "joint_orbit_entry": bool(joint_entry_ok),
        "dropout_triggered_valid": bool(dropout_event_ok and pre_drop_ok),
        "safe_park_hold": bool(safe_park_hold_s >= c["safe_park_hold_s"]),
        "breakpoint_resume_coverage": bool(breakpoint_resumed_ok and coverage_ok and survivors_active_ok and reverse_violations == 0),
        "full_coverage_and_hold": bool(terminal_hold_s >= c["joint_hold_s"]),
        "ordered_milestones_reached": bool(ordered_ok),
        "target_in_fpv": bool(fpv_frac >= c["min_target_in_fpv_fraction"]),
        "continuous_synchronized_sampling": bool(cont_sampling and camera_streams_ok),
        "separation": bool(min_sep >= c["min_separation_m"]),
        "downwash_safety": bool(dw_violations == 0),
        "min_agl_safety": bool(min_agl >= c["min_agl_m"]),
        "collision_free": bool(len(collisions) == 0),
    }

    return {
        "success": all(checks.values()),
        "task_id": spec["task_id"],
        "task_slug": spec["task_slug"],
        "level": spec["level"],
        "primary_dimension": spec["primary_dimension"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": round(ts[-1] - ts[0], 3),
        "max_sample_gap_s": round(max_gap_s, 4),
        "dropped_drone": dropped_drone,
        "survivors": survivors,
        "dropout_t_s": round(ts[drop_idx], 3) if drop_idx is not None else None,
        "breakpoint_az_deg": round(breakpoint_az, 2) if breakpoint_az is not None else None,
        "neighbor_start_az_deg": round(neighbor_start_az, 2) if neighbor_start_az is not None else None,
        "pre_drop_arc_deg": {k: round(v, 2) for k, v in pre_drop_arc.items()},
        "total_arc_deg": {k: round(v, 2) for k, v in total_arc.items()},
        "covered_union_deg": round(covered_deg, 2),
        "uncovered_gap_deg": round(gap_deg, 4),
        "post_drop_covered_deg": round(post_covered_deg, 2),
        "reverse_violations": reverse_violations,
        "safe_park_hold_s": round(safe_park_hold_s, 3),
        "terminal_hold_s": round(terminal_hold_s, 3),
        "target_in_fpv_fraction": round(fpv_frac, 4),
        "min_separation_m": round(min_sep, 4),
        "min_downwash_clearance_m": round(min_dw, 4),
        "downwash_violations": dw_violations,
        "min_agl_m": round(min_agl, 4),
        "collisions": collisions,
        "milestones_reached": milestones_reached,
        "milestones": milestones,
    }


def score_directory(output_dir: Path, spec_path: Path = TASK_SPEC_PATH) -> dict:
    spec = load_spec(spec_path)
    traj = json.loads((Path(output_dir) / "trajectory.json").read_text(encoding="utf-8"))
    return evaluate(spec, traj)
