"""Role-agnostic evaluator for CoFly-S L2-16 S3 (Arctic ice-bay zipper merge)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error, transit_speed_metrics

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


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    r, p, y = math.radians(roll_deg) * 0.5, math.radians(pitch_deg) * 0.5, math.radians(yaw_deg) * 0.5
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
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


def heading_axes(heading_deg: float) -> tuple[np.ndarray, np.ndarray]:
    rad = math.radians(float(heading_deg))
    fwd = np.array([math.cos(rad), math.sin(rad)], dtype=float)
    right = np.array([math.sin(rad), -math.cos(rad)], dtype=float)
    return fwd, right


def progress_and_lat(pos_xy: list[float], origin_xy: list[float], heading_deg: float) -> tuple[float, float]:
    fwd, right = heading_axes(heading_deg)
    rel = np.array([float(pos_xy[0]) - float(origin_xy[0]), float(pos_xy[1]) - float(origin_xy[1])], dtype=float)
    return float(np.dot(rel, fwd)), float(np.dot(rel, right))


def evaluate(spec: dict, traj_or_frames: dict | list[dict]) -> dict:
    frames = traj_or_frames["frames"] if isinstance(traj_or_frames, dict) else list(traj_or_frames)
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    names = list(spec["names"])
    cor = spec["corridor"]
    origin = cor["origin_xy_ned_m"]
    heading = float(cor["heading_deg"])
    z_cruise = float(cor["cruise_z_ned_m"])
    gz = float(cor["ground_z_ned_m"])
    gate_s = float(cor["gate_s_m"])
    exit_s = float(cor["exit_s_m"])
    c = spec["criteria"]

    ts = [float(fr["t_s"]) for fr in frames]
    gaps = [b - a for a, b in zip(ts[:-1], ts[1:])]
    max_gap_s = max(gaps) if gaps else 0.0
    min_gap_s = min(gaps) if gaps else 0.0
    cont_sampling = (len(frames) >= 10) and (max_gap_s <= c["max_sample_gap_s"]) and (min_gap_s > 0.01)

    fr0 = frames[0]
    s0, lat0, spds0, yerrs0 = {}, {}, [], []
    for n in names:
        ag = fr0["agents"][n]
        p = ag["position_world_ned_m"]
        s0[n], lat0[n] = progress_and_lat(p[:2], origin, heading)
        spds0.append(float(np.linalg.norm(ag["velocity_world_ned_mps"])))
        yerrs0.append(abs(wrap_deg(quat_yaw_deg(ag["quaternion_xyzw"]) - heading)))

    left_col = sorted([n for n in names if lat0[n] < 0.0], key=lambda n: -s0[n])
    right_col = sorted([n for n in names if lat0[n] > 0.0], key=lambda n: -s0[n])
    col_map = {**{n: "L" for n in left_col}, **{n: "R" for n in right_col}}
    mean_col_sep0 = (
        (sum(lat0[n] for n in right_col) / max(1, len(right_col)))
        - (sum(lat0[n] for n in left_col) / max(1, len(left_col)))
    ) if left_col and right_col else 0.0

    initial_staging_ok = (
        len(left_col) == 2
        and len(right_col) == 2
        and mean_col_sep0 >= c["min_pre_merge_col_sep_m"]
        and max(spds0) <= c["start_speed_mps"]
        and max(yerrs0) <= c["start_yaw_error_deg"]
    )

    min_sep = float("inf")
    min_dw = float("inf")
    dw_violations = 0
    min_agl = float("inf")
    collisions = []
    s_traj: dict[str, list[float]] = {n: [] for n in names}
    lat_traj: dict[str, list[float]] = {n: [] for n in names}
    z_traj: dict[str, list[float]] = {n: [] for n in names}
    spd_traj: dict[str, list[float]] = {n: [] for n in names}

    for fr in frames:
        for i in range(len(names)):
            ni = names[i]
            ai = fr["agents"][ni]
            pi = np.array(ai["position_world_ned_m"], dtype=float)
            vi = np.array(ai["velocity_world_ned_mps"], dtype=float)
            min_agl = min(min_agl, gz - float(pi[2]))
            if ai.get("collision", False):
                collisions.append({"frame": fr["frame"], "drone": ni})
            si, li = progress_and_lat(pi[:2], origin, heading)
            s_traj[ni].append(si)
            lat_traj[ni].append(li)
            z_traj[ni].append(float(pi[2]))
            spd_traj[ni].append(float(np.linalg.norm(vi)))

            for j in range(i + 1, len(names)):
                pj = np.array(fr["agents"][names[j]]["position_world_ned_m"], dtype=float)
                d3 = float(np.linalg.norm(pi - pj))
                h = math.hypot(pi[0] - pj[0], pi[1] - pj[1])
                vz = abs(float(pi[2]) - float(pj[2]))
                min_sep = min(min_sep, d3)
                if h < c["downwash_h_sep_m"] and vz < c["downwash_v_sep_m"]:
                    dw_violations += 1
                min_dw = min(min_dw, max(h - c["downwash_h_sep_m"], vz - c["downwash_v_sep_m"]))

    parallel_idx = None
    if initial_staging_ok:
        for idx in range(len(frames)):
            col_sep_i = (
                sum(lat_traj[n][idx] for n in right_col) / 2.0
                - sum(lat_traj[n][idx] for n in left_col) / 2.0
            )
            min_adv = min(s_traj[n][idx] - s0[n] for n in names)
            if col_sep_i >= c["min_pre_merge_col_sep_m"] and min_adv >= c["min_parallel_travel_m"] and max(s_traj[n][idx] for n in names) < gate_s:
                parallel_idx = idx
                break

    def _file_metrics_at(idx: int) -> tuple[list[str], list[float], float, float]:
        ordered = sorted(names, key=lambda n: -s_traj[n][idx])
        long_gaps = [s_traj[ordered[k]][idx] - s_traj[ordered[k + 1]][idx] for k in range(3)]
        max_lat = max(abs(lat_traj[n][idx]) for n in names)
        max_dz = max(abs(z_traj[n][idx] - z_cruise) for n in names)
        return ordered, long_gaps, max_lat, max_dz

    def _is_valid_zipper(idx: int) -> bool:
        ordered, long_gaps, max_lat, max_dz = _file_metrics_at(idx)
        sides = [col_map.get(n, "?") for n in ordered]
        alt_ok = sides in (["L", "R", "L", "R"], ["R", "L", "R", "L"])
        spacing_ok = (
            min(long_gaps) >= c["min_file_spacing_m"]
            and max(long_gaps) <= c["max_file_spacing_m"]
            and (max(long_gaps) - min(long_gaps)) <= c["max_spacing_spread_m"]
        )
        return alt_ok and spacing_ok and max_lat <= c["merge_centerline_tol_m"] and max_dz <= c["altitude_error_m"]

    merge_idx = None
    merged_order: list[str] = []
    if parallel_idx is not None:
        for idx in range(parallel_idx, len(frames)):
            if max(s_traj[n][idx] for n in names) < gate_s and _is_valid_zipper(idx):
                merge_idx = idx
                merged_order, _, _, _ = _file_metrics_at(idx)
                break

    gate_transit_idx = None
    transit_order_swaps = 0
    max_transit_lat = 0.0
    max_transit_spacing_spread = 0.0
    spacing_ok = True
    if merge_idx is not None:
        for idx in range(merge_idx, len(frames)):
            ordered, long_gaps, max_lat, _ = _file_metrics_at(idx)
            if gate_transit_idx is None:
                spacing_ok &= min(long_gaps) >= c["min_file_spacing_m"] and max(long_gaps) <= c["max_file_spacing_m"]
            if ordered != merged_order:
                transit_order_swaps += 1
            max_transit_lat = max(max_transit_lat, max_lat)
            max_transit_spacing_spread = max(max_transit_spacing_spread, max(long_gaps) - min(long_gaps))
            if min(s_traj[n][idx] for n in names) >= exit_s + c["min_tail_past_gate_m"] and max(s_traj[n][idx] for n in names) >= exit_s + c["min_post_gate_lead_m"]:
                if gate_transit_idx is None:
                    gate_transit_idx = idx

    hold_s = 0.0
    hold_idx = None
    if gate_transit_idx is not None:
        run_start = None
        for idx in range(gate_transit_idx, len(frames)):
            ok_now = (
                _is_valid_zipper(idx)
                and _file_metrics_at(idx)[0] == merged_order
                and max(spd_traj[n][idx] for n in names) <= c["max_hold_speed_mps"]
                and min(s_traj[n][idx] for n in names) >= exit_s + c["min_tail_past_gate_m"]
            )
            if ok_now:
                if run_start is None:
                    run_start = idx
                    hold_idx = idx
                hold_s = ts[idx] - ts[run_start]
            else:
                run_start = None
                hold_idx = None
                hold_s = 0.0

    milestones = {}
    milestones_reached = []
    if initial_staging_ok:
        milestones_reached.append("initial_staging")
        milestones["initial_staging"] = {"frame": 0, "t_s": ts[0], "left": left_col, "right": right_col}
    if parallel_idx is not None:
        milestones_reached.append("parallel_column_cruise")
        milestones["parallel_column_cruise"] = {"frame": parallel_idx, "t_s": ts[parallel_idx]}
    if merge_idx is not None:
        milestones_reached.append("zipper_merge_complete")
        milestones["zipper_merge_complete"] = {"frame": merge_idx, "t_s": ts[merge_idx], "order": merged_order}
    if gate_transit_idx is not None:
        milestones_reached.append("single_file_gate_transit")
        milestones["single_file_gate_transit"] = {"frame": gate_transit_idx, "t_s": ts[gate_transit_idx]}
    if hold_idx is not None and hold_s >= c["joint_hold_s"]:
        milestones_reached.append("post_gate_hold")
        milestones["post_gate_hold"] = {"frame": hold_idx, "t_s": ts[hold_idx], "hold_s": hold_s}

    ordered_ok = (milestones_reached == list(spec["phase_order"]))
    transit = transit_speed_metrics(frames, merge_idx, gate_transit_idx, heading_axes(heading)[0].tolist(), c)
    checks = {
        "continuous_forward_transit": transit["passed"],
        "initial_staging": bool(initial_staging_ok),
        "parallel_column_cruise": bool(parallel_idx is not None),
        "zipper_merge_before_gate": bool(merge_idx is not None),
        "single_file_gate_transit": bool(
            gate_transit_idx is not None and spacing_ok
            and transit_order_swaps == 0
            and max_transit_lat <= c["merge_centerline_tol_m"] + 0.15
            and max_transit_spacing_spread <= c["max_spacing_spread_m"] + 0.2
        ),
        "post_gate_hold": bool(hold_s >= c["joint_hold_s"]),
        "ordered_milestones_reached": bool(ordered_ok),
        "continuous_synchronized_sampling": bool(cont_sampling),
        "separation": bool(min_sep >= c["min_separation_m"]),
        "downwash_safety": bool(dw_violations == 0),
        "min_agl_safety": bool(min_agl >= c["min_agl_m"]),
        "collision_free": bool(len(collisions) == 0),
    }

    final_ord, final_gaps, final_lat, _ = _file_metrics_at(len(frames) - 1)
    return {
        "success": all(checks.values()),
        "task_id": spec["task_id"],
        "task_slug": spec["task_slug"],
        "level": spec["level"],
        "primary_dimension": spec["primary_dimension"],
        "checks": checks,
        "transit_speed": transit,
        "frames": len(frames),
        "duration_s": round(ts[-1] - ts[0], 3),
        "max_sample_gap_s": round(max_gap_s, 4),
        "discovered_columns": {"left": left_col, "right": right_col},
        "merged_order": merged_order,
        "merged_side_pattern": [col_map.get(n, "?") for n in merged_order],
        "final_order": final_ord,
        "final_gaps_m": [round(g, 3) for g in final_gaps],
        "final_max_lat_m": round(final_lat, 3),
        "transit_order_swaps": transit_order_swaps,
        "max_transit_lat_m": round(max_transit_lat, 3),
        "max_transit_spacing_spread_m": round(max_transit_spacing_spread, 3),
        "post_gate_hold_s": round(hold_s, 3),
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
