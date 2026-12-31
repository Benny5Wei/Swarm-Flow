"""Role-agnostic, observation-driven evaluator for L2-6 S3 (industrial_plant / Map_ChemicalPlant_1)."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error


_HERE = Path(__file__).resolve().parent
DEFAULT_TASK_SPEC_PATH = _HERE / "task_spec.json"
NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")


def default_task_spec() -> dict[str, Any]:
    """Load the self-contained S3 industrial_plant task specification."""
    return json.loads(DEFAULT_TASK_SPEC_PATH.read_text(encoding="utf-8"))


def wrap_deg(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def heading_axes(heading_deg: float) -> tuple[np.ndarray, np.ndarray]:
    rad = math.radians(float(heading_deg))
    fwd = np.array([math.cos(rad), math.sin(rad)], dtype=float)
    right = np.array([-math.sin(rad), math.cos(rad)], dtype=float)
    return fwd, right


def landmark_relative_coords(
    pos_ned: list[float] | np.ndarray,
    center_xy: list[float] | np.ndarray,
    heading_deg: float,
) -> tuple[float, float]:
    fwd, right = heading_axes(heading_deg)
    dxy = np.asarray(pos_ned[:2], dtype=float) - np.asarray(center_xy[:2], dtype=float)
    return float(np.dot(dxy, fwd)), float(np.dot(dxy, right))


def _extract_frames(traj: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(traj, list):
        return traj
    for key in ("frames", "trajectory", "poses", "samples"):
        if isinstance(traj.get(key), list):
            return traj[key]
    raise ValueError("Trajectory must contain a 'frames'/'trajectory'/'poses' list.")


def _agent_entry(frame: dict[str, Any], name: str) -> dict[str, Any]:
    entry = (
        frame.get("agents", {}).get(name)
        or frame.get("drones", {}).get(name)
        or frame.get(name)
    )
    if entry is None:
        raise KeyError(f"Missing agent '{name}' in frame")
    return entry


def _agent_pos(frame: dict[str, Any], name: str) -> np.ndarray:
    entry = _agent_entry(frame, name)
    for key in ("pos_ned_m", "pos", "position_ned_m", "position"):
        if key in entry:
            return np.asarray(entry[key], dtype=float)
    raise KeyError(f"Missing position for '{name}'")


def _agent_vel(frame: dict[str, Any], prev_frame: dict[str, Any] | None, dt: float, name: str) -> np.ndarray:
    entry = _agent_entry(frame, name)
    for key in ("vel_ned_mps", "vel", "velocity_ned_mps", "velocity"):
        if key in entry:
            return np.asarray(entry[key], dtype=float)
    if prev_frame is not None and dt > 1e-6:
        return (_agent_pos(frame, name) - _agent_pos(prev_frame, name)) / dt
    return np.zeros(3, dtype=float)


def _cam_pose_ned(frame: dict[str, Any], name: str, default_pitch: float = 0.0) -> tuple[np.ndarray, float, float]:
    entry = _agent_entry(frame, name)
    cam_pos = np.asarray(entry.get("cam_pos_ned_m", _agent_pos(frame, name)), dtype=float)
    if "cam_rot_deg" in entry:
        rot = entry["cam_rot_deg"]
        if isinstance(rot, dict):
            pitch = float(rot.get("pitch_deg", default_pitch))
            yaw = float(rot.get("yaw_deg", entry.get("yaw_deg", 0.0)))
        else:
            pitch, yaw = float(rot[0]), float(rot[1])
    else:
        pitch = float(entry.get("cam_pitch_deg", default_pitch))
        yaw = float(entry.get("cam_yaw_deg", entry.get("yaw_deg", 0.0)))
    return cam_pos, pitch, yaw


def is_target_in_frame(
    cam_pos_ned: np.ndarray,
    cam_pitch_deg: float,
    cam_yaw_deg: float,
    target_pos_ned: np.ndarray,
    fov_h_deg: float = 90.0,
    fov_v_deg: float = 60.0,
) -> bool:
    d = np.asarray(target_pos_ned, dtype=float) - np.asarray(cam_pos_ned, dtype=float)
    yr, pr = math.radians(cam_yaw_deg), math.radians(cam_pitch_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    cp, sp = math.cos(pr), math.sin(pr)
    fwd = np.array([cy * cp, sy * cp, -sp], dtype=float)
    right = np.array([-sy, cy, 0.0], dtype=float)
    up = np.cross(right, fwd)
    up /= max(1e-9, float(np.linalg.norm(up)))
    x_fwd = float(np.dot(d, fwd))
    if x_fwd <= 0.5:
        return False
    h_deg = math.degrees(math.atan2(float(np.dot(d, right)), x_fwd))
    v_deg = math.degrees(math.atan2(float(np.dot(d, up)), x_fwd))
    return abs(h_deg) <= 0.5 * fov_h_deg and abs(v_deg) <= 0.5 * fov_v_deg


def _line_geom(p_map: dict[str, np.ndarray], center_xy: list[float], heading_deg: float) -> dict[str, Any]:
    coords = {n: landmark_relative_coords(p_map[n], center_xy, heading_deg) for n in NAMES}
    alongs = [coords[n][0] for n in NAMES]
    lats = sorted(coords[n][1] for n in NAMES)
    spacings = [lats[i + 1] - lats[i] for i in range(len(lats) - 1)]
    mean_sp = float(np.mean(spacings)) if spacings else 0.0
    cv = float(np.std(spacings) / mean_sp) if mean_sp > 1e-6 else 1.0
    return {
        "along_min": min(alongs),
        "along_max": max(alongs),
        "along_spread": max(alongs) - min(alongs),
        "lateral_span": lats[-1] - lats[0],
        "spacing_cv": cv,
    }


def _evaluate_roles(frames, times, pos_series, vel_series, site, orbit, criteria, fov):
    center_xy, ground_z, target_3d = site
    r_orb, z_orb, orbit_sign, orb = orbit
    c = criteria
    fov_h, fov_v = fov
    best_eval: dict[str, Any] | None = None
    best_rank = (-1, -1.0)

    for ow_pair in combinations(NAMES, 2):
        mob_pair = tuple(name for name in NAMES if name not in ow_pair)
        ring_idxs = [
            i for i in range(len(frames))
            if all(
                abs(float(np.linalg.norm(pos_series[i][m][:2] - center_xy)) - r_orb) <= c["max_orbit_radius_error_m"]
                and abs(float(pos_series[i][m][2]) - z_orb) <= c["max_orbit_z_error_m"]
                for m in mob_pair
            )
        ]
        if len(ring_idxs) < 20:
            continue
        blocks: list[tuple[int, int]] = []
        b_start = b_prev = ring_idxs[0]
        for idx in ring_idxs[1:]:
            if idx - b_prev <= 3:
                b_prev = idx
            else:
                blocks.append((b_start, b_prev))
                b_start = b_prev = idx
        blocks.append((b_start, b_prev))
        i_start, i_end = max(blocks, key=lambda pair: pair[1] - pair[0])
        if i_end <= i_start + 10:
            continue

        prev_az = {
            m: math.degrees(math.atan2(pos_series[i_start][m][1] - center_xy[1], pos_series[i_start][m][0] - center_xy[0]))
            for m in mob_pair
        }
        cum_deg = {m: 0.0 for m in mob_pair}
        max_deg = {m: 0.0 for m in mob_pair}
        max_rev_deg = 0.0
        max_r_err = 0.0
        max_z_err = 0.0
        inspection_since = None
        inspection_s = 0.0
        inspection_angles = [
            start + orbit_sign * float(orb["target_arc_deg"]) / 2
            for start in orb["mobile_start_azimuths_deg"]
        ]

        ow_hover_pos = {o: [pos_series[i][o] for i in range(i_start, i_end + 1)] for o in ow_pair}
        ow_hover_disp = max(
            float(np.max(np.linalg.norm(np.asarray(pts) - np.mean(pts, axis=0), axis=1)))
            for pts in ow_hover_pos.values()
        )
        ow_hover_speed = max(
            float(np.linalg.norm(vel_series[i][o]))
            for i in range(i_start, i_end + 1)
            for o in ow_pair
        )
        ow_mean_z = float(np.mean([pos_series[i][o][2] for i in range(i_start, i_end + 1) for o in ow_pair]))
        mob_mean_z = float(np.mean([pos_series[i][m][2] for i in range(i_start, i_end + 1) for m in mob_pair]))
        ow_agl = ground_z - ow_mean_z
        vert_sep = mob_mean_z - ow_mean_z

        target_in_count = 0
        mob_in_count = 0
        total_vis_checks = 0

        for i in range(i_start, i_end + 1):
            for m in mob_pair:
                d_xy = pos_series[i][m][:2] - center_xy
                r_m = float(np.linalg.norm(d_xy))
                max_r_err = max(max_r_err, abs(r_m - r_orb))
                max_z_err = max(max_z_err, abs(float(pos_series[i][m][2]) - z_orb))
                az = math.degrees(math.atan2(d_xy[1], d_xy[0]))
                d_az = wrap_deg(az - prev_az[m])
                prev_az[m] = az
                cum_deg[m] += orbit_sign * d_az
                max_deg[m] = max(max_deg[m], cum_deg[m])
                max_rev_deg = max(max_rev_deg, max_deg[m] - cum_deg[m])

            if orb.get("inspection_hold_s"):
                inspecting = all(
                    abs(wrap_deg(prev_az[m] - expected)) <= 7.0
                    and np.linalg.norm(vel_series[i][m]) <= 0.65
                    for m, expected in zip(mob_pair, inspection_angles, strict=True)
                )
                if inspecting:
                    inspection_since = times[i] if inspection_since is None else inspection_since
                    inspection_s = max(inspection_s, times[i] - inspection_since)
                else:
                    inspection_since = None

            for o in ow_pair:
                cam_pos, cpitch, cyaw = _cam_pose_ned(frames[i], o, default_pitch=float(orb["overwatch_cam_pitch_deg"]))
                total_vis_checks += 1
                if is_target_in_frame(cam_pos, cpitch, cyaw, target_3d, fov_h, fov_v):
                    target_in_count += 1
                if all(is_target_in_frame(cam_pos, cpitch, cyaw, pos_series[i][m], fov_h, fov_v) for m in mob_pair):
                    mob_in_count += 1

        min_arc = min(cum_deg.values())
        target_frac = target_in_count / max(1, total_vis_checks)
        mob_frac = mob_in_count / max(1, total_vis_checks)

        checks_cand = {
            "overwatch_altitude_and_vertical_gap": (
                ow_agl >= c["min_overwatch_agl_m"]
                and vert_sep >= c["min_vertical_separation_m"]
            ),
            "overwatch_hover_stability": (
                ow_hover_disp <= c["max_overwatch_hover_disp_m"]
                and ow_hover_speed <= c["max_overwatch_hover_speed_mps"]
            ),
            "overwatch_tower_in_frame": target_frac >= c["min_overwatch_target_in_frame_fraction"],
            "overwatch_mobile_in_frame": mob_frac >= c["min_mobile_in_frame_fraction"],
            "mobile_orbit_ccw_half_plus": min_arc >= c["min_orbit_arc_deg"],
            "mobile_orbit_monotonic": max_rev_deg <= c["max_reverse_angle_deg"],
            "mobile_orbit_radius_and_altitude": (
                max_r_err <= c["max_orbit_radius_error_m"]
                and max_z_err <= c["max_orbit_z_error_m"]
            ),
        }
        if orb.get("inspection_hold_s"):
            checks_cand["mid_orbit_inspection_hold"] = inspection_s >= c["min_inspection_hold_s"]
        rank = (sum(1 for v in checks_cand.values() if v), min_arc)
        if rank > best_rank:
            best_rank = rank
            best_eval = {
                "overwatch_team": list(ow_pair),
                "mobile_team": list(mob_pair),
                "checks": checks_cand,
                "overwatch_agl_m": round(ow_agl, 3),
                "vertical_separation_m": round(vert_sep, 3),
                "overwatch_hover_disp_m": round(ow_hover_disp, 3),
                "overwatch_hover_speed_mps": round(ow_hover_speed, 3),
                "overwatch_tower_in_frame_fraction": round(target_frac, 4),
                "mobile_in_frame_fraction": round(mob_frac, 4),
                "min_mobile_orbit_arc_deg": round(min_arc, 2),
                "max_reverse_angle_deg": round(max_rev_deg, 2),
                "max_orbit_radius_error_m": round(max_r_err, 3),
                "max_orbit_z_error_m": round(max_z_err, 3),
            }
            if orb.get("inspection_hold_s"):
                best_eval["inspection_hold_s"] = round(inspection_s, 3)

    return best_eval


def evaluate(
    traj: dict[str, Any] | list[dict[str, Any]],
    task_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a trajectory against L2-6 S3 industrial_plant hold-and-orbit invariants."""
    spec = task_spec or default_task_spec()
    site = spec["site"]
    lm = site["landmark"]
    orb = spec["orbit"]
    params = spec["parameters"]
    c = spec["criteria"]

    center_xy = np.asarray(lm["center_ned_m"][:2], dtype=float)
    target_3d = np.array([float(center_xy[0]), float(center_xy[1]), float(lm["target_z_ned_m"])], dtype=float)
    ground_z = float(site["ground_z_ned_m"])
    heading_deg = float(site["heading_deg"])
    orbit_sign = 1.0 if orb["direction"] == "clockwise" else -1.0
    r_orb = float(orb["radius_m"])
    z_orb = float(orb["orbit_z_ned_m"])
    fov_h = float(params["fov_h_deg"])
    fov_v = float(params["fov_v_deg"])

    frames = _extract_frames(traj)
    reason = telemetry_error(frames, compact=True)
    if reason and reason != "collision_telemetry_missing":
        return invalid_telemetry(frames, reason)
    if len(frames) < int(c["min_sample_count"]):
        raise ValueError(f"Too few frames: {len(frames)} < {c['min_sample_count']}")

    times = [float(f.get("time_s", f.get("t", i * 0.05))) for i, f in enumerate(frames)]
    if any(times[i + 1] <= times[i] for i in range(len(times) - 1)):
        raise ValueError("Timestamps must be strictly increasing.")

    pos_series: list[dict[str, np.ndarray]] = []
    vel_series: list[dict[str, np.ndarray]] = []
    min_pair_dist = float("inf")
    min_tower_dist = float("inf")

    for i, frame in enumerate(frames):
        dt = times[i] - times[i - 1] if i > 0 else 0.05
        prev = frames[i - 1] if i > 0 else None
        p_map = {n: _agent_pos(frame, n) for n in NAMES}
        v_map = {n: _agent_vel(frame, prev, dt, n) for n in NAMES}
        pos_series.append(p_map)
        vel_series.append(v_map)
        for n in NAMES:
            if not np.all(np.isfinite(p_map[n])):
                raise ValueError(f"Non-finite position for {n} at frame {i}")
            min_tower_dist = min(min_tower_dist, float(np.linalg.norm(p_map[n][:2] - center_xy)))
        for a, b in combinations(NAMES, 2):
            min_pair_dist = min(min_pair_dist, float(np.linalg.norm(p_map[a] - p_map[b])))

    start_geom = _line_geom(pos_series[0], center_xy.tolist(), heading_deg)
    end_geom = _line_geom(pos_series[-1], center_xy.tolist(), heading_deg)

    best_eval = _evaluate_roles(
        frames, times, pos_series, vel_series, (center_xy, ground_z, target_3d),
        (r_orb, z_orb, orbit_sign, orb), c, (fov_h, fov_v),
    )

    t_end = times[-1]
    hover_start = next(
        (i for i, t in enumerate(times) if t >= t_end - float(c["hover_window_s"])),
        max(0, len(times) - 2),
    )
    max_hover_disp = 0.0
    final_speed = 0.0
    for n in NAMES:
        pts = np.asarray([pos_series[i][n] for i in range(hover_start, len(pos_series))], dtype=float)
        max_hover_disp = max(max_hover_disp, float(np.max(np.linalg.norm(pts - pts[-1], axis=1))))
        final_speed = max(final_speed, float(np.linalg.norm(vel_series[-1][n])))

    if best_eval is None:
        role_checks = {
            "overwatch_altitude_and_vertical_gap": False,
            "overwatch_hover_stability": False,
            "overwatch_tower_in_frame": False,
            "overwatch_mobile_in_frame": False,
            "mobile_orbit_ccw_half_plus": False,
            "mobile_orbit_monotonic": False,
            "mobile_orbit_radius_and_altitude": False,
        }
    else:
        role_checks = best_eval["checks"]
    if best_eval is None and orb.get("inspection_hold_s"):
        role_checks["mid_orbit_inspection_hold"] = False

    checks = {
        "collision_free": reason is None,
        "start_abreast_south_side": (
            start_geom["along_max"] <= -15.0
            and start_geom["lateral_span"] >= c["min_initial_lateral_span_m"]
            and start_geom["along_spread"] <= c["max_initial_along_spread_m"]
        ),
        **role_checks,
        "tower_clearance": min_tower_dist >= c["min_pillar_center_dist_m"],
        "inter_drone_separation": min_pair_dist >= c["min_inter_drone_distance_m"],
        "rejoin_abreast_south_side_hover": (
            end_geom["along_max"] <= -15.0
            and end_geom["lateral_span"] >= c["min_final_lateral_span_m"]
            and end_geom["along_spread"] <= c["max_final_along_spread_m"]
            and end_geom["spacing_cv"] <= c["max_final_spacing_cv"]
            and final_speed <= c["max_final_speed_mps"]
            and max_hover_disp <= c["max_hover_displacement_m"]
        ),
    }

    passed = sum(1 for v in checks.values() if v)
    return {
        "task_id": spec["task_id"],
        "variant_id": spec["variant_id"],
        "scene_id": spec["scene_id"],
        "invalid_reason": reason,
        "success": all(checks.values()),
        "score": round(passed / len(checks), 4),
        "checks": checks,
        "summary": {
            "sample_count": len(frames),
            "duration_s": round(times[-1] - times[0], 3),
            "min_tower_center_dist_m": round(min_tower_dist, 3),
            "min_inter_drone_distance_m": round(min_pair_dist, 3),
            "final_speed_mps": round(final_speed, 3),
            "max_hover_displacement_m": round(max_hover_disp, 3),
            "end_along_max_m": round(end_geom["along_max"], 3),
            "end_lateral_span_m": round(end_geom["lateral_span"], 3),
            "end_spacing_cv": round(end_geom["spacing_cv"], 3),
            "best_partition": best_eval,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score L2-6 S3 industrial_plant trajectory.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_score = sub.add_parser("score", help="Evaluate trajectory.json against task_spec.json.")
    p_score.add_argument("trajectory", type=Path)
    p_score.add_argument("--task-spec", type=Path, default=DEFAULT_TASK_SPEC_PATH)
    p_score.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    spec = json.loads(args.task_spec.read_text(encoding="utf-8"))
    traj = json.loads(args.trajectory.read_text(encoding="utf-8"))
    metrics = evaluate(traj, spec)
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
