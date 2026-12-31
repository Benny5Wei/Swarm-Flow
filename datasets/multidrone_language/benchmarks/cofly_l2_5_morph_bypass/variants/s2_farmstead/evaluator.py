"""Role-agnostic evaluator for the native L2-5 S2 warehouse passage."""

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
NAMES = ("Drone1", "Drone2", "Drone3")


def default_task_spec() -> dict[str, Any]:
    """Load the self-contained S2 farmstead task specification."""
    return json.loads(DEFAULT_TASK_SPEC_PATH.read_text(encoding="utf-8"))


def make_task() -> dict[str, Any]:
    task = default_task_spec()
    if task.get("native_survey_required"):
        raise ValueError("L2-5 S2 needs a verified native warehouse route before normal evaluation")
    return task


def heading_axes(heading_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D NED unit vectors (forward, right) for the given heading."""
    rad = math.radians(float(heading_deg))
    fwd = np.array([math.cos(rad), math.sin(rad)], dtype=float)
    right = np.array([-math.sin(rad), math.cos(rad)], dtype=float)
    return fwd, right


def landmark_relative_coords(
    pos_ned: list[float] | np.ndarray,
    center_xy: list[float] | np.ndarray,
    heading_deg: float,
) -> tuple[float, float]:
    """Project NED position onto (along_m, lateral_m) relative to landmark."""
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


def _agent_pos(frame: dict[str, Any], name: str) -> np.ndarray:
    entry = (
        frame.get("agents", {}).get(name)
        or frame.get("drones", {}).get(name)
        or frame.get(name)
    )
    if entry is None:
        raise KeyError(f"Missing agent '{name}' in frame")
    for key in ("pos_ned_m", "pos", "position_ned_m", "position"):
        if key in entry:
            return np.asarray(entry[key], dtype=float)
    raise KeyError(f"Missing position vector for '{name}'")


def _agent_vel(
    frame: dict[str, Any],
    prev_frame: dict[str, Any] | None,
    dt: float,
    name: str,
) -> np.ndarray:
    entry = (
        frame.get("agents", {}).get(name)
        or frame.get("drones", {}).get(name)
        or frame.get(name)
        or {}
    )
    for key in ("vel_ned_mps", "vel", "velocity_ned_mps", "velocity"):
        if key in entry:
            return np.asarray(entry[key], dtype=float)
    if prev_frame is not None and dt > 1e-6:
        return (_agent_pos(frame, name) - _agent_pos(prev_frame, name)) / dt
    return np.zeros(3, dtype=float)


def _box_clearance(along_m: float, lateral_m: float, half_a: float, half_l: float) -> float:
    dx = max(0.0, abs(along_m) - half_a)
    dy = max(0.0, abs(lateral_m) - half_l)
    if dx > 0.0 or dy > 0.0:
        return math.hypot(dx, dy)
    return -min(half_a - abs(along_m), half_l - abs(lateral_m))


def _frame_geom(
    p_map: dict[str, np.ndarray],
    v_map: dict[str, np.ndarray],
    center_xy: list[float],
    heading_deg: float,
) -> dict[str, Any]:
    fwd, _ = heading_axes(heading_deg)
    coords = {n: landmark_relative_coords(p_map[n], center_xy, heading_deg) for n in NAMES}
    alongs = [coords[n][0] for n in NAMES]
    lats = [coords[n][1] for n in NAMES]
    fwd_speeds = [float(np.dot(v_map[n][:2], fwd)) for n in NAMES]
    return {
        "coords": coords,
        "along_min": min(alongs),
        "along_max": max(alongs),
        "along_mean": float(np.mean(alongs)),
        "along_spread": max(alongs) - min(alongs),
        "lateral_min": min(lats),
        "lateral_max": max(lats),
        "lateral_mean": float(np.mean(lats)),
        "lateral_span": max(lats) - min(lats),
        "mean_fwd_speed": float(np.mean(fwd_speeds)),
    }


def _formation_timing(geoms, criteria, half_along, half_lateral, wall_bounds):
    c = criteria
    is_abreast = [
        g["lateral_span"] >= c["min_abreast_lateral_span_m"]
        and g["along_spread"] <= c["max_abreast_along_spread_m"]
        for g in geoms
    ]
    is_column = [
        g["lateral_span"] <= c["max_column_lateral_span_m"]
        and g["along_spread"] >= c["min_column_along_spread_m"]
        for g in geoms
    ]

    # Pre-obstacle column formation index.
    pre_col_idxs = [
        i for i, g in enumerate(geoms)
        if is_column[i] and g["along_max"] <= -(half_along + 1.0)
    ]
    morph_window_ok = False
    min_morph_speed = 0.0
    if pre_col_idxs:
        col_i = pre_col_idxs[0]
        last_abr_before = max((i for i in range(col_i) if is_abreast[i]), default=None)
        if last_abr_before is not None and col_i > last_abr_before:
            morph_speeds = [geoms[i]["mean_fwd_speed"] for i in range(last_abr_before, col_i + 1)]
            min_morph_speed = min(morph_speeds)
            morph_window_ok = min_morph_speed >= c["min_morph_fwd_speed_mps"]

    # Obstacle passage check: all drones strictly on LEFT of barn in column.
    zone_idxs = [
        i for i, g in enumerate(geoms)
        if any(abs(g["coords"][n][0]) <= half_along + 1.5 for n in NAMES)
    ]
    zone_ok = bool(zone_idxs) and all(
        is_column[i] and (wall_bounds is not None or geoms[i]["lateral_max"] <= -(half_lateral + c["min_bypass_clearance_m"]))
        for i in zone_idxs
    )

    # Post-obstacle restore in motion check.
    post_abr_idxs = [
        i for i, g in enumerate(geoms)
        if is_abreast[i] and g["along_min"] >= half_along + 1.0
    ]
    restore_window_ok = False
    min_restore_speed = 0.0
    if post_abr_idxs:
        abr_i = post_abr_idxs[0]
        last_col_before = max((i for i in range(abr_i) if is_column[i]), default=None)
        if last_col_before is not None and abr_i > last_col_before:
            restore_speeds = [geoms[i]["mean_fwd_speed"] for i in range(last_col_before, abr_i + 1)]
            min_restore_speed = min(restore_speeds)
            restore_window_ok = min_restore_speed >= c["min_restore_fwd_speed_mps"]

    return is_abreast, is_column, morph_window_ok, min_morph_speed, zone_ok, post_abr_idxs, restore_window_ok, min_restore_speed


def evaluate(
    traj: dict[str, Any] | list[dict[str, Any]],
    task_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a trajectory against L2-5 S2 farmstead morph-bypass invariants."""
    spec = task_spec or default_task_spec()
    site = spec["site"]
    lm = site["landmark"]
    c = spec["criteria"]
    center_xy = lm["center_ned_m"][:2]
    heading_deg = float(site["heading_deg"])
    nominal_z = float(site["flight_z_ned_m"])
    wall_bounds = spec["site"].get("corridor_walls_m")
    half_a = float(lm["half_along_m"])
    half_l = float(lm["half_lateral_m"])

    frames = _extract_frames(traj)
    reason = telemetry_error(frames, compact=True)
    if reason and reason != "collision_telemetry_missing":
        return invalid_telemetry(frames, reason)
    if len(frames) < int(c["min_sample_count"]):
        raise ValueError(f"Too few frames: {len(frames)} < {c['min_sample_count']}")

    times = [float(f.get("time_s", f.get("t", i * 0.05))) for i, f in enumerate(frames)]
    if any(times[i + 1] <= times[i] for i in range(len(times) - 1)):
        raise ValueError("Timestamps must be strictly increasing.")

    geoms: list[dict[str, Any]] = []
    pos_series: list[dict[str, np.ndarray]] = []
    vel_series: list[dict[str, np.ndarray]] = []
    min_pair_dist = float("inf")
    min_obs_clr = float("inf")
    max_alt_dev = 0.0

    for i, frame in enumerate(frames):
        dt = times[i] - times[i - 1] if i > 0 else 0.05
        prev = frames[i - 1] if i > 0 else None
        p_map = {n: _agent_pos(frame, n) for n in NAMES}
        v_map = {n: _agent_vel(frame, prev, dt, n) for n in NAMES}
        pos_series.append(p_map)
        vel_series.append(v_map)
        g = _frame_geom(p_map, v_map, center_xy, heading_deg)
        geoms.append(g)

        for n in NAMES:
            if not np.all(np.isfinite(p_map[n])):
                raise ValueError(f"Non-finite position for {n} at frame {i}")
            max_alt_dev = max(max_alt_dev, abs(float(p_map[n][2]) - nominal_z))
            a_m, l_m = g["coords"][n]
            if wall_bounds is None:
                min_obs_clr = min(min_obs_clr, _box_clearance(a_m, l_m, half_a, half_l))
            elif abs(a_m) <= half_a:
                min_obs_clr = min(min_obs_clr, l_m - wall_bounds[0], wall_bounds[1] - l_m)
        for a, b in combinations(NAMES, 2):
            min_pair_dist = min(min_pair_dist, float(np.linalg.norm(p_map[a] - p_map[b])))

    (is_abreast, is_column, morph_window_ok, min_morph_speed, zone_ok, post_abr_idxs,
     restore_window_ok, min_restore_speed) = _formation_timing(geoms, c, half_a, half_l, wall_bounds)

    # Final hover check.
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

    start_g = geoms[0]
    end_g = geoms[-1]
    both_walls = True
    if wall_bounds is not None:
        lower, upper = wall_bounds
        both_walls = all(lower + c["min_bypass_clearance_m"] <= lat <= upper - c["min_bypass_clearance_m"]
                         for frame_geom in geoms for s, lat in frame_geom["coords"].values() if abs(s) <= half_a)
        both_walls &= start_g["lateral_span"] > upper - lower - 2 * c["min_bypass_clearance_m"]
    checks = {
        "measured_narrow_passage": both_walls,
        "collision_free": reason is None,
        "start_abreast_west_of_barn": (
            start_g["along_max"] <= c["start_along_max_m"]
            and is_abreast[0]
        ),
        "morph_abreast_to_column_in_motion": morph_window_ok,
        "bypass_left_of_barn_in_column": zone_ok,
        "restore_column_to_abreast_in_motion": restore_window_ok,
        "obstacle_clearance": min_obs_clr >= c["min_bypass_clearance_m"],
        "inter_drone_separation": min_pair_dist >= c["min_inter_drone_distance_m"],
        "altitude_stability": max_alt_dev <= c["max_altitude_deviation_m"],
        "final_abreast_hover_east_of_barn": (
            end_g["along_min"] >= c["finish_along_min_m"]
            and is_abreast[-1]
            and final_speed <= c["max_final_speed_mps"]
            and max_hover_disp <= c["max_hover_displacement_m"]
        ),
    }
    if detour := spec["site"].get("exit_detour"):
        start, shifted, unshift, _ = detour["along_m"]
        shift = detour["lateral_m"]
        checks["all_drones_follow_container_end_detour"] = all(
            any(shifted <= geom["coords"][name][0] <= unshift
                and abs(geom["coords"][name][1] - shift) <= 0.45 for geom in geoms)
            for name in NAMES
        )
        checks["restore_after_tail_has_turned"] = bool(post_abr_idxs) and all(
            is_column[i] for i, g in enumerate(geoms[:post_abr_idxs[0]])
            if g["along_min"] < start and g["along_max"] > half_a
        )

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
            "min_morph_fwd_speed_mps": round(min_morph_speed, 3),
            "min_restore_fwd_speed_mps": round(min_restore_speed, 3),
            "min_obstacle_clearance_m": round(min_obs_clr, 3),
            "min_inter_drone_distance_m": round(min_pair_dist, 3),
            "max_altitude_deviation_m": round(max_alt_dev, 3),
            "final_speed_mps": round(final_speed, 3),
            "max_hover_displacement_m": round(max_hover_disp, 3),
            "end_along_min_m": round(end_g["along_min"], 3),
            "end_lateral_span_m": round(end_g["lateral_span"], 3),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score L2-5 S2 farmstead trajectory.")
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
