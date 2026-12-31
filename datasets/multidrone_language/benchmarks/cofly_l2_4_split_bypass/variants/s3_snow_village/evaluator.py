"""Role-agnostic, observation-driven evaluator for L2-4 S3 (snow_village / PostSoviet_Village)."""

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
    """Load the self-contained S3 snow_village task specification."""
    return json.loads(DEFAULT_TASK_SPEC_PATH.read_text(encoding="utf-8"))


def heading_axes(heading_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D NED unit vectors (forward, right) for the given heading in degrees."""
    rad = math.radians(float(heading_deg))
    fwd = np.array([math.cos(rad), math.sin(rad)], dtype=float)
    right = np.array([-math.sin(rad), math.cos(rad)], dtype=float)
    return fwd, right


def landmark_relative_coords(
    pos_ned: list[float] | np.ndarray,
    center_xy: list[float] | np.ndarray,
    heading_deg: float,
) -> tuple[float, float]:
    """Project a 2D/3D NED position onto (along_m, lateral_m) relative to landmark."""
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
    if "agents" in frame and name in frame["agents"]:
        entry = frame["agents"][name]
    elif "drones" in frame and name in frame["drones"]:
        entry = frame["drones"][name]
    elif name in frame:
        entry = frame[name]
    else:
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


def _line_geometry(
    positions: dict[str, np.ndarray],
    center_xy: list[float],
    heading_deg: float,
) -> dict[str, Any]:
    coords = {
        n: landmark_relative_coords(positions[n], center_xy, heading_deg)
        for n in NAMES
    }
    alongs = [coords[n][0] for n in NAMES]
    lats = sorted(coords[n][1] for n in NAMES)
    spacings = [lats[i + 1] - lats[i] for i in range(len(lats) - 1)]
    mean_sp = float(np.mean(spacings)) if spacings else 0.0
    cv = float(np.std(spacings) / mean_sp) if mean_sp > 1e-6 else 1.0
    return {
        "coords": coords,
        "along_min": min(alongs),
        "along_max": max(alongs),
        "along_spread": max(alongs) - min(alongs),
        "lateral_span": lats[-1] - lats[0],
        "spacing_cv": cv,
    }


def _box_clearance(
    along_m: float,
    lateral_m: float,
    half_along_m: float,
    half_lateral_m: float,
) -> float:
    dx = max(0.0, abs(along_m) - half_along_m)
    dy = max(0.0, abs(lateral_m) - half_lateral_m)
    if dx > 0.0 or dy > 0.0:
        return math.hypot(dx, dy)
    return -min(half_along_m - abs(along_m), half_lateral_m - abs(lateral_m))


def evaluate(
    traj: dict[str, Any] | list[dict[str, Any]],
    task_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a trajectory against L2-4 S3 snow_village split-bypass invariants."""
    spec = task_spec or default_task_spec()
    site = spec["site"]
    lm = site["landmark"]
    c = spec["criteria"]
    center_xy = lm["center_ned_m"][:2]
    heading_deg = float(site["heading_deg"])
    nominal_z = float(site["flight_z_ned_m"])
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

    pos_series: list[dict[str, np.ndarray]] = []
    vel_series: list[dict[str, np.ndarray]] = []
    min_pair_dist = float("inf")
    min_obs_clearance = float("inf")
    max_alt_dev = 0.0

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
            max_alt_dev = max(max_alt_dev, abs(float(p_map[n][2]) - nominal_z))
            a_m, l_m = landmark_relative_coords(p_map[n], center_xy, heading_deg)
            min_obs_clearance = min(
                min_obs_clearance,
                _box_clearance(a_m, l_m, half_a, half_l),
            )
        for a, b in combinations(NAMES, 2):
            min_pair_dist = min(min_pair_dist, float(np.linalg.norm(p_map[a] - p_map[b])))

    start_geom = _line_geometry(pos_series[0], center_xy, heading_deg)
    end_geom = _line_geometry(pos_series[-1], center_xy, heading_deg)

    # Role-agnostic 2-vs-2 split search across all unordered partitions.
    all_names = set(NAMES)
    best_split: dict[str, Any] | None = None
    best_score = -1.0
    for left_pair in combinations(NAMES, 2):
        right_pair = tuple(sorted(all_names - set(left_pair)))
        zone_frames = 0
        min_zone_obs_clr = float("inf")
        max_team_sep = 0.0
        for p_map in pos_series:
            coords = {
                n: landmark_relative_coords(p_map[n], center_xy, heading_deg)
                for n in NAMES
            }
            if all(abs(coords[n][0]) <= half_a + 1.5 for n in NAMES):
                left_ok = all(coords[n][1] <= -(half_l + c["min_bypass_clearance_m"]) for n in left_pair)
                right_ok = all(coords[n][1] >= (half_l + c["min_bypass_clearance_m"]) for n in right_pair)
                if left_ok and right_ok:
                    zone_frames += 1
                    c_left = np.mean([p_map[n][:2] for n in left_pair], axis=0)
                    c_right = np.mean([p_map[n][:2] for n in right_pair], axis=0)
                    max_team_sep = max(max_team_sep, float(np.linalg.norm(c_left - c_right)))
                    for n in NAMES:
                        min_zone_obs_clr = min(
                            min_zone_obs_clr,
                            _box_clearance(coords[n][0], coords[n][1], half_a, half_l),
                        )
        # Also verify every drone monotonically crossed from start side to finish side.
        crossed_ok = True
        for n in NAMES:
            a_vals = [landmark_relative_coords(pm[n], center_xy, heading_deg)[0] for pm in pos_series]
            if not (a_vals[0] <= c["start_along_max_m"] and a_vals[-1] >= c["finish_along_min_m"]):
                crossed_ok = False
                break
        if zone_frames > 0 and crossed_ok and max_team_sep > best_score:
            best_score = max_team_sep
            best_split = {
                "left_team": list(left_pair),
                "right_team": list(right_pair),
                "zone_frame_count": zone_frames,
                "max_team_separation_m": max_team_sep,
                "min_zone_clearance_m": min_zone_obs_clr,
            }

    # Both pairs must clear the rear wall before closing ranks.
    exit_times = []
    for name in NAMES:
        crossings = [t for t, points in zip(times, pos_series, strict=True)
                     if landmark_relative_coords(points[name], center_xy, heading_deg)[0] > half_a]
        if crossings:
            exit_times.append(crossings[0])
    exit_gap = max(exit_times) - min(exit_times) if len(exit_times) == len(NAMES) else None

    # Final hover check over trailing hover_window_s.
    t_end = times[-1]
    hover_start_idx = next(
        (i for i, t in enumerate(times) if t >= t_end - float(c["hover_window_s"])),
        max(0, len(times) - 2),
    )
    max_hover_disp = 0.0
    final_speed = 0.0
    for n in NAMES:
        pts = np.asarray([pos_series[i][n] for i in range(hover_start_idx, len(pos_series))], dtype=float)
        max_hover_disp = max(max_hover_disp, float(np.max(np.linalg.norm(pts - pts[-1], axis=1))))
        final_speed = max(final_speed, float(np.linalg.norm(vel_series[-1][n])))

    checks = {
        "collision_free": reason is None,
        "start_abreast_south_of_barn": (
            start_geom["along_max"] <= c["start_along_max_m"]
            and start_geom["lateral_span"] >= c["min_initial_lateral_span_m"]
            and start_geom["along_spread"] <= c["max_initial_along_spread_m"]
        ),
        "split_two_vs_two_around_barn": (
            best_split is not None
            and best_split["max_team_separation_m"] >= c["min_split_team_separation_m"]
        ),
        "obstacle_clearance": min_obs_clearance >= c["min_bypass_clearance_m"],
        "synchronized_exit": exit_gap is not None and exit_gap <= c.get("max_exit_gap_s", math.inf),
        "inter_drone_separation": min_pair_dist >= c["min_inter_drone_distance_m"],
        "altitude_stability": max_alt_dev <= c["max_altitude_deviation_m"],
        "rejoin_abreast_north_of_barn": (
            end_geom["along_min"] >= c["finish_along_min_m"]
            and end_geom["lateral_span"] >= c["min_final_lateral_span_m"]
            and end_geom["along_spread"] <= c["max_final_along_spread_m"]
            and end_geom["spacing_cv"] <= c["max_final_spacing_cv"]
        ),
        "final_hover_stability": (
            final_speed <= c["max_final_speed_mps"]
            and max_hover_disp <= c["max_hover_displacement_m"]
        ),
    }

    passed = sum(1 for v in checks.values() if v)
    success = all(checks.values())
    return {
        "task_id": spec["task_id"],
        "variant_id": spec["variant_id"],
        "scene_id": spec["scene_id"],
        "invalid_reason": reason,
        "success": success,
        "score": round(passed / len(checks), 4),
        "checks": checks,
        "summary": {
            "sample_count": len(frames),
            "exit_gap_s": exit_gap,
            "duration_s": round(times[-1] - times[0], 3),
            "min_obstacle_clearance_m": round(min_obs_clearance, 3),
            "min_inter_drone_distance_m": round(min_pair_dist, 3),
            "max_altitude_deviation_m": round(max_alt_dev, 3),
            "final_speed_mps": round(final_speed, 3),
            "max_hover_displacement_m": round(max_hover_disp, 3),
            "start_along_max_m": round(start_geom["along_max"], 3),
            "end_along_min_m": round(end_geom["along_min"], 3),
            "end_lateral_span_m": round(end_geom["lateral_span"], 3),
            "end_spacing_cv": round(end_geom["spacing_cv"], 3),
            "best_split": best_split,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score L2-4 S3 snow_village trajectory.")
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
