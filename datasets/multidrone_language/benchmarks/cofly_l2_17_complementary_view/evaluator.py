"""Complementary front and rear coverage and terminal hover for L2-17."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

_BENCHMARKS = str(Path(__file__).resolve().parents[1])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, target_report, telemetry_error

BENCH_DIR = Path(__file__).resolve().parent
TASK_SPEC_PATH = BENCH_DIR / "task_spec.json"


def load_spec(path: Path = TASK_SPEC_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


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


def resolve_winning_bay(spec):
    winner, = [
        bay for bay in spec["bays"]
        if all(bay[k] == v for k, v in spec["target_predicate"].items())
    ]
    return winner


def observer_roles(spec, agents):
    axis = 0 if spec["site"]["heading_deg"] == 0 else 1
    front, rear = sorted(spec["names"], key=lambda n: agents[n]["position_world_ned_m"][axis], reverse=True)
    return axis, front, rear


def _coverage(spec, frames, axis, front, rear):
    c = spec["criteria"]
    center = spec["yard"]["center_xy_ned_m"][axis]
    half = spec["yard"]["half_length_m"]
    dwell = {name: {b["bay_id"]: 0.0 for b in spec["bays"]} for name in spec["names"]}
    since = {}
    settled = None
    for i, fr in enumerate(frames):
        t = fr["t_s"]
        steady = True
        for name, sign, key in ((front, 1, "front_anchor_ned_m"), (rear, -1, "rear_anchor_ned_m")):
            agent = fr["agents"][name]
            p = agent["position_world_ned_m"]
            cam = agent["camera"]
            if sign * (p[axis] - center) < half:
                return None, dwell
            steady &= math.hypot(*agent["velocity_world_ned_mps"]) <= c["max_hold_speed_mps"]
            for bay in spec["bays"]:
                anchor = bay[key]
                bid = bay["bay_id"]
                visible = is_in_camera_fov(cam, anchor)
                steady &= visible
                if visible and math.dist(p, anchor) <= c["scan_fov_range_m"]:
                    start = since.setdefault((name, bid), t)
                    dwell[name][bid] = max(dwell[name][bid], t - start)
                else:
                    since.pop((name, bid), None)
        if not steady:
            since.pop("joint", None)
        elif t - since.setdefault("joint", t) >= c["obs_settle_s"]:
            settled = i
        if settled is not None and all(min(d.values()) >= c["min_anchor_dwell_s"] for d in dwell.values()):
            return i, dwell
    return None, dwell


def evaluate(spec, trajectory):
    frames = trajectory["frames"] if isinstance(trajectory, dict) else trajectory
    reason = telemetry_error(frames, require_camera=True)
    if reason or not frames:
        return invalid_telemetry(frames, reason or "empty_trajectory")

    names = spec["names"]
    initial = frames[0]["agents"]
    if set(initial) != set(names) or any("t_s" not in f for f in frames):
        return invalid_telemetry(frames, "invalid_agents_or_time")
    axis, front, rear = observer_roles(spec, initial)
    c = spec["criteria"]
    starts = [a["start"]["world_ned_m"] for a in spec["agents"].values()]
    starts.sort(key=lambda p: p[axis], reverse=True)
    staging = all(
        math.dist(initial[n]["position_world_ned_m"], start) <= c["start_pos_error_m"]
        and math.hypot(*initial[n]["velocity_world_ned_mps"]) <= c["start_speed_mps"]
        for n, start in zip((front, rear), starts)
    )
    scan, dwell = _coverage(spec, frames, axis, front, rear)
    winner = resolve_winning_bay(spec)
    wx, wy, gz = winner["center_ned_m"]
    center = spec["yard"]["center_xy_ned_m"][axis]
    half = spec["yard"]["half_length_m"]
    times = [f["t_s"] for f in frames]
    gaps = [b - a for a, b in zip(times, times[1:])]
    stamp0 = frames[0]["simulation_timestamp_ns"]
    synchronized = all(
        abs((f["simulation_timestamp_ns"] - stamp0) * 1e-9 - (f["t_s"] - times[0])) <= 1e-6
        for f in frames
    )
    min_sep = min_agl = math.inf
    downwash = peeking = 0
    converge = hold = None
    for i, frame in enumerate(frames):
        agents = frame["agents"]
        p, q = [agents[n]["position_world_ned_m"] for n in names]
        min_sep = min(min_sep, math.dist(p, q))
        if math.dist(p[:2], q[:2]) < c["downwash_h_sep_m"] and abs(p[2] - q[2]) < c["downwash_v_sep_m"]:
            downwash += 1

        above = scan is not None and i > scan
        steady = True
        for n, pos in zip(names, (p, q)):
            agl = gz - pos[2]
            min_agl = min(min_agl, agl)
            if abs(pos[axis] - center) < half and agl < c["overhead_min_agl_m"]:
                peeking += 1
            above &= c["overhead_min_agl_m"] <= agl <= c["overhead_max_agl_m"]
            above &= math.dist(pos[:2], (wx, wy)) <= c["overhead_xy_tol_m"]
            steady &= math.hypot(*agents[n]["velocity_world_ned_mps"]) <= c["max_hold_speed_mps"]
        if above and converge is None:
            converge = i
        if not above or not steady:
            hold = None
        elif hold is None:
            hold = i

    hold_s = times[-1] - times[hold] if hold is not None else 0.0
    held = hold_s >= c["joint_hold_s"]
    milestones = {
        phase: {"frame": i, "t_s": times[i]}
        for phase, i in zip(spec["phase_order"], (0 if staging else None, scan, converge, hold if held else None))
        if i is not None
    }
    checks = {
        "initial_staging": staging,
        "complementary_front_rear_split": scan is not None,
        "no_low_deadband_peeking": peeking == 0,
        "target_overhead_converge": converge is not None,
        "overhead_joint_hold": held,
        "ordered_milestones_reached": list(milestones) == spec["phase_order"],
        "continuous_synchronized_sampling": synchronized and all(0 < dt <= c["max_sample_gap_s"] + 1e-9 for dt in gaps),
        "separation": min_sep >= c["min_separation_m"],
        "downwash_safety": downwash == 0,
        "min_agl_safety": min_agl >= c["min_agl_m"],
        "collision_free": True,  # telemetry_error rejects any hit before geometry is evaluated.
    }
    return {
        "task_id": spec["task_id"], "task_version": spec["task_version"],
        "success": all(checks.values()), "checks": checks,
        "frames": len(frames), "duration_s": times[-1] - times[0], "max_sample_gap_s": round(max(gaps, default=0), 4),
        "winning_bay": winner["bay_id"], **target_report(trajectory, frames, winner["bay_id"]),
        "front_scanner": front, "rear_scanner": rear,
        "anchor_dwell_s": {n: {b: round(t, 3) for b, t in d.items()} for n, d in dwell.items()},
        "overhead_hold_s": round(hold_s, 3), "min_separation_m": round(min_sep, 4),
        "min_agl_m": round(min_agl, 4), "downwash_violations": downwash,
        "low_deadband_violations": peeking, "collisions": [],
        "milestones_reached": list(milestones), "milestones": milestones,
        "invalid_reason": None if scan is not None else "insufficient_camera_coverage",
    }


def score_directory(output_dir, spec_path=TASK_SPEC_PATH):
    return evaluate(load_spec(spec_path), json.loads((Path(output_dir) / "trajectory.json").read_text()))
