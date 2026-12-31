"""Observed-state evaluator for CoFly-S L1-3b rigid 3-drone clockwise orbit (Snow Village)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC_PATH = HERE / "task_spec.json"


def load_task_spec(path: Path | None = None) -> dict:
    """Load the L1-3b variant JSON task specification."""
    return json.loads((path or DEFAULT_SPEC_PATH).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Write deterministic formatted UTF-8 JSON."""
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap(degrees: float) -> float:
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt: list[float]) -> list[float]:
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt: list[float]) -> list[float]:
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    """Roll, pitch, yaw (deg) -> quaternion [qx, qy, qz, qw]."""
    r = math.radians(float(roll_deg)) * 0.5
    p = math.radians(float(pitch_deg)) * 0.5
    y = math.radians(float(yaw_deg)) * 0.5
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
    """Build NED quaternion xyzw from yaw (deg) and pitch (deg, +up/-down)."""
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


def rotate_vec(q: list[float], v: list[float], inverse: bool = False) -> list[float]:
    x, y, z, w = [float(a) for a in q]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        raise ValueError("Invalid zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = [float(a) for a in v]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    ]


def yaw_degrees(q: list[float]) -> float:
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def projection(
    target_ned_m: list[float],
    camera_pos_ned_m: list[float],
    camera_q_xyzw: list[float],
    hfov_degrees: float,
    aspect: float = 16.0 / 9.0,
) -> dict:
    delta = [a - b for a, b in zip(target_ned_m, camera_pos_ned_m)]
    forward, right, down = rotate_vec(camera_q_xyzw, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tangent = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tangent)
    v = 0.5 + down * aspect / (2.0 * forward * tangent)
    return {
        "in_front": True,
        "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0,
        "u": u,
        "v": v,
    }


def polar_from_target(target_2d: list[float], point_xy: list[float]) -> tuple[float, float]:
    dx = point_xy[0] - target_2d[0]
    dy = point_xy[1] - target_2d[1]
    return math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))


def centroid_point_ned(target_2d: list[float], radius_m: float, az_ned_deg: float, z_ned_m: float) -> list[float]:
    rad = math.radians(az_ned_deg)
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def expected_slot_positions(spec: dict, az_ned_deg: float, radius_m: float | None = None) -> dict[str, list[float]]:
    orb = spec["orbit"]
    r = float(orb["radius_m"] if radius_m is None else radius_m)
    center = centroid_point_ned(spec["target"]["target_2d_ned_m"], r, az_ned_deg, orb["orbit_z_ned_m"])
    slots = spec["formation"]["slot_offsets_ned_m"]
    return {
        name: [center[i] + float(slots[name][i]) for i in range(3)]
        for name in spec["names"]
    }


def _circular_mean_deg(angles_deg: list[float]) -> float:
    sx = sum(math.cos(math.radians(a)) for a in angles_deg)
    sy = sum(math.sin(math.radians(a)) for a in angles_deg)
    return math.degrees(math.atan2(sy, sx))


def _derive_initial_reference(spec: dict, agents: dict) -> tuple[float, float, float, dict[str, list[float]]]:
    names = spec["names"]
    target_2d = spec["target"]["target_2d_ned_m"]
    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    centroid = [sum(positions[n][i] for n in names) / len(names) for i in range(3)]
    r0, _ = polar_from_target(target_2d, centroid[:2])
    z0 = centroid[2]
    yaws = [yaw_degrees(agents[n]["quaternion_xyzw"]) for n in names]
    yaw0 = _circular_mean_deg(yaws)
    slot_offsets = {
        n: [positions[n][0] - centroid[0], positions[n][1] - centroid[1], 0.0]
        for n in names
    }
    return r0, z0, yaw0, slot_offsets


def frame_metrics(
    spec: dict,
    agents: dict,
    *,
    target_r: float | None = None,
    target_z: float | None = None,
    fixed_yaw: float | None = None,
    slot_offsets: dict[str, list[float]] | None = None,
) -> dict:
    names = spec["names"]
    target_2d = spec["target"]["target_2d_ned_m"]
    look_at = spec["target"]["look_at_world_ned_m"]
    target_r = float(spec["orbit"]["radius_m"] if target_r is None else target_r)
    target_z = float(spec["orbit"]["orbit_z_ned_m"] if target_z is None else target_z)
    fixed_yaw = float(spec["formation"]["fixed_yaw_deg"] if fixed_yaw is None else fixed_yaw)
    slot_offsets = spec["formation"]["slot_offsets_ned_m"] if slot_offsets is None else slot_offsets

    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    centroid = [sum(positions[n][i] for n in names) / len(names) for i in range(3)]
    c_radius, c_az = polar_from_target(target_2d, centroid[:2])
    radial_err = abs(c_radius - target_r)

    slot_keys = list(names)
    best_assign = None
    for perm in itertools.permutations(names):
        errs = {
            d: math.dist([positions[d][i] - centroid[i] for i in range(3)], slot_offsets[sk])
            for d, sk in zip(perm, slot_keys)
        }
        max_e = max(errs.values())
        sum_sq = sum(e * e for e in errs.values())
        if best_assign is None or (max_e, sum_sq) < best_assign[0]:
            best_assign = ((max_e, sum_sq), perm, errs)
    _, best_perm, slot_errors = best_assign

    z_errors = {}
    heading_errors = {}
    speeds = {}
    in_frame = {}
    for n in names:
        pos = positions[n]
        vel = agents[n]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        z_errors[n] = abs(pos[2] - target_z)
        heading_errors[n] = abs(wrap(yaw - fixed_yaw))
        speeds[n] = math.hypot(*vel)
        cam = agents[n].get("camera")
        if cam:
            proj = projection(
                look_at,
                cam["position_world_ned_m"],
                cam["quaternion_xyzw"],
                cam["hfov_deg"],
                cam["size_px"][0] / cam["size_px"][1],
            )
            in_frame[n] = bool(proj["in_frame"])
        else:
            in_frame[n] = False

    min_pair = math.inf
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            min_pair = min(min_pair, math.dist(positions[a], positions[b]))

    d12 = math.dist(positions[best_perm[0]], positions[best_perm[1]])
    d23 = math.dist(positions[best_perm[1]], positions[best_perm[2]])
    return {
        "centroid_ned_m": centroid,
        "centroid_radius_m": c_radius,
        "centroid_azimuth_deg": c_az,
        "radial_error_m": radial_err,
        "slot_errors_m": slot_errors,
        "max_slot_error_m": max(slot_errors.values()),
        "adjacent_spacings_m": [d12, d23],
        "z_errors_m": z_errors,
        "max_z_error_m": max(z_errors.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "target_in_frame": in_frame,
        "min_pair_m": min_pair,
    }


def evaluate(spec: dict, frames: list[dict]) -> dict:
    """Evaluate observed 3-drone telemetry against all L1-3b rigid formation orbit criteria."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    names = list(spec["names"])
    c = spec["criteria"]
    phase_order = list(spec["phase_order"])
    ground_z = float(c.get("default_ground_z_ned_m", -48.35))
    direction_sign = 1.0 if spec["orbit"]["direction"] == "clockwise" else -1.0
    ref_r, ref_z, ref_yaw, ref_slots = _derive_initial_reference(spec, frames[0]["agents"])
    min_r_band = float(c.get("min_orbit_radius_m", 8.0))
    max_r_band = float(c.get("max_orbit_radius_m", 30.0))

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest_sep = math.inf
    airborne_collisions: set[str] = set()
    path_length = dict.fromkeys(names, 0.0)
    last_pos: dict[str, list[float]] = {}

    prev_az = None
    cum_orbit_deg = 0.0
    peak_orbit_deg = 0.0
    cum_reverse_deg = 0.0
    max_drawdown_deg = 0.0

    max_radial_err = 0.0
    max_slot_err = 0.0
    max_alt_err = 0.0
    max_heading_err = 0.0
    in_frame_any = 0

    reached_phases: dict[str, dict] = {}
    phase_idx = 0
    hold_from_ns: int | None = None
    start_summary = None
    final_summary = None

    for idx, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Frame {idx}: expected agents {names}, got {sorted(agents)}")

        gap_s = (stamp - prev_ns) / 1e9
        if idx > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (idx == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        fm = frame_metrics(
            spec,
            agents,
            target_r=ref_r,
            target_z=ref_z,
            fixed_yaw=ref_yaw,
            slot_offsets=ref_slots,
        )
        if any(fm["target_in_frame"].values()):
            in_frame_any += 1

        for n in names:
            ag = agents[n]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"{n}: missing bool collision observation")
            pos = ag["position_world_ned_m"]
            agl = ground_z - pos[2]
            if ag["collision"] and agl > c["ground_contact_margin_m"]:
                airborne_collisions.add(n)
            if n in last_pos:
                path_length[n] += math.dist(last_pos[n], pos)
            last_pos[n] = pos
            cam = ag.get("camera")
            if cam is not None:
                timestamps_ok &= int(cam["simulation_timestamp_ns"]) == stamp

        closest_sep = min(closest_sep, fm["min_pair_m"])
        max_radial_err = max(max_radial_err, fm["radial_error_m"])
        max_slot_err = max(max_slot_err, fm["max_slot_error_m"])
        max_alt_err = max(max_alt_err, fm["max_z_error_m"])
        max_heading_err = max(max_heading_err, fm["max_heading_error_deg"])

        az = fm["centroid_azimuth_deg"]
        if prev_az is not None:
            d_az = wrap(az - prev_az)
            step_signed = direction_sign * d_az
            cum_orbit_deg += step_signed
            if step_signed < 0.0:
                cum_reverse_deg += -step_signed
            peak_orbit_deg = max(peak_orbit_deg, cum_orbit_deg)
            max_drawdown_deg = max(max_drawdown_deg, peak_orbit_deg - cum_orbit_deg)
        prev_az = az

        geom_ok = (
            fm["radial_error_m"] <= c["max_radial_error_m"]
            and fm["max_slot_error_m"] <= c["max_slot_error_m"]
            and fm["max_z_error_m"] <= c["max_altitude_error_m"]
            and fm["max_heading_error_deg"] <= c["max_heading_error_deg"]
        )

        if idx == 0:
            radius_band_ok = min_r_band <= ref_r <= max_r_band
            agls0 = [ground_z - agents[n]["position_world_ned_m"][2] for n in names]
            start_ok = (
                radius_band_ok
                and min(agls0) > c["ground_contact_margin_m"]
                and fm["min_pair_m"] >= c["min_separation_m"]
                and fm["max_speed_mps"] <= c["start_speed_mps"]
                and geom_ok
            )
            start_summary = {
                "max_pos_error_m": fm["max_slot_error_m"],
                "initial_radius_m": ref_r,
                "initial_z_ned_m": ref_z,
                "initial_heading_deg": ref_yaw,
                "max_speed_mps": fm["max_speed_mps"],
                "radial_error_m": fm["radial_error_m"],
                "max_slot_error_m": fm["max_slot_error_m"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_formation_ready"] = {"frame": idx, "t_s": 0.0}
                phase_idx = 1

        t_s = (stamp - first_ns) / 1e9
        quarter_deg = float(c["min_orbit_angle_deg"])
        for milestone_name, thresh_deg in (("orbit_45deg", 0.5 * quarter_deg), ("orbit_90deg", quarter_deg)):
            if phase_idx < len(phase_order) and phase_order[phase_idx] == milestone_name:
                if cum_orbit_deg >= thresh_deg - 1e-6 and geom_ok and cum_reverse_deg <= c["max_reverse_backtrack_deg"]:
                    reached_phases[milestone_name] = {
                        "frame": idx,
                        "t_s": t_s,
                        "orbit_angle_deg": cum_orbit_deg,
                        "radial_error_m": fm["radial_error_m"],
                        "max_slot_error_m": fm["max_slot_error_m"],
                    }
                    phase_idx += 1

        terminal_ok = (
            (c["min_orbit_angle_deg"] - 1e-6) <= cum_orbit_deg <= c["max_orbit_angle_deg"]
            and geom_ok
            and fm["max_speed_mps"] <= c["max_hold_speed_mps"]
        )
        if phase_idx == 3 and phase_order[phase_idx] == "terminal_hover_hold" and terminal_ok:
            reached_phases["terminal_hover_hold"] = {
                "frame": idx,
                "t_s": t_s,
                "orbit_angle_deg": cum_orbit_deg,
            }
            phase_idx = 4

        if phase_idx == len(phase_order) and terminal_ok:
            if hold_from_ns is None:
                hold_from_ns = stamp
        else:
            hold_from_ns = None

        final_summary = {
            "centroid_radius_m": fm["centroid_radius_m"],
            "centroid_azimuth_deg": fm["centroid_azimuth_deg"],
            "radial_error_m": fm["radial_error_m"],
            "max_slot_error_m": fm["max_slot_error_m"],
            "adjacent_spacings_m": fm["adjacent_spacings_m"],
            "max_heading_error_deg": fm["max_heading_error_deg"],
            "max_speed_mps": fm["max_speed_mps"],
        }
        prev_ns = stamp

    hold_s = (prev_ns - hold_from_ns) / 1e9 if hold_from_ns is not None else 0.0
    checks = {
        "initial_formation_ready": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": phase_idx == len(phase_order),
        "orbit_angle_completed": (c["min_orbit_angle_deg"] - 1e-6) <= cum_orbit_deg <= c["max_orbit_angle_deg"],
        "clockwise_direction_and_low_backtrack": cum_orbit_deg > 0.0 and cum_reverse_deg <= c["max_reverse_backtrack_deg"],
        "radial_error_maintained": max_radial_err <= c["max_radial_error_m"],
        "formation_slot_maintained": max_slot_err <= c["max_slot_error_m"],
        "altitude_and_heading_maintained": max_alt_err <= c["max_altitude_error_m"] and max_heading_err <= c["max_heading_error_deg"],
        "terminal_hover_hold": hold_s >= c["min_hold_duration_s"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_maintained": closest_sep >= c["min_separation_m"],
        "collision_free": not airborne_collisions,
    }
    return {
        "success": all(checks.values()),
        "task_id": spec["task_id"],
        "task_slug": spec["task_slug"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "net_orbit_angle_deg": cum_orbit_deg,
        "peak_orbit_angle_deg": peak_orbit_deg,
        "cum_reverse_backtrack_deg": cum_reverse_deg,
        "max_drawdown_deg": max_drawdown_deg,
        "max_radial_error_m": max_radial_err,
        "max_slot_error_m": max_slot_err,
        "max_altitude_error_m": max_alt_err,
        "max_heading_error_deg": max_heading_err,
        "joint_terminal_hold_s": hold_s,
        "min_separation_m": closest_sep,
        "target_in_any_fpv_fraction": in_frame_any / len(frames),
        "collisions": sorted(airborne_collisions),
        "path_length_m": path_length,
        "phases_reached": list(reached_phases),
        "phases": reached_phases,
        "start": start_summary,
        "final": final_summary,
    }


def load_frames(path: Path) -> list[dict]:
    if path.is_dir():
        path = path / "trajectory.json" if (path / "trajectory.json").is_file() else path / "trajectory.jsonl"
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data["frames"] if isinstance(data, dict) and "frames" in data else data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Run directory or trajectory.json/jsonl")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    args = parser.parse_args()
    spec = load_task_spec(args.spec)
    result = evaluate(spec, load_frames(args.target))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
