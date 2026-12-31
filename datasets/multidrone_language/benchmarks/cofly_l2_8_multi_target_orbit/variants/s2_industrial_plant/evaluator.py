"""Observed-state evaluator for CoFly-S L2-8 S2 (Map_ChemicalPlant_1) multi-target allocation & orbit."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, start_pose_errors, telemetry_error

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC_PATH = HERE / "task_spec.json"


def load_task_spec(path: Path | None = None) -> dict:
    """Load the L2-8 S2 JSON task specification."""
    return json.loads((path or DEFAULT_SPEC_PATH).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Write deterministic formatted UTF-8 JSON."""
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap_deg(degrees: float) -> float:
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def wrap_360(degrees: float) -> float:
    """Wrap angle to [0, 360)."""
    return float(degrees) % 360.0


def ned_m_to_ue_cm(p_ned):
    """Convert UnrealZoo working coordinates [E_m, N_m, Down_m] to UE cm [X, Y, Z_up]."""
    return [float(p_ned[0]) * 100.0, float(p_ned[1]) * 100.0, -float(p_ned[2]) * 100.0]


def ue_cm_to_ned_m(p_ue):
    """Convert UE cm [X_east, Y_north, Z_up] to working coordinates [E_m, N_m, Down_m]."""
    return [float(p_ue[0]) / 100.0, float(p_ue[1]) / 100.0, -float(p_ue[2]) / 100.0]


def rotate_vec(q: list[float], v: list[float], inverse: bool = False) -> list[float]:
    """Rotate 3D vector `v` by quaternion `q` (xyzw)."""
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
    """Extract yaw angle (deg, +X East=0, +Y North=90) from xyzw quaternion."""
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    """Convert ZYX Euler angles (deg) to quaternion [x, y, z, w]."""
    hr = math.radians(float(roll_deg)) / 2.0
    hp = math.radians(float(pitch_deg)) / 2.0
    hy = math.radians(float(yaw_deg)) / 2.0
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    """Build quaternion xyzw from yaw and pitch (deg)."""
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


def projection(
    target: list[float],
    camera_position: list[float],
    camera_q: list[float],
    hfov_degrees: float,
    aspect: float = 16.0 / 9.0,
) -> dict:
    """Project 3D point into normalized image coordinates [0, 1]^2."""
    delta = [a - b for a, b in zip(target, camera_position)]
    forward, right, down = rotate_vec(camera_q, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tan_half = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tan_half)
    v = 0.5 + down * aspect / (2.0 * forward * tan_half)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def polar_from_target(target_2d: list[float], point_xy: list[float]) -> tuple[float, float]:
    """Return horizontal radius (m) and azimuth (deg, +X East=0, +Y North=90) from target center."""
    dx = point_xy[0] - target_2d[0]
    dy = point_xy[1] - target_2d[1]
    return math.hypot(dx, dy), wrap_360(math.degrees(math.atan2(dy, dx)))


def inward_yaw_deg(target_2d: list[float], point_xy: list[float]) -> float:
    """Return yaw (deg) pointing horizontally from `point_xy` toward `target_2d`."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def orbit_point_ned(target_2d: list[float], radius_m: float, az_ned_deg: float, z_ned_m: float) -> list[float]:
    """Convert polar offset around target_2d into working [x, y, z]."""
    rad = math.radians(az_ned_deg)
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def direction_az_sign(direction: str) -> float:
    """In right-handed (+X East, +Y North) UnrealZoo XY, clockwise orbits decrease atan2(dy, dx)."""
    return -1.0 if direction == "clockwise" else 1.0


def resolve_allocation_mode(spec: dict) -> tuple[str, int, int]:
    """Infer allocation regime ('under_allocated', 'over_allocated', or 'exact') from fleet vs total target capacity."""
    names = list(spec["names"])
    targets = spec["targets"]
    total_cap = sum(int(t.get("max_concurrency", 1)) for t in targets.values())
    num_drones = len(names)
    if num_drones < total_cap:
        inferred = "under_allocated"
    elif num_drones > total_cap:
        inferred = "over_allocated"
    else:
        inferred = "exact"
    declared = spec.get("allocation", {}).get("mode")
    if declared and declared != inferred:
        raise ValueError(f"Allocation mode mismatch: spec declares {declared!r} but fleet={num_drones} vs cap={total_cap} is {inferred!r}")
    return inferred, num_drones, total_cap


def _downwash_metrics(positions: dict[str, list[float]], names: list[str], criteria: dict) -> tuple[float, float, int]:
    """Evaluate piecewise Z-axis downwash and 3D separation across all drone pairs."""
    z_same = float(criteria.get("downwash_z_same_layer_m", 1.0))
    r_dw = float(criteria.get("downwash_r_dw_m", 1.5))
    h_dw = float(criteria.get("downwash_h_dw_m", 2.5))
    d_min = float(criteria["min_separation_m"])

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i, a in enumerate(names):
        pa = positions[a]
        for b in names[i + 1:]:
            pb = positions[b]
            d3 = math.dist(pa, pb)
            min_pair_3d = min(min_pair_3d, d3)
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < z_same:
                clearance = dxy - d_min
                if dxy < d_min:
                    violations += 1
            else:
                clearance = max(dxy - r_dw, dz - h_dw)
                if dxy < r_dw and dz < h_dw:
                    violations += 1
            min_clearance = min(min_clearance, clearance)
    return min_pair_3d, min_clearance, violations


def frame_metrics(spec: dict, agents: dict) -> dict:
    """Compute per-frame speeds, headings, per-target occupancy/concurrency, standby status, and separation."""
    names = list(spec["names"])
    targets = spec["targets"]
    c = spec["criteria"]
    alloc = spec.get("allocation", {})
    sb = alloc.get("standby_zone", {})
    sb_cx, sb_cy = sb.get("center_xy_ned_m", [0.0, 0.0])
    sb_r = float(sb.get("radius_m", 16.0))
    sb_max_agl = float(sb.get("max_agl_m", 22.0))
    sb_gz = float(sb.get("default_ground_z_ned_m", c.get("default_ground_z_ned_m", 128.24)))

    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    speeds = {}
    yaws = {}
    in_standby = {}
    standby_dist = {}

    for n in names:
        vel = agents[n]["velocity_world_ned_mps"]
        speeds[n] = math.hypot(*vel)
        yaws[n] = yaw_degrees(agents[n]["quaternion_xyzw"])
        pos = positions[n]
        d_sb = math.hypot(pos[0] - sb_cx, pos[1] - sb_cy)
        agl_sb = sb_gz - pos[2]
        standby_dist[n] = d_sb
        in_standby[n] = (d_sb <= sb_r) and (agl_sb <= sb_max_agl)

    occupancy: dict[str, list[str]] = {}
    concurrency_ok: dict[str, bool] = {}
    for tid, tspec in targets.items():
        t2d = tspec["center_2d_ned_m"]
        occ_r = float(tspec["occupancy_zone_radius_m"])
        cap = int(tspec.get("max_concurrency", 1))
        occ = [n for n in names if math.hypot(positions[n][0] - t2d[0], positions[n][1] - t2d[1]) <= occ_r]
        occupancy[tid] = occ
        concurrency_ok[tid] = len(occ) <= cap

    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, names, c)
    return {
        "positions": positions,
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "yaws_deg": yaws,
        "occupancy_by_target": occupancy,
        "concurrency_by_target": {tid: len(v) for tid, v in occupancy.items()},
        "concurrency_ok_by_target": concurrency_ok,
        "max_concurrency_observed": max(len(v) for v in occupancy.values()),
        "in_standby": in_standby,
        "standby_dist_m": standby_dist,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def evaluate(spec: dict, frames: list[dict]) -> dict:
    """Strictly evaluate observed telemetry against CoFly-S L2-8 S2 rules."""
    reason = telemetry_error(frames, require_camera=True)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    mode, num_drones, total_cap = resolve_allocation_mode(spec)
    names = list(spec["names"])
    targets = spec["targets"]
    target_ids = list(targets.keys())
    c = spec["criteria"]
    ground_z = float(c.get("default_ground_z_ned_m", 128.24))

    alloc = spec.get("allocation", {})
    explicit_surplus = list(alloc.get("surplus_drones", []))

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest_sep = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    airborne_collisions: set[str] = set()
    ground_contacts: set[str] = set()
    path_length = dict.fromkeys(names, 0.0)
    last_pos: dict[str, list[float]] = {}

    max_concurrency_observed = 0
    concurrency_violations = 0
    concurrency_violation_events: list[dict] = []

    ever_left_standby = dict.fromkeys(names, False)
    ever_entered_target = dict.fromkeys(names, False)
    standby_max_dist_by_drone = dict.fromkeys(names, 0.0)

    r_ring_min = float(c.get("orbit_min_radius_m", 9.0))
    r_ring_max = float(c.get("orbit_max_radius_m", 21.0))
    agl_orb_min = float(c.get("orbit_min_agl_m", 5.0))
    agl_orb_max = float(c.get("orbit_max_agl_m", 24.0))
    max_entry_r_rate = float(c.get("entry_max_radial_rate_mps", 0.45))
    max_entry_v_rate = float(c.get("entry_max_vertical_rate_mps", 0.35))
    prev_positions: dict[str, list[float]] | None = None

    sessions = {
        tid: {
            "active_drone": None,
            "ref_r_m": None,
            "ref_z_ned_m": None,
            "prev_az": None,
            "cum_orbit_deg": 0.0,
            "cum_reverse_deg": 0.0,
            "max_radial_err_m": 0.0,
            "max_alt_err_m": 0.0,
            "max_heading_err_deg": 0.0,
            "start_arrived_t_s": None,
            "completed": False,
            "completed_by": None,
            "completed_t_s": None,
            "best_orbit_deg": 0.0,
            "aborted_attempts": 0,
        }
        for tid in target_ids
    }

    start_summary = None
    reached_phases: dict[str, dict] = {}
    all_completed_since_ns: int | None = None
    orbit_owners = {tid: set() for tid in target_ids}
    hold_from_ns: int | None = None
    in_frame_any = 0

    for idx, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Frame {idx}: expected agents {names}, got {sorted(agents)}")

        gap_s = (stamp - prev_ns) / 1e9
        if idx > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (idx == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        fm = frame_metrics(spec, agents)
        closest_sep = min(closest_sep, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        max_concurrency_observed = max(max_concurrency_observed, fm["max_concurrency_observed"])

        for tid, ok in fm["concurrency_ok_by_target"].items():
            if not ok:
                concurrency_violations += 1
                if len(concurrency_violation_events) < 10:
                    concurrency_violation_events.append({
                        "frame": idx,
                        "t_s": t_s,
                        "target": tid,
                        "occupants": fm["occupancy_by_target"][tid],
                    })

        occupied_any = {n for occ in fm["occupancy_by_target"].values() for n in occ}
        visible = set()
        for n in names:
            ag = agents[n]
            pos = ag["position_world_ned_m"]
            agl = ground_z - pos[2]
            if ag["collision"]:
                if agl > c["ground_contact_margin_m"]:
                    airborne_collisions.add(n)
                else:
                    ground_contacts.add(n)
            if n in last_pos:
                path_length[n] += math.dist(last_pos[n], pos)
            last_pos[n] = pos
            cam = ag["camera"]
            for tid, target in targets.items():
                view = projection(
                    target["look_at_world_ned_m"], cam["position_world_ned_m"],
                    cam["quaternion_xyzw"], cam["hfov_deg"], cam["size_px"][0] / cam["size_px"][1],
                )
                if view["in_frame"]:
                    visible.add((n, tid))

            standby_max_dist_by_drone[n] = max(standby_max_dist_by_drone[n], fm["standby_dist_m"][n])
            if not fm["in_standby"][n]:
                ever_left_standby[n] = True
            if n in occupied_any:
                ever_entered_target[n] = True
        if visible:
            in_frame_any += 1

        if idx == 0:
            start_pos_err, start_yaw_err = start_pose_errors(agents, spec["agents"])
            start_ok = (
                start_pos_err <= c["start_pos_error_m"]
                and start_yaw_err <= c["max_heading_error_deg"]
                and fm["max_speed_mps"] <= c["start_speed_mps"]
                and len(visible) == len(names) * len(target_ids)
            )
            start_summary = {
                "max_pos_error_m": start_pos_err,
                "max_yaw_error_deg": start_yaw_err,
                "max_speed_mps": fm["max_speed_mps"],
                "all_targets_in_each_initial_fpv": len(visible) == len(names) * len(target_ids),
                "pass": start_ok,
            }
            if start_ok:
                reached_phases["initial_staging_ready"] = {"frame": idx, "t_s": t_s}

        for tid in target_ids:
            st = sessions[tid]
            if st["completed"] and st["active_drone"] is None:
                continue
            tspec = targets[tid]
            t2d = tspec["center_2d_ned_m"]
            t_gz = float(tspec.get("ground_z_ned_m", ground_z))
            dir_sign = direction_az_sign(tspec.get("direction", "clockwise"))
            min_arc = float(tspec.get("min_orbit_angle_deg", c["min_orbit_angle_deg"]))

            if st["active_drone"] is None:
                if idx > 0 and gap_s > 1e-9 and prev_positions is not None and fm["concurrency_ok_by_target"][tid]:
                    for n in names:
                        pos = fm["positions"][n]
                        r_obs, az_obs = polar_from_target(t2d, pos[:2])
                        agl_t = t_gz - pos[2]
                        yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                        r_prev = math.hypot(prev_positions[n][0] - t2d[0], prev_positions[n][1] - t2d[1])
                        r_rate = abs(r_obs - r_prev) / gap_s
                        v_rate = abs(pos[2] - prev_positions[n][2]) / gap_s
                        if (
                            r_ring_min <= r_obs <= r_ring_max
                            and agl_orb_min <= agl_t <= agl_orb_max
                            and yaw_err <= c["max_heading_error_deg"]
                            and r_rate <= max_entry_r_rate
                            and v_rate <= max_entry_v_rate
                            and (n, tid) in visible
                        ):
                            st["active_drone"] = n
                            st["ref_r_m"] = r_obs
                            st["ref_z_ned_m"] = float(pos[2])
                            st["prev_az"] = az_obs
                            st["cum_orbit_deg"] = 0.0
                            st["cum_reverse_deg"] = 0.0
                            st["max_radial_err_m"] = 0.0
                            st["max_alt_err_m"] = 0.0
                            st["max_heading_err_deg"] = yaw_err
                            st["start_arrived_t_s"] = t_s
                            break
            else:
                n = st["active_drone"]
                pos = fm["positions"][n]
                r_obs, az_obs = polar_from_target(t2d, pos[:2])
                agl_t = t_gz - pos[2]
                r_err = abs(r_obs - st["ref_r_m"])
                alt_err = abs(pos[2] - st["ref_z_ned_m"])
                yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                occ_ok = fm["concurrency_ok_by_target"][tid]

                env_ok = (
                    r_ring_min <= r_obs <= r_ring_max
                    and agl_orb_min <= agl_t <= agl_orb_max
                    and r_err <= c["max_radial_error_m"]
                    and alt_err <= c["max_altitude_error_m"]
                    and yaw_err <= c["max_heading_error_deg"]
                    and occ_ok
                    and (n, tid) in visible
                )
                if env_ok:
                    step_signed = dir_sign * wrap_deg(az_obs - st["prev_az"])
                    if st["completed"] and step_signed < -0.5:
                        st["active_drone"] = None
                        st["prev_az"] = None
                        continue
                    st["cum_orbit_deg"] += step_signed
                    if st["cum_orbit_deg"] >= 15.0:
                        orbit_owners[tid].add(n)
                    if step_signed < 0.0:
                        st["cum_reverse_deg"] += -step_signed
                    st["prev_az"] = az_obs
                    if not st["completed"]:
                        st["max_radial_err_m"] = max(st["max_radial_err_m"], r_err)
                        st["max_alt_err_m"] = max(st["max_alt_err_m"], alt_err)
                        st["max_heading_err_deg"] = max(st["max_heading_err_deg"], yaw_err)
                    st["best_orbit_deg"] = max(st["best_orbit_deg"], st["cum_orbit_deg"])

                    if not st["completed"] and st["cum_orbit_deg"] < 15.0 and st["cum_reverse_deg"] > 1.0:
                        st["active_drone"] = None
                        st["ref_r_m"] = None
                        st["ref_z_ned_m"] = None
                        st["prev_az"] = None
                        st["cum_orbit_deg"] = 0.0
                        st["cum_reverse_deg"] = 0.0
                        st["best_orbit_deg"] = 0.0
                    elif (
                        not st["completed"]
                        and st["cum_orbit_deg"] >= min_arc - 1e-6
                        and st["cum_reverse_deg"] <= c["max_reverse_backtrack_deg"]
                    ):
                        st["completed"] = True
                        st["completed_by"] = n
                        st["completed_t_s"] = t_s
                else:
                    st["active_drone"] = None
                    st["ref_r_m"] = None
                    st["ref_z_ned_m"] = None
                    st["prev_az"] = None
                    if not st["completed"]:
                        st["aborted_attempts"] += 1

        active_count = sum(1 for st in sessions.values() if st["active_drone"] is not None or st["completed"])
        completed_count = sum(1 for st in sessions.values() if st["completed"])

        if "initial_staging_ready" in reached_phases and "first_wave_started" not in reached_phases:
            expected_wave1 = min(num_drones, total_cap)
            if active_count >= expected_wave1:
                reached_phases["first_wave_started"] = {"frame": idx, "t_s": t_s}

        if (
            mode == "under_allocated"
            and "first_wave_started" in reached_phases
            and "sequential_reassigned" not in reached_phases
        ):
            completed_by_drone: dict[str, list[str]] = {}
            for tid, st in sessions.items():
                if st["completed"]:
                    completed_by_drone.setdefault(st["completed_by"], []).append(tid)
            for tid, st in sessions.items():
                d = st["active_drone"]
                if not st["completed"] and d is not None and len(completed_by_drone.get(d, [])) >= 1:
                    reached_phases["sequential_reassigned"] = {
                        "frame": idx,
                        "t_s": t_s,
                        "drone": d,
                        "next_target": tid,
                        "prior_targets": completed_by_drone[d],
                    }
                    break

        if completed_count == len(target_ids):
            if all_completed_since_ns is None:
                all_completed_since_ns = stamp
            if fm["max_speed_mps"] <= c["max_hold_speed_mps"]:
                if hold_from_ns is None:
                    hold_from_ns = stamp
            else:
                hold_from_ns = None
        else:
            all_completed_since_ns = None
            hold_from_ns = None

        prev_positions = fm["positions"]
        prev_ns = stamp

    targets_by_drone: dict[str, list[dict]] = {n: [] for n in names}
    for tid in target_ids:
        st = sessions[tid]
        if st["completed"]:
            targets_by_drone[st["completed_by"]].append({
                "target_id": tid,
                "start_arrived_t_s": st["start_arrived_t_s"],
                "completed_t_s": st["completed_t_s"],
                "orbit_deg": st["cum_orbit_deg"],
            })

    reused_drones = []
    sequential_reuse_ok = True
    for n, items in targets_by_drone.items():
        if len(items) >= 2:
            reused_drones.append(n)
            items_sorted = sorted(items, key=lambda x: x["start_arrived_t_s"])
            for a, b in zip(items_sorted, items_sorted[1:]):
                if a["completed_t_s"] > b["start_arrived_t_s"] + 1e-6:
                    sequential_reuse_ok = False

    if mode == "under_allocated":
        underalloc_ok = bool(reused_drones) and sequential_reuse_ok
    else:
        underalloc_ok = True

    surplus_needed = max(0, num_drones - total_cap)
    if mode == "over_allocated":
        if explicit_surplus:
            if len(explicit_surplus) < surplus_needed:
                standby_ok = False
                verified_standby_drones = []
            else:
                verified_standby_drones = [
                    n for n in explicit_surplus
                    if not ever_left_standby[n] and not ever_entered_target[n]
                ]
                standby_ok = len(verified_standby_drones) == len(explicit_surplus)
        else:
            verified_standby_drones = [
                n for n in names
                if not ever_left_standby[n] and not ever_entered_target[n]
            ]
            standby_ok = len(verified_standby_drones) >= surplus_needed
        if standby_ok and "first_wave_started" in reached_phases:
            reached_phases["standby_compliance_verified"] = {
                "surplus_drones": verified_standby_drones,
            }
    else:
        verified_standby_drones = []
        standby_ok = True

    all_targets_ok = all(sessions[tid]["completed"] for tid in target_ids)
    hold_s = (prev_ns - hold_from_ns) / 1e9 if hold_from_ns is not None else 0.0
    hold_ok = hold_s >= c["min_hold_duration_s"]
    if all_targets_ok and hold_ok:
        if mode == "under_allocated" and "sequential_reassigned" not in reached_phases and underalloc_ok:
            reached_phases["sequential_reassigned"] = {"reused_drones": reused_drones}
        reached_phases["all_targets_orbited_and_hold"] = {
            "t_s": (prev_ns - first_ns) / 1e9,
            "hold_s": hold_s,
        }

    expected_phases = (
        ["initial_staging_ready", "first_wave_started", "sequential_reassigned", "all_targets_orbited_and_hold"]
        if mode == "under_allocated"
        else ["initial_staging_ready", "first_wave_started", "standby_compliance_verified", "all_targets_orbited_and_hold"]
    )
    if mode == "exact":
        expected_phases = ["initial_staging_ready", "first_wave_started", "all_targets_orbited_and_hold"]

    checks = {
        "initial_staging_ready": bool(start_summary and start_summary["pass"]),
        "all_targets_orbited": all_targets_ok,
        "unique_orbit_owner": all(len(owners) <= 1 for owners in orbit_owners.values()),
        "concurrency_within_cap": concurrency_violations == 0,
        "under_allocated_sequential_reuse": underalloc_ok,
        "over_allocated_standby_compliant": standby_ok,
        "ordered_milestones_reached": all(p in reached_phases for p in expected_phases),
        "terminal_hover_hold": hold_ok,
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash_safe": closest_sep >= c["min_separation_m"] and dw_violations_total == 0,
        "collision_free": not airborne_collisions and not ground_contacts,
    }

    max_radial_err = max(sessions[tid]["max_radial_err_m"] for tid in target_ids)
    max_alt_err = max(sessions[tid]["max_alt_err_m"] for tid in target_ids)
    max_heading_err = max(sessions[tid]["max_heading_err_deg"] for tid in target_ids)
    max_backtrack = max(sessions[tid]["cum_reverse_deg"] for tid in target_ids)

    return {
        "success": all(checks.values()),
        "task_id": spec["task_id"],
        "parent_task_id": spec.get("parent_task_id", "L2-8"),
        "variant_id": spec.get("variant_id"),
        "scene_slot": spec.get("scene_slot"),
        "scene_id": spec.get("scene_id"),
        "map": spec.get("map"),
        "task_slug": spec["task_slug"],
        "allocation_mode": mode,
        "num_drones": num_drones,
        "num_targets": len(target_ids),
        "total_target_capacity": total_cap,
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "max_concurrency_observed": max_concurrency_observed,
        "concurrency_violations": concurrency_violations,
        "concurrency_violation_events": concurrency_violation_events,
        "reused_drones": reused_drones,
        "standby_drones_verified": verified_standby_drones,
        "standby_max_dist_m": standby_max_dist_by_drone,
        "targets_summary": {
            tid: {
                "completed": sessions[tid]["completed"],
                "completed_by": sessions[tid]["completed_by"],
                "start_arrived_t_s": sessions[tid]["start_arrived_t_s"],
                "completed_t_s": sessions[tid]["completed_t_s"],
                "orbit_angle_deg": sessions[tid]["cum_orbit_deg"] if sessions[tid]["completed"] else sessions[tid]["best_orbit_deg"],
                "cum_reverse_backtrack_deg": sessions[tid]["cum_reverse_deg"],
                "max_radial_error_m": sessions[tid]["max_radial_err_m"],
                "max_alt_error_m": sessions[tid]["max_alt_err_m"],
                "max_heading_error_deg": sessions[tid]["max_heading_err_deg"],
                "aborted_attempts": sessions[tid]["aborted_attempts"],
            }
            for tid in target_ids
        },
        "max_radial_error_m": max_radial_err,
        "max_altitude_error_m": max_alt_err,
        "max_heading_error_deg": max_heading_err,
        "max_reverse_backtrack_deg": max_backtrack,
        "joint_terminal_hold_s": hold_s,
        "min_separation_m": closest_sep,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "framed_arc_deg": {tid: st["best_orbit_deg"] for tid, st in sessions.items()},
        "target_in_any_fpv_fraction": in_frame_any / len(frames),
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "phases_reached": [p for p in expected_phases if p in reached_phases],
        "phases": reached_phases,
        "start": start_summary,
    }


def load_frames(path: Path) -> list[dict]:
    """Load trajectory frames from a directory or trajectory.json / trajectory.jsonl file."""
    if path.is_dir():
        if (path / "trajectory.json").is_file():
            path = path / "trajectory.json"
        else:
            path = path / "trajectory.jsonl"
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
