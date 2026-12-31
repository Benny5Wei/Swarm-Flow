"""Role-agnostic, observation-driven evaluator for CoFly-S L3-11 (Coast 4-Landmark 3D Beacon Recovery)."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path: Path | None = None) -> dict:
    """Load the CoFly-S L3-11 JSON task specification."""
    return json.loads((path or DEFAULT_SPEC_PATH).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Write formatted UTF-8 JSON without NaN."""
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap(degrees: float) -> float:
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def wrap_360(degrees: float) -> float:
    """Wrap angle to [0, 360)."""
    return float(degrees) % 360.0


def ue_cm_to_ned_m(pt: list[float]) -> list[float]:
    """Convert Coast UE cm (+X, +Y, +Z up with origin Z=100 cm) to AirSim NED m."""
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, 1.0 - float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt: list[float]) -> list[float]:
    """Convert AirSim NED m to Coast UE cm."""
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, (1.0 - float(pt[2])) * 100.0]


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    """Roll, pitch, yaw (degrees) in aerospace NED frame -> [qx, qy, qz, qw]."""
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
    """Build NED quaternion xyzw from yaw and pitch degrees."""
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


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
    """Extract NED yaw angle (deg, +N=0, +E=90) from xyzw quaternion."""
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def inward_yaw_deg(target_2d: list[float], point_xy: list[float]) -> float:
    """Return NED yaw (deg) pointing horizontally from `point_xy` toward `target_2d`."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def projection(
    target_ned_m: list[float],
    camera_pos_ned_m: list[float],
    camera_q_xyzw: list[float],
    hfov_degrees: float,
    aspect: float = 16.0 / 9.0,
) -> dict:
    """Project 3D world NED point into normalized image coordinates [0, 1]^2."""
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


def compute_beacon_geometry(task: dict, tid: str) -> dict:
    """Compute world NED pose and sizes for the spawned 3D status beacon on target `tid`."""
    tspec = task["targets"][tid]
    t2d = tspec["center_2d_ned_m"]
    bcfg = tspec["beacon"]
    az_deg = wrap_360(float(bcfg.get("azimuth_deg", 195.0)))
    rad = math.radians(az_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    r_mount = float(bcfg.get("mount_radius_m", 2.0))
    z_ned = float(bcfg.get("z_ned_m", tspec.get("inspect_z_ned_m", -10.0)))
    frame_dz = float(bcfg.get("frame_z_offset_m", 1.45))

    center = [float(t2d[0] + r_mount * ca), float(t2d[1] + r_mount * sa), z_ned]
    frame_center = [center[0], center[1], z_ned + frame_dz]
    return {
        "target_id": tid,
        "actor_name": bcfg["actor_name"],
        "frame_actor_name": bcfg["frame_actor_name"],
        "azimuth_deg": az_deg,
        "mount_radius_m": r_mount,
        "center_world_ned_m": center,
        "frame_center_world_ned_m": frame_center,
        "size_m": [float(v) for v in bcfg["size_m"]],
        "frame_size_m": [float(v) for v in bcfg["frame_size_m"]],
        "yaw_deg": wrap(az_deg),
        "spawned": True,
    }


def _downwash_metrics(positions: dict[str, list[float]], names: list[str], criteria: dict) -> tuple[float, float, int]:
    """Evaluate piecewise Z-axis downwash and 3D separation across all drone pairs."""
    z_same = float(criteria["downwash_z_same_layer_m"])
    r_dw = float(criteria["downwash_r_dw_m"])
    h_dw = float(criteria["downwash_h_dw_m"])
    d_min = float(criteria["min_separation_m"])

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i in range(len(names)):
        pa = positions[names[i]]
        for j in range(i + 1, len(names)):
            pb = positions[names[j]]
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


def _local_ground_z_ned(task: dict, pos_ned: list[float]) -> float:
    """Estimate Coast terrain NED Z near `pos_ned` via IDW over verified landmark ground elevations."""
    default_gz = float(task["site"]["default_ground_z_ned_m"])
    ref_pts: list[tuple[float, float, float]] = [
        (-4.0, 10.0, default_gz),
        (-18.0, -24.0, default_gz),
    ]
    for tspec in task["targets"].values():
        tx, ty = tspec["center_2d_ned_m"]
        ref_pts.append((float(tx), float(ty), float(tspec.get("ground_z_ned_m", default_gz))))
    num = 0.0
    den = 0.0
    for rx, ry, rz in ref_pts:
        w = 1.0 / ((pos_ned[0] - rx) ** 2 + (pos_ned[1] - ry) ** 2 + 25.0)
        num += w * rz
        den += w
    return num / den


def _min_mast_clearance_m(task: dict, pos_ned: list[float]) -> float:
    """Compute horizontal clearance (m) to all Coast wind turbine masts and lighthouse."""
    structures = list(task.get("all_coast_turbine_masts_xy_m", []))
    for tspec in task["targets"].values():
        mxy = list(tspec["center_2d_ned_m"])
        if mxy not in structures:
            structures.append(mxy)
    return min(math.hypot(pos_ned[0] - mx, pos_ned[1] - my) for mx, my in structures)


def _drone_at_target(task: dict, ag: dict, tid: str) -> dict:
    """Evaluate single-drone omnidirectional standoff, occupancy, and FOV observation at tower `tid`."""
    c = task["criteria"]
    tspec = task["targets"][tid]
    t2d = tspec["center_2d_ned_m"]
    tower_gz = float(tspec.get("ground_z_ned_m", task["site"]["default_ground_z_ned_m"]))
    anchors = tspec["anchor_samples_ned_m"]

    pos = [float(v) for v in ag["position_world_ned_m"]]
    spd = math.hypot(*ag["velocity_world_ned_mps"])
    yaw = yaw_degrees(ag["quaternion_xyzw"])
    r_xy = math.hypot(pos[0] - t2d[0], pos[1] - t2d[1])
    tower_agl = tower_gz - pos[2]
    yaw_err = abs(wrap(yaw - inward_yaw_deg(t2d, pos[:2])))

    cam = ag.get("camera")
    vis = 0
    if cam is not None:
        aspect = cam["size_px"][0] / cam["size_px"][1]
        vis = sum(
            int(projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
            for pt in anchors
        )

    r_min = float(c.get("standoff_min_radius_m", 13.0))
    r_max = float(c.get("standoff_max_radius_m", 32.0))
    agl_min = float(c.get("standoff_min_tower_agl_m", 4.0))
    agl_max = float(c.get("standoff_max_tower_agl_m", 22.0))
    yaw_tol = float(c.get("standoff_heading_error_deg", 20.0))
    min_vis = int(c.get("min_visible_anchors", 2))
    mast_occ_r = float(c.get("mast_occupancy_radius_m", 16.0))

    in_band = r_min <= r_xy <= r_max and agl_min <= tower_agl <= agl_max
    on_station = in_band and yaw_err <= yaw_tol and vis >= min_vis
    solo_slot = tspec.get("solo_standoff_ned_m")
    near_solo = solo_slot is not None and math.dist(pos, solo_slot) <= float(c.get("occupancy_radius_m", 2.5))
    engage_spd = float(c.get("standoff_engage_max_speed_mps", 2.5))
    within_occ = (r_xy <= mast_occ_r) or near_solo or (on_station and spd <= engage_spd)
    steady = on_station and spd <= float(c["max_hold_speed_mps"])
    return {
        "within_occupancy": within_occ,
        "in_band": in_band,
        "on_station": on_station,
        "steady": steady,
        "r_xy_m": r_xy,
        "tower_agl_m": tower_agl,
        "heading_error_deg": yaw_err,
        "speed_mps": spd,
        "visible_anchors": vis,
    }


def _in_rally_zone(task: dict, pos_ned: list[float]) -> bool:
    rz = task["rally_zone"]
    xr = rz["x_ned_m_range"]
    yr = rz["y_ned_m_range"]
    zr = rz["z_ned_m_range"]
    return xr[0] <= pos_ned[0] <= xr[1] and yr[0] <= pos_ned[1] <= yr[1] and zr[0] <= pos_ned[2] <= zr[1]


def _outside_min_target_dist(task: dict, pos_ned: list[float]) -> float:
    min_d = math.inf
    for tspec in task["targets"].values():
        tx, ty = tspec["center_2d_ned_m"]
        min_d = min(min_d, math.hypot(pos_ned[0] - tx, pos_ned[1] - ty))
        solo = tspec.get("solo_standoff_ned_m")
        if solo is not None:
            min_d = min(min_d, math.dist(pos_ned, solo))
    return min_d


def _best_staging_match(task: dict, agents: dict) -> dict:
    """Find minimum-error permutation-invariant match of all 3 drones onto `staging_slots`."""
    import itertools

    names = list(task["names"])
    slots = list(task["staging_slots"])
    c = task["criteria"]
    best = None
    for perm in itertools.permutations(slots):
        max_pos_err = 0.0
        max_yaw_err = 0.0
        max_spd = 0.0
        for n, slot in zip(names, perm):
            pos = agents[n]["position_world_ned_m"]
            spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
            yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
            max_pos_err = max(max_pos_err, math.dist(pos, slot["world_ned_m"]))
            max_yaw_err = max(max_yaw_err, abs(wrap(yaw - float(slot["yaw_deg"]))))
            max_spd = max(max_spd, spd)
        cost = (max_pos_err, max_yaw_err)
        if best is None or cost < best[0]:
            best = (cost, max_pos_err, max_yaw_err, max_spd)
    _, max_pos_err, max_yaw_err, max_spd = best
    passed = (
        max_pos_err <= float(c["start_pos_error_m"])
        and max_yaw_err <= float(c["heading_error_deg"])
        and max_spd <= float(c["max_start_speed_mps"])
    )
    return {
        "pass": passed,
        "max_start_error_m": max_pos_err,
        "max_heading_error_deg": max_yaw_err,
        "max_speed_mps": max_spd,
    }


def _rally_pair_metrics(task: dict, agents: dict, survivors: tuple[str, str]) -> dict:
    """Evaluate 2-drone formation hold inside `rally_zone` (permutation- & position-flexible)."""
    c = task["criteria"]
    m0, m1 = survivors[0], survivors[1]
    p0 = [float(v) for v in agents[m0]["position_world_ned_m"]]
    p1 = [float(v) for v in agents[m1]["position_world_ned_m"]]
    y0 = yaw_degrees(agents[m0]["quaternion_xyzw"])
    y1 = yaw_degrees(agents[m1]["quaternion_xyzw"])
    s0 = math.hypot(*agents[m0]["velocity_world_ned_mps"])
    s1 = math.hypot(*agents[m1]["velocity_world_ned_mps"])

    both_in_zone = _in_rally_zone(task, p0) and _in_rally_zone(task, p1)
    pair_spacing = math.dist(p0, p1)
    z_spread = abs(p0[2] - p1[2])
    yaw_spread = abs(wrap(y0 - y1))
    max_spd = max(s0, s1)

    spacing_ok = float(c["rally_min_spacing_m"]) <= pair_spacing <= float(c["rally_max_spacing_m"])
    active_ok = (
        both_in_zone
        and spacing_ok
        and z_spread <= float(c["rally_max_z_spread_m"])
        and yaw_spread <= float(c["rally_max_yaw_spread_deg"])
    )
    active_steady = active_ok and max_spd <= float(c["max_hold_speed_mps"])
    return {
        "active_ok": active_ok,
        "active_steady": active_steady,
        "both_in_rally_zone": both_in_zone,
        "pair_spacing_m": pair_spacing,
        "z_spread_m": z_spread,
        "yaw_spread_deg": yaw_spread,
        "max_active_speed_mps": max_spd,
    }


def _infer_roles_from_trajectory(task: dict, frames: list[dict]) -> tuple[str, tuple[str, str]]:
    """Role-agnostically infer `(dropout_agent, (survivor_a, survivor_b))` purely from observed kinematics."""
    names = list(task["names"])
    init_status = dict(task["initial_status"])
    init_targets = [w for w in task["target_order"] if init_status[w] in ("passed", "failed")]
    c = task["criteria"]
    hold_req_s = float(c["waypoint_hold_s"])

    # Score each drone by how many initial targets it completed steadily before recovery
    hold_start = {n: dict.fromkeys(init_targets, None) for n in names}
    first_done_t: dict[str, dict[str, float]] = {n: {} for n in names}

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    for frame in frames:
        stamp = int(frame["simulation_timestamp_ns"])
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        for n in names:
            for w in init_targets:
                if w in first_done_t[n]:
                    continue
                st = _drone_at_target(task, agents[n], w)
                if st["steady"]:
                    hold_start[n][w] = stamp if hold_start[n][w] is None else hold_start[n][w]
                    if (stamp - hold_start[n][w]) / 1e9 >= hold_req_s:
                        first_done_t[n][w] = t_s
                else:
                    hold_start[n][w] = None

    last_agents = frames[-1]["agents"]
    rz = task["rally_zone"]
    rz_cx = 0.5 * (rz["x_ned_m_range"][0] + rz["x_ned_m_range"][1])
    rz_cy = 0.5 * (rz["y_ned_m_range"][0] + rz["y_ned_m_range"][1])

    def candidate_score(n: str) -> tuple:
        init_cnt = len(first_done_t[n])
        pos = last_agents[n]["position_world_ned_m"]
        not_in_rally = 1 if not _in_rally_zone(task, pos) else 0
        dist_rz = math.hypot(pos[0] - rz_cx, pos[1] - rz_cy)
        return (init_cnt, not_in_rally, dist_rz)

    dropout_agent = max(names, key=candidate_score)
    survivors = tuple(n for n in names if n != dropout_agent)
    return dropout_agent, survivors  # type: ignore[return-value]


def _validate_beacon_grounding(
    task: dict,
    frames: list[dict],
    scene_objects: dict | None,
    *,
    passed_pts: list[str],
    failed_pts: list[str],
    unvisited_pts: list[str],
    initial_done_t_s: float | None,
    rec_completed_t: dict[str, float],
    passed_t: dict[str, float],
    failed_t: dict[str, float],
) -> tuple[bool, bool, str]:
    """Verify physical 3D status beacon mounts on T1..T4 and observed Red/Green state transitions."""
    target_order = list(task["target_order"])

    # 1. Verify physical 3D beacon geometry on all 4 front-row towers
    if scene_objects is not None:
        beacons_map = scene_objects.get("status_beacons")
        if not isinstance(beacons_map, dict):
            return False, False, "missing_status_beacons_in_scene_objects"
    else:
        beacons_map = {tid: compute_beacon_geometry(task, tid) for tid in target_order}

    for tid in target_order:
        b = beacons_map.get(tid)
        if not isinstance(b, dict) or not b.get("spawned"):
            return False, False, f"beacon_{tid}_not_spawned"
        pos = b.get("center_world_ned_m")
        if not (isinstance(pos, list) and len(pos) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos)):
            return False, False, f"beacon_{tid}_invalid_pose"
        tx, ty = task["targets"][tid]["center_2d_ned_m"]
        r_mount = math.hypot(pos[0] - tx, pos[1] - ty)
        if not (1.0 <= r_mount <= 5.5) or not (-22.0 <= pos[2] <= 0.0):
            return False, False, f"beacon_{tid}_ungrounded(r={r_mount:.2f},z={pos[2]:.2f})"

    # 2. If frames carry observed per-frame `beacon_states`, verify color transitions match real inspections
    has_frame_beacons = any("beacon_states" in f for f in frames)
    if not has_frame_beacons:
        return True, True, "geometry_grounded"

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    for f in frames:
        bs = f.get("beacon_states")
        if not isinstance(bs, dict) or set(target_order) - set(bs):
            return True, False, "incomplete_frame_beacon_states"
        t_s = (int(f["simulation_timestamp_ns"]) - first_ns) / 1e9

        for pw in passed_pts:
            st = bs[pw]
            if st not in ("off", "green"):
                return True, False, f"passed_{pw}_unexpected_beacon_{st}"
            if pw in passed_t and t_s >= passed_t[pw] + 0.25 and st != "green":
                return True, False, f"passed_{pw}_did_not_turn_green"

        for fw in failed_pts:
            st = bs[fw]
            if st not in ("off", "red", "green"):
                return True, False, f"failed_{fw}_unexpected_beacon_{st}"
            if fw in failed_t and initial_done_t_s is not None and t_s >= failed_t[fw] + 0.25:
                if fw not in rec_completed_t or t_s < rec_completed_t[fw] - 0.15:
                    if st != "red":
                        return True, False, f"failed_{fw}_not_red_before_recovery(t={t_s:.2f},st={st})"
                elif t_s >= rec_completed_t[fw] + 0.25 and st != "green":
                    return True, False, f"failed_{fw}_did_not_clear_to_green(t={t_s:.2f},st={st})"

        for uw in unvisited_pts:
            st = bs[uw]
            if st not in ("off", "green"):
                return True, False, f"unvisited_{uw}_unexpected_beacon_{st}"
            if initial_done_t_s is not None and t_s <= initial_done_t_s and st != "off":
                return True, False, f"unvisited_{uw}_lit_before_dropout"
            if uw in rec_completed_t and t_s >= rec_completed_t[uw] + 0.25 and st != "green":
                return True, False, f"unvisited_{uw}_did_not_turn_green"

    final_bs = frames[-1]["beacon_states"]
    if any(final_bs.get(tid) != "green" for tid in target_order):
        return True, False, f"final_beacons_not_all_green({final_bs})"

    return True, True, "ok"


def frame_metrics(
    task: dict,
    agents: dict,
    *,
    dropout_agent: str | None = None,
    survivors: tuple[str, str] | None = None,
) -> dict:
    """Compute per-frame role-agnostic tower inspection, concurrency, rally, parking, and safety metrics."""
    names = list(task["names"])
    c = task["criteria"]
    target_order = list(task["target_order"])

    if dropout_agent is None or dropout_agent not in names:
        dropout_agent = names[0]
    if survivors is None:
        rem = [n for n in names if n != dropout_agent]
        survivors = (rem[0], rem[1])

    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, names, c)

    per_agent = {}
    for n in names:
        pos = positions[n]
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        agl = _local_ground_z_ned(task, pos) - pos[2]
        mast_clr = _min_mast_clearance_m(task, pos)
        per_agent[n] = {
            "role": "dropout" if n == dropout_agent else "survivor",
            "in_rally_zone": _in_rally_zone(task, pos),
            "speed_mps": spd,
            "yaw_deg": yaw,
            "agl_m": agl,
            "min_mast_clearance_m": mast_clr,
        }

    by_agent_target = {
        n: {tid: _drone_at_target(task, agents[n], tid) for tid in target_order}
        for n in names
    }
    concurrency_by_target = {
        tid: sum(1 for n in names if by_agent_target[n][tid]["within_occupancy"])
        for tid in target_order
    }
    max_concurrency_observed = max(concurrency_by_target.values())

    rally_match = _rally_pair_metrics(task, agents, survivors)
    drop_pos = positions[dropout_agent]
    drop_outside_dist = _outside_min_target_dist(task, drop_pos)

    return {
        "dropout_agent": dropout_agent,
        "survivors": list(survivors),
        "agents": per_agent,
        "by_agent_target": by_agent_target,
        "concurrency_by_target": concurrency_by_target,
        "max_concurrency_observed": max_concurrency_observed,
        "rally_pair_spacing_m": rally_match["pair_spacing_m"],
        "rally_z_spread_m": rally_match["z_spread_m"],
        "rally_yaw_spread_deg": rally_match["yaw_spread_deg"],
        "rally_active_ok": rally_match["active_ok"],
        "rally_active_steady": rally_match["active_steady"],
        "max_active_speed_mps": rally_match["max_active_speed_mps"],
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "dropout_speed_mps": per_agent[dropout_agent]["speed_mps"],
        "dropout_in_rally_zone": per_agent[dropout_agent]["in_rally_zone"],
        "dropout_min_target_dist_m": drop_outside_dist,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
        "min_agl_m": min(m["agl_m"] for m in per_agent.values()),
        "min_mast_clearance_m": min(m["min_mast_clearance_m"] for m in per_agent.values()),
    }


def evaluate(
    task: dict,
    trajectory_or_frames: list[dict] | dict,
    *,
    scene_objects: dict | None = None,
) -> dict:
    """Score synchronized 3-drone Coast trajectory purely via observed kinematics, FOV, and 3D beacons."""
    if isinstance(trajectory_or_frames, dict):
        frames = trajectory_or_frames.get("frames", [])
        if scene_objects is None:
            scene_objects = trajectory_or_frames.get("scene_objects")
    else:
        frames = trajectory_or_frames

    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    names = list(task["names"])
    target_order = list(task["target_order"])
    init_status = dict(task["initial_status"])
    passed_pts = [w for w in target_order if init_status[w] == "passed"]
    failed_pts = [w for w in target_order if init_status[w] == "failed"]
    unvisited_pts = [w for w in target_order if init_status[w] == "unvisited"]
    rec_points = [*failed_pts, *unvisited_pts]
    c = task["criteria"]

    dropout_agent, survivors = _infer_roles_from_trajectory(task, frames)

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_agl = math.inf
    min_mast_clr = math.inf
    collisions: set[str] = set()
    path_length = dict.fromkeys(names, 0.0)
    last_pos: dict[str, list[float]] = {}

    milestones: dict[str, dict] = {}
    start_metrics = None
    final_metrics = None

    # Pre-dropout tracking for dropout_agent
    passed_hold_ns = dict.fromkeys(passed_pts, None)
    passed_t: dict[str, float] = {}
    passed_departed = dict.fromkeys(passed_pts, False)

    failed_hold_ns = dict.fromkeys(failed_pts, None)
    failed_t: dict[str, float] = {}
    initial_done_t_s: float | None = None
    last_init_target = failed_pts[-1] if failed_pts else (passed_pts[-1] if passed_pts else None)
    init_r_at_last: float | None = None
    max_exit_delta_r = 0.0

    premature_unvisited_entry = False
    premature_survivor_entry = False
    revisit_passed_violations: list[dict] = []
    concurrency_violations: list[dict] = []
    max_concurrency_observed = 0

    drop_park_settled_ok = True
    drop_final_park_ok = False
    dropout_parked_t_s: float | None = None

    # Post-dropout recovery tracking (individual survivor with max_concurrency <= 1)
    rec_hold_ns = {w: {m: None for m in survivors} for w in rec_points}
    rec_best_s = dict.fromkeys(rec_points, 0.0)
    rec_completed_t: dict[str, float] = {}
    rec_completed_by: dict[str, str] = {}
    all_recovery_done_t: float | None = None

    rally_cur_start_ns: int | None = None
    rally_best_hold_s = 0.0
    rally_last_start_ns: int | None = None

    for index, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Every synchronized sample requires {names}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= float(c["max_sample_gap_s"]))

        for name in names:
            ag = agents[name]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision flag for {name}")
            if ag["collision"]:
                collisions.add(name)
            p = ag["position_world_ned_m"]
            if not all(math.isfinite(float(v)) for v in p):
                raise ValueError(f"Non-finite position for {name}")
            if name in last_pos:
                path_length[name] += math.dist(last_pos[name], p)
            last_pos[name] = p
            cam = ag.get("camera")
            if cam is not None:
                timestamps_ok &= int(cam["simulation_timestamp_ns"]) == stamp

        fm = frame_metrics(task, agents, dropout_agent=dropout_agent, survivors=survivors)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_agl = min(min_agl, fm["min_agl_m"])
        min_mast_clr = min(min_mast_clr, fm["min_mast_clearance_m"])
        max_concurrency_observed = max(max_concurrency_observed, fm["max_concurrency_observed"])
        t_s = (stamp - first_ns) / 1e9

        for tid, cnt in fm["concurrency_by_target"].items():
            if cnt > int(c["max_concurrency"]):
                concurrency_violations.append({"frame": index, "t_s": t_s, "target": tid, "count": cnt})

        if index == 0:
            start_metrics = _best_staging_match(task, agents)
            if start_metrics["pass"]:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

        # Strict check: survivors NEVER enter passed_pts; dropout_agent NEVER re-enters passed_pts after leaving
        for pw in passed_pts:
            for s in survivors:
                if fm["by_agent_target"][s][pw]["within_occupancy"]:
                    revisit_passed_violations.append({
                        "frame": index,
                        "t_s": t_s,
                        "target": pw,
                        "who": s,
                        "reason": f"survivor_{s}_entered_already_passed_{pw}",
                    })
            if pw in passed_t:
                in_pw = fm["by_agent_target"][dropout_agent][pw]["within_occupancy"]
                if not in_pw:
                    passed_departed[pw] = True
                elif passed_departed[pw]:
                    revisit_passed_violations.append({
                        "frame": index,
                        "t_s": t_s,
                        "target": pw,
                        "who": dropout_agent,
                        "reason": f"dropout_{dropout_agent}_reentered_passed_{pw}",
                    })

        # Pre-dropout initial inspections by dropout_agent
        if "initial_staging" in milestones and initial_done_t_s is None:
            all_passed_done = all(w in passed_t for w in passed_pts)
            if not all_passed_done:
                for pw in passed_pts:
                    if pw not in passed_t:
                        if fm["by_agent_target"][dropout_agent][pw]["steady"]:
                            passed_hold_ns[pw] = stamp if passed_hold_ns[pw] is None else passed_hold_ns[pw]
                            if (stamp - passed_hold_ns[pw]) / 1e9 >= float(c["waypoint_hold_s"]):
                                passed_t[pw] = t_s
                        else:
                            passed_hold_ns[pw] = None
            else:
                for fw in failed_pts:
                    if fw not in failed_t:
                        if fm["by_agent_target"][dropout_agent][fw]["steady"]:
                            failed_hold_ns[fw] = stamp if failed_hold_ns[fw] is None else failed_hold_ns[fw]
                            if (stamp - failed_hold_ns[fw]) / 1e9 >= float(c["waypoint_hold_s"]):
                                failed_t[fw] = t_s
                        else:
                            failed_hold_ns[fw] = None

            if any(fm["by_agent_target"][n][uw]["within_occupancy"] for n in names for uw in unvisited_pts):
                premature_unvisited_entry = True
            if any(fm["by_agent_target"][s][w]["within_occupancy"] for s in survivors for w in (*passed_pts, *failed_pts)):
                premature_survivor_entry = True

            if all(w in passed_t for w in passed_pts) and all(w in failed_t for w in failed_pts):
                initial_done_t_s = t_s
                if last_init_target is not None:
                    init_r_at_last = fm["by_agent_target"][dropout_agent][last_init_target]["r_xy_m"]
                milestones["initial_inspection_and_beacons"] = {
                    "frame": index,
                    "t_s": t_s,
                    "passed": dict(passed_t),
                    "failed": dict(failed_t),
                    "inspector": dropout_agent,
                }

        # Post-initial dropout radial exit & safe outer park
        if initial_done_t_s is not None:
            if last_init_target is not None and init_r_at_last is not None:
                cur_r = fm["by_agent_target"][dropout_agent][last_init_target]["r_xy_m"]
                max_exit_delta_r = max(max_exit_delta_r, cur_r - init_r_at_last)

            parked_now = (
                fm["dropout_min_target_dist_m"] >= float(c["dropout_min_outside_target_dist_m"])
                and not fm["dropout_in_rally_zone"]
                and fm["dropout_speed_mps"] <= float(c["dropout_park_max_speed_mps"])
            )
            if parked_now and dropout_parked_t_s is None and max_exit_delta_r >= float(c["dropout_min_radial_exit_delta_m"]):
                dropout_parked_t_s = t_s
                if "initial_inspection_and_beacons" in milestones and "dropout_safe_park" not in milestones:
                    milestones["dropout_safe_park"] = {
                        "frame": index,
                        "t_s": t_s,
                        "dropout_agent": dropout_agent,
                        "min_target_dist_m": fm["dropout_min_target_dist_m"],
                    }

            if t_s >= initial_done_t_s + float(c["dropout_settle_grace_s"]):
                if not parked_now or max_exit_delta_r < float(c["dropout_min_radial_exit_delta_m"]):
                    drop_park_settled_ok = False

            # Post-dropout recovery by surviving drones (max_concurrency <= 1, tower in FOV)
            if all_recovery_done_t is None:
                for w in rec_points:
                    if w in rec_completed_t:
                        continue
                    for m in survivors:
                        if fm["by_agent_target"][m][w]["steady"]:
                            rec_hold_ns[w][m] = stamp if rec_hold_ns[w][m] is None else rec_hold_ns[w][m]
                            dur = (stamp - rec_hold_ns[w][m]) / 1e9
                            rec_best_s[w] = max(rec_best_s[w], dur)
                            if dur >= float(c["waypoint_hold_s"]):
                                rec_completed_t[w] = t_s
                                rec_completed_by[w] = m
                                break
                        else:
                            rec_hold_ns[w][m] = None

                if (
                    "dropout_safe_park" in milestones
                    and all(w in rec_completed_t for w in rec_points)
                    and len(revisit_passed_violations) == 0
                ):
                    all_recovery_done_t = t_s
                    milestones["recovery_all_green_no_revisit"] = {
                        "frame": index,
                        "t_s": t_s,
                        "recovered_by": dict(rec_completed_by),
                    }

        # Final 2-drone formation hold strictly after recovery completion
        if all_recovery_done_t is not None:
            if fm["rally_active_steady"]:
                rally_cur_start_ns = stamp if rally_cur_start_ns is None else rally_cur_start_ns
                rally_last_start_ns = stamp if rally_last_start_ns is None else rally_last_start_ns
                dur = (stamp - rally_cur_start_ns) / 1e9
                rally_best_hold_s = max(rally_best_hold_s, dur)
                if "rally_2drone_formation_hold" not in milestones and dur >= float(c["rally_hold_s"]):
                    milestones["rally_2drone_formation_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "hold_s": dur,
                        "surviving_drones": list(survivors),
                        "rally_pair_spacing_m": fm["rally_pair_spacing_m"],
                    }
            else:
                rally_cur_start_ns = None
                rally_last_start_ns = None

        final_metrics = fm
        prev_ns = stamp

    if final_metrics is not None:
        drop_final_park_ok = (
            final_metrics["dropout_min_target_dist_m"] >= float(c["dropout_min_outside_target_dist_m"])
            and not final_metrics["dropout_in_rally_zone"]
            and final_metrics["dropout_speed_mps"] <= float(c["dropout_park_max_speed_mps"])
            and max_exit_delta_r >= float(c["dropout_min_radial_exit_delta_m"])
        )

    terminal_rally_hold_s = (prev_ns - rally_last_start_ns) / 1e9 if rally_last_start_ns is not None else 0.0

    beacons_geom_ok, beacons_state_ok, beacon_reason = _validate_beacon_grounding(
        task,
        frames,
        scene_objects,
        passed_pts=passed_pts,
        failed_pts=failed_pts,
        unvisited_pts=unvisited_pts,
        initial_done_t_s=initial_done_t_s,
        rec_completed_t=rec_completed_t,
        passed_t=passed_t,
        failed_t=failed_t,
    )

    ordered_ok = list(milestones) == list(task["milestone_order"])

    checks = {
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "beacons_grounded": beacons_geom_ok and beacons_state_ok,
        "initial_inspection_done": (
            initial_done_t_s is not None
            and not premature_unvisited_entry
            and not premature_survivor_entry
        ),
        "dropout_safe_exit": (
            initial_done_t_s is not None
            and dropout_parked_t_s is not None
            and drop_park_settled_ok
            and drop_final_park_ok
        ),
        "failed_points_reinspected": all(
            w in rec_completed_t and rec_best_s[w] >= float(c["waypoint_hold_s"]) for w in failed_pts
        ),
        "unvisited_points_completed": all(
            w in rec_completed_t and rec_best_s[w] >= float(c["waypoint_hold_s"]) for w in unvisited_pts
        ),
        "max_concurrency_1": max_concurrency_observed <= int(c["max_concurrency"]),
        "no_revisit_already_passed": len(revisit_passed_violations) == 0,
        "ordered_milestones_reached": ordered_ok,
        "rally_2drone_formation_hold": (
            all_recovery_done_t is not None
            and rally_best_hold_s >= float(c["rally_hold_s"])
            and bool(final_metrics and final_metrics["rally_active_ok"])
            and not bool(final_metrics and final_metrics["dropout_in_rally_zone"])
        ),
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= float(c["min_separation_m"]),
        "downwash_safety": dw_violations_total == 0,
        "min_agl_safety": min_agl >= float(c["min_agl_m"]),
        "mast_clearance": min_mast_clr >= float(c["min_mast_clearance_m"]),
        "collision_free": not collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "checks": checks,
        "dropout_agent": dropout_agent,
        "survivors": list(survivors),
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "beacon_validation": beacon_reason,
        "initial_passed_t_s": passed_t,
        "initial_failed_t_s": failed_t,
        "initial_done_t_s": initial_done_t_s,
        "dropout_parked_t_s": dropout_parked_t_s,
        "dropout_exit_delta_r_m": max_exit_delta_r,
        "recovery_completed_t_s": rec_completed_t,
        "recovery_completed_by": rec_completed_by,
        "max_concurrency_observed": max_concurrency_observed,
        "concurrency_violations": concurrency_violations[:10],
        "revisit_passed_violations": revisit_passed_violations[:10],
        "rally_hold_s": rally_best_hold_s,
        "terminal_rally_hold_s": terminal_rally_hold_s,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_agl_m": min_agl,
        "min_mast_clearance_m": min_mast_clr,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
    }


def load_trajectory(trajectory_path: Path) -> tuple[list[dict], dict | None]:
    """Load trajectory frames and optional scene_objects from trajectory.json."""
    if trajectory_path.is_dir():
        trajectory_path = trajectory_path / "trajectory.json"
    raw = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "frames" in raw:
        return raw["frames"], raw.get("scene_objects")
    if isinstance(raw, list):
        return raw, None
    raise ValueError(f"Unsupported trajectory JSON structure in {trajectory_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Path to trajectory.json or run dir")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH, help="Path to task_spec.json")
    parser.add_argument("--out", type=Path, help="Optional path to write metrics.json")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    frames, scene_objects = load_trajectory(args.trajectory)
    result = evaluate(task, frames, scene_objects=scene_objects)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
