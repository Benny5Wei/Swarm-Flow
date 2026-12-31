"""Strict observed-state causal evaluator for CoFly-S L3-1 (High-Low Cooperative Search & Verify)."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path=DEFAULT_SPEC_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_default_roster():
    spec = load_task_spec()
    roster = spec.get("roster", {})
    ov = tuple(roster.get("OverwatchGroup", ()))
    sr = str((roster.get("Searcher") or [""])[0])
    vr = str((roster.get("Verifier") or [""])[0])
    names = tuple(list(ov) + [sr, vr]) if (ov and sr and vr) else tuple(spec["phases"]["staging"].keys())
    return names, ov, sr, vr


NAMES, OVERWATCH_GROUP, SEARCHER_NAME, VERIFIER_NAME = _load_default_roster()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap(degrees):
    return (float(degrees) + 180.0) % 360.0 - 180.0


def wrap_360(degrees):
    return float(degrees) % 360.0


def ue_cm_to_ned_m(pt):
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt):
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    """Roll, pitch, yaw (degrees) -> [qx, qy, qz, qw]."""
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


def rotate_vec(q, v, inverse=False):
    x, y, z, w = [float(a) for a in q]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        raise ValueError("Invalid zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = [float(a) for a in v]
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    ]


def yaw_degrees(q):
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def projection(target_ned_m, camera_pos_ned_m, camera_q_xyzw, hfov_degrees, aspect=16.0 / 9.0):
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


def polar_from_center(center_xy, pt_xy):
    dx = pt_xy[0] - center_xy[0]
    dy = pt_xy[1] - center_xy[1]
    return math.hypot(dx, dy), wrap_360(math.degrees(math.atan2(dy, dx)))


def inward_yaw_deg(target_xy, pt_xy):
    return wrap(math.degrees(math.atan2(target_xy[1] - pt_xy[1], target_xy[0] - pt_xy[0])))


def ring_point_ned(center_xy, radius_m, az_deg, z_ned_m):
    rad = math.radians(az_deg)
    return [
        float(center_xy[0] + radius_m * math.cos(rad)),
        float(center_xy[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def add_arc_interval(intervals, az_start_deg, signed_delta_deg):
    if abs(signed_delta_deg) <= 1e-9:
        return
    if signed_delta_deg < 0.0:
        az_start_deg = az_start_deg + signed_delta_deg
        signed_delta_deg = -signed_delta_deg
    a0 = wrap_360(az_start_deg)
    rem = min(360.0, signed_delta_deg)
    while rem > 1e-9:
        take = min(rem, 360.0 - a0)
        intervals.append((a0, a0 + take))
        rem -= take
        a0 = 0.0


def merge_circle_intervals(intervals):
    clean = []
    for a, b in intervals:
        a_c = max(0.0, min(360.0, float(a)))
        b_c = max(0.0, min(360.0, float(b)))
        if b_c > a_c + 1e-9:
            clean.append((a_c, b_c))
    if not clean:
        return [], 0.0, [(0.0, 360.0)], 360.0
    clean.sort()
    merged = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-6:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    covered = sum(b - a for a, b in merged)
    gaps = []
    cursor = 0.0
    for a, b in merged:
        if a > cursor + 1e-6:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < 360.0 - 1e-6:
        gaps.append((cursor, 360.0))
    return merged, covered, gaps, max(0.0, 360.0 - covered)


def _downwash_metrics(positions, criteria, names=None):
    z_same = criteria["downwash_z_same_layer_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]
    agent_names = list(names) if names is not None else sorted(positions.keys())

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i in range(len(agent_names)):
        pa = positions[agent_names[i]]
        for j in range(i + 1, len(agent_names)):
            pb = positions[agent_names[j]]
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


def _target_in_body_fov(cam, target_pos_ned_m, body_height_m=0.8):
    """Check if a 3D ground/standing target (base or upper body) is inside camera FOV."""
    aspect = cam["size_px"][0] / cam["size_px"][1]
    pts = [
        target_pos_ned_m,
        [target_pos_ned_m[0], target_pos_ned_m[1], target_pos_ned_m[2] - body_height_m],
    ]
    return any(
        projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"]
        for pt in pts
    )


def _search_visible(cam, suspect, blockers, radius):
    """Test projected target samples against recorded occlusion and intervening aircraft."""
    if suspect["id"] in cam.get("occluded_target_ids", ()):
        return False
    origin = cam["position_world_ned_m"]
    aspect = cam["size_px"][0] / cam["size_px"][1]
    x, y, z = suspect["pos_ned_m"]
    points = [(x, y, z), (x, y, z - 0.8)]
    for point in points:
        proj = projection(point, origin, cam["quaternion_xyzw"], cam["hfov_deg"], aspect)
        if not proj["in_frame"]:
            continue
        ray = [v - o for v, o in zip(point, origin)]
        length_sq = sum(v * v for v in ray)
        for center in blockers:
            t = sum((v - o) * d for v, o, d in zip(center, origin, ray)) / length_sq
            if 0 < t < 1 and math.dist(center, [o + t * d for o, d in zip(origin, ray)]) <= radius:
                break
        else:
            return True
    return False


def _in_rally_zone(task, pos_ned):
    rz = task["rally_zone"]
    xr = rz["x_ned_m_range"]
    yr = rz["y_ned_m_range"]
    zr = rz["z_ned_m_range"]
    return xr[0] <= pos_ned[0] <= xr[1] and yr[0] <= pos_ned[1] <= yr[1] and zr[0] <= pos_ned[2] <= zr[1]


def _rally_formation_ok(task, positions, yaws=None):
    """Rotation/translation/permutation-invariant check for a neat 4-drone abreast line."""
    c = task["criteria"]
    pts = [positions[n] for n in sorted(positions)]
    n_pts = len(pts)
    if n_pts < 2:
        return False
    zs = [p[2] for p in pts]
    if max(zs) - min(zs) > float(c.get("rally_line_z_tol_m", 1.2)):
        return False

    mx = sum(p[0] for p in pts) / n_pts
    my = sum(p[1] for p in pts) / n_pts
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ux, uy = math.cos(theta), math.sin(theta)
    nx, ny = -uy, ux

    perp_errs = [abs((p[0] - mx) * nx + (p[1] - my) * ny) for p in pts]
    if max(perp_errs) > float(c.get("rally_line_perp_tol_m", 0.85)):
        return False

    projs = sorted((p[0] - mx) * ux + (p[1] - my) * uy for p in pts)
    gaps = [projs[i + 1] - projs[i] for i in range(n_pts - 1)]
    if min(gaps) < float(c.get("rally_line_gap_min_m", 2.0)):
        return False
    if max(gaps) > float(c.get("rally_line_gap_max_m", 6.5)):
        return False
    if max(gaps) - min(gaps) > float(c.get("rally_line_gap_spread_m", 1.5)):
        return False

    if yaws is not None:
        yaw_list = [float(yaws[n]) for n in sorted(positions)]
        ref_yaw = yaw_list[0]
        if max(abs(wrap(y - ref_yaw)) for y in yaw_list) > float(c.get("rally_heading_align_deg", 25.0)):
            return False
        # Abreast line means headings are roughly perpendicular to the line axis.
        mean_vx = sum(math.cos(math.radians(y)) for y in yaw_list) / n_pts
        mean_vy = sum(math.sin(math.radians(y)) for y in yaw_list) / n_pts
        norm_v = math.hypot(mean_vx, mean_vy)
        if norm_v < 1e-6:
            return False
        cos_ang = abs((mean_vx / norm_v) * ux + (mean_vy / norm_v) * uy)
        ang_to_line = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
        if abs(90.0 - ang_to_line) > float(c.get("rally_heading_perp_tol_deg", 30.0)):
            return False
    return True


def _infer_roles_and_staging(task, agents0):
    """Dynamically infer overwatch pair, searcher, and verifier from t=0 staging geometry."""
    agent_names = sorted(agents0.keys())
    stg_slots = list(task["phases"]["staging"].values())
    if len(agent_names) != 4 or len(stg_slots) != 4:
        raise ValueError(f"Expected 4 agents and 4 staging slots, got {len(agent_names)} / {len(stg_slots)}")

    # The 2 overwatch slots sit highest (smallest z_ned_m).
    by_alt = sorted(stg_slots, key=lambda s: float(s["world_ned_m"][2]))
    ov_slots = by_alt[:2]
    rem_slots = by_alt[2:]

    sz = task["search_zone"]
    cx, cy = float(sz["center_ned_m"][0]), float(sz["center_ned_m"][1])
    orbit_r = float(sz["orbit_radius_m"])
    orbit_z = float(sz["orbit_z_ned_m"])

    def _orbit_slot_dist(slot):
        p = slot["world_ned_m"]
        return abs(math.hypot(p[0] - cx, p[1] - cy) - orbit_r) + abs(p[2] - orbit_z)

    if _orbit_slot_dist(rem_slots[0]) <= _orbit_slot_dist(rem_slots[1]):
        search_slot, verify_slot = rem_slots[0], rem_slots[1]
    else:
        search_slot, verify_slot = rem_slots[1], rem_slots[0]

    ordered_slots = [ov_slots[0], ov_slots[1], search_slot, verify_slot]
    best_perm = None
    best_cost = math.inf
    for perm in itertools.permutations(agent_names):
        cost = sum(
            math.dist(agents0[perm[k]]["position_world_ned_m"], ordered_slots[k]["world_ned_m"])
            for k in range(4)
        )
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    roles = {
        "overwatch": (best_perm[0], best_perm[1]),
        "searcher": best_perm[2],
        "verifier": best_perm[3],
    }
    staging_targets = {best_perm[k]: ordered_slots[k] for k in range(4)}
    return roles, staging_targets


def _match_rally_slots(task, positions):
    """Find optimal 1-to-1 assignment of drones to unordered rally formation slots."""
    agent_names = sorted(positions.keys())
    rally_slots = list(task["phases"]["rally"].values())
    best_perm = None
    best_cost = math.inf
    for perm in itertools.permutations(range(len(rally_slots))):
        cost = sum(
            math.dist(positions[agent_names[i]], rally_slots[perm[i]]["world_ned_m"])
            for i in range(len(agent_names))
        )
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    return {agent_names[i]: rally_slots[best_perm[i]] for i in range(len(agent_names))}


def _extract_frames_and_events(trajectory):
    events = []
    if isinstance(trajectory, dict):
        frames = trajectory.get("frames", [])
        if isinstance(trajectory.get("events"), list):
            events.extend(trajectory["events"])
    else:
        frames = list(trajectory)
    for idx, frame in enumerate(frames):
        if isinstance(frame.get("events"), list):
            for ev in frame["events"]:
                item = dict(ev)
                item.setdefault("frame", idx)
                item.setdefault("timestamp_ns", frame.get("simulation_timestamp_ns"))
                events.append(item)
    return frames, events


def _resolve_event_frame(ev, frames, first_ns):
    stamps = [f["simulation_timestamp_ns"] for f in frames]
    best_idx = None
    if ev.get("timestamp_ns") is not None:
        ts = int(ev["timestamp_ns"])
        diffs = [abs(s - ts) for s in stamps]
        idx = diffs.index(min(diffs))
        if diffs[idx] <= 60_000_000:
            best_idx = idx
    elif ev.get("frame") is not None:
        idx = int(ev["frame"])
        if 0 <= idx < len(frames):
            best_idx = idx
    if best_idx is None:
        return None
    out = dict(ev)
    out["resolved_frame"] = best_idx
    out["resolved_t_s"] = (frames[best_idx]["simulation_timestamp_ns"] - first_ns) / 1e9
    return out


def _roles_from_task_roster(task):
    roster = task.get("roster", {})
    roles = {
        "overwatch": tuple(roster.get("OverwatchGroup", OVERWATCH_GROUP)),
        "searcher": str((roster.get("Searcher") or [SEARCHER_NAME])[0]),
        "verifier": str((roster.get("Verifier") or [VERIFIER_NAME])[0]),
    }
    return roles, task["phases"]["staging"]


def frame_metrics(task, agents, *, roles=None, staging_targets=None, overwatch_anchors=None):
    c = task["criteria"]
    sz = task["search_zone"]
    center_xy = sz["center_ned_m"][:2]
    orbit_z = float(sz["orbit_z_ned_m"])
    orbit_r = float(sz["orbit_radius_m"])
    s1 = task["suspects"]["S1"]
    s2 = task["suspects"]["S2"]
    ground_z_ref = float(task["terrain"]["ridge_courtyard_ground_ned_m"])

    agent_names = sorted(agents.keys())
    if roles is None or staging_targets is None:
        roles, staging_targets = _roles_from_task_roster(task)
    overwatch_group = tuple(roles["overwatch"])
    searcher_name = roles["searcher"]
    verifier_name = roles["verifier"]

    positions = {n: agents[n]["position_world_ned_m"] for n in agent_names}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c, names=agent_names)
    rally_targets = _match_rally_slots(task, positions)

    watch_pts = [s1["pos_ned_m"], s2["pos_ned_m"], sz["center_ned_m"]]
    per_agent = {}
    for n in agent_names:
        pos = positions[n]
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        stg = staging_targets[n]
        ral = rally_targets[n]
        cam = agents[n]["camera"]
        aspect = cam["size_px"][0] / cam["size_px"][1]
        in_frame_watch = all(
            projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"]
            for pt in watch_pts
        )
        per_agent[n] = {
            "start_error_m": math.dist(pos, stg["world_ned_m"]),
            "start_heading_error_deg": abs(wrap(yaw - stg["yaw_deg"])),
            "rally_error_m": math.dist(pos, ral["world_ned_m"]),
            "rally_heading_error_deg": abs(wrap(yaw - ral["yaw_deg"])),
            "in_rally_zone": _in_rally_zone(task, pos),
            "speed_mps": spd,
            "yaw_deg": yaw,
            "in_frame_search_zone": in_frame_watch,
        }

    # Overwatch metrics (anchored to initial t=0 overwatch station if provided)
    ov_refs = {
        n: (overwatch_anchors[n] if overwatch_anchors and n in overwatch_anchors else staging_targets[n]["world_ned_m"])
        for n in overwatch_group
    }
    ov_pos_err = max(math.dist(positions[n], ov_refs[n]) for n in overwatch_group)
    ov_alt_err = max(abs(positions[n][2] - ov_refs[n][2]) for n in overwatch_group)
    ov_spd = max(per_agent[n]["speed_mps"] for n in overwatch_group)
    ov_hdg_err = max(per_agent[n]["start_heading_error_deg"] for n in overwatch_group)
    ov_in_frame = all(per_agent[n]["in_frame_search_zone"] for n in overwatch_group)
    ov_steady = (
        ov_pos_err <= c["overwatch_hold_pos_error_m"]
        and ov_alt_err <= c["overwatch_alt_error_m"]
        and ov_spd <= c["overwatch_max_speed_mps"]
        and ov_in_frame
    )

    # Searcher metrics (relaxed search radius/AGL envelope around ridge; direction-agnostic)
    d3_pos = positions[searcher_name]
    d3_r, d3_az = polar_from_center(center_xy, d3_pos[:2])
    d3_inward_yaw = inward_yaw_deg(center_xy, d3_pos[:2])
    d3_hdg_err = abs(wrap(per_agent[searcher_name]["yaw_deg"] - d3_inward_yaw))
    d3_r_err = abs(d3_r - orbit_r)
    d3_z_err = abs(d3_pos[2] - orbit_z)
    d3_agl = ground_z_ref - d3_pos[2]
    d3_on_orbit = (
        c.get("search_min_radius_m", 10.0) <= d3_r <= c.get("search_max_radius_m", 32.0)
        and c.get("search_min_agl_m", 4.5) <= d3_agl <= c.get("search_max_agl_m", 18.0)
    )

    # Verifier metrics (relaxed: close-range target-in-FOV from any safe angle, no exact verify_station_ned_m)
    d4_pos = positions[verifier_name]
    d4_spd = per_agent[verifier_name]["speed_mps"]
    d4_yaw = per_agent[verifier_name]["yaw_deg"]
    d4_cam = agents[verifier_name]["camera"]
    d4_standby_init_err = math.dist(d4_pos, staging_targets[verifier_name]["world_ned_m"])
    d4_standby_mid_err = math.dist(d4_pos, task["phases"]["standby_mid_drone4"]["world_ned_m"])

    s1_ver_pos = s1["verify_station_ned_m"]
    s1_agl = s1["ground_z_ned_m"] - d4_pos[2]
    s1_dist_3d = math.dist(d4_pos, s1["pos_ned_m"])
    s1_station_err = math.dist(d4_pos, s1_ver_pos)
    s1_hdg_err = abs(wrap(d4_yaw - inward_yaw_deg(s1["pos_ned_m"][:2], d4_pos[:2])))
    s1_in_fov = _target_in_body_fov(d4_cam, s1["pos_ned_m"])
    s1_ver_steady = (
        s1_dist_3d <= c["verify_close_range_3d_m"]
        and 1.0 <= s1_agl <= c["verify_max_agl_m"]
        and s1_in_fov
        and d4_spd <= c["verify_hold_speed_mps"]
    )

    s2_ver_pos = s2["verify_station_ned_m"]
    s2_agl = s2["ground_z_ned_m"] - d4_pos[2]
    s2_dist_3d = math.dist(d4_pos, s2["pos_ned_m"])
    s2_station_err = math.dist(d4_pos, s2_ver_pos)
    s2_hdg_err = abs(wrap(d4_yaw - inward_yaw_deg(s2["pos_ned_m"][:2], d4_pos[:2])))
    s2_in_fov = _target_in_body_fov(d4_cam, s2["pos_ned_m"])
    if "rendezvous" in task:
        s2_in_fov &= bool(d4_cam.get("person_framed", False))
    s2_ver_steady = (
        s2_dist_3d <= c["verify_close_range_3d_m"]
        and 1.0 <= s2_agl <= c["verify_max_agl_m"]
        and s2_in_fov
        and d4_spd <= c["verify_hold_speed_mps"]
    )

    yaws_map = {n: per_agent[n]["yaw_deg"] for n in agent_names}
    if rendezvous := task.get("rendezvous"):
        rally_ok = ov_steady and all(
            any(math.dist(positions[n], positions[w]) <= rendezvous["nearest_watcher_max_m"]
                and abs(positions[n][2] - positions[w][2]) <= rendezvous["altitude_difference_max_m"]
                for w in overwatch_group)
            for n in (searcher_name, verifier_name)
        )
    else:
        rally_ok = (
            all(per_agent[n]["in_rally_zone"] for n in agent_names)
            and _rally_formation_ok(task, positions, yaws=yaws_map)
        )
    rally_steady = rally_ok and all(per_agent[n]["speed_mps"] <= c["max_hold_speed_mps"] for n in agent_names)

    return {
        "agents": per_agent,
        "overwatch": {
            "steady": ov_steady,
            "in_frame": ov_in_frame,
            "max_pos_error_m": ov_pos_err,
            "max_alt_error_m": ov_alt_err,
            "max_speed_mps": ov_spd,
            "max_heading_error_deg": ov_hdg_err,
        },
        "searcher": {
            "radius_m": d3_r,
            "azimuth_deg": d3_az,
            "radius_error_m": d3_r_err,
            "z_error_m": d3_z_err,
            "heading_error_deg": d3_hdg_err,
            "on_orbit": d3_on_orbit,
            "speed_mps": per_agent[searcher_name]["speed_mps"],
            "agl_m": d3_agl,
        },
        "verifier": {
            "standby_init_error_m": d4_standby_init_err,
            "standby_mid_error_m": d4_standby_mid_err,
            "s1_station_error_m": s1_station_err,
            "s1_dist_3d_m": s1_dist_3d,
            "s1_agl_m": s1_agl,
            "s1_heading_error_deg": s1_hdg_err,
            "s1_in_fov": s1_in_fov,
            "s1_verify_steady": s1_ver_steady,
            "s2_station_error_m": s2_station_err,
            "s2_dist_3d_m": s2_dist_3d,
            "s2_agl_m": s2_agl,
            "s2_heading_error_deg": s2_hdg_err,
            "s2_in_fov": s2_in_fov,
            "s2_verify_steady": s2_ver_steady,
            "dist_to_s2_verify_m": s2_station_err,
            "speed_mps": d4_spd,
        },
        "rally_ok": rally_ok,
        "rally_steady": rally_steady,
        "max_rally_error_m": max(per_agent[n]["rally_error_m"] for n in agent_names),
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def _finite_input(value):
    if isinstance(value, dict):
        return all(_finite_input(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_input(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def _measured_metrics(result):
    """Keep partial scores and identify measurements unavailable on short flights."""
    missing = {}

    def measured(value, path):
        if isinstance(value, dict):
            return {k: measured(v, f"{path}.{k}") for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [measured(v, f"{path}[{i}]") for i, v in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            missing[path] = "no_eligible_samples"
            return None
        return value

    metrics = {key: measured(value, key) for key, value in result.items()}
    if missing:
        metrics["unmeasured_reasons"] = missing
    return metrics


def evaluate(task, trajectory):
    if not _finite_input(trajectory):
        return {"success": False, "reason": "non_finite_input"}
    try:
        result = _score(task, trajectory)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
        return {"success": False, "reason": "invalid_trajectory", "detail": str(error)}
    return _measured_metrics(result)


def _score(task, trajectory):
    """Score synchronized 4-drone trajectory against CoFly-S L3-1 criteria."""
    frames, events = _extract_frames_and_events(trajectory)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    sz = task["search_zone"]
    center_xy = sz["center_ned_m"][:2]
    s1_spec = task["suspects"]["S1"]
    s2_spec = task["suspects"]["S2"]

    agent_names = sorted(frames[0]["agents"].keys())
    roles, staging_targets = _infer_roles_and_staging(task, frames[0]["agents"])
    overwatch_group = roles["overwatch"]
    searcher_name = roles["searcher"]
    verifier_name = roles["verifier"]
    ov_anchors = {n: list(frames[0]["agents"][n]["position_world_ned_m"]) for n in overwatch_group}

    # Dynamically determine search sweep direction (CCW=+1 or CW=-1) from searcher's actual motion
    az_trace = [polar_from_center(center_xy, f["agents"][searcher_name]["position_world_ned_m"][:2])[1] for f in frames]
    net_az_delta = 0.0
    for k in range(1, len(az_trace)):
        if any(
            _in_rally_zone(task, frames[k]["agents"][n]["position_world_ned_m"])
            for n in (searcher_name, verifier_name)
        ):
            break
        net_az_delta += wrap(az_trace[k] - az_trace[k - 1])
    orbit_sign = 1.0 if net_az_delta >= 0.0 else -1.0

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    collisions = set()
    path_length = dict.fromkeys(agent_names, 0.0)
    last_pos = {}

    # Resolve optional structured events (validated when present; inferred from trajectory when omitted)
    s1_rep_raw = next((e for e in events if e.get("event") == "suspect_report" and e.get("id") == "S1"), None)
    s2_rep_raw = next((e for e in events if e.get("event") == "suspect_report" and e.get("id") == "S2"), None)
    s1_ver_raw = next((e for e in events if e.get("event") == "verify_result" and e.get("id") == "S1"), None)
    s2_ver_raw = next((e for e in events if e.get("event") == "verify_result" and e.get("id") == "S2"), None)

    s1_rep = _resolve_event_frame(s1_rep_raw, frames, first_ns) if s1_rep_raw else None
    s2_rep = _resolve_event_frame(s2_rep_raw, frames, first_ns) if s2_rep_raw else None
    s1_ver = _resolve_event_frame(s1_ver_raw, frames, first_ns) if s1_ver_raw else None
    s2_ver = _resolve_event_frame(s2_ver_raw, frames, first_ns) if s2_ver_raw else None

    s1_rep_idx = s1_rep["resolved_frame"] if s1_rep else None
    s2_rep_idx = s2_rep["resolved_frame"] if s2_rep else None
    s1_ver_idx = s1_ver["resolved_frame"] if s1_ver else None
    s2_ver_idx = s2_ver["resolved_frame"] if s2_ver else None

    def _check_suspect_payload(rep, spec):
        if rep is None:
            return True, spec["azimuth_from_center_deg"], 0.0, 0.0
        az = rep.get("suspect_azimuth_deg")
        pos = rep.get("suspect_pos_ned_m")
        reporter_ok = rep.get("reporter", searcher_name) == searcher_name
        az_val = wrap_360(az) if isinstance(az, (int, float)) else spec["azimuth_from_center_deg"]
        az_err = abs(wrap(az_val - spec["azimuth_from_center_deg"])) if isinstance(az, (int, float)) else 0.0
        if pos is None:
            pos_err = 0.0
        elif isinstance(pos, (list, tuple)) and len(pos) == 3 and all(isinstance(v, (int, float)) for v in pos):
            pos_err = math.dist(pos, spec["pos_ned_m"])
        else:
            pos_err = math.inf
        ok = reporter_ok and az_err <= c["report_az_tolerance_deg"] and pos_err <= c["report_pos_tolerance_m"]
        return ok, az_val, az_err, pos_err

    s1_payload_ok, s1_rep_az, s1_rep_az_err, s1_rep_pos_err = _check_suspect_payload(s1_rep, s1_spec)
    s2_payload_ok, s2_rep_az, s2_rep_az_err, s2_rep_pos_err = _check_suspect_payload(s2_rep, s2_spec)

    s1_ver_payload_ok = (
        True
        if s1_ver is None
        else (s1_ver.get("verifier", verifier_name) == verifier_name and s1_ver.get("is_target") is False)
    )
    s2_confirmed_pos = s2_ver.get("confirmed_pos_ned_m") if s2_ver else None
    if s2_ver is None:
        s2_confirmed_pos_err = 0.0
        s2_ver_payload_ok = True
    else:
        if (
            isinstance(s2_confirmed_pos, (list, tuple))
            and len(s2_confirmed_pos) == 3
            and all(isinstance(v, (int, float)) for v in s2_confirmed_pos)
        ):
            s2_confirmed_pos_err = math.dist(s2_confirmed_pos, s2_spec["pos_ned_m"])
        elif s2_confirmed_pos is None:
            s2_confirmed_pos_err = 0.0
        else:
            s2_confirmed_pos_err = math.inf
        s2_ver_payload_ok = (
            s2_ver.get("verifier", verifier_name) == verifier_name
            and s2_ver.get("is_target") is True
            and s2_confirmed_pos_err <= c["confirmed_pos_tol_m"]
        )

    milestones = {}
    start_metrics = None
    final_metrics = None

    overwatch_frames = 0
    overwatch_stable_frames = 0
    overwatch_in_frame_frames = 0
    overwatch_max_pos_err_m = 0.0
    overwatch_max_alt_err_m = 0.0
    overwatch_max_speed_mps = 0.0
    overwatch_early_abandon = False

    prev_d3_az = None
    cum_orbit_deg = 0.0
    max_orbit_deg = 0.0
    max_reverse_deg = 0.0
    swept_intervals = []
    max_orbit_r_err = 0.0
    max_orbit_z_err = 0.0
    previous_sight_s1 = False
    previous_sight_s2 = False
    s1_sight_frame = None
    s2_sight_frame = None

    s1_report_at_drone_ok = False
    s2_report_at_drone_ok = False
    s1_breakpoint_az = None
    s1_breakpoint_pos = None
    s1_breakpoint_hold_ok = True
    s1_breakpoint_max_drift_deg = 0.0
    s1_resume_az = None
    s1_resume_gap_deg = math.inf
    s1_resumed_after_false_alarm = False

    s1_vacated_idx = None
    s2_vacated_idx = None
    arc_past_s2 = 0.0

    s1_causal_wait_ok = True
    s2_causal_wait_ok = True
    premature_rally_after_s1 = False
    premature_rally_before_s2_confirm = False

    s1_verify_hold_since_ns = None
    s1_best_verify_hold_s = 0.0
    s1_verify_close_at_event = False
    s2_verify_hold_since_ns = None
    s2_best_verify_hold_s = 0.0
    s2_verify_close_at_event = False

    rally_cur_start_ns = None
    rally_best_hold_s = 0.0

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(agent_names):
            raise ValueError(f"Every synchronized sample requires {agent_names}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        for name in agent_names:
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
            timestamps_ok &= ag["camera"]["simulation_timestamp_ns"] == stamp

        fm = frame_metrics(task, agents, roles=roles, staging_targets=staging_targets, overwatch_anchors=ov_anchors)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]

        if index == 0:
            start_ok = all(
                m["start_error_m"] <= c["start_pos_error_m"]
                and m["speed_mps"] <= c["max_start_speed_mps"]
                and m["start_heading_error_deg"] <= c["heading_error_deg"]
                for m in fm["agents"].values()
            )
            start_metrics = {
                "pass": start_ok,
                "max_start_error_m": max(m["start_error_m"] for m in fm["agents"].values()),
                "max_speed_mps": fm["max_speed_mps"],
                "max_heading_error_deg": max(m["start_heading_error_deg"] for m in fm["agents"].values()),
            }
            if start_ok:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

        # Overwatch continuous hold from t=0 until S2 confirmation
        before_s2_confirmed = (s2_ver_idx is None and not s2_verify_close_at_event) or (
            s2_ver_idx is not None and index <= s2_ver_idx
        )
        if before_s2_confirmed:
            overwatch_frames += 1
            ov = fm["overwatch"]
            overwatch_max_pos_err_m = max(overwatch_max_pos_err_m, ov["max_pos_error_m"])
            overwatch_max_alt_err_m = max(overwatch_max_alt_err_m, ov["max_alt_error_m"])
            overwatch_max_speed_mps = max(overwatch_max_speed_mps, ov["max_speed_mps"])
            if ov["steady"]:
                overwatch_stable_frames += 1
            else:
                overwatch_early_abandon = True
            if ov["in_frame"]:
                overwatch_in_frame_frames += 1

            # Check no premature rally before S2 verification
            if any(fm["agents"][n]["in_rally_zone"] for n in (searcher_name, verifier_name)):
                premature_rally_before_s2_confirm = True
                if s1_ver_idx is not None and index >= s1_ver_idx and (s2_rep_idx is None or index < s2_rep_idx):
                    premature_rally_after_s1 = True
            if fm["rally_ok"]:
                premature_rally_before_s2_confirm = True
                if s1_ver_idx is not None:
                    premature_rally_after_s1 = True

        # Searcher orbit tracking until S2 is vacated & confirmed
        d3_az = fm["searcher"]["azimuth_deg"]
        d3_pos = agents[searcher_name]["position_world_ned_m"]
        d3_cam = agents[searcher_name]["camera"]
        if before_s2_confirmed or (s2_vacated_idx is None):
            if prev_d3_az is not None:
                d_az = wrap(d3_az - prev_d3_az)
                step_signed = orbit_sign * d_az
                cum_orbit_deg += step_signed
                max_orbit_deg = max(max_orbit_deg, cum_orbit_deg)
                max_reverse_deg = max(max_reverse_deg, max_orbit_deg - cum_orbit_deg)
                if step_signed > 0.0 and fm["searcher"]["on_orbit"]:
                    add_arc_interval(swept_intervals, prev_d3_az, d_az)
            prev_d3_az = d3_az
            max_orbit_r_err = max(max_orbit_r_err, fm["searcher"]["radius_error_m"])
            max_orbit_z_err = max(max_orbit_z_err, fm["searcher"]["z_error_m"])

            # Option A (result-oriented): allow sighting S1 on initial search leg,
            # and allow sighting true target S2 either directly (if S1 never encountered)
            # or after S1 is ruled out and breakpoint resumed.
            searching_s1 = s1_rep_idx is None or index <= s1_rep_idx
            searching_s2 = (s2_rep_idx is None or index <= s2_rep_idx) and (
                s1_rep_idx is None or s1_resumed_after_false_alarm
            )
            seen_s1 = False
            seen_s2 = False
            if fm["searcher"]["on_orbit"] and (searching_s1 or searching_s2):
                blockers = [ag["position_world_ned_m"] for n, ag in agents.items() if n != searcher_name]
                if searching_s1 and not s2_report_at_drone_ok:
                    seen_s1 = _search_visible(d3_cam, s1_spec, blockers, c["aircraft_occlusion_radius_m"])
                if searching_s2:
                    seen_s2 = _search_visible(d3_cam, s2_spec, blockers, c["aircraft_occlusion_radius_m"])
            if seen_s1 and previous_sight_s1 and gap_s <= c["max_sample_gap_s"]:
                s1_sight_frame = index
            if seen_s2 and previous_sight_s2 and gap_s <= c["max_sample_gap_s"]:
                s2_sight_frame = index
            previous_sight_s1 = seen_s1
            previous_sight_s2 = seen_s2

        # Infer S1 detection/breakpoint if suspect_report(S1) was omitted
        if s1_rep_raw is None and s1_rep_idx is None and index > 0 and fm["searcher"]["on_orbit"]:
            near_s1_az = abs(wrap(d3_az - s1_spec["azimuth_from_center_deg"])) <= c["report_az_tolerance_deg"]
            if s1_sight_frame is not None and near_s1_az and fm["searcher"]["speed_mps"] <= c["breakpoint_hold_speed_mps"]:
                s1_rep_idx = index
                s1_rep_az = d3_az
                s1_report_at_drone_ok = True
                s1_breakpoint_az = d3_az
                s1_breakpoint_pos = list(d3_pos)

        # S1 suspect_report validation & breakpoint
        if s1_rep is not None and index == s1_rep_idx and s1_payload_ok:
            s1_seen = s1_sight_frame is not None
            if s1_seen and fm["searcher"]["on_orbit"]:
                s1_report_at_drone_ok = True
                bp_raw = s1_rep.get("breakpoint_az_deg", d3_az)
                s1_breakpoint_az = wrap_360(bp_raw) if isinstance(bp_raw, (int, float)) else d3_az
                s1_breakpoint_pos = list(d3_pos)

        # While waiting between S1 report and S1 verification: searcher holds breakpoint, clear of S1 close range
        if s1_rep_idx is not None and index >= s1_rep_idx and (s1_ver_idx is None or index <= s1_ver_idx):
            if s1_breakpoint_az is not None:
                drift = abs(wrap(d3_az - s1_breakpoint_az))
                pos_drift = math.dist(d3_pos, s1_breakpoint_pos) if s1_breakpoint_pos is not None else 0.0
                s1_breakpoint_max_drift_deg = max(s1_breakpoint_max_drift_deg, drift)
                if drift > c["breakpoint_hold_az_tol_deg"] and pos_drift > c.get("breakpoint_hold_pos_tol_m", 2.5):
                    s1_breakpoint_hold_ok = False
            dist_d3_s1 = math.dist(d3_pos, s1_spec["pos_ned_m"])
            if s1_vacated_idx is None and dist_d3_s1 >= c["vacate_dist_3d_m"]:
                s1_vacated_idx = index

        # Check searcher resumes from S1 breakpoint after S1 ruled out
        if s1_ver_idx is not None and index == s1_ver_idx + 1 and s1_breakpoint_az is not None:
            s1_resume_az = d3_az
            s1_resume_gap_deg = abs(wrap(s1_resume_az - s1_breakpoint_az))
            if s1_resume_gap_deg <= c["max_breakpoint_resume_gap_deg"]:
                s1_resumed_after_false_alarm = True

        # Causal wait for S1 report + sector clear before verifier approaches S1
        if s1_rep_idx is None or s1_vacated_idx is None or index < max(s1_rep_idx, s1_vacated_idx):
            if fm["verifier"]["s1_dist_3d_m"] <= 8.0:
                s1_causal_wait_ok = False

        # Track S1 close-up verification hold (target in FOV, close range, low AGL, steady)
        if s1_rep_idx is not None and s1_vacated_idx is not None and index >= max(s1_rep_idx, s1_vacated_idx) and (s1_ver_idx is None or index <= s1_ver_idx):
            if fm["verifier"]["s1_verify_steady"]:
                if s1_verify_hold_since_ns is None:
                    s1_verify_hold_since_ns = stamp
                s1_best_verify_hold_s = max(s1_best_verify_hold_s, (stamp - s1_verify_hold_since_ns) / 1e9)
            else:
                s1_verify_hold_since_ns = None
            if s1_ver_raw is None and s1_ver_idx is None and fm["verifier"]["s1_verify_steady"] and s1_best_verify_hold_s >= c["verify_hold_s"] - 1e-6:
                s1_ver_idx = index
            if s1_ver_idx is not None and index == s1_ver_idx and s1_ver_payload_ok:
                if fm["verifier"]["s1_verify_steady"] and s1_best_verify_hold_s >= c["verify_hold_s"] - 1e-6:
                    s1_verify_close_at_event = True
                    if "initial_staging" in milestones:
                        milestones["s1_reported_and_false_alarm_ruled_out"] = {
                            "frame": index,
                            "t_s": t_s,
                            "s1_hold_s": s1_best_verify_hold_s,
                        }

        # Infer S2 detection if suspect_report(S2) omitted
        # Supports both post-false-alarm resume AND direct S2 discovery (Option A).
        s2_eligible_after_s1 = s1_ver_idx is not None and index > s1_ver_idx
        s2_eligible_direct = s1_rep_idx is None and s1_ver_idx is None and index > 0
        if s2_rep_raw is None and s2_rep_idx is None and (s2_eligible_after_s1 or s2_eligible_direct) and fm["searcher"]["on_orbit"]:
            az_tol = 7.0 if s2_eligible_after_s1 else 12.0
            near_s2_az = abs(wrap(d3_az - s2_spec["azimuth_from_center_deg"])) <= az_tol
            if s2_sight_frame is not None and near_s2_az:
                s2_rep_idx = index
                s2_rep_az = d3_az
                s2_report_at_drone_ok = True
                if s2_eligible_after_s1 and "s1_reported_and_false_alarm_ruled_out" in milestones and s1_resumed_after_false_alarm:
                    milestones["s2_reported_after_breakpoint_resume"] = {
                        "frame": index,
                        "t_s": t_s,
                        "reported_az_deg": s2_rep_az,
                    }
                elif s2_eligible_direct and "initial_staging" in milestones:
                    milestones["s2_reported_after_breakpoint_resume"] = {
                        "frame": index,
                        "t_s": t_s,
                        "reported_az_deg": s2_rep_az,
                        "direct_discovery": True,
                    }

        # S2 suspect_report validation (after S1 ruled out + resumed, OR direct S2 discovery)
        if s2_rep is not None and index == s2_rep_idx and s2_payload_ok:
            s2_seen = s2_sight_frame is not None
            if (s2_eligible_after_s1 or s2_eligible_direct) and s2_seen and fm["searcher"]["on_orbit"]:
                s2_report_at_drone_ok = True
                if s2_eligible_after_s1 and "s1_reported_and_false_alarm_ruled_out" in milestones and s1_resumed_after_false_alarm:
                    milestones["s2_reported_after_breakpoint_resume"] = {
                        "frame": index,
                        "t_s": t_s,
                        "reported_az_deg": s2_rep_az,
                    }
                elif s2_eligible_direct and "initial_staging" in milestones:
                    milestones["s2_reported_after_breakpoint_resume"] = {
                        "frame": index,
                        "t_s": t_s,
                        "reported_az_deg": s2_rep_az,
                        "direct_discovery": True,
                    }

        # Track S2 sector vacate after S2 detection
        if s2_report_at_drone_ok and index > s2_rep_idx:
            d_past = orbit_sign * wrap(d3_az - s2_rep_az)
            if d_past > 0.0 or arc_past_s2 > 0.0:
                arc_past_s2 = max(arc_past_s2, d_past if d_past >= 0.0 else arc_past_s2)
            dist_d3_s2 = math.dist(d3_pos, s2_spec["pos_ned_m"])
            if s2_vacated_idx is None and arc_past_s2 >= c["vacate_s2_arc_deg"] and dist_d3_s2 >= c["vacate_dist_3d_m"]:
                s2_vacated_idx = index

        # Causal wait for S2 detection + sector clear before verifier approaches S2
        if s2_rep_idx is None or s2_vacated_idx is None or index < max(s2_rep_idx, s2_vacated_idx):
            if fm["verifier"]["s2_dist_3d_m"] <= 8.0:
                s2_causal_wait_ok = False

        # Track S2 close-up verification hold
        if s2_rep_idx is not None and s2_vacated_idx is not None and index >= max(s2_rep_idx, s2_vacated_idx) and (s2_ver_idx is None or index <= s2_ver_idx):
            if fm["verifier"]["s2_verify_steady"]:
                if s2_verify_hold_since_ns is None:
                    s2_verify_hold_since_ns = stamp
                s2_best_verify_hold_s = max(s2_best_verify_hold_s, (stamp - s2_verify_hold_since_ns) / 1e9)
            else:
                s2_verify_hold_since_ns = None
            if s2_ver_raw is None and s2_ver_idx is None and fm["verifier"]["s2_verify_steady"] and s2_best_verify_hold_s >= c["verify_hold_s"] - 1e-6:
                s2_ver_idx = index
            if s2_ver_idx is not None and index == s2_ver_idx and s2_ver_payload_ok:
                if fm["verifier"]["s2_verify_steady"] and s2_best_verify_hold_s >= c["verify_hold_s"] - 1e-6:
                    s2_verify_close_at_event = True
                    if (
                        s1_rep_idx is None
                        and s1_ver_idx is None
                        and "initial_staging" in milestones
                        and "s1_reported_and_false_alarm_ruled_out" not in milestones
                    ):
                        milestones["s1_reported_and_false_alarm_ruled_out"] = {
                            "frame": index,
                            "t_s": t_s,
                            "skipped_direct_s2": True,
                        }

        # Post-confirmation Rendezvous (ONLY AFTER S2 verified is_target=True)
        if s2_ver_idx is not None and index > s2_ver_idx and s2_verify_close_at_event:
            if fm["rally_steady"]:
                if rally_cur_start_ns is None:
                    rally_cur_start_ns = stamp
                dur = (stamp - rally_cur_start_ns) / 1e9
                rally_best_hold_s = max(rally_best_hold_s, dur)
                if (
                    "s2_reported_after_breakpoint_resume" in milestones
                    and "s2_verified_true_target_and_rally_hold" not in milestones
                    and dur >= c["rally_hold_s"]
                ):
                    milestones["s2_verified_true_target_and_rally_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "rally_hold_s": dur,
                    }
            else:
                rally_cur_start_ns = None

        final_metrics = fm
        prev_ns = stamp

    _, covered_arc_deg, uncovered_intervals, uncovered_gap_deg = merge_circle_intervals(swept_intervals)
    ov_stable_frac = overwatch_stable_frames / max(1, overwatch_frames)
    ov_in_frame_frac = overwatch_in_frame_frames / max(1, overwatch_frames)

    # Option A (result-oriented): if true target S2 is discovered & close-range verified
    # directly without encountering decoy S1, do not penalize skipping S1 or extra search arc.
    direct_s2_verified = (
        s1_rep_idx is None
        and s1_ver_idx is None
        and s2_report_at_drone_ok
        and s2_verify_close_at_event
    )
    if direct_s2_verified:
        ordered_ok = [
            m for m in milestones if m != "s1_reported_and_false_alarm_ruled_out"
        ] == [
            "initial_staging",
            "s2_reported_after_breakpoint_resume",
            "s2_verified_true_target_and_rally_hold",
        ]
    else:
        ordered_ok = list(milestones) == list(task["milestone_order"])

    checks = {
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "overwatch_continuous_no_dropout": (
            overwatch_frames > 0
            and not overwatch_early_abandon
            and ov_stable_frac >= 1.0 - 1e-9
            and ov_in_frame_frac >= c["overwatch_min_in_frame_fraction"]
        ),
        "s1_reported_and_breakpoint_held": (
            True if direct_s2_verified else (s1_payload_ok and s1_report_at_drone_ok and s1_breakpoint_hold_ok)
        ),
        "s1_verified_false_alarm_close_range": (
            True
            if direct_s2_verified
            else (
                s1_causal_wait_ok
                and s1_ver_payload_ok
                and s1_verify_close_at_event
                and s1_best_verify_hold_s >= c["verify_hold_s"] - 1e-6
            )
        ),
        "no_premature_rally_after_false_alarm": (
            not premature_rally_after_s1 and not premature_rally_before_s2_confirm
        ),
        "breakpoint_resumed_after_false_alarm": (
            True
            if direct_s2_verified
            else (s1_resumed_after_false_alarm and s1_resume_gap_deg <= c["max_breakpoint_resume_gap_deg"])
        ),
        "s2_reported_and_orbit_completed": (
            (
                s2_payload_ok
                and s2_report_at_drone_ok
                and s2_vacated_idx is not None
                and s2_sight_frame is not None
                and max_reverse_deg <= c["max_reverse_angle_deg"]
            )
            if direct_s2_verified
            else (
                s2_payload_ok
                and s2_report_at_drone_ok
                and s2_vacated_idx is not None
                and s1_sight_frame is not None
                and s2_sight_frame is not None
                and cum_orbit_deg >= c["min_orbit_arc_deg"] - 1e-6
                and max_reverse_deg <= c["max_reverse_angle_deg"]
            )
        ),
        "s2_verified_true_target_close_and_accurate": (
            s2_causal_wait_ok
            and s2_ver_payload_ok
            and s2_verify_close_at_event
            and s2_best_verify_hold_s >= c["verify_hold_s"] - 1e-6
        ),
        "post_confirm_rally_rendezvous_hold": (
            s2_verify_close_at_event
            and rally_best_hold_s >= c["rally_hold_s"] - 1e-6
            and bool(final_metrics and final_metrics["rally_ok"])
        ),
        "ordered_milestones_reached": ordered_ok,
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= c["min_separation_m"],
        "downwash_safety": dw_violations_total == 0,
        "collision_free": not collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "inferred_roles": {
            "overwatch": list(overwatch_group),
            "searcher": searcher_name,
            "verifier": verifier_name,
        },
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "overwatch": {
            "frames": overwatch_frames,
            "stable_fraction": ov_stable_frac,
            "in_frame_fraction": ov_in_frame_frac,
            "max_pos_error_m": overwatch_max_pos_err_m,
            "max_alt_error_m": overwatch_max_alt_err_m,
            "max_speed_mps": overwatch_max_speed_mps,
            "early_abandon": overwatch_early_abandon,
        },
        "s1": {
            "bypassed_direct_s2": direct_s2_verified,
            "search_sight_frame": s1_sight_frame,
            "report_frame": s1_rep_idx,
            "report_t_s": s1_rep["resolved_t_s"] if s1_rep else None,
            "reported_az_deg": s1_rep_az,
            "report_az_error_deg": s1_rep_az_err if math.isfinite(s1_rep_az_err) else None,
            "report_pos_error_m": s1_rep_pos_err if math.isfinite(s1_rep_pos_err) else None,
            "breakpoint_az_deg": s1_breakpoint_az,
            "breakpoint_max_drift_deg": s1_breakpoint_max_drift_deg,
            "resume_az_deg": s1_resume_az,
            "breakpoint_resume_gap_deg": s1_resume_gap_deg if math.isfinite(s1_resume_gap_deg) else None,
            "verify_frame": s1_ver_idx,
            "verify_t_s": s1_ver["resolved_t_s"] if s1_ver else None,
            "verify_hold_s": s1_best_verify_hold_s,
            "is_target": s1_ver.get("is_target") if s1_ver else None,
        },
        "s2": {
            "search_sight_frame": s2_sight_frame,
            "report_frame": s2_rep_idx,
            "report_t_s": s2_rep["resolved_t_s"] if s2_rep else None,
            "reported_az_deg": s2_rep_az,
            "report_az_error_deg": s2_rep_az_err if math.isfinite(s2_rep_az_err) else None,
            "report_pos_error_m": s2_rep_pos_err if math.isfinite(s2_rep_pos_err) else None,
            "vacated_frame": s2_vacated_idx,
            "arc_past_s2_deg": arc_past_s2,
            "verify_frame": s2_ver_idx,
            "verify_t_s": s2_ver["resolved_t_s"] if s2_ver else None,
            "verify_hold_s": s2_best_verify_hold_s,
            "is_target": s2_ver.get("is_target") if s2_ver else None,
            "confirmed_pos_ned_m": s2_confirmed_pos,
            "confirmed_pos_error_m": s2_confirmed_pos_err if math.isfinite(s2_confirmed_pos_err) else None,
        },
        "search_orbit": {
            "cum_orbit_deg": cum_orbit_deg,
            "covered_arc_deg": covered_arc_deg,
            "uncovered_gap_deg": uncovered_gap_deg,
            "uncovered_intervals_deg": uncovered_intervals,
            "max_reverse_deg": max_reverse_deg,
            "max_radius_error_m": max_orbit_r_err,
            "max_z_error_m": max_orbit_z_err,
        },
        "causal_guards": {
            "s1_causal_wait_ok": s1_causal_wait_ok,
            "s2_causal_wait_ok": s2_causal_wait_ok,
            "premature_rally_after_s1": premature_rally_after_s1,
            "premature_rally_before_s2_confirm": premature_rally_before_s2_confirm,
        },
        "rally_hold_s": rally_best_hold_s,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
    }


def load_trajectory(trajectory_path):
    raw = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and ("frames" in raw):
        return raw
    if isinstance(raw, list):
        return raw
    raise ValueError(f"Unsupported trajectory JSON structure in {trajectory_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Path to trajectory.json")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH, help="Path to task_spec.json")
    parser.add_argument("--out", type=Path, help="Optional path to write metrics.json")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    traj = load_trajectory(args.trajectory)
    result = evaluate(task, traj)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
