"""Role-agnostic, permutation-invariant observed-state evaluator for CoFly-S L3-4."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path=DEFAULT_SPEC_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def polar_from_target(target_2d, point_xy):
    dx = point_xy[0] - target_2d[0]
    dy = point_xy[1] - target_2d[1]
    return math.hypot(dx, dy), wrap_360(math.degrees(math.atan2(dy, dx)))


def inward_yaw_deg(target_2d, point_xy):
    return wrap(math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0])))


def ring_point_ned(target_2d, radius_m, az_deg, z_ned_m):
    rad = math.radians(az_deg)
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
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
        return [], 0.0
    clean.sort()
    merged = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-6:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged, sum(b - a for a, b in merged)


def _downwash_metrics(positions, drone_names, criteria):
    z_same = criteria["downwash_z_same_layer_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i in range(len(drone_names)):
        pa = positions[drone_names[i]]
        for j in range(i + 1, len(drone_names)):
            pb = positions[drone_names[j]]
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


def _pair_at_cottage_band(task, agents, members, cp_name):
    """Behavioral leapfrog check: pair is cohesive inside embankment corridor at cottage cp_name's Y band."""
    c = task["criteria"]
    cp = task["checkpoints"][cp_name]
    ground_z = float(task["frame"]["ground_z_ned_m"])
    target_y = float(cp["y_ned_m"])
    target_z = float(cp["z_ned_m"])
    x_min = float(c["patrol_x_min_m"])
    x_max = float(c["patrol_x_max_m"])
    y_tol = float(c.get("station_y_tol_m", 4.5))
    z_tol = float(c.get("station_z_band_m", 3.5))
    max_span = float(c.get("pair_max_span_m", 8.0))

    p0 = agents[members[0]]["position_world_ned_m"]
    p1 = agents[members[1]]["position_world_ned_m"]
    pair_span = math.dist(p0, p1)
    y_mean = 0.5 * (p0[1] + p1[1])
    max_y_err = max(abs(p0[1] - target_y), abs(p1[1] - target_y))
    max_z_err = max(abs(p0[2] - target_z), abs(p1[2] - target_z))
    in_corridor = all(
        x_min <= p[0] <= x_max and (ground_z - p[2]) >= c["min_agl_m"]
        for p in (p0, p1)
    )
    max_spd = max(math.hypot(*agents[m]["velocity_world_ned_mps"]) for m in members)

    on_station = in_corridor and max_y_err <= y_tol and max_z_err <= z_tol and pair_span <= max_span
    steady = on_station and max_spd <= c["max_hold_speed_mps"]
    anchored = (
        in_corridor
        and abs(y_mean - target_y) <= y_tol
        and max_z_err <= z_tol
        and pair_span <= max_span
        and max_spd <= c["max_hold_anchor_speed_mps"]
    )
    return {
        "on_station": on_station,
        "steady": steady,
        "anchored": anchored,
        "y_mean_m": y_mean,
        "max_y_error_m": max_y_err,
        "max_z_error_m": max_z_err,
        "pair_span_m": pair_span,
        "max_speed_mps": max_spd,
    }


def _pair_at_checkpoint(task, agents, members, lane_name, cp_name):
    """Evaluate whether any 2-drone pair is on a checkpoint's lane slots via optimal 1-to-1 slot matching."""
    c = task["criteria"]
    cp = task["checkpoints"][cp_name]
    slots = cp[f"{lane_name}_slots_ned_m"]
    expected_yaw = float(cp["yaw_deg"])

    p0 = agents[members[0]]["position_world_ned_m"]
    p1 = agents[members[1]]["position_world_ned_m"]
    d_direct = max(math.dist(p0, slots[0]), math.dist(p1, slots[1]))
    d_flipped = max(math.dist(p0, slots[1]), math.dist(p1, slots[0]))
    slot_map = (slots[0], slots[1]) if d_direct <= d_flipped else (slots[1], slots[0])

    max_pos_err = 0.0
    max_alt_err = 0.0
    max_yaw_err = 0.0
    max_spd = 0.0
    for m, slot in zip(members, slot_map):
        ag = agents[m]
        pos = ag["position_world_ned_m"]
        spd = math.hypot(*ag["velocity_world_ned_mps"])
        yaw = yaw_degrees(ag["quaternion_xyzw"])
        yaw_err = abs(wrap(yaw - expected_yaw))
        pos_err = math.dist(pos, slot)
        alt_err = abs(pos[2] - slot[2])
        max_pos_err = max(max_pos_err, pos_err)
        max_alt_err = max(max_alt_err, alt_err)
        max_yaw_err = max(max_yaw_err, yaw_err)
        max_spd = max(max_spd, spd)

    on_station = (
        max_pos_err <= c["station_pos_error_m"]
        and max_alt_err <= c["station_alt_error_m"]
        and max_yaw_err <= c["heading_error_deg"]
    )
    steady = on_station and max_spd <= c["max_hold_speed_mps"]
    anchored = (
        max_pos_err <= c["hold_anchor_pos_error_m"]
        and max_spd <= c["max_hold_anchor_speed_mps"]
    )
    overwatch_steady = (
        max_pos_err <= c["overwatch_hold_pos_error_m"]
        and max_yaw_err <= c["heading_error_deg"]
        and max_spd <= c["overwatch_hold_speed_mps"]
    )
    return {
        "on_station": on_station,
        "steady": steady,
        "anchored": anchored,
        "overwatch_steady": overwatch_steady,
        "max_pos_error_m": max_pos_err,
        "max_alt_error_m": max_alt_err,
        "max_heading_error_deg": max_yaw_err,
        "max_speed_mps": max_spd,
    }


def infer_initial_pairs_and_lanes(task, agents0):
    """Dynamically identify the two lateral pairs at south embankment staging P0."""
    drones = tuple(task.get("drones", NAMES))
    c = task["criteria"]
    cp0 = task["checkpoints"]["P0"]
    slots_a = cp0["LaneA_slots_ned_m"]
    slots_b = cp0["LaneB_slots_ned_m"]
    yaw0 = float(cp0["yaw_deg"])

    best = None
    for pair_a in itertools.combinations(drones, 2):
        pair_b = tuple(d for d in drones if d not in pair_a)
        err_a_dir = max(
            math.dist(agents0[pair_a[0]]["position_world_ned_m"], slots_a[0]),
            math.dist(agents0[pair_a[1]]["position_world_ned_m"], slots_a[1]),
        )
        err_a_swp = max(
            math.dist(agents0[pair_a[0]]["position_world_ned_m"], slots_a[1]),
            math.dist(agents0[pair_a[1]]["position_world_ned_m"], slots_a[0]),
        )
        err_b_dir = max(
            math.dist(agents0[pair_b[0]]["position_world_ned_m"], slots_b[0]),
            math.dist(agents0[pair_b[1]]["position_world_ned_m"], slots_b[1]),
        )
        err_b_swp = max(
            math.dist(agents0[pair_b[0]]["position_world_ned_m"], slots_b[1]),
            math.dist(agents0[pair_b[1]]["position_world_ned_m"], slots_b[0]),
        )
        score = max(min(err_a_dir, err_a_swp), min(err_b_dir, err_b_swp))
        if best is None or score < best["score"]:
            best = {"score": score, "LaneA": pair_a, "LaneB": pair_b}

    by_x = sorted(drones, key=lambda n: agents0[n]["position_world_ned_m"][0])
    pair_a = best["LaneA"]
    pair_b = best["LaneB"]
    max_start_err = best["score"]
    max_start_spd = max(math.hypot(*agents0[n]["velocity_world_ned_mps"]) for n in drones)
    max_start_yaw_err = max(abs(wrap(yaw_degrees(agents0[n]["quaternion_xyzw"]) - yaw0)) for n in drones)

    # Also allow behavioral lateral-pair staging near south embankment P0 if not pinned to exact slots
    if max_start_err > c["start_pos_error_m"]:
        pair_a = tuple(by_x[:2])
        pair_b = tuple(by_x[2:])
        band_a = _pair_at_cottage_band(task, agents0, pair_a, "P0")
        band_b = _pair_at_cottage_band(task, agents0, pair_b, "P0")
        x_gap = min(agents0[n]["position_world_ned_m"][0] for n in pair_b) - max(
            agents0[n]["position_world_ned_m"][0] for n in pair_a
        )
        start_ok = (
            band_a["steady"]
            and band_b["steady"]
            and x_gap >= c["min_lane_separation_m"]
            and max_start_spd <= c["max_start_speed_mps"]
        )
    else:
        start_ok = (
            max_start_err <= c["start_pos_error_m"]
            and max_start_spd <= c["max_start_speed_mps"]
            and max_start_yaw_err <= c["heading_error_deg"]
        )
    return {
        "LaneA": pair_a,
        "LaneB": pair_b,
        "pass": start_ok,
        "max_start_error_m": max_start_err,
        "max_speed_mps": max_start_spd,
        "max_heading_error_deg": max_start_yaw_err,
    }


def _in_rally_zone(task, pos_ned):
    rz = task["rally_zone"]
    xr = rz["x_ned_m_range"]
    yr = rz["y_ned_m_range"]
    zr = rz["alt_up_m_range"]
    alt_up = -pos_ned[2]
    return xr[0] <= pos_ned[0] <= xr[1] and yr[0] <= pos_ned[1] <= yr[1] and zr[0] <= alt_up <= zr[1]


def _rally_formation_ok(task, positions, drone_names, yaws=None):
    """Rotation/translation/permutation-invariant check for unified 4-drone line-abreast at Rally."""
    c = task["criteria"]
    pts = [positions[n] for n in drone_names]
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
        yaw_list = [float(yaws[n]) for n in drone_names]
        ref_yaw = yaw_list[0]
        if max(abs(wrap(y - ref_yaw)) for y in yaw_list) > float(c.get("rally_heading_align_deg", 25.0)):
            return False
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


def _permutation_invariant_rally_error(task, positions, drone_names):
    """Minimum max-error matching any permutation of the 4 drones onto rally_zone.slots_ned_m."""
    slots = task["rally_zone"]["slots_ned_m"]
    best_max_err = math.inf
    best_per_drone = {}
    for perm in itertools.permutations(range(len(drone_names))):
        errs = {drone_names[i]: math.dist(positions[drone_names[i]], slots[perm[i]]) for i in range(len(drone_names))}
        merr = max(errs.values())
        if merr < best_max_err:
            best_max_err = merr
            best_per_drone = errs
    return best_max_err, best_per_drone


def frame_metrics(task, agents, lane_pairs=None):
    """Compute per-frame role-agnostic metrics for 4 drones along PostSoviet_Village embankment."""
    c = task["criteria"]
    drones = tuple(task.get("drones", NAMES))
    if lane_pairs is None:
        roster = task.get("default_roster", {"PairA": list(drones[:2]), "PairB": list(drones[2:])})
        lane_pairs = {"LaneA": tuple(roster["PairA"]), "LaneB": tuple(roster["PairB"])}
    pair_a = tuple(lane_pairs["LaneA"])
    pair_b = tuple(lane_pairs["LaneB"])

    ground_z = float(task["frame"]["ground_z_ned_m"])
    positions = {n: agents[n]["position_world_ned_m"] for n in drones}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, drones, c)

    x_min = float(c["patrol_x_min_m"])
    x_max = float(c["patrol_x_max_m"])
    outlet_p1 = task["outlets"]["Outlet@P1"]
    o1_xy = outlet_p1["center_ned_m"][:2]
    o1_r = float(outlet_p1["orbit_radius_m"])
    o1_z = float(outlet_p1["orbit_z_ned_m"])
    rally_yaw = float(task["rally_zone"]["yaw_deg"])

    max_rally_err, per_drone_rally_err = _permutation_invariant_rally_error(task, positions, drones)

    per_agent = {}
    for n in drones:
        pos = positions[n]
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        assigned_lane = "LaneA" if n in pair_a else "LaneB"
        in_corridor = x_min <= pos[0] <= x_max
        agl = ground_z - pos[2]
        r_o1, az_o1 = polar_from_target(o1_xy, pos[:2])
        inward_err_o1 = abs(wrap(yaw - inward_yaw_deg(o1_xy, pos[:2])))

        cam = agents[n].get("camera")
        o1_in_frame = False
        if cam is not None:
            proj = projection(
                outlet_p1["look_at_ned_m"],
                cam["position_world_ned_m"],
                cam["quaternion_xyzw"],
                cam["hfov_deg"],
                cam["size_px"][0] / cam["size_px"][1],
            )
            o1_in_frame = bool(proj["in_frame"])

        per_agent[n] = {
            "assigned_lane": assigned_lane,
            "rally_error_m": per_drone_rally_err[n],
            "rally_heading_error_deg": abs(wrap(yaw - rally_yaw)),
            "in_rally_zone": _in_rally_zone(task, pos),
            "in_assigned_lane": in_corridor,
            "speed_mps": spd,
            "yaw_deg": yaw,
            "agl_m": agl,
            "outlet_p1_radius_m": r_o1,
            "outlet_p1_radius_err_m": abs(r_o1 - o1_r),
            "outlet_p1_az_deg": az_o1,
            "outlet_p1_z_err_m": abs(pos[2] - o1_z),
            "outlet_p1_inward_err_deg": inward_err_o1,
            "outlet_p1_in_frame": o1_in_frame,
        }

    cp_status = {}
    band_status = {}
    for lane_name, members in (("LaneA", pair_a), ("LaneB", pair_b)):
        for cp_name in ("P0", "P1", "P2", "P3", "P4"):
            cp_status[f"{lane_name}@{cp_name}"] = _pair_at_checkpoint(task, agents, members, lane_name, cp_name)
            band_status[f"{lane_name}@{cp_name}"] = _pair_at_cottage_band(task, agents, members, cp_name)

    y_a = 0.5 * sum(positions[n][1] for n in pair_a)
    y_b = 0.5 * sum(positions[n][1] for n in pair_b)
    x_a_vals = [positions[n][0] for n in pair_a]
    x_b_vals = [positions[n][0] for n in pair_b]
    lane_gap_m = max(min(x_b_vals) - max(x_a_vals), min(x_a_vals) - max(x_b_vals))
    pair_a_span = math.dist(positions[pair_a[0]], positions[pair_a[1]])
    pair_b_span = math.dist(positions[pair_b[0]], positions[pair_b[1]])
    max_span = float(c.get("pair_max_span_m", 8.0))
    lanes_ok = (
        all(per_agent[n]["in_assigned_lane"] for n in drones)
        and pair_a_span <= max_span
        and pair_b_span <= max_span
    )

    margin = float(c["lead_margin_m"])
    if y_a > y_b + margin:
        leader_lane = "LaneA"
    elif y_b > y_a + margin:
        leader_lane = "LaneB"
    else:
        leader_lane = None

    yaws_map = {n: per_agent[n]["yaw_deg"] for n in drones}
    rally_ok = (
        all(per_agent[n]["in_rally_zone"] for n in drones)
        and _rally_formation_ok(task, positions, drones, yaws=yaws_map)
    )
    rally_steady = rally_ok and all(per_agent[n]["speed_mps"] <= c["max_hold_speed_mps"] for n in drones)

    return {
        "agents": per_agent,
        "checkpoints": cp_status,
        "cottage_bands": band_status,
        "lane_y_mean_m": {"LaneA": y_a, "LaneB": y_b},
        "lane_gap_m": lane_gap_m,
        "lanes_ok": lanes_ok,
        "leader_lane": leader_lane,
        "rally_ok": rally_ok,
        "rally_steady": rally_steady,
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "max_rally_error_m": max_rally_err,
        "min_agl_m": min(m["agl_m"] for m in per_agent.values()),
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def _extract_event_members(ev, keys_members):
    for k in keys_members:
        val = ev.get(k)
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return {str(x) for x in val}
    return None


def _validate_interrupt_event(ev, step2_settled_t_s, step3_entry_t_s, expected_overwatch_pair, expected_mobile_pair):
    if not isinstance(ev, dict):
        return False, "invalid_event_dict"
    t_cmd = ev.get("t_s")
    if t_cmd is None or not math.isfinite(float(t_cmd)):
        return False, "missing_t_s"
    t_cmd = float(t_cmd)
    if step2_settled_t_s is None or t_cmd < step2_settled_t_s - 1e-6:
        return False, "interrupt_before_p2_settled"
    if step3_entry_t_s is not None and t_cmd >= step3_entry_t_s - 1e-6:
        return False, "interrupt_after_p3_started"

    # Optional fields: validate only if reported (drop mandatory 10-field JSON bureaucracy).
    ow_members = _extract_event_members(ev, ("selected_overwatch_members", "overwatch_members"))
    if ow_members is not None and ow_members != set(expected_overwatch_pair):
        return False, f"wrong_overwatch_members:{sorted(ow_members)}"
    mob_members = _extract_event_members(ev, ("selected_mobile_members", "mobile_members"))
    if mob_members is not None and mob_members != set(expected_mobile_pair):
        return False, f"wrong_mobile_members:{sorted(mob_members)}"
    if "selected_outlet" in ev and ev.get("selected_outlet") != "Outlet@P1":
        return False, f"wrong_outlet_selected:{ev.get('selected_outlet')}"
    if "resume_waypoint" in ev and ev.get("resume_waypoint") != "P3":
        return False, f"wrong_resume_waypoint:{ev.get('resume_waypoint')}"

    prog = ev.get("progress_at_cmd")
    if isinstance(prog, dict):
        if "active_front_checkpoint" in prog and prog.get("active_front_checkpoint") != "P2":
            return False, f"progress_wrong_front_checkpoint:{prog.get('active_front_checkpoint')}"
        if "last_passed_outlet" in prog and prog.get("last_passed_outlet") != "Outlet@P1":
            return False, f"progress_wrong_last_passed_outlet:{prog.get('last_passed_outlet')}"
        if "first_uncompleted_waypoint" in prog and prog.get("first_uncompleted_waypoint") != "P3":
            return False, f"progress_wrong_first_uncompleted:{prog.get('first_uncompleted_waypoint')}"
        if "completed_checkpoints" in prog:
            completed = prog.get("completed_checkpoints")
            if not isinstance(completed, list) or set(completed) != {"P1", "P2"}:
                return False, f"progress_wrong_completed_checkpoints:{completed}"
    return True, "ok"


def _collect_logged_events(frames, interrupt_events):
    logged = list(interrupt_events) if interrupt_events else []
    seen = {(ev.get("frame"), ev.get("t_s")) for ev in logged if isinstance(ev, dict)}
    for idx, f in enumerate(frames):
        ev = f.get("interrupt_event")
        if isinstance(ev, dict):
            key = (ev.get("frame", idx), ev.get("t_s"))
            if key not in seen:
                seen.add(key)
                logged.append(ev)
    return logged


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


def evaluate(
    task, frames, interrupt_events=None, *,
    eval_mode: str = "replay", require_explicit_events: bool = False,
) -> dict:
    if "native_patrol" in task:
        sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
        from native_patrol import evaluate as evaluate_native_patrol

        return evaluate_native_patrol(task, frames)
    if not _finite_input((frames, interrupt_events)):
        return {"success": False, "reason": "non_finite_input"}
    if isinstance(frames, dict):
        if interrupt_events is None:
            interrupt_events = frames.get("interrupt_events")
        frames = frames.get("frames", [])
    try:
        result = _score(task, frames, interrupt_events=interrupt_events)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
        return {"success": False, "reason": "invalid_trajectory", "detail": str(error)}
    evidence = {
        "interrupt": result.get("interrupt_validation") == "ok",
    }
    grounded = all(evidence.values())
    result["event_grounded"] = grounded
    result["event_grounding"] = evidence
    result["inference_mode"] = "explicit" if grounded else ("mixed" if any(evidence.values()) else "trajectory")
    strict = eval_mode == "strict" or task.get("eval_mode") == "strict"
    if (strict or require_explicit_events or task.get("require_explicit_events")) and not grounded:
        result.update(success=False, reason="missing_runtime_event", inference_mode="disabled")
        result["missing_runtime_events"] = [key for key, present in evidence.items() if not present]
        result.setdefault("checks", {})["runtime_events_grounded"] = False
    return _measured_metrics(result)


def _score(task, frames, interrupt_events=None):
    """Score synchronized 4-drone telemetry strictly and role-agnostically against CoFly-S L3-4."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    drones = tuple(task.get("drones", NAMES))
    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_agl = math.inf
    collisions = set()
    path_length = dict.fromkeys(drones, 0.0)
    last_pos = {}

    if set(frames[0]["agents"]) != set(drones):
        raise ValueError(f"Every synchronized sample requires {drones}")
    init_info = infer_initial_pairs_and_lanes(task, frames[0]["agents"])
    lane_pairs = {"LaneA": init_info["LaneA"], "LaneB": init_info["LaneB"]}

    milestones = {}
    start_metrics = {
        "pass": init_info["pass"],
        "max_start_error_m": init_info["max_start_error_m"],
        "max_speed_mps": init_info["max_speed_mps"],
        "max_heading_error_deg": init_info["max_heading_error_deg"],
        "inferred_lanes": {k: list(v) for k, v in lane_pairs.items()},
    }
    if init_info["pass"]:
        milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

    logged_events = _collect_logged_events(frames, interrupt_events)
    cmd_t_s = logged_events[0].get("t_s") if logged_events else None
    cmd_t_s = float(cmd_t_s) if cmd_t_s is not None and math.isfinite(float(cmd_t_s)) else None

    # Dynamically discovered role lanes after Step 1 / Step 2
    first_mover_lane = None   # Advances to P1, then later orbits Outlet@P1 and resumes P3
    second_mover_lane = None  # Holds P0 during Step 1, overtakes to P2, holds Overwatch, then advances to P4

    step1_cur_lane = None
    step1_cur_start_ns = None
    step1_best_hold_s = 0.0
    step1_settled_ns = None
    step1_settled_t_s = None
    premature_step2_violation = False

    step2_cur_start_ns = None
    step2_best_hold_s = 0.0
    step2_settled_ns = None
    step2_settled_t_s = None
    premature_depart_before_p2_violation = False

    # Overwatch / mobile dynamically verified from positions at cmd_t_s
    overwatch_lane_at_cmd = None
    mobile_lane_at_cmd = None

    o1 = task["outlets"]["Outlet@P1"]
    o1_xy = o1["center_ned_m"][:2]
    o1_z = float(o1["orbit_z_ned_m"])
    station_z = float(task["checkpoints"]["P1"]["z_ned_m"])

    prev_az_o1 = {}
    prev_r_o1 = {}
    cum_deg_o1 = {}
    max_ccw_o1 = {}
    max_cw_o1 = {}
    per_drone_ccw_o1 = {}
    per_drone_cw_o1 = {}
    max_rev_ccw_o1 = {}
    max_rev_cw_o1 = {}
    ow_anchor_pos = {}
    mob_anchor_x = None
    max_orbit_radius_err = 0.0
    max_orbit_z_err = 0.0
    max_orbit_heading_err_deg = 0.0
    min_outlet_center_dist_m = math.inf
    orbit_frames = 0
    orbit_in_frame_frames = 0
    orbit_arc_done_t_s = None
    orbit_started = False
    interrupt_done_t_s = None
    interrupt_done_ns = None

    overwatch_interrupt_frames = 0
    overwatch_stable_frames = 0
    overwatch_max_drift_m = 0.0
    overwatch_max_speed_mps = 0.0
    overwatch_max_heading_err_deg = 0.0

    step3_entry_t_s = None
    step3_cur_start_ns = None
    step3_best_hold_s = 0.0
    step3_settled_ns = None
    step3_settled_t_s = None
    premature_step4_violation = False
    unnecessary_redo_violation = False
    post_interrupt_p1_hold_ns = None
    post_interrupt_p1_hold_max_s = 0.0

    step4_cur_start_ns = None
    step4_best_hold_s = 0.0
    step4_settled_ns = None
    step4_settled_t_s = None
    premature_rally_violation = False

    rally_cur_start_ns = None
    rally_best_hold_s = 0.0
    rally_last_start_ns = None

    leader_seq = []
    min_leapfrog_lane_gap_m = math.inf
    min_overtake_lane_gap_m = math.inf
    leapfrog_lanes_ok = True
    overtake_unsafe = False
    final_metrics = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(drones):
            raise ValueError(f"Every synchronized sample requires {drones}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        for name in drones:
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

        fm = frame_metrics(task, agents, lane_pairs=lane_pairs)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_agl = min(min_agl, fm["min_agl_m"])
        t_s = (stamp - first_ns) / 1e9

        cps = fm["checkpoints"]
        bands = fm["cottage_bands"]
        if mobile_lane_at_cmd is not None and bands[f"{mobile_lane_at_cmd}@P3"]["on_station"] and step3_entry_t_s is None:
            step3_entry_t_s = t_s

        # Lane discipline during leapfrog transits (outside interrupt orbit window & before Step 4 settles)
        in_interrupt_window = cmd_t_s is not None and t_s >= cmd_t_s - 1e-6 and interrupt_done_ns is None
        if step4_settled_ns is None and not in_interrupt_window:
            min_leapfrog_lane_gap_m = min(min_leapfrog_lane_gap_m, fm["lane_gap_m"])
            if not fm["lanes_ok"]:
                leapfrog_lanes_ok = False
            y_diff = abs(fm["lane_y_mean_m"]["LaneA"] - fm["lane_y_mean_m"]["LaneB"])
            if y_diff <= c["overtake_window_y_m"] and step1_settled_ns is not None:
                min_overtake_lane_gap_m = min(min_overtake_lane_gap_m, fm["lane_gap_m"])
                if (
                    fm["lane_gap_m"] < c["min_lane_separation_m"]
                    or fm["min_pair_m"] < c["min_separation_m"]
                    or fm["downwash_violations"] > 0
                ):
                    overtake_unsafe = True

        if fm["leader_lane"] is not None:
            if not leader_seq or leader_seq[-1] != fm["leader_lane"]:
                leader_seq.append(fm["leader_lane"])

        # Step 1: Either pair advances from P0 to P1 while the other holds anchored at P0
        if "initial_staging" in milestones and step1_settled_ns is None:
            a_at_p0 = bands["LaneA@P0"]["anchored"]
            b_at_p0 = bands["LaneB@P0"]["anchored"]
            if not a_at_p0 and not b_at_p0:
                premature_step2_violation = True
            cand_lane = None
            if bands["LaneA@P1"]["steady"] and b_at_p0:
                cand_lane = "LaneA"
            elif bands["LaneB@P1"]["steady"] and a_at_p0:
                cand_lane = "LaneB"

            if cand_lane is not None:
                if step1_cur_lane != cand_lane:
                    step1_cur_lane = cand_lane
                    step1_cur_start_ns = stamp
                dur = (stamp - step1_cur_start_ns) / 1e9
                step1_best_hold_s = max(step1_best_hold_s, dur)
                if dur >= c["step1_hold_s"]:
                    step1_settled_ns = stamp
                    step1_settled_t_s = t_s
                    first_mover_lane = cand_lane
                    second_mover_lane = "LaneB" if cand_lane == "LaneA" else "LaneA"
            else:
                step1_cur_lane = None
                step1_cur_start_ns = None

        # Step 2: Second pair overtakes along embankment to P2 while first_mover holds P1
        elif step1_settled_ns is not None and step2_settled_ns is None:
            if not bands[f"{first_mover_lane}@P1"]["anchored"]:
                premature_depart_before_p2_violation = True
            if bands[f"{second_mover_lane}@P2"]["steady"]:
                if step2_cur_start_ns is None:
                    step2_cur_start_ns = stamp
                dur = (stamp - step2_cur_start_ns) / 1e9
                step2_best_hold_s = max(step2_best_hold_s, dur)
                if dur >= c["step2_hold_s"]:
                    step2_settled_ns = stamp
                    step2_settled_t_s = t_s
                    milestones["initial_leapfrog_p1_p2_settled"] = {
                        "frame": index,
                        "t_s": t_s,
                        "step1_settled_t_s": step1_settled_t_s,
                        "first_mover_lane": first_mover_lane,
                        "second_mover_lane": second_mover_lane,
                    }
            else:
                step2_cur_start_ns = None

        # Interrupt phase: determine overwatch vs mobile directly from positions at t_cmd
        elif step2_settled_ns is not None and interrupt_done_ns is None:
            if cmd_t_s is None and not logged_events:
                rear_lane = "LaneB" if fm["lane_y_mean_m"]["LaneA"] >= fm["lane_y_mean_m"]["LaneB"] else "LaneA"
                if any(
                    math.hypot(agents[n]["position_world_ned_m"][0] - o1_xy[0], agents[n]["position_world_ned_m"][1] - o1_xy[1]) <= 15.0
                    for n in lane_pairs[rear_lane]
                ):
                    cmd_t_s = t_s
            if cmd_t_s is not None and t_s >= cmd_t_s - 1e-6:
                if overwatch_lane_at_cmd is None:
                    y_a = fm["lane_y_mean_m"]["LaneA"]
                    y_b = fm["lane_y_mean_m"]["LaneB"]
                    overwatch_lane_at_cmd = "LaneA" if y_a >= y_b else "LaneB"
                    mobile_lane_at_cmd = "LaneB" if overwatch_lane_at_cmd == "LaneA" else "LaneA"
                    ow_pair = lane_pairs[overwatch_lane_at_cmd]
                    mob_pair = lane_pairs[mobile_lane_at_cmd]
                    ow_anchor_pos = {n: list(agents[n]["position_world_ned_m"]) for n in ow_pair}
                    mob_anchor_x = 0.5 * sum(agents[n]["position_world_ned_m"][0] for n in mob_pair)
                    cum_deg_o1 = dict.fromkeys(mob_pair, 0.0)
                    max_ccw_o1 = dict.fromkeys(mob_pair, 0.0)
                    max_cw_o1 = dict.fromkeys(mob_pair, 0.0)
                    per_drone_ccw_o1 = {n: [] for n in mob_pair}
                    per_drone_cw_o1 = {n: [] for n in mob_pair}
                    max_rev_ccw_o1 = dict.fromkeys(mob_pair, 0.0)
                    max_rev_cw_o1 = dict.fromkeys(mob_pair, 0.0)

                ow_pair = lane_pairs[overwatch_lane_at_cmd]
                mob_pair = lane_pairs[mobile_lane_at_cmd]

                overwatch_interrupt_frames += 1
                ow_drift = max(math.dist(agents[n]["position_world_ned_m"], ow_anchor_pos[n]) for n in ow_pair)
                ow_spd = max(fm["agents"][n]["speed_mps"] for n in ow_pair)
                ow_hdg_err = max(cps[f"{overwatch_lane_at_cmd}@P2"]["max_heading_error_deg"], 0.0)
                overwatch_max_drift_m = max(overwatch_max_drift_m, ow_drift)
                overwatch_max_speed_mps = max(overwatch_max_speed_mps, ow_spd)
                overwatch_max_heading_err_deg = max(overwatch_max_heading_err_deg, ow_hdg_err)
                if (
                    ow_drift <= c["overwatch_hold_pos_error_m"]
                    and ow_spd <= c["overwatch_hold_speed_mps"]
                    and bands[f"{overwatch_lane_at_cmd}@P2"]["on_station"]
                ):
                    overwatch_stable_frames += 1

                all_on_ring = True
                all_facing_inward = True
                r_min = float(c.get("orbit_min_radius_m", 4.3))
                r_max = float(c.get("orbit_max_radius_m", 11.0))
                z_band = float(c.get("orbit_z_band_m", 3.5))
                cur_r = {}
                for n in mob_pair:
                    am = fm["agents"][n]
                    pos = agents[n]["position_world_ned_m"]
                    d_o1 = math.hypot(pos[0] - o1_xy[0], pos[1] - o1_xy[1])
                    cur_r[n] = d_o1
                    min_outlet_center_dist_m = min(min_outlet_center_dist_m, d_o1)
                    on_ring = r_min <= am["outlet_p1_radius_m"] <= r_max and am["outlet_p1_z_err_m"] <= z_band
                    all_on_ring &= on_ring
                    all_facing_inward &= (
                        am["outlet_p1_inward_err_deg"] <= c["orbit_heading_error_deg"]
                        or am["outlet_p1_in_frame"]
                    )

                # Wait until radial inbound approach settles (|dr/dt| <= 1.2 m/s) before starting orbit arc tracking
                dt_prev = max(1e-3, (stamp - prev_ns) / 1e9) if index > 0 else 0.1
                radial_settled = all(
                    n in prev_r_o1 and abs(cur_r[n] - prev_r_o1[n]) / dt_prev <= 1.2
                    for n in mob_pair
                )
                prev_r_o1.update(cur_r)

                if not orbit_started and all_on_ring and all_facing_inward and radial_settled:
                    orbit_started = True

                if orbit_started and all_on_ring and orbit_arc_done_t_s is None:
                    orbit_frames += 1
                    if all(fm["agents"][n]["outlet_p1_in_frame"] for n in mob_pair):
                        orbit_in_frame_frames += 1
                    for n in mob_pair:
                        am = fm["agents"][n]
                        max_orbit_radius_err = max(max_orbit_radius_err, am["outlet_p1_radius_err_m"])
                        max_orbit_z_err = max(max_orbit_z_err, am["outlet_p1_z_err_m"])
                        max_orbit_heading_err_deg = max(max_orbit_heading_err_deg, am["outlet_p1_inward_err_deg"])
                        az = am["outlet_p1_az_deg"]
                        if n in prev_az_o1:
                            daz = wrap(az - prev_az_o1[n])
                            cum_deg_o1[n] += daz
                            if daz > 0.0:
                                add_arc_interval(per_drone_ccw_o1[n], prev_az_o1[n], daz)
                            elif daz < 0.0:
                                add_arc_interval(per_drone_cw_o1[n], prev_az_o1[n], daz)
                            max_ccw_o1[n] = max(max_ccw_o1[n], cum_deg_o1[n])
                            max_cw_o1[n] = max(max_cw_o1[n], -cum_deg_o1[n])
                            max_rev_ccw_o1[n] = max(max_rev_ccw_o1[n], max_ccw_o1[n] - cum_deg_o1[n])
                            max_rev_cw_o1[n] = max(max_rev_cw_o1[n], max_cw_o1[n] + cum_deg_o1[n])
                        prev_az_o1[n] = az

                if orbit_arc_done_t_s is None and mob_pair:
                    ccw_arcs = [merge_circle_intervals(per_drone_ccw_o1[n])[1] for n in mob_pair]
                    cw_arcs = [merge_circle_intervals(per_drone_cw_o1[n])[1] for n in mob_pair]
                    ccw_done = min(ccw_arcs) >= c["min_orbit_arc_deg"] and min(max_ccw_o1.values()) >= c["min_orbit_arc_deg"]
                    cw_done = min(cw_arcs) >= c["min_orbit_arc_deg"] and min(max_cw_o1.values()) >= c["min_orbit_arc_deg"]
                    if ccw_done or cw_done:
                        orbit_arc_done_t_s = t_s

                if orbit_arc_done_t_s is not None:
                    mob_x_mean = 0.5 * sum(agents[n]["position_world_ned_m"][0] for n in mob_pair)
                    returned_to_lane = (
                        (mob_anchor_x is None or abs(mob_x_mean - mob_anchor_x) <= 2.5)
                        and all(
                            fm["agents"][n]["in_assigned_lane"]
                            and fm["agents"][n]["agl_m"] >= c["min_agl_m"]
                            and abs(agents[n]["velocity_world_ned_mps"][0]) <= 0.85
                            and task["checkpoints"]["P1"]["y_ned_m"] - 3.5
                            <= agents[n]["position_world_ned_m"][1]
                            <= task["checkpoints"]["P3"]["y_ned_m"] - 3.5
                            for n in mob_pair
                        )
                    )
                    if returned_to_lane:
                        interrupt_done_t_s = t_s
                        interrupt_done_ns = stamp
                        milestones["interrupt_orbit_outlet_p1_completed"] = {
                            "frame": index,
                            "t_s": t_s,
                            "orbit_arc_done_t_s": orbit_arc_done_t_s,
                            "elapsed_since_cmd_s": t_s - cmd_t_s,
                            "overwatch_members": list(ow_pair),
                            "mobile_members": list(mob_pair),
                        }

        # Step 3: Mobile pair resumes directly from first uncompleted cottage P3 while overwatch holds P2
        elif interrupt_done_ns is not None and step3_settled_ns is None:
            if not bands[f"{overwatch_lane_at_cmd}@P2"]["anchored"]:
                premature_step4_violation = True
            if fm["lane_y_mean_m"][mobile_lane_at_cmd] < task["checkpoints"]["P1"]["y_ned_m"] - 3.0:
                unnecessary_redo_violation = True
            if bands[f"{mobile_lane_at_cmd}@P1"]["steady"]:
                if post_interrupt_p1_hold_ns is None:
                    post_interrupt_p1_hold_ns = stamp
                dur_p1 = (stamp - post_interrupt_p1_hold_ns) / 1e9
                post_interrupt_p1_hold_max_s = max(post_interrupt_p1_hold_max_s, dur_p1)
                if dur_p1 >= 1.5:
                    unnecessary_redo_violation = True
            else:
                post_interrupt_p1_hold_ns = None

            if bands[f"{mobile_lane_at_cmd}@P3"]["steady"]:
                if step3_cur_start_ns is None:
                    step3_cur_start_ns = stamp
                dur = (stamp - step3_cur_start_ns) / 1e9
                step3_best_hold_s = max(step3_best_hold_s, dur)
                if dur >= c["step3_hold_s"]:
                    step3_settled_ns = stamp
                    step3_settled_t_s = t_s
            else:
                step3_cur_start_ns = None

        # Step 4: Overwatch pair advances to P4 while mobile pair holds P3
        elif step3_settled_ns is not None and step4_settled_ns is None:
            if not bands[f"{mobile_lane_at_cmd}@P3"]["anchored"]:
                premature_rally_violation = True
            if bands[f"{overwatch_lane_at_cmd}@P4"]["steady"]:
                if step4_cur_start_ns is None:
                    step4_cur_start_ns = stamp
                dur = (stamp - step4_cur_start_ns) / 1e9
                step4_best_hold_s = max(step4_best_hold_s, dur)
                if dur >= c["step4_hold_s"]:
                    step4_settled_ns = stamp
                    step4_settled_t_s = t_s
                    milestones["resume_patrol_p3_p4_settled"] = {
                        "frame": index,
                        "t_s": t_s,
                        "step3_settled_t_s": step3_settled_t_s,
                    }
            else:
                step4_cur_start_ns = None

        # Step 5: Permutation-invariant 4-drone unified rally hold
        elif step4_settled_ns is not None:
            if fm["rally_steady"]:
                if rally_cur_start_ns is None:
                    rally_cur_start_ns = stamp
                if rally_last_start_ns is None:
                    rally_last_start_ns = stamp
                dur = (stamp - rally_cur_start_ns) / 1e9
                rally_best_hold_s = max(rally_best_hold_s, dur)
                if "rally_rendezvous_hold" not in milestones and dur >= c["rally_hold_s"]:
                    milestones["rally_rendezvous_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "hold_s": dur,
                        "max_rally_error_m": fm["max_rally_error_m"],
                    }
            else:
                rally_cur_start_ns = None
                rally_last_start_ns = None

        final_metrics = fm
        prev_ns = stamp

    terminal_rally_hold_s = (prev_ns - rally_last_start_ns) / 1e9 if rally_last_start_ns is not None else 0.0
    ordered_ok = list(milestones) == list(task["milestone_order"])
    role_swaps = max(0, len(leader_seq) - 1)

    expected_ow_pair = lane_pairs[overwatch_lane_at_cmd] if overwatch_lane_at_cmd else ()
    expected_mob_pair = lane_pairs[mobile_lane_at_cmd] if mobile_lane_at_cmd else ()

    event_valid = False
    event_reason = "no_interrupt_event"
    if logged_events and overwatch_lane_at_cmd is not None:
        ok, msg = _validate_interrupt_event(
            logged_events[0],
            step2_settled_t_s,
            step3_entry_t_s,
            expected_ow_pair,
            expected_mob_pair,
        )
        event_valid = ok
        event_reason = msg
    elif not logged_events and overwatch_lane_at_cmd is not None and cmd_t_s is not None:
        event_valid = True
        event_reason = "inferred_from_trajectory"

    ccw_arcs_o1 = {
        n: merge_circle_intervals(per_drone_ccw_o1[n])[1]
        for n in expected_mob_pair
    }
    cw_arcs_o1 = {
        n: merge_circle_intervals(per_drone_cw_o1[n])[1]
        for n in expected_mob_pair
    }
    use_ccw = (sum(cum_deg_o1.values()) if cum_deg_o1 else 0.0) >= 0.0
    drone_arcs_o1 = ccw_arcs_o1 if use_ccw else cw_arcs_o1
    max_reverse_deg_o1 = (
        max(max_rev_ccw_o1.values(), default=0.0)
        if use_ccw
        else max(max_rev_cw_o1.values(), default=0.0)
    )
    min_orbit_arc_deg = min(drone_arcs_o1.values()) if drone_arcs_o1 else 0.0
    overwatch_stable_fraction = (
        overwatch_stable_frames / overwatch_interrupt_frames if overwatch_interrupt_frames > 0 else 0.0
    )
    orbit_in_frame_fraction = orbit_in_frame_frames / orbit_frames if orbit_frames > 0 else 0.0
    interrupt_elapsed_s = (
        interrupt_done_t_s - cmd_t_s if (interrupt_done_t_s is not None and cmd_t_s is not None) else math.inf
    )

    no_premature_advance = not (
        premature_step2_violation
        or premature_depart_before_p2_violation
        or premature_step4_violation
        or premature_rally_violation
    )

    checks = {
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "step1_first_pair_at_p1_settled": step1_settled_ns is not None and step1_best_hold_s >= c["step1_hold_s"],
        "step2_second_pair_overtake_p2_settled": step2_settled_ns is not None and step2_best_hold_s >= c["step2_hold_s"],
        "interrupt_event_progress_valid": event_valid,
        "overwatch_uninterrupted_during_interrupt": (
            overwatch_interrupt_frames > 0
            and overwatch_stable_fraction == 1.0
            and overwatch_max_drift_m <= c["overwatch_hold_pos_error_m"]
            and overwatch_max_speed_mps <= c["overwatch_hold_speed_mps"]
        ),
        "interrupt_orbit_outlet_p1_complete": (
            interrupt_done_ns is not None
            and min_orbit_arc_deg >= c["min_orbit_arc_deg"]
            and max_reverse_deg_o1 <= c["max_reverse_angle_deg"]
            and min_outlet_center_dist_m >= c["min_outlet_center_dist_m"]
        ),
        "interrupt_within_time_limit": interrupt_elapsed_s <= c["interrupt_time_limit_s"],
        "step3_resume_p3_no_skip_no_redo": (
            step3_settled_ns is not None
            and step3_best_hold_s >= c["step3_hold_s"]
            and not unnecessary_redo_violation
        ),
        "step4_overwatch_overtake_p4_settled": step4_settled_ns is not None and step4_best_hold_s >= c["step4_hold_s"],
        "no_premature_advance": no_premature_advance,
        "three_role_swaps_completed": role_swaps >= c["min_role_swaps"],
        "adjacent_lane_overtaking_safe": (
            leapfrog_lanes_ok
            and (not math.isfinite(min_overtake_lane_gap_m) or min_overtake_lane_gap_m >= c["min_lane_separation_m"])
            and not overtake_unsafe
        ),
        "ordered_milestones_reached": ordered_ok,
        "rally_rendezvous_hold": (
            step4_settled_ns is not None
            and rally_best_hold_s >= c["rally_hold_s"]
            and bool(final_metrics and final_metrics["rally_ok"])
        ),
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= c["min_separation_m"],
        "downwash_safety": dw_violations_total == 0,
        "min_agl_safety": min_agl >= c["min_agl_m"],
        "collision_free": not collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "inferred_lanes": {k: list(v) for k, v in lane_pairs.items()},
        "first_mover_lane": first_mover_lane,
        "second_mover_lane": second_mover_lane,
        "overwatch_lane_at_cmd": overwatch_lane_at_cmd,
        "overwatch_members": list(expected_ow_pair),
        "mobile_lane_at_cmd": mobile_lane_at_cmd,
        "mobile_members": list(expected_mob_pair),
        "step1_hold_s": step1_best_hold_s,
        "step1_settled_t_s": step1_settled_t_s,
        "step2_hold_s": step2_best_hold_s,
        "step2_settled_t_s": step2_settled_t_s,
        "interrupt_events": logged_events,
        "interrupt_validation": event_reason,
        "cmd_t_s": cmd_t_s,
        "orbit_arc_done_t_s": orbit_arc_done_t_s,
        "interrupt_done_t_s": interrupt_done_t_s,
        "interrupt_elapsed_s": interrupt_elapsed_s if math.isfinite(interrupt_elapsed_s) else None,
        "overwatch_interrupt_frames": overwatch_interrupt_frames,
        "overwatch_stable_fraction": overwatch_stable_fraction,
        "overwatch_max_drift_m": overwatch_max_drift_m,
        "overwatch_max_speed_mps": overwatch_max_speed_mps,
        "overwatch_max_heading_error_deg": overwatch_max_heading_err_deg,
        "orbit_arcs_deg": drone_arcs_o1,
        "min_orbit_arc_deg": min_orbit_arc_deg,
        "max_reverse_angle_deg": max_reverse_deg_o1,
        "max_orbit_radius_error_m": max_orbit_radius_err,
        "max_orbit_z_error_m": max_orbit_z_err,
        "max_orbit_heading_error_deg": max_orbit_heading_err_deg,
        "min_outlet_center_dist_m": min_outlet_center_dist_m if math.isfinite(min_outlet_center_dist_m) else None,
        "orbit_in_frame_fraction": orbit_in_frame_fraction,
        "step3_hold_s": step3_best_hold_s,
        "step3_settled_t_s": step3_settled_t_s,
        "step4_hold_s": step4_best_hold_s,
        "step4_settled_t_s": step4_settled_t_s,
        "rally_hold_s": rally_best_hold_s,
        "terminal_rally_hold_s": terminal_rally_hold_s,
        "leader_sequence": leader_seq,
        "role_swaps": role_swaps,
        "premature_violations": {
            "step2_before_step1": premature_step2_violation,
            "depart_before_p2": premature_depart_before_p2_violation,
            "step4_before_step3": premature_step4_violation,
            "rally_before_step4": premature_rally_violation,
        },
        "unnecessary_redo_violation": unnecessary_redo_violation,
        "post_interrupt_p1_hold_max_s": post_interrupt_p1_hold_max_s,
        "leapfrog_lanes_ok": leapfrog_lanes_ok,
        "min_leapfrog_lane_gap_m": min_leapfrog_lane_gap_m,
        "min_overtake_lane_gap_m": min_overtake_lane_gap_m if math.isfinite(min_overtake_lane_gap_m) else None,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_agl_m": min_agl,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
    }


def load_trajectory(trajectory_path):
    raw = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "registered_actors_ned_m" in raw:
        return raw, None
    if isinstance(raw, dict) and "frames" in raw:
        return raw["frames"], raw.get("interrupt_events")
    if isinstance(raw, list):
        return raw, None
    raise ValueError(f"Unsupported trajectory JSON structure in {trajectory_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Path to trajectory.json")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH, help="Path to task_spec.json")
    parser.add_argument("--out", type=Path, help="Optional path to write metrics.json")
    parser.add_argument("--eval-mode", choices=("strict", "replay"), default="replay")
    parser.add_argument("--require-explicit-events", action="store_true")
    args = parser.parse_args()
    options = {"eval_mode": args.eval_mode, "require_explicit_events": args.require_explicit_events}

    task = load_task_spec(args.spec)
    frames, events = load_trajectory(args.trajectory)
    result = evaluate(task, frames, interrupt_events=events, **options)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
