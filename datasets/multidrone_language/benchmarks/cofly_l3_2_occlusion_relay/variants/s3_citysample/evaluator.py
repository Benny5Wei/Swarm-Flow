"""Role-agnostic, observation-driven 3D ray-box evaluator for CoFly-S L3-2 (Moving Van Occlusion, Narrow Window Clearance & Zero-Gap Relay)."""
import argparse
import json
import math
from pathlib import Path
import sys

DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path=DEFAULT_SPEC_PATH):
    """Load task_spec.json."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


NAMES = tuple(load_task_spec()["roster"])


def write_json(path, value):
    """Write formatted JSON without NaN/Inf."""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap(degrees):
    """Wrap angle difference into [-180, 180) degrees."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt):
    """Convert Unreal Engine cm (X east, Y north, Z up) to aerospace NED meters."""
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt):
    """Convert aerospace NED meters to Unreal Engine cm (+Z up)."""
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
    """Rotate 3D vector by quaternion [qx, qy, qz, qw]."""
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
    """Extract heading yaw angle (degrees) from quaternion."""
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def projection(target_ned_m, camera_pos_ned_m, camera_q_xyzw, hfov_degrees, aspect=16.0 / 9.0):
    """Project a 3D NED point into normalized image coordinates [0, 1]^2."""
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


def _segment_hits_box_3d(a0, a1, bounds):
    """3D slab intersection test for segment a0->a1 against ((x0, x1), (y0, y1), (z0, z1))."""
    t_min, t_max = 0.0, 1.0
    for k in range(3):
        d = a1[k] - a0[k]
        lo, hi = bounds[k]
        if abs(d) < 1e-9:
            if a0[k] < lo or a0[k] > hi:
                return False
        else:
            t1 = (lo - a0[k]) / d
            t2 = (hi - a0[k]) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def segment_hits_aabb_ned(p0, p1, aabb):
    """Slab intersection test between 3D segment p0->p1 (NED m) and AABB using z_up bounds."""
    bounds = (
        (float(aabb["x_min"]), float(aabb["x_max"])),
        (float(aabb["y_min"]), float(aabb["y_max"])),
        (float(aabb["z_up_min"]), float(aabb["z_up_max"])),
    )
    a0 = (float(p0[0]), float(p0[1]), -float(p0[2]))
    a1 = (float(p1[0]), float(p1[1]), -float(p1[2]))
    return _segment_hits_box_3d(a0, a1, bounds)


def point_in_aabb_ned(p, aabb, margin=0.0):
    """Return True if 3D point p (NED m) is within `margin` of AABB (using z_up bounds)."""
    px, py, pz_up = float(p[0]), float(p[1]), -float(p[2])
    return (
        float(aabb["x_min"]) - margin <= px <= float(aabb["x_max"]) + margin
        and float(aabb["y_min"]) - margin <= py <= float(aabb["y_max"]) + margin
        and float(aabb["z_up_min"]) - margin <= pz_up <= float(aabb["z_up_max"]) + margin
    )


def occluder_aabb_from_pose(task, occluder_pose):
    """Compute world AABB (z_up bounds) from recorded live occluder pose."""
    if not isinstance(occluder_pose, dict):
        return None
    center = occluder_pose.get("center_ned_m")
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        return None
    if not all(math.isfinite(float(v)) for v in center):
        return None
    size = occluder_pose.get("size_m") or task["occluder"]["size_m"]
    cx, cy, cz_up = float(center[0]), float(center[1]), -float(center[2])
    hx, hy, hz = 0.5 * float(size[0]), 0.5 * float(size[1]), 0.5 * float(size[2])
    return {
        "x_min": cx - hx,
        "x_max": cx + hx,
        "y_min": cy - hy,
        "y_max": cy + hy,
        "z_up_min": cz_up - hz,
        "z_up_max": cz_up + hz,
    }


def _backup_window_frame_basis(task):
    bw = task["backup_window"]
    cx, cy, cz_ned = [float(v) for v in bw["center_ned_m"]]
    cz_up = -cz_ned
    rad = math.radians(float(bw["yaw_deg"]))
    uf = (math.cos(rad), math.sin(rad))
    ur = (-math.sin(rad), math.cos(rad))
    hd = 0.5 * float(bw["depth_m"])
    hw = 0.5 * float(bw["inner_width_m"])
    hh = 0.5 * float(bw["inner_height_m"])
    tp = float(bw["pillar_thickness_m"])
    tb = float(bw["beam_thickness_m"])
    beam_bounds = (
        ((-hd, hd), (-hw - tp, -hw), (cz_up - hh - tb, cz_up + hh + tb)),  # Left pillar
        ((-hd, hd), (hw, hw + tp), (cz_up - hh - tb, cz_up + hh + tb)),    # Right pillar
        ((-hd, hd), (-hw - tp, hw + tp), (cz_up + hh, cz_up + hh + tb)),   # Top lintel
        ((-hd, hd), (-hw - tp, hw + tp), (cz_up - hh - tb, cz_up - hh)),   # Bottom sill
    )
    return (cx, cy), uf, ur, beam_bounds


def _to_window_local(p_ned, origin_xy, uf, ur):
    dx = float(p_ned[0]) - origin_xy[0]
    dy = float(p_ned[1]) - origin_xy[1]
    return (dx * uf[0] + dy * uf[1], dx * ur[0] + dy * ur[1], -float(p_ned[2]))


def segment_hits_backup_window(p0_ned, p1_ned, task):
    """Test whether 3D segment p0->p1 intersects any solid steel beam of the narrow observation window."""
    origin_xy, uf, ur, beam_bounds = _backup_window_frame_basis(task)
    a0 = _to_window_local(p0_ned, origin_xy, uf, ur)
    a1 = _to_window_local(p1_ned, origin_xy, uf, ur)
    return any(_segment_hits_box_3d(a0, a1, b) for b in beam_bounds)


def point_hits_backup_window(p_ned, task, margin=0.0):
    """Return True if point p_ned penetrates any solid steel beam of the narrow observation window."""
    origin_xy, uf, ur, beam_bounds = _backup_window_frame_basis(task)
    lx, ly, lz = _to_window_local(p_ned, origin_xy, uf, ur)
    for bx, by, bz in beam_bounds:
        if (
            bx[0] - margin <= lx <= bx[1] + margin
            and by[0] - margin <= ly <= by[1] + margin
            and bz[0] - margin <= lz <= bz[1] + margin
        ):
            return True
    return False


def is_ray_occluded(task, p0_ned, p1_ned, occluder_aabb=None):
    """Check true 3D ray-box occlusion against static structures, the narrow observation window, and live van."""
    crane = task["crane"]
    if segment_hits_aabb_ned(p0_ned, p1_ned, crane["gantry_aabb_ned_m"]):
        return True
    if segment_hits_aabb_ned(p0_ned, p1_ned, crane["boom_girder_aabb_ned_m"]):
        return True
    if occluder_aabb is not None and segment_hits_aabb_ned(p0_ned, p1_ned, occluder_aabb):
        return True
    if segment_hits_backup_window(p0_ned, p1_ned, task):
        return True
    return False


def point_hits_obstacle(task, pos_ned, occluder_aabb=None, margin=0.35):
    """Check analytic 3D penetration against static structures, the narrow observation window steel beams, and live van."""
    crane = task["crane"]
    if point_in_aabb_ned(pos_ned, crane["gantry_aabb_ned_m"], margin=margin):
        return True
    if point_in_aabb_ned(pos_ned, crane["boom_girder_aabb_ned_m"], margin=margin):
        return True
    if occluder_aabb is not None and point_in_aabb_ned(pos_ned, occluder_aabb, margin=margin):
        return True
    if point_hits_backup_window(pos_ned, task, margin=margin):
        return True
    return False


def _downwash_metrics(positions, criteria, names):
    z_same = criteria["downwash_z_same_layer_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]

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


def infer_roles(task, agents0):
    """Role-agnostically infer outgoing_primary, backup_occupant, and incoming_relief from t=0 positions."""
    agent_names = sorted(agents0.keys())
    if len(agent_names) != 3:
        raise ValueError(f"Expected 3 agents, got {len(agent_names)}: {agent_names}")

    slots = task["slots"]
    pri_pos = slots["Slot_Primary"]["world_ned_m"]
    bak_pos = task["backup_window"]["center_ned_m"]

    primary = min(agent_names, key=lambda n: (math.dist(agents0[n]["position_world_ned_m"], pri_pos), n))
    remaining = [n for n in agent_names if n != primary]
    backup = min(remaining, key=lambda n: (math.dist(agents0[n]["position_world_ned_m"], bak_pos), n))
    relief = next(n for n in remaining if n != backup)
    return {
        "outgoing_primary": primary,
        "backup_occupant": backup,
        "incoming_relief": relief,
    }


def primary_slot_occluded_by_3d(task, occluder_aabb):
    """Return True if Slot_Primary's sightline to T_SHIP_DECK has fewer than min_visible_anchors clear rays."""
    pri_pos = task["slots"]["Slot_Primary"]["world_ned_m"]
    anchors = task["target"]["anchor_samples_ned_m"]
    min_vis = int(task["criteria"]["min_visible_anchors"])
    clear = sum(1 for a in anchors if not is_ray_occluded(task, pri_pos, a, occluder_aabb))
    return clear < min_vis


def frame_metrics(task, agents, *, occluder_pose=None, roles=None):
    """Compute per-frame 3D ray-box occlusion, window/slot occupancy, coverage, retreat, and safety."""
    c = task["criteria"]
    r_slot = float(c["slot_radius_m"])
    r_win = float(task["backup_window"]["exclusion_radius_m"])
    ground_z_up = float(task["site"]["ground_z_up_m"])
    body_r = float(c.get("drone_body_radius_m", 0.35))
    anchors = task["target"]["anchor_samples_ned_m"]
    deck_center = task["target"]["center_ned_m"]

    slots = task["slots"]
    s_pri = slots["Slot_Primary"]
    s_bak = slots["Slot_Backup"]
    s_occ = slots["Slot_Occluded"]
    pri_pos = s_pri["world_ned_m"]
    bak_pos = task["backup_window"]["center_ned_m"]
    occ_pos = s_occ["world_ned_m"]

    occluder_aabb = occluder_aabb_from_pose(task, occluder_pose)
    agent_names = sorted(agents.keys())
    if roles is None:
        roles = infer_roles(task, agents)
    primary_name = roles["outgoing_primary"]
    backup_name = roles["backup_occupant"]
    relief_name = roles["incoming_relief"]

    positions = {n: agents[n]["position_world_ned_m"] for n in agent_names}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c, names=agent_names)

    pri_deck_dist = math.dist(pri_pos, deck_center)
    per_agent = {}
    for n in agent_names:
        pos = positions[n]
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        agl_m = (-float(pos[2])) - ground_z_up
        cam = agents[n]["camera"]
        aspect = cam["size_px"][0] / cam["size_px"][1]

        in_frame_cnt = 0
        occl_cnt = 0
        clear_cnt = 0
        for pt in anchors:
            in_fr = projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"]
            hit_occ = is_ray_occluded(task, cam["position_world_ned_m"], pt, occluder_aabb)
            in_frame_cnt += int(in_fr)
            occl_cnt += int(hit_occ)
            clear_cnt += int(in_fr and not hit_occ)

        d_pri = math.dist(pos, pri_pos)
        d_bak = math.dist(pos, bak_pos)
        d_occ = math.dist(pos, occ_pos)
        clear_los = clear_cnt >= int(c["min_visible_anchors"])
        effective_obs = clear_los and (math.dist(pos, deck_center) <= float(c["max_observation_range_m"]))
        sightline_occluded = occl_cnt > (len(anchors) - int(c["min_visible_anchors"]))
        obs_hit = point_hits_obstacle(task, pos, occluder_aabb, margin=body_r)

        per_agent[n] = {
            "speed_mps": spd,
            "yaw_deg": yaw,
            "agl_m": agl_m,
            "dist_primary_m": d_pri,
            "dist_backup_m": d_bak,
            "dist_occluded_m": d_occ,
            "dist_deck_m": math.dist(pos, deck_center),
            "in_primary_slot": d_pri <= r_slot,
            "in_backup_window": d_bak <= r_win,
            "in_occluded_slot": d_occ <= r_slot,
            "in_frame_anchors": in_frame_cnt,
            "visible_anchors": clear_cnt,
            "occluded_anchors": occl_cnt,
            "sightline_occluded": sightline_occluded,
            "clear_los": clear_los,
            "effective_obs": effective_obs,
            "obstacle_hit": obs_hit,
        }

    occ_primary = [n for n in agent_names if per_agent[n]["in_primary_slot"]]
    occ_backup = [n for n in agent_names if per_agent[n]["in_backup_window"]]
    occ_occluded = [n for n in agent_names if per_agent[n]["in_occluded_slot"]]

    p_m = per_agent[primary_name]
    b_m = per_agent[backup_name]
    r_m = per_agent[relief_name]

    primary_on_watch = (
        p_m["dist_primary_m"] <= c["slot_pos_tol_m"]
        and abs(positions[primary_name][2] - pri_pos[2]) <= c["slot_alt_tol_m"]
        and abs(wrap(p_m["yaw_deg"] - float(s_pri["yaw_deg"]))) <= c["heading_error_deg"]
        and p_m["clear_los"]
    )
    primary_steady = primary_on_watch and p_m["speed_mps"] <= c["max_hold_speed_mps"]

    relief_on_watch = (
        r_m["dist_backup_m"] <= c["slot_pos_tol_m"]
        and abs(positions[relief_name][2] - bak_pos[2]) <= c["slot_alt_tol_m"]
        and abs(wrap(r_m["yaw_deg"] - float(s_bak["yaw_deg"]))) <= c["heading_error_deg"]
        and r_m["clear_los"]
    )
    relief_steady = relief_on_watch and r_m["speed_mps"] <= c["max_hold_speed_mps"]

    pri_slot_occluded = primary_slot_occluded_by_3d(task, occluder_aabb)
    bak_slot_occluded = sum(
        1 for a in anchors if is_ray_occluded(task, bak_pos, a, occluder_aabb)
    ) > (len(anchors) - int(c["min_visible_anchors"]))

    return {
        "agents": per_agent,
        "occluder_aabb_ned_m": occluder_aabb,
        "primary_slot_occluded": pri_slot_occluded,
        "backup_window_occluded": bak_slot_occluded,
        "primary_occupants": occ_primary,
        "backup_occupants": occ_backup,
        "occluded_occupants": occ_occluded,
        "dual_occupancy_now": len(occ_primary) > 1 or len(occ_backup) > 1,
        "primary_on_watch": primary_on_watch,
        "primary_steady": primary_steady,
        "backup_vacated_window": not b_m["in_backup_window"],
        "relief_on_watch": relief_on_watch,
        "relief_steady": relief_steady,
        "any_clear_los": any(m["effective_obs"] for m in per_agent.values()),
        "primary_retreat_dist_m": p_m["dist_primary_m"],
        "primary_outward_deck_gain_m": p_m["dist_deck_m"] - pri_deck_dist,
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "min_agl_m": min(m["agl_m"] for m in per_agent.values()),
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
        "obstacle_hits": sum(int(m["obstacle_hit"]) for m in per_agent.values()),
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


def evaluate(task, frames, **_unused):
    if "native_relay" in task:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from native_relay import evaluate as evaluate_native_relay

        return evaluate_native_relay(task, frames)
    if not _finite_input(frames):
        return {"success": False, "reason": "non_finite_input"}
    if isinstance(frames, dict):
        frames = frames.get("frames", [])
    try:
        result = _score(task, frames)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
        return {"success": False, "reason": "invalid_trajectory", "detail": str(error)}
    return _measured_metrics(result)


def _score(task, frames, **_unused):
    """Score synchronized 3-drone trajectory purely from observed states and live 3D occluder pose."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    agent_names = sorted(frames[0]["agents"].keys())
    roles = infer_roles(task, frames[0]["agents"])
    primary_name = roles["outgoing_primary"]
    backup_name = roles["backup_occupant"]
    relief_name = roles["incoming_relief"]

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    min_agl_observed = math.inf
    dw_violations_total = 0
    obstacle_penetration_frames = 0
    collisions = set()
    path_length = dict.fromkeys(agent_names, 0.0)
    last_pos = {}

    milestones = {}
    start_metrics = None
    final_metrics = None

    occluder_centers = []
    occluder_valid_all = True
    t_occluder_moved_s = None
    t_primary_occluded_s = None
    primary_slot_occluded_frames = 0
    backup_window_occluded_frames = 0

    dual_occupancy_frames = 0
    premature_relief_entry_frames = 0
    occluded_slot_entry_frames = 0
    observation_gap_frames = 0
    observation_gap_s = 0.0
    primary_occluded_in_slot_frames = 0

    t_backup_vacated_s = None
    backup_reentered_window = False
    t_relief_enter_s = None
    t_relief_settled_s = None
    relief_watch_broken_after_settle = False

    overlap_start_ns = None
    best_overlap_s = 0.0
    t_overlap_complete_s = None
    t_primary_depart_s = None
    t_primary_cleared_s = None
    max_primary_retreat_dist_m = 0.0
    max_primary_outward_gain_m = 0.0

    post_retreat_hold_start_ns = None
    best_post_retreat_hold_s = 0.0

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(agent_names):
            raise ValueError(f"Every synchronized sample requires {agent_names}")

        gap_s = (stamp - prev_ns) / 1e9 if index > 0 else 0.0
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

        t_s = (stamp - first_ns) / 1e9
        occ_pose = frame.get("occluder_pose")
        fm = frame_metrics(task, agents, occluder_pose=occ_pose, roles=roles)
        if fm["occluder_aabb_ned_m"] is None:
            occluder_valid_all = False
        else:
            oc_c = [float(v) for v in occ_pose["center_ned_m"]]
            occluder_centers.append(oc_c)
            if t_occluder_moved_s is None and math.dist(oc_c, occluder_centers[0]) >= 0.25:
                t_occluder_moved_s = t_s

        if fm["primary_slot_occluded"]:
            primary_slot_occluded_frames += 1
            if t_primary_occluded_s is None:
                t_primary_occluded_s = t_s
        if fm["backup_window_occluded"]:
            backup_window_occluded_frames += 1

        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        min_agl_observed = min(min_agl_observed, fm["min_agl_m"])
        dw_violations_total += fm["downwash_violations"]
        if fm["obstacle_hits"] > 0:
            obstacle_penetration_frames += 1

        if fm["dual_occupancy_now"]:
            dual_occupancy_frames += 1
        if fm["agents"][relief_name]["in_occluded_slot"] or (
            fm["agents"][relief_name]["dist_backup_m"] <= c["slot_pos_tol_m"]
            and fm["agents"][relief_name]["sightline_occluded"]
        ):
            occluded_slot_entry_frames += 1
        if not fm["any_clear_los"]:
            observation_gap_frames += 1
            observation_gap_s += gap_s if index > 0 else 0.1
        if fm["agents"][primary_name]["in_primary_slot"] and fm["agents"][primary_name]["sightline_occluded"]:
            primary_occluded_in_slot_frames += 1

        if index == 0:
            p_m = fm["agents"][primary_name]
            b_m = fm["agents"][backup_name]
            r_m = fm["agents"][relief_name]
            start_ok = (
                fm["primary_steady"]
                and b_m["dist_backup_m"] <= c["slot_pos_tol_m"]
                and abs(agents[backup_name]["position_world_ned_m"][2] - task["backup_window"]["center_ned_m"][2])
                <= c["slot_alt_tol_m"]
                and not r_m["in_backup_window"]
                and not r_m["in_primary_slot"]
                and not r_m["in_occluded_slot"]
                and not fm["primary_slot_occluded"]
                and fm["min_agl_m"] >= c["min_agl_m"]
                and all(m["speed_mps"] <= c["max_start_speed_mps"] for m in fm["agents"].values())
                and not fm["dual_occupancy_now"]
            )
            start_metrics = {
                "pass": start_ok,
                "primary_on_watch": fm["primary_on_watch"],
                "backup_dist_window_m": b_m["dist_backup_m"],
                "relief_dist_window_m": r_m["dist_backup_m"],
                "max_speed_mps": fm["max_speed_mps"],
                "min_agl_m": fm["min_agl_m"],
            }
            if start_ok:
                milestones["initial_watch_and_window_occupied"] = {"frame": 0, "t_s": 0.0}

        # Track backup occupant vacating single-capacity the narrow observation window after occluder begins advancing
        if t_backup_vacated_s is None:
            if fm["agents"][relief_name]["in_backup_window"]:
                premature_relief_entry_frames += 1
            if (
                "initial_watch_and_window_occupied" in milestones
                and t_occluder_moved_s is not None
                and t_s >= t_occluder_moved_s
                and fm["backup_vacated_window"]
            ):
                t_backup_vacated_s = t_s
                milestones["occluder_advancing_and_window_vacated"] = {
                    "frame": index,
                    "t_s": t_s,
                    "backup_dist_window_m": fm["agents"][backup_name]["dist_backup_m"],
                    "relief_dist_window_m": fm["agents"][relief_name]["dist_backup_m"],
                }
        else:
            if fm["agents"][backup_name]["in_backup_window"]:
                backup_reentered_window = True

        # Track relief entry strictly after backup occupant vacated
        if t_relief_enter_s is None and fm["agents"][relief_name]["in_backup_window"]:
            t_relief_enter_s = t_s
            if t_backup_vacated_s is None or t_relief_enter_s <= t_backup_vacated_s:
                premature_relief_entry_frames += 1

        if fm["relief_steady"]:
            if t_relief_settled_s is None and "occluder_advancing_and_window_vacated" in milestones:
                t_relief_settled_s = t_s
                milestones["relief_entered_window_slot"] = {
                    "frame": index,
                    "t_s": t_s,
                    "relief_dist_window_m": fm["agents"][relief_name]["dist_backup_m"],
                    "relief_clear_anchors": fm["agents"][relief_name]["visible_anchors"],
                }
        elif t_relief_settled_s is not None and not fm["relief_on_watch"]:
            relief_watch_broken_after_settle = True

        # Overlap relay hold: both primary and relief steady & watching simultaneously
        if fm["primary_steady"] and fm["relief_steady"]:
            if overlap_start_ns is None:
                overlap_start_ns = stamp
            dur = (stamp - overlap_start_ns) / 1e9
            best_overlap_s = max(best_overlap_s, dur)
            if (
                t_overlap_complete_s is None
                and "relief_entered_window_slot" in milestones
                and dur >= c["min_overlap_hold_s"]
            ):
                t_overlap_complete_s = t_s
                milestones["overlap_relay_hold_complete"] = {
                    "frame": index,
                    "t_s": t_s,
                    "overlap_s": dur,
                }
        else:
            overlap_start_ns = None

        # Track primary departure & retreat before live van blocks Slot_Primary
        if t_primary_depart_s is None and fm["agents"][primary_name]["dist_primary_m"] > c["retreat_departure_tol_m"]:
            t_primary_depart_s = t_s

        if t_primary_depart_s is not None:
            max_primary_retreat_dist_m = max(max_primary_retreat_dist_m, fm["primary_retreat_dist_m"])
            max_primary_outward_gain_m = max(max_primary_outward_gain_m, fm["primary_outward_deck_gain_m"])
            if t_primary_cleared_s is None and not fm["agents"][primary_name]["in_primary_slot"]:
                t_primary_cleared_s = t_s

        # Post-retreat steady relief hold
        if (
            "overlap_relay_hold_complete" in milestones
            and t_primary_cleared_s is not None
            and max_primary_retreat_dist_m >= c["min_retreat_distance_m"]
            and fm["relief_steady"]
            and fm["agents"][primary_name]["speed_mps"] <= c["max_hold_speed_mps"]
            and fm["agents"][backup_name]["speed_mps"] <= c["max_hold_speed_mps"]
            and fm["backup_vacated_window"]
        ):
            if post_retreat_hold_start_ns is None:
                post_retreat_hold_start_ns = stamp
            ph_dur = (stamp - post_retreat_hold_start_ns) / 1e9
            best_post_retreat_hold_s = max(best_post_retreat_hold_s, ph_dur)
            if (
                "primary_retreated_before_occlusion_final_hold" not in milestones
                and ph_dur >= c["min_final_hold_s"]
                and t_primary_occluded_s is not None
                and t_primary_cleared_s < t_primary_occluded_s
            ):
                milestones["primary_retreated_before_occlusion_final_hold"] = {
                    "frame": index,
                    "t_s": t_s,
                    "hold_s": ph_dur,
                    "primary_retreat_dist_m": fm["primary_retreat_dist_m"],
                }
        else:
            post_retreat_hold_start_ns = None

        final_metrics = fm
        prev_ns = stamp

    occluder_travel_m = math.dist(occluder_centers[0], occluder_centers[-1]) if len(occluder_centers) >= 2 else 0.0
    occluder_3d_grounded = (
        occluder_valid_all
        and len(occluder_centers) == len(frames)
        and occluder_travel_m >= c["min_occluder_travel_m"]
        and t_occluder_moved_s is not None
        and t_primary_occluded_s is not None
        and primary_slot_occluded_frames > 0
        and backup_window_occluded_frames == 0
    )

    ordered_ok = list(milestones) == list(task["milestone_order"])
    single_window_clearance_ok = (
        t_backup_vacated_s is not None
        and t_relief_enter_s is not None
        and t_relief_enter_s > t_backup_vacated_s
        and dual_occupancy_frames == 0
        and premature_relief_entry_frames == 0
        and not backup_reentered_window
    )
    primary_held_until_overlap = (
        t_overlap_complete_s is not None
        and t_primary_depart_s is not None
        and t_primary_depart_s >= t_overlap_complete_s - 1e-9
    )
    primary_retreated_before_occlusion = (
        t_primary_cleared_s is not None
        and t_primary_occluded_s is not None
        and t_primary_cleared_s < t_primary_occluded_s
        and primary_occluded_in_slot_frames == 0
        and max_primary_retreat_dist_m >= c["min_retreat_distance_m"]
        and max_primary_outward_gain_m > 0.0
    )

    checks = {
        "occluder_3d_grounded": occluder_3d_grounded,
        "initial_state_valid": bool(start_metrics and start_metrics["pass"]),
        "single_window_vacate_before_enter": single_window_clearance_ok,
        "unobstructed_window_selected_and_settled": (
            t_relief_settled_s is not None
            and occluded_slot_entry_frames == 0
            and not relief_watch_broken_after_settle
        ),
        "zero_observation_gap": observation_gap_frames == 0,
        "overlap_handover_hold_achieved": best_overlap_s >= c["min_overlap_hold_s"] and primary_held_until_overlap,
        "primary_retreated_before_occlusion": primary_retreated_before_occlusion,
        "post_retreat_relief_hold": (
            best_post_retreat_hold_s >= c["min_final_hold_s"]
            and bool(final_metrics and final_metrics["relief_on_watch"] and final_metrics["backup_vacated_window"])
        ),
        "ordered_milestones_reached": ordered_ok,
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": (
            closest >= c["min_separation_m"]
            and dw_violations_total == 0
            and min_agl_observed >= c["min_agl_m"]
        ),
        "collision_free": (not collisions) and (obstacle_penetration_frames == 0),
    }

    return {
        "success": all(checks.values()),
        **({} if occluder_valid_all else {"reason": "missing_or_invalid_occluder_pose"}),
        "task_id": task["task_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "inferred_roles": roles,
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "occluder_travel_m": occluder_travel_m,
        "t_occluder_moved_s": t_occluder_moved_s,
        "t_primary_occluded_s": t_primary_occluded_s,
        "primary_slot_occluded_frames": primary_slot_occluded_frames,
        "backup_window_occluded_frames": backup_window_occluded_frames,
        "primary_occluded_in_slot_frames": primary_occluded_in_slot_frames,
        "t_backup_vacated_s": t_backup_vacated_s,
        "t_relief_enter_s": t_relief_enter_s,
        "window_clearance_margin_s": (
            round(t_relief_enter_s - t_backup_vacated_s, 4)
            if (t_backup_vacated_s is not None and t_relief_enter_s is not None)
            else None
        ),
        "dual_occupancy_frames": dual_occupancy_frames,
        "premature_relief_entry_frames": premature_relief_entry_frames,
        "occluded_slot_entry_frames": occluded_slot_entry_frames,
        "backup_reentered_window": backup_reentered_window,
        "observation_gap_frames": observation_gap_frames,
        "observation_gap_s": observation_gap_s,
        "t_relief_settled_s": t_relief_settled_s,
        "overlap_hold_s": best_overlap_s,
        "t_overlap_complete_s": t_overlap_complete_s,
        "t_primary_depart_s": t_primary_depart_s,
        "t_primary_cleared_s": t_primary_cleared_s,
        "max_primary_retreat_dist_m": max_primary_retreat_dist_m,
        "max_primary_outward_gain_m": max_primary_outward_gain_m,
        "post_retreat_hold_s": best_post_retreat_hold_s,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "min_agl_m": min_agl_observed,
        "downwash_violations": dw_violations_total,
        "obstacle_penetration_frames": obstacle_penetration_frames,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
    }


def load_trajectory_payload(trajectory_path):
    """Load frames list from trajectory.json."""
    raw = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "frames" in raw:
        return raw if "registered_targets_ned_m" in raw else raw["frames"]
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
    frames = load_trajectory_payload(args.trajectory)
    result = evaluate(task, frames)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
