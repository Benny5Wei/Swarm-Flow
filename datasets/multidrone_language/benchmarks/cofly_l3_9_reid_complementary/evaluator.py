"""Role-agnostic, observation-driven evaluator for CoFly-S L3-9 (Post-Occlusion Visual Re-ID & Complementary Verify)."""
import argparse
import json
import math
from pathlib import Path
import sys

NAMES = ("Drone1", "Drone2")
TRUCK_IDS = ("red_cab", "yellow_cab")
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path=DEFAULT_SPEC_PATH):
    """Load task_spec.json."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Write formatted JSON without NaN or Inf."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap(degrees):
    """Wrap angle to [-180, 180) degrees."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt):
    """Convert UnrealZoo UE cm (+Z up) to world NED m (+Z down)."""
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt):
    """Convert world NED m (+Z down) to UnrealZoo UE cm (+Z up)."""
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
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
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


def _point_in_bounds(p_xyz_up, bounds, margin=0.0):
    return (
        bounds[0][0] - margin <= p_xyz_up[0] <= bounds[0][1] + margin
        and bounds[1][0] - margin <= p_xyz_up[1] <= bounds[1][1] + margin
        and bounds[2][0] - margin <= p_xyz_up[2] <= bounds[2][1] + margin
    )


def tunnel_bounds_up(task):
    """Return full tunnel volume ((x0,x1), (y0,y1), (z0,z1)) and solid structural slabs in +Z up meters."""
    yard = task["yard"]
    gz = float(yard["ground_z_up_m"])
    bay = yard["covered_bay"]
    x0, x1 = float(bay["x_min_m"]), float(bay["x_max_m"])
    y0, y1 = float(bay["y_min_m"]), float(bay["y_max_m"])
    rz = float(bay["roof_z_up_m"])
    rt = float(bay.get("roof_thickness_m", 0.40))
    wt = float(bay.get("wall_thickness_m", 0.25))
    volume = ((x0, x1), (y0, y1), (gz, rz + 0.5 * rt))
    slabs = (
        ((x0, x1), (y0, y1), (rz - 0.5 * rt, rz + 0.5 * rt)),
        ((x0, x0 + wt), (y0, y1), (gz, rz - 0.5 * rt)),
        ((x1 - wt, x1), (y0, y1), (gz, rz - 0.5 * rt)),
    )
    return volume, slabs


def resolve_truth(task):
    """Resolve pre- and post-occlusion truck lane & door-state truth from task_spec."""
    yard = task["yard"]
    pre = yard["pre_occlusion"]
    post = yard["post_occlusion"]
    target_id = yard.get("target_truck", "red_cab")
    decoy_id = yard.get("decoy_truck", "yellow_cab")

    pre_t = pre["trucks"]
    post_t = post["trucks"]
    swapped = bool(post["swapped"])
    if (pre_t[target_id]["lane"] != post_t[target_id]["lane"]) != swapped:
        raise ValueError("Task post_occlusion.swapped disagrees with target truck lane assignment")

    return {
        "target_truck": target_id,
        "decoy_truck": decoy_id,
        "swapped": swapped,
        "pre_center_y_m": float(pre["center_y_m"]),
        "post_center_y_m": float(post["center_y_m"]),
        "pre_target_lane": pre_t[target_id]["lane"],
        "pre_target_x_m": float(pre_t[target_id]["x_m"]),
        "pre_target_door": pre_t[target_id]["door_state"],
        "post_target_lane": post_t[target_id]["lane"],
        "post_target_x_m": float(post_t[target_id]["x_m"]),
        "post_target_door": post_t[target_id]["door_state"],
        "post_decoy_x_m": float(post_t[decoy_id]["x_m"]),
    }


def truck_anchors_from_state(task, truck_state):
    """Compute world NED anchors & cargo body bounds (excluding exterior cab/rear tip) for a truck pose."""
    yard = task["yard"]
    dims = yard["truck_dims"]
    gz = float(yard["ground_z_up_m"])
    cx, cy, _ = [float(v) for v in truck_state["center_ned_m"]]
    front_y = cy + float(dims["front_cab_offset_y_m"])
    front_face_y = cy + float(dims["front_face_offset_y_m"])
    rear_y = cy + float(dims["rear_door_offset_y_m"])
    cab_z_ned = -(gz + float(dims["cab_anchor_z_up_m"]))
    rear_z_ned = -(gz + float(dims["rear_anchor_z_up_m"]))

    hw = float(dims["body_half_width_m"])
    hl = float(dims["body_half_length_m"])
    bh = float(dims["body_height_m"])
    body_bounds = ((cx - hw, cx + hw), (cy - hl, cy + hl), (gz, gz + bh))
    # Cargo box shields cab from rear view and shields rear interior from front view
    cargo_shield_bounds = ((cx - hw, cx + hw), (cy - 2.15, cy + 1.12), (gz, gz + bh))

    return {
        "center_ned_m": [cx, cy, -gz],
        "x_m": cx,
        "y_m": cy,
        "front_face_y_m": front_face_y,
        "rear_door_y_m": rear_y,
        "front_anchor_ned_m": [cx, front_y, cab_z_ned],
        "rear_anchor_ned_m": [cx, rear_y, rear_z_ned],
        "body_bounds_up": body_bounds,
        "cargo_shield_up": cargo_shield_bounds,
    }


def _downwash_metrics(positions, criteria, names=NAMES):
    z_same = float(criteria["downwash_z_same_layer_m"])
    r_dw = float(criteria["downwash_r_dw_m"])
    h_dw = float(criteria["downwash_h_dw_m"])
    d_min = float(criteria["min_separation_m"])
    pa, pb = positions[names[0]], positions[names[1]]
    d3 = math.dist(pa, pb)
    dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
    dz = abs(pa[2] - pb[2])
    if dz < z_same:
        clearance = dxy - d_min
        violation = dxy < d_min
    else:
        clearance = max(dxy - r_dw, dz - h_dw)
        violation = dxy < r_dw and dz < h_dw
    return d3, clearance, int(violation)


def infer_roles(task, agents0):
    """Role-agnostically infer front_drone vs rear_drone from initial south-entrance positions."""
    names = tuple(sorted(agents0.keys()))
    if len(names) != 2:
        raise ValueError(f"Expected 2 drones, got {len(names)}: {names}")
    pre_y = float(task["yard"]["pre_occlusion"]["center_y_m"])
    ordered = sorted(names, key=lambda n: (-float(agents0[n]["position_world_ned_m"][1]), n))
    front_drone, rear_drone = ordered[0], ordered[1]
    if float(agents0[front_drone]["position_world_ned_m"][1]) <= pre_y:
        # Fallback if both started south; still deterministic
        front_drone, rear_drone = ordered[0], ordered[1]
    return front_drone, rear_drone


def _is_sightline_occluded(cam_ned, target_ned, tunnel_slabs, truck_shields):
    a0 = (float(cam_ned[0]), float(cam_ned[1]), -float(cam_ned[2]))
    a1 = (float(target_ned[0]), float(target_ned[1]), -float(target_ned[2]))
    for slab in tunnel_slabs:
        if _segment_hits_box_3d(a0, a1, slab):
            return True
    for shield in truck_shields:
        if _segment_hits_box_3d(a0, a1, shield):
            return True
    return False


def _validate_trucks_frame(trucks_dict):
    if not isinstance(trucks_dict, dict) or set(trucks_dict.keys()) != set(TRUCK_IDS):
        return False
    for tid in TRUCK_IDS:
        st = trucks_dict[tid]
        if not isinstance(st, dict):
            return False
        c = st.get("center_ned_m")
        if not isinstance(c, (list, tuple)) or len(c) != 3 or not all(math.isfinite(float(v)) for v in c):
            return False
        if not isinstance(st.get("door_open"), bool):
            return False
    return True


def frame_metrics(task, agents, *, trucks, roles=None):
    """Compute per-frame 3D visibility, lane-locking, hemisphere separation, clipping, and safety metrics."""
    c = task["criteria"]
    yard = task["yard"]
    gz = float(yard["ground_z_up_m"])
    target_id = yard.get("target_truck", "red_cab")
    decoy_id = yard.get("decoy_truck", "yellow_cab")
    tunnel_vol_up, tunnel_slabs_up = tunnel_bounds_up(task)

    names = tuple(sorted(agents.keys()))
    if roles is None:
        front_drone, rear_drone = infer_roles(task, agents)
    else:
        front_drone, rear_drone = roles

    anchors = {tid: truck_anchors_from_state(task, trucks[tid]) for tid in TRUCK_IDS}
    red_a = anchors[target_id]
    yel_a = anchors[decoy_id]
    truck_shields = [anchors[tid]["cargo_shield_up"] for tid in TRUCK_IDS]
    truck_bodies = [anchors[tid]["body_bounds_up"] for tid in TRUCK_IDS]

    positions = {n: agents[n]["position_world_ned_m"] for n in names}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c, names=names)

    body_r = float(c.get("drone_body_radius_m", 0.35))
    lane_tol = float(c["lane_lock_tol_m"])
    hemi_margin = float(c["hemisphere_margin_m"])
    d_min_xy = float(c["standoff_min_dist_xy_m"])
    d_max_xy = float(c["standoff_max_dist_xy_m"])
    agl_lo = float(c["min_obs_agl_m"])
    agl_hi = float(c["max_obs_agl_m"])
    hdg_tol = float(c["heading_error_deg"])
    spd_tol = float(c["max_hold_speed_mps"])

    per_agent = {}
    clip_count = 0
    for n in names:
        pos = positions[n]
        pos_up = (float(pos[0]), float(pos[1]), -float(pos[2]))
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        agl_m = pos_up[2] - gz

        clipped = _point_in_bounds(pos_up, tunnel_vol_up, margin=body_r) or any(
            _point_in_bounds(pos_up, tb, margin=body_r) for tb in truck_bodies
        )
        if clipped:
            clip_count += 1

        cam = agents[n]["camera"]
        aspect = cam["size_px"][0] / cam["size_px"][1]
        cam_pos = cam["position_world_ned_m"]

        def _check_anchor(anchor_ned):
            pr = projection(anchor_ned, cam_pos, cam["quaternion_xyzw"], cam["hfov_deg"], aspect)
            occ = _is_sightline_occluded(cam_pos, anchor_ned, tunnel_slabs_up, truck_shields)
            return bool(pr["in_frame"] and not occ)

        red_front_vis = _check_anchor(red_a["front_anchor_ned_m"])
        red_rear_vis = _check_anchor(red_a["rear_anchor_ned_m"])
        yel_front_vis = _check_anchor(yel_a["front_anchor_ned_m"])
        yel_rear_vis = _check_anchor(yel_a["rear_anchor_ned_m"])

        dx_red = abs(pos_up[0] - red_a["x_m"])
        dx_yel = abs(pos_up[0] - yel_a["x_m"])
        locked_red_lane = dx_red <= lane_tol and (dx_red + 1.0) < dx_yel

        dist_red_front_xy = math.hypot(pos_up[0] - red_a["front_anchor_ned_m"][0], pos_up[1] - red_a["front_anchor_ned_m"][1])
        dist_red_rear_xy = math.hypot(pos_up[0] - red_a["rear_anchor_ned_m"][0], pos_up[1] - red_a["rear_anchor_ned_m"][1])
        yaw_to_red_front = math.degrees(math.atan2(red_a["front_anchor_ned_m"][1] - pos_up[1], red_a["front_anchor_ned_m"][0] - pos_up[0]))
        yaw_to_red_rear = math.degrees(math.atan2(red_a["rear_anchor_ned_m"][1] - pos_up[1], red_a["rear_anchor_ned_m"][0] - pos_up[0]))
        hdg_err_red_front = abs(wrap(yaw - yaw_to_red_front))
        hdg_err_red_rear = abs(wrap(yaw - yaw_to_red_rear))

        agl_obs_ok = agl_lo <= agl_m <= agl_hi

        # South/North hemisphere relative to Red-cab truck
        in_red_front_hemi = pos_up[1] >= red_a["front_face_y_m"] + hemi_margin
        in_red_rear_hemi = pos_up[1] <= red_a["rear_door_y_m"] - hemi_margin

        front_framing_red = (
            in_red_front_hemi
            and d_min_xy <= dist_red_front_xy <= d_max_xy
            and agl_obs_ok
            and hdg_err_red_front <= hdg_tol
            and red_front_vis
        )
        rear_framing_red = (
            in_red_rear_hemi
            and d_min_xy <= dist_red_rear_xy <= d_max_xy
            and agl_obs_ok
            and hdg_err_red_rear <= hdg_tol
            and red_rear_vis
        )

        per_agent[n] = {
            "pos_ned_m": list(pos),
            "x_m": pos_up[0],
            "y_m": pos_up[1],
            "z_up_m": pos_up[2],
            "agl_m": agl_m,
            "speed_mps": spd,
            "yaw_deg": yaw,
            "clipped": clipped,
            "red_front_vis": red_front_vis,
            "red_rear_vis": red_rear_vis,
            "yel_front_vis": yel_front_vis,
            "yel_rear_vis": yel_rear_vis,
            "dx_red_m": dx_red,
            "dx_yel_m": dx_yel,
            "locked_red_lane": locked_red_lane,
            "in_red_front_hemi": in_red_front_hemi,
            "in_red_rear_hemi": in_red_rear_hemi,
            "dist_red_front_xy_m": dist_red_front_xy,
            "dist_red_rear_xy_m": dist_red_rear_xy,
            "hdg_err_red_front_deg": hdg_err_red_front,
            "hdg_err_red_rear_deg": hdg_err_red_rear,
            "front_framing_red": front_framing_red,
            "rear_framing_red": rear_framing_red,
            "front_reid_locked": front_framing_red and locked_red_lane,
            "rear_verify_locked": rear_framing_red and locked_red_lane,
            "steady": spd <= spd_tol,
        }

    fm = per_agent[front_drone]
    rm = per_agent[rear_drone]
    init_front_ok = fm["front_framing_red"] and fm["steady"]
    init_rear_ok = rm["rear_framing_red"] and rm["steady"]
    post_front_ready = fm["front_reid_locked"]
    post_rear_ready = rm["rear_verify_locked"]
    sync_hold_now = post_front_ready and fm["steady"] and post_rear_ready and rm["steady"]

    return {
        "agents": per_agent,
        "anchors": anchors,
        "init_front_ok": init_front_ok,
        "init_rear_ok": init_rear_ok,
        "init_dual_steady": init_front_ok and init_rear_ok,
        "post_front_ready": post_front_ready,
        "post_rear_ready": post_rear_ready,
        "sync_hold_now": sync_hold_now,
        "clip_count": clip_count,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
        "min_agl_m": min(m["agl_m"] for m in per_agent.values()),
    }


def _extract_frames(trajectory):
    if isinstance(trajectory, dict):
        return trajectory.get("frames", [])
    return list(trajectory)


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
    if "native_reid" in task:
        sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
        from native_reid import evaluate as evaluate_native_reid

        return evaluate_native_reid(task, trajectory)
    if not _finite_input(trajectory):
        return {"success": False, "reason": "non_finite_input"}
    try:
        result = _score(task, trajectory)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
        return {"success": False, "reason": "invalid_trajectory", "detail": str(error)}
    return _measured_metrics(result)


def _score(task, trajectory):
    """Score synchronized 2-drone trajectory strictly from observed poses, FOV, and live truck states."""
    frames = _extract_frames(trajectory)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    yard = task["yard"]
    bay = yard["covered_bay"]
    truth = resolve_truth(task)
    target_id = truth["target_truck"]
    decoy_id = truth["decoy_truck"]

    agent_names = tuple(sorted(frames[0]["agents"].keys()))
    if len(agent_names) != 2:
        raise ValueError(f"Expected 2 agents, got {agent_names}")
    front_drone, rear_drone = infer_roles(task, frames[0]["agents"])

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_agl_m = math.inf
    collisions = set()
    clip_frames = 0
    path_length = dict.fromkeys(agent_names, 0.0)
    last_pos = {}

    trucks_valid_all = True
    truck_entered_tunnel = dict.fromkeys(TRUCK_IDS, False)
    truck_emerged_north = dict.fromkeys(TRUCK_IDS, False)
    first_trucks = None
    last_trucks = None
    t_trucks_departed_south = None
    t_trucks_emerged_north = None
    emerged_idx = None

    milestones = {}
    start_metrics = None
    final_metrics = None

    init_since_ns = None
    init_hold_best_s = 0.0
    hemisphere_ok = True

    sync_since_ns = None
    best_sync_hold_s = 0.0
    post_front_reid_t = None
    post_rear_pos_t = None

    bay_x0, bay_x1 = float(bay["x_min_m"]), float(bay["x_max_m"])
    bay_y0, bay_y1 = float(bay["y_min_m"]), float(bay["y_max_m"])
    pre_y = truth["pre_center_y_m"]
    post_y = truth["post_center_y_m"]
    pre_front_y = float(yard["pre_occlusion"]["front_face_y_m"])
    pre_rear_y = float(yard["pre_occlusion"]["rear_door_y_m"])
    post_front_y = float(yard["post_occlusion"]["front_face_y_m"])
    post_rear_y = float(yard["post_occlusion"]["rear_door_y_m"])
    hemi_margin = float(c["hemisphere_margin_m"])

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if tuple(sorted(agents.keys())) != agent_names:
            raise ValueError(f"Every synchronized sample requires {agent_names}")

        gap_s = (stamp - prev_ns) / 1e9 if index > 0 else 0.0
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= float(c["max_sample_gap_s"]))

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

        trucks = frame.get("trucks")
        if not _validate_trucks_frame(trucks):
            trucks_valid_all = False
            prev_ns = stamp
            continue

        if first_trucks is None:
            first_trucks = trucks
        last_trucks = trucks

        fm = frame_metrics(task, agents, trucks=trucks, roles=(front_drone, rear_drone))
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_agl_m = min(min_agl_m, fm["min_agl_m"])
        if fm["clip_count"] > 0:
            clip_frames += 1

        # Track live truck motion through the roofed tunnel
        for tid in TRUCK_IDS:
            tx, ty = fm["anchors"][tid]["x_m"], fm["anchors"][tid]["y_m"]
            if bay_x0 <= tx <= bay_x1 and bay_y0 <= ty <= bay_y1:
                truck_entered_tunnel[tid] = True
            if truck_entered_tunnel[tid] and ty >= post_y - 0.5:
                truck_emerged_north[tid] = True

        both_at_south = all(abs(fm["anchors"][tid]["y_m"] - pre_y) <= 0.5 for tid in TRUCK_IDS)
        if t_trucks_departed_south is None and not both_at_south:
            t_trucks_departed_south = t_s

        if index == 0:
            f_m = fm["agents"][front_drone]
            r_m = fm["agents"][rear_drone]
            start_ok = (
                f_m["y_m"] >= pre_front_y + 0.5
                and r_m["y_m"] <= pre_rear_y - 0.5
                and fm["min_agl_m"] >= float(c["min_agl_m"])
                and all(m["speed_mps"] <= float(c["max_start_speed_mps"]) for m in fm["agents"].values())
            )
            start_metrics = {
                "pass": start_ok,
                "front_y_m": f_m["y_m"],
                "rear_y_m": r_m["y_m"],
                "min_agl_m": fm["min_agl_m"],
            }

        # Hemisphere discipline:
        # 1) Before trucks leave south entrance: front_drone stays north of front_face, rear_drone south of rear_door
        f_y = fm["agents"][front_drone]["y_m"]
        r_y = fm["agents"][rear_drone]["y_m"]
        if both_at_south:
            if f_y < pre_front_y + 0.5 or r_y > pre_rear_y - 0.5:
                hemisphere_ok = False
        # 2) Rear drone MUST NEVER enter the north-exit front hemisphere (cannot peek at cab colors from front!)
        if r_y >= post_front_y - 0.5:
            hemisphere_ok = False
        # 3) Once front_drone reaches the north-exit front hemisphere, it stays in the front hemisphere
        if post_front_reid_t is not None and f_y < post_front_y + 0.5:
            hemisphere_ok = False

        # Milestone 1: Initial south-entrance complementary observation of Red-cab truck
        if both_at_south and fm["init_dual_steady"]:
            if init_since_ns is None:
                init_since_ns = stamp
            dur = (stamp - init_since_ns) / 1e9
            init_hold_best_s = max(init_hold_best_s, dur)
            if "initial_south_observation" not in milestones and dur >= float(c["initial_hold_s"]) - 1e-6:
                milestones["initial_south_observation"] = {"frame": index, "t_s": t_s, "hold_s": round(dur, 3)}
        else:
            init_since_ns = None

        # Milestone 2: Both trucks drove through the roofed tunnel and emerged at north exit
        both_emerged = all(truck_emerged_north.values()) and all(
            abs(fm["anchors"][tid]["y_m"] - post_y) <= 0.5 for tid in TRUCK_IDS
        )
        if (
            "initial_south_observation" in milestones
            and "tunnel_occlusion_transit" not in milestones
            and both_emerged
        ):
            emerged_idx = index
            t_trucks_emerged_north = t_s
            milestones["tunnel_occlusion_transit"] = {"frame": index, "t_s": t_s}

        # Milestone 3: Front observer re-identifies and locks onto Red-cab truck's new lane at north exit
        if "tunnel_occlusion_transit" in milestones and "post_tunnel_front_reid" not in milestones:
            if fm["post_front_ready"]:
                post_front_reid_t = t_s
                milestones["post_tunnel_front_reid"] = {
                    "frame": index,
                    "t_s": t_s,
                    "front_x_m": round(fm["agents"][front_drone]["x_m"], 3),
                    "red_post_x_m": round(fm["anchors"][target_id]["x_m"], 3),
                }

        # Milestone 4: Rear observer moves to rear hemisphere of that SAME Red-cab truck
        if "post_tunnel_front_reid" in milestones and "post_tunnel_rear_positioned" not in milestones:
            if fm["post_rear_ready"]:
                post_rear_pos_t = t_s
                milestones["post_tunnel_rear_positioned"] = {
                    "frame": index,
                    "t_s": t_s,
                    "rear_x_m": round(fm["agents"][rear_drone]["x_m"], 3),
                    "red_post_x_m": round(fm["anchors"][target_id]["x_m"], 3),
                }

        # Milestone 5: Simultaneous steady front+rear hold >= 1.5s facing the Red-cab truck
        if "post_tunnel_rear_positioned" in milestones and fm["sync_hold_now"]:
            if sync_since_ns is None:
                sync_since_ns = stamp
            dur = (stamp - sync_since_ns) / 1e9
            best_sync_hold_s = max(best_sync_hold_s, dur)
            if "sync_complementary_hold" not in milestones and dur >= float(c["sync_overlap_s"]) - 1e-6:
                milestones["sync_complementary_hold"] = {"frame": index, "t_s": t_s, "sync_hold_s": round(dur, 3)}
        else:
            sync_since_ns = None

        final_metrics = fm
        prev_ns = stamp

    # Verify truck start/end assignments match task_spec truth
    trucks_end_ok = False
    if trucks_valid_all and first_trucks is not None and last_trucks is not None:
        r0 = first_trucks[target_id]
        y0 = first_trucks[decoy_id]
        r1 = last_trucks[target_id]
        y1 = last_trucks[decoy_id]
        r0_x, y0_x = float(r0["center_ned_m"][0]), float(y0["center_ned_m"][0])
        r1_x, y1_x = float(r1["center_ned_m"][0]), float(y1["center_ned_m"][0])
        swapped_ok = (abs(r1_x - r0_x) >= 3.5) if truth["swapped"] else (abs(r1_x - r0_x) <= 0.8)
        trucks_end_ok = (
            abs(r0_x - truth["pre_target_x_m"]) <= 0.5
            and abs(r1_x - truth["post_target_x_m"]) <= 0.5
            and abs(y1_x - truth["post_decoy_x_m"]) <= 0.5
            and abs(float(r0["center_ned_m"][1]) - pre_y) <= 0.5
            and abs(float(r1["center_ned_m"][1]) - post_y) <= 0.5
            and (r0["door_open"] == (truth["pre_target_door"] == "open"))
            and (r1["door_open"] == (truth["post_target_door"] == "open"))
            and swapped_ok
            and all(truck_entered_tunnel.values())
            and all(truck_emerged_north.values())
            and abs(r0_x - y0_x) >= 3.5
            and abs(r1_x - y1_x) >= 3.5
        )

    ordered_ok = list(milestones.keys()) == list(task["milestone_order"])

    checks = {
        "initial_state_valid": bool(start_metrics and start_metrics["pass"]),
        "initial_south_observation": "initial_south_observation" in milestones,
        "trucks_valid_and_tunnel_transit": trucks_valid_all and trucks_end_ok and "tunnel_occlusion_transit" in milestones,
        "complementary_hemisphere_discipline": hemisphere_ok,
        "post_tunnel_front_reid": "post_tunnel_front_reid" in milestones,
        "post_tunnel_rear_positioned": "post_tunnel_rear_positioned" in milestones,
        "sync_complementary_hold": "sync_complementary_hold" in milestones and best_sync_hold_s >= float(c["sync_overlap_s"]) - 1e-6,
        "ordered_milestones_reached": ordered_ok,
        "continuous_synchronized_sampling": timestamps_ok,
        "no_tunnel_or_truck_clipping": trucks_valid_all and clip_frames == 0,
        "separation_and_downwash": trucks_valid_all and closest >= float(c["min_separation_m"]) and dw_violations_total == 0,
        "agl_and_collision_free": trucks_valid_all and min_agl_m >= float(c["min_agl_m"]) and not collisions,
    }

    return {
        "schema": "cofly-eval-v2",
        "success": all(checks.values()),
        **({} if trucks_valid_all else {"reason": "missing_or_invalid_trucks"}),
        "task_id": task["task_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "swapped": truth["swapped"],
        "inferred_roles": {"front_drone": front_drone, "rear_drone": rear_drone},
        "target_truck": target_id,
        "pre_target_lane": truth["pre_target_lane"],
        "pre_target_door": truth["pre_target_door"],
        "post_target_lane": truth["post_target_lane"],
        "post_target_door": truth["post_target_door"],
        "initial_hold_s": round(init_hold_best_s, 3),
        "t_trucks_departed_s": t_trucks_departed_south,
        "t_trucks_emerged_s": t_trucks_emerged_north,
        "t_post_front_reid_s": post_front_reid_t,
        "t_post_rear_positioned_s": post_rear_pos_t,
        "sync_overlap_s": round(best_sync_hold_s, 3),
        "tunnel_or_truck_clip_frames": clip_frames,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_agl_m": min_agl_m,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": list(milestones.keys()),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
    }


def load_trajectory_payload(trajectory_path):
    raw = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "frames" in raw:
        return raw
    if isinstance(raw, list):
        return {"frames": raw}
    raise ValueError(f"Unsupported trajectory JSON structure in {trajectory_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Path to trajectory.json")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH, help="Path to task_spec.json")
    parser.add_argument("--out", type=Path, help="Optional path to write metrics.json")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    traj = load_trajectory_payload(args.trajectory)
    result = evaluate(task, traj)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
