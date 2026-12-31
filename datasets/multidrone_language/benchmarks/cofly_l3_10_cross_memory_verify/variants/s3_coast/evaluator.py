"""Role-agnostic, observation-driven evaluator for CoFly-S L3-10 S3 (Coast Wind Turbines & Lighthouse 3D Color Memory & Recall)."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

NAMES = ("Drone1", "Drone2")
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path=DEFAULT_SPEC_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def configure_task(base_task, *, target_color=None, stack_colors=None, orbit_direction=None):
    task = copy.deepcopy(base_task)
    palette = task["color_palette"]
    stack_order = list(task["stack_order"])

    if stack_colors is not None:
        if set(stack_colors.keys()) != set(stack_order):
            raise ValueError(f"stack_colors keys must match {stack_order}, got {list(stack_colors.keys())}")
        if set(stack_colors.values()) != set(palette.keys()):
            raise ValueError(f"stack_colors values must be a bijection of {list(palette.keys())}, got {stack_colors}")
        task["stack_colors"] = {s: str(stack_colors[s]).lower() for s in stack_order}

    if target_color is not None:
        tc = str(target_color).lower()
        if tc not in palette:
            raise ValueError(f"Unknown target_color {tc!r}")
        task["target_color"] = tc

    tc = str(task["target_color"]).lower()
    matched = [s for s in stack_order if task["stack_colors"][s] == tc]
    if len(matched) != 1:
        raise ValueError(f"Expected unique stack for target_color={tc!r}, got {matched}")
    task["expected_stack"] = matched[0]

    if orbit_direction is not None:
        od = str(orbit_direction).lower()
        if od in ("cw", "clockwise"):
            task["flight_plan"]["orbit_direction"] = "clockwise"
        elif od in ("ccw", "counterclockwise"):
            task["flight_plan"]["orbit_direction"] = "counterclockwise"
        else:
            raise ValueError(f"Unknown orbit_direction {orbit_direction!r}")
    return task


def wrap_deg(degrees):
    return (float(degrees) + 180.0) % 360.0 - 180.0


def wrap_360(degrees):
    return float(degrees) % 360.0


def ue_cm_to_ned_m(pt):
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt):
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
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
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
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


def polar_from_center(center_xy, point_xy):
    dx = float(point_xy[0]) - float(center_xy[0])
    dy = float(point_xy[1]) - float(center_xy[1])
    return math.hypot(dx, dy), wrap_360(math.degrees(math.atan2(dy, dx)))


def yaw_toward_xy(from_xy, to_xy):
    return math.degrees(math.atan2(float(to_xy[1]) - float(from_xy[1]), float(to_xy[0]) - float(from_xy[0])))


def ring_point_ned(center_xy, radius_m, az_ned_deg, z_ned_m):
    rad = math.radians(float(az_ned_deg))
    return [
        float(center_xy[0]) + float(radius_m) * math.cos(rad),
        float(center_xy[1]) + float(radius_m) * math.sin(rad),
        float(z_ned_m),
    ]


def stack_aabb_clearance_m(pos_ned, stack_cfg):
    bx0, bx1 = float(stack_cfg["bounds_x_ned_m"][0]), float(stack_cfg["bounds_x_ned_m"][1])
    by0, by1 = float(stack_cfg["bounds_y_ned_m"][0]), float(stack_cfg["bounds_y_ned_m"][1])
    h_up = float(stack_cfg["height_up_m"])
    px, py, pz = float(pos_ned[0]), float(pos_ned[1]), float(pos_ned[2])
    alt_up = -pz
    dx = max(bx0 - px, 0.0, px - bx1)
    dy = max(by0 - py, 0.0, py - by1)
    dz = max(0.0, alt_up - h_up)
    if dx > 0.0 or dy > 0.0 or dz > 0.0:
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    return -min(px - bx0, bx1 - px, py - by0, by1 - py, h_up - alt_up)


def stack_xy_wall_clearance_m(pos_xy, stack_cfg):
    bx0, bx1 = float(stack_cfg["bounds_x_ned_m"][0]), float(stack_cfg["bounds_x_ned_m"][1])
    by0, by1 = float(stack_cfg["bounds_y_ned_m"][0]), float(stack_cfg["bounds_y_ned_m"][1])
    px, py = float(pos_xy[0]), float(pos_xy[1])
    dx = max(bx0 - px, 0.0, px - bx1)
    dy = max(by0 - py, 0.0, py - by1)
    if dx > 0.0 or dy > 0.0:
        return math.hypot(dx, dy)
    return -min(px - bx0, bx1 - px, py - by0, by1 - py)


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


def add_arc_interval(intervals, az_start_deg, signed_delta_deg):
    if abs(signed_delta_deg) <= 1e-9:
        return
    if signed_delta_deg < 0:
        az_start_deg = az_start_deg + signed_delta_deg
        signed_delta_deg = -signed_delta_deg
    a0 = wrap_360(az_start_deg)
    rem = min(360.0, signed_delta_deg)
    while rem > 1e-9:
        take = min(rem, 360.0 - a0)
        intervals.append((a0, a0 + take))
        rem -= take
        a0 = 0.0


def _downwash_metrics(positions, criteria, names=NAMES):
    z_same = criteria["downwash_z_same_layer_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]
    pa, pb = positions[names[0]], positions[names[1]]
    d3 = math.dist(pa, pb)
    dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
    dz = abs(pa[2] - pb[2])
    if dz < z_same:
        clearance = dxy - d_min
        violations = 1 if dxy < d_min else 0
    else:
        clearance = max(dxy - r_dw, dz - h_dw)
        violations = 1 if (dxy < r_dw and dz < h_dw) else 0
    return d3, clearance, violations


def validate_cue_props(task, trajectory):
    if not isinstance(trajectory, dict) or not isinstance(trajectory.get("scene_props"), dict):
        return False, "missing_scene_props", None
    sp = trajectory["scene_props"]
    palette = task["color_palette"]
    stack_colors = task["stack_colors"]
    target_color = str(task["target_color"]).lower()
    expected_stack = task["expected_stack"]
    stack_order = task["stack_order"]

    if set(stack_colors.keys()) != set(stack_order) or set(stack_colors.values()) != set(palette.keys()):
        return False, "invalid_task_stack_colors", None
    if stack_colors.get(expected_stack) != target_color:
        return False, "inconsistent_expected_stack", None

    wb = sp.get("west_boards")
    if not isinstance(wb, dict) or set(wb.keys()) != set(stack_order):
        return False, "missing_or_incomplete_west_boards", None

    seen_colors = set()
    remove_times = []
    for sname in stack_order:
        scfg = task["stacks"][sname]
        b = wb.get(sname)
        if not isinstance(b, dict) or not b.get("spawned"):
            return False, f"west_board_not_spawned:{sname}", None
        exp_col = stack_colors[sname]
        exp_rgb = list(palette[exp_col]["rgb"])
        if str(b.get("color", "")).lower() != exp_col or list(b.get("rgb", [])) != exp_rgb:
            return False, f"west_board_color_mismatch:{sname}", None
        seen_colors.add(exp_col)
        pos = b.get("pos_ned_m")
        if not isinstance(pos, list) or len(pos) != 3 or math.dist(pos, scfg["marker_center_ned_m"]) > 0.6:
            return False, f"west_board_bad_pos:{sname}", None
        if pos[1] >= scfg["bounds_y_ned_m"][0]:
            return False, f"west_board_not_on_west_face:{sname}", None
        if not b.get("removed_after_round1"):
            return False, f"west_board_not_physically_removed:{sname}", None
        rt = b.get("removed_t_s")
        if not isinstance(rt, (int, float)) or not math.isfinite(float(rt)) or float(rt) <= 0.0:
            return False, f"west_board_invalid_removed_t:{sname}", None
        if b.get("visible_after_removal", True) is not False:
            return False, f"west_board_still_visible:{sname}", None
        remove_times.append(float(rt))

    if len(seen_colors) != 3:
        return False, "duplicate_board_colors", None

    eb = sp.get("east_beacon")
    eg = task["east_gantry"]
    if not isinstance(eb, dict) or not eb.get("spawned") or not eb.get("initially_hidden") or not eb.get("revealed"):
        return False, "east_beacon_state_invalid", None
    if str(eb.get("color", "")).lower() != target_color or list(eb.get("rgb", [])) != list(palette[target_color]["rgb"]):
        return False, "east_beacon_color_mismatch", None
    epos = eb.get("pos_ned_m")
    if not isinstance(epos, list) or len(epos) != 3 or math.dist(epos, eg["beacon_center_ned_m"]) > 0.8:
        return False, "east_beacon_bad_pos", None
    rev_t = eb.get("revealed_t_s")
    max_remove_t = max(remove_times)
    if not isinstance(rev_t, (int, float)) or float(rev_t) < max_remove_t - 1e-6:
        return False, "east_beacon_revealed_before_boards_removed", None

    return True, "ok", {
        "boards_removed_t_s": max_remove_t,
        "beacon_revealed_t_s": float(rev_t),
        "target_color": target_color,
        "expected_stack": expected_stack,
    }


def frame_metrics(task, agents, *, names=NAMES):
    c = task["criteria"]
    stacks = task["stacks"]
    stack_order = task["stack_order"]
    expected_stack = task["expected_stack"]
    exp_cfg = stacks[expected_stack]
    exp_center_2d = exp_cfg["center_ned_m"][:2]
    exp_look_at = exp_cfg["look_at_ned_m"]
    beacon_pos = task["east_gantry"]["beacon_center_ned_m"]
    gz_ned = min([float(task["site"]["ground_z_ned_m"])] + [float(s.get("ground_z_ned_m", task["site"]["ground_z_ned_m"])) for s in stacks.values()])

    positions = {n: agents[n]["position_world_ned_m"] for n in names}
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in names}
    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in names}
    agls = {n: gz_ned - positions[n][2] for n in names}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c, names=names)

    west_board_obs = {s: {} for s in stack_order}
    stack_xy_dists = {n: {} for n in names}
    stack_wall_clrs = {n: {} for n in names}
    stack_aabb_clrs = {n: {} for n in names}
    for s in stack_order:
        scfg = stacks[s]
        m_pos = scfg["marker_center_ned_m"]
        west_y_limit = float(scfg["bounds_y_ned_m"][0])
        for n in names:
            p = positions[n]
            cam = agents[n]["camera"]
            aspect = cam["size_px"][0] / cam["size_px"][1]
            d_xy = math.hypot(p[0] - m_pos[0], p[1] - m_pos[1])
            yaw_err = abs(wrap_deg(yaws[n] - yaw_toward_xy(p[:2], m_pos[:2])))
            in_fov = bool(projection(m_pos, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
            obs_ok = p[1] < west_y_limit and d_xy <= c["west_obs_max_dist_xy_m"] and yaw_err <= c["west_obs_heading_error_deg"] and in_fov
            west_board_obs[s][n] = {"d_xy_m": d_xy, "yaw_err_deg": yaw_err, "in_fov": in_fov, "obs_ok": obs_ok}
            stack_xy_dists[n][s] = math.hypot(p[0] - scfg["center_ned_m"][0], p[1] - scfg["center_ned_m"][1])
            stack_wall_clrs[n][s] = stack_xy_wall_clearance_m(p[:2], scfg)
            stack_aabb_clrs[n][s] = stack_aabb_clearance_m(p, scfg)

    east_beacon_obs = {}
    for n in names:
        p = positions[n]
        cam = agents[n]["camera"]
        aspect = cam["size_px"][0] / cam["size_px"][1]
        d_xy = math.hypot(p[0] - beacon_pos[0], p[1] - beacon_pos[1])
        yaw_err = abs(wrap_deg(yaws[n] - yaw_toward_xy(p[:2], beacon_pos[:2])))
        in_fov = bool(projection(beacon_pos, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
        obs_ok = p[1] > beacon_pos[1] and d_xy <= c["beacon_obs_max_dist_xy_m"] and yaw_err <= c["beacon_obs_heading_error_deg"] and in_fov
        east_beacon_obs[n] = {"d_xy_m": d_xy, "yaw_err_deg": yaw_err, "in_fov": in_fov, "obs_ok": obs_ok}

    exp_radii, exp_azimuths, exp_inward_yaw_err = {}, {}, {}
    exp_in_frame, exp_in_orbit_shell, exp_in_closeup_steady = {}, {}, {}
    for n in names:
        p = positions[n]
        r_m, az_deg = polar_from_center(exp_center_2d, p[:2])
        exp_radii[n] = r_m
        exp_azimuths[n] = az_deg
        yaw_err = abs(wrap_deg(yaws[n] - yaw_toward_xy(p[:2], exp_center_2d)))
        exp_inward_yaw_err[n] = yaw_err
        cam = agents[n]["camera"]
        aspect = cam["size_px"][0] / cam["size_px"][1]
        anchor_pts = exp_cfg.get("anchor_samples_ned_m", [exp_look_at, exp_cfg["center_ned_m"]])
        in_fov = any(projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"] for pt in anchor_pts)
        exp_in_frame[n] = in_fov
        alt_up = -p[2]
        exp_in_orbit_shell[n] = c["orbit_min_radius_m"] <= r_m <= c["orbit_max_radius_m"] and c["orbit_min_alt_up_m"] <= alt_up <= c["orbit_max_alt_up_m"] and yaw_err <= c["orbit_heading_error_deg"]
        wall_clr = stack_wall_clrs[n][expected_stack]
        exp_in_closeup_steady[n] = (
            wall_clr >= c["closeup_min_wall_clearance_m"]
            and r_m <= c["closeup_max_dist_xy_m"]
            and c["closeup_min_alt_up_m"] <= alt_up <= c["closeup_max_alt_up_m"]
            and yaw_err <= c["closeup_heading_error_deg"]
            and in_fov
            and speeds[n] <= c["max_hold_speed_mps"]
        )

    min_stack_aabb_clr = min(stack_aabb_clrs[n][s] for n in names for s in stack_order)
    return {
        "positions": positions,
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "yaws_deg": yaws,
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "west_board_obs": west_board_obs,
        "east_beacon_obs": east_beacon_obs,
        "stack_xy_dists_m": stack_xy_dists,
        "stack_wall_clearances_m": stack_wall_clrs,
        "stack_aabb_clearances_m": stack_aabb_clrs,
        "min_stack_aabb_clearance_m": min_stack_aabb_clr,
        "exp_radii_m": exp_radii,
        "exp_azimuths_deg": exp_azimuths,
        "exp_inward_yaw_err_deg": exp_inward_yaw_err,
        "exp_in_frame": exp_in_frame,
        "exp_in_orbit_shell": exp_in_orbit_shell,
        "exp_in_closeup_steady": exp_in_closeup_steady,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def _extract_frames(trajectory):
    return trajectory.get("frames", []) if isinstance(trajectory, dict) else list(trajectory)


def _in_staging_zone(task, pos_ned):
    sz = task["staging_zone"]
    return sz["x_min_ned_m"] <= pos_ned[0] <= sz["x_max_ned_m"] and sz["y_min_ned_m"] <= pos_ned[1] <= sz["y_max_ned_m"]


def _stack_visited_at(fm, task, drone_name, stack_name):
    c = task["criteria"]
    return fm["stack_xy_dists_m"][drone_name][stack_name] <= c["stack_visit_perimeter_xy_m"] or fm["stack_wall_clearances_m"][drone_name][stack_name] <= c.get("stack_visit_wall_clearance_m", 3.8)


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
    frames = _extract_frames(trajectory)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    lh_xy = task["east_gantry"]["landmark_xy_ned_m"]
    premature_beacon_dist = float(c.get("beacon_premature_max_dist_xy_m", 22.0))
    names = tuple(task.get("roster", NAMES))
    stack_order = list(task["stack_order"])
    expected_stack = task["expected_stack"]
    target_color = str(task["target_color"]).lower()

    cue_ok, cue_reason, cue_info = validate_cue_props(task, trajectory)
    boards_removed_t = cue_info["boards_removed_t_s"] if cue_info else None
    beacon_revealed_t = cue_info["beacon_revealed_t_s"] if cue_info else None

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_agl = math.inf
    min_stack_clr = math.inf
    collisions = set()
    path_length = dict.fromkeys(names, 0.0)
    last_pos = {}

    milestones = {}
    start_metrics = None
    final_metrics = None

    west_obs_acc_s = dict.fromkeys(stack_order, 0.0)
    west_obs_done_t = {}
    r1_all_observed_idx = None
    r1_all_observed_t = None
    premature_east_before_r1 = False

    beacon_obs_acc_s = dict.fromkeys(names, 0.0)
    beacon_observed_idx = None
    beacon_observed_t = None

    first_visited_stack = None
    first_visited_stack_idx = None
    first_visited_drone = None
    wrong_stacks_visited = []

    orbit_trackers = {n: {"in_shell": False, "prev_az": None, "episodes": [], "cur": None} for n in names}
    orbit_milestone_idx = None
    inferred_orbiter = None

    closeup_hold_since = dict.fromkeys(names, None)
    best_closeup_hold_s = dict.fromkeys(names, 0.0)
    verify_milestone_idx = None
    inferred_verifier = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Every synchronized sample requires {names}")

        dt_s = (stamp - prev_ns) / 1e9 if index > 0 else 0.0
        if index > 0:
            max_gap_s = max(max_gap_s, dt_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < dt_s <= c["max_sample_gap_s"])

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
            timestamps_ok &= ag["camera"]["simulation_timestamp_ns"] == stamp

        fm = frame_metrics(task, agents, names=names)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_agl = min(min_agl, fm["min_agl_m"])
        min_stack_clr = min(min_stack_clr, fm["min_stack_aabb_clearance_m"])

        if index == 0:
            in_stg = all(_in_staging_zone(task, fm["positions"][n]) for n in names)
            start_ok = in_stg and fm["max_speed_mps"] <= c["max_start_speed_mps"] and fm["min_pair_m"] >= c["min_separation_m"] and fm["min_agl_m"] >= c["min_agl_m"]
            start_metrics = {"pass": start_ok, "in_staging_zone": in_stg, "max_speed_mps": fm["max_speed_mps"], "min_separation_m": fm["min_pair_m"]}
            if start_ok:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

        if "initial_staging" in milestones and r1_all_observed_idx is None:
            if any(math.hypot(fm["positions"][n][0] - lh_xy[0], fm["positions"][n][1] - lh_xy[1]) <= premature_beacon_dist for n in names):
                premature_east_before_r1 = True
            if boards_removed_t is None or t_s <= boards_removed_t + 1e-6:
                for sname in stack_order:
                    if any(fm["west_board_obs"][sname][n]["obs_ok"] for n in names) and index > 0:
                        west_obs_acc_s[sname] += dt_s
                    if sname not in west_obs_done_t and west_obs_acc_s[sname] >= c["west_obs_min_hold_s"] - 1e-6:
                        west_obs_done_t[sname] = t_s
                if len(west_obs_done_t) == len(stack_order) and not premature_east_before_r1:
                    r1_all_observed_idx = index
                    r1_all_observed_t = t_s
                    milestones["round1_west_boards_observed"] = {"frame": index, "t_s": t_s, "board_obs_times_s": dict(west_obs_done_t)}

        if r1_all_observed_idx is not None and beacon_revealed_t is not None and t_s >= beacon_revealed_t - 1e-6 and beacon_observed_idx is None:
            for n in names:
                if fm["east_beacon_obs"][n]["obs_ok"] and fm["speeds_mps"][n] <= 1.5:
                    beacon_obs_acc_s[n] += dt_s
                if beacon_obs_acc_s[n] >= c["beacon_obs_min_hold_s"] - 1e-6:
                    beacon_observed_idx = index
                    beacon_observed_t = t_s
                    milestones["east_beacon_observed"] = {"frame": index, "t_s": t_s, "observer": n, "target_color": target_color}
                    break

        if beacon_revealed_t is not None and t_s >= beacon_revealed_t - 1e-6:
            for n in names:
                for sname in stack_order:
                    if _stack_visited_at(fm, task, n, sname):
                        if first_visited_stack is None:
                            first_visited_stack = sname
                            first_visited_stack_idx = index
                            first_visited_drone = n
                        if sname != expected_stack and sname not in wrong_stacks_visited:
                            wrong_stacks_visited.append(sname)

        if first_visited_stack == expected_stack and first_visited_stack_idx is not None and index >= first_visited_stack_idx and not wrong_stacks_visited:
            for n in names:
                tr = orbit_trackers[n]
                in_sh = fm["exp_in_orbit_shell"][n]
                az = fm["exp_azimuths_deg"][n]
                if in_sh:
                    if not tr["in_shell"]:
                        tr["in_shell"] = True
                        tr["prev_az"] = az
                        tr["cur"] = {"cum_deg": 0.0, "max_cw": 0.0, "min_ccw": 0.0, "max_rev_cw": 0.0, "max_rev_ccw": 0.0, "intervals": [], "in_frame_count": 1 if fm["exp_in_frame"][n] else 0, "total_frames": 1}
                    else:
                        cur = tr["cur"]
                        d_az = wrap_deg(az - tr["prev_az"])
                        tr["prev_az"] = az
                        cur["cum_deg"] += d_az
                        cur["max_cw"] = max(cur["max_cw"], cur["cum_deg"])
                        cur["min_ccw"] = min(cur["min_ccw"], cur["cum_deg"])
                        cur["max_rev_cw"] = max(cur["max_rev_cw"], cur["max_cw"] - cur["cum_deg"])
                        cur["max_rev_ccw"] = max(cur["max_rev_ccw"], cur["cum_deg"] - cur["min_ccw"])
                        add_arc_interval(cur["intervals"], az - d_az, d_az)
                        cur["total_frames"] += 1
                        if fm["exp_in_frame"][n]:
                            cur["in_frame_count"] += 1
                        _, cov_now, _, _ = merge_circle_intervals(cur["intervals"])
                        net_now = abs(cur["cum_deg"])
                        rev_now = cur["max_rev_cw"] if cur["cum_deg"] >= 0 else cur["max_rev_ccw"]
                        frac_now = cur["in_frame_count"] / cur["total_frames"]
                        if (
                            orbit_milestone_idx is None
                            and "east_beacon_observed" in milestones
                            and beacon_observed_idx is not None
                            and first_visited_stack_idx >= beacon_observed_idx
                            and cov_now >= c["min_orbit_arc_deg"] - 1e-6
                            and net_now >= c["min_orbit_arc_deg"] - 1e-6
                            and rev_now <= c["max_reverse_angle_deg"]
                            and frac_now >= c["min_orbit_in_frame_fraction"]
                        ):
                            orbit_milestone_idx = index
                            inferred_orbiter = n
                            milestones["first_shot_target_and_orbit"] = {"frame": index, "t_s": t_s, "orbiter": n, "first_visited_stack": first_visited_stack, "covered_deg": cov_now, "net_arc_deg": net_now}
                else:
                    if tr["in_shell"] and tr["cur"] is not None:
                        tr["episodes"].append(tr["cur"])
                        tr["cur"] = None
                    tr["in_shell"] = False
                    tr["prev_az"] = None

        if orbit_milestone_idx is not None and index >= orbit_milestone_idx:
            for n in names:
                peer = names[1] if n == names[0] else names[0]
                if fm["exp_in_closeup_steady"][n] and fm["speeds_mps"][peer] <= c["max_hold_speed_mps"]:
                    if closeup_hold_since[n] is None:
                        closeup_hold_since[n] = stamp
                    held_s = (stamp - closeup_hold_since[n]) / 1e9
                    if held_s > best_closeup_hold_s[n]:
                        best_closeup_hold_s[n] = held_s
                    if verify_milestone_idx is None and held_s >= c["verify_hold_s"] - 1e-6:
                        verify_milestone_idx = index
                        inferred_verifier = n
                        milestones["closeup_verify_hold_complete"] = {"frame": index, "t_s": t_s, "verifier": n, "stack": expected_stack, "verify_hold_s": held_s}
                else:
                    closeup_hold_since[n] = None

        final_metrics = {"t_s": t_s, "max_speed_mps": fm["max_speed_mps"], "min_pair_m": fm["min_pair_m"]}
        prev_ns = stamp

    best_orbit = {"drone": None, "covered_deg": 0.0, "net_arc_deg": 0.0, "direction": None, "reverse_deg": 0.0, "in_frame_fraction": 0.0}
    for n in names:
        tr = orbit_trackers[n]
        eps = list(tr["episodes"]) + ([tr["cur"]] if tr["cur"] is not None else [])
        for ep in eps:
            _, cov, _, _ = merge_circle_intervals(ep["intervals"])
            net = abs(ep["cum_deg"])
            direction = "clockwise" if ep["cum_deg"] >= 0 else "counterclockwise"
            rev = ep["max_rev_cw"] if ep["cum_deg"] >= 0 else ep["max_rev_ccw"]
            frac = ep["in_frame_count"] / ep["total_frames"] if ep["total_frames"] > 0 else 0.0
            if (cov, net) > (best_orbit["covered_deg"], best_orbit["net_arc_deg"]):
                best_orbit = {"drone": n, "covered_deg": cov, "net_arc_deg": net, "direction": direction, "reverse_deg": rev, "in_frame_fraction": frac}

    best_verify_drone = max(names, key=lambda n: best_closeup_hold_s[n])
    best_verify_hold = best_closeup_hold_s[best_verify_drone]
    ordered_ok = list(milestones) == list(task["milestone_order"])

    checks = {
        "cue_props_grounded": cue_ok,
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "round1_west_boards_observed_before_removal": r1_all_observed_idx is not None and not premature_east_before_r1 and boards_removed_t is not None and r1_all_observed_t <= boards_removed_t + 1e-6,
        "east_beacon_observed_after_reveal": beacon_observed_idx is not None and beacon_revealed_t is not None and beacon_observed_t >= beacon_revealed_t - 1e-6,
        "first_shot_target_stack": first_visited_stack == expected_stack and not wrong_stacks_visited and beacon_observed_idx is not None and first_visited_stack_idx is not None and first_visited_stack_idx >= beacon_observed_idx,
        "orbit_survey_complete": best_orbit["covered_deg"] >= c["min_orbit_arc_deg"] - 1e-6 and best_orbit["net_arc_deg"] >= c["min_orbit_arc_deg"] - 1e-6 and best_orbit["reverse_deg"] <= c["max_reverse_angle_deg"] and best_orbit["in_frame_fraction"] >= c["min_orbit_in_frame_fraction"],
        "closeup_verify_hold": best_verify_hold >= c["verify_hold_s"] - 1e-6,
        "ordered_milestones_reached": ordered_ok,
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest >= c["min_separation_m"] and dw_violations_total == 0,
        "collision_free_and_agl": not collisions and min_agl >= c["min_agl_m"] and min_stack_clr >= 0.0,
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
        "cue_props_validation": cue_reason,
        "stack_colors": task["stack_colors"],
        "target_color": target_color,
        "expected_stack": expected_stack,
        "boards_removed_t_s": boards_removed_t,
        "beacon_revealed_t_s": beacon_revealed_t,
        "round1_observed_t_s": r1_all_observed_t,
        "beacon_observed_t_s": beacon_observed_t,
        "first_visited_stack": first_visited_stack,
        "first_visited_drone": first_visited_drone,
        "wrong_stacks_visited": wrong_stacks_visited,
        "inferred_orbiter": inferred_orbiter or best_orbit["drone"],
        "inferred_verifier": inferred_verifier or best_verify_drone,
        "orbit_covered_deg": best_orbit["covered_deg"],
        "orbit_net_arc_deg": best_orbit["net_arc_deg"],
        "orbit_direction": best_orbit["direction"],
        "orbit_reverse_deg": best_orbit["reverse_deg"],
        "orbit_in_frame_fraction": best_orbit["in_frame_fraction"],
        "best_closeup_hold_s": best_verify_hold,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_agl_m": min_agl,
        "min_stack_aabb_clearance_m": min_stack_clr,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": list(milestones),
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
