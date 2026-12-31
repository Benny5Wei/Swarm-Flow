"""Task specification loader and strict role-agnostic evaluator for CoFly-S L2-2 (S2 Fishing Village)."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
GROUP_A = ("Drone1", "Drone2")
GROUP_B = ("Drone3", "Drone4")

MILESTONE_ORDER = (
    "initial_watch_and_staging",
    "relief_arrived",
    "overlap_handover_hold",
    "outgoing_forward_departure",
    "relief_steady_watch_hold",
)

DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap(degrees):
    return (float(degrees) + 180.0) % 360.0 - 180.0


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    """Convert UE intrinsic ZYX Euler angles (roll, pitch, yaw in deg) to quaternion [x, y, z, w]."""
    hr = math.radians(float(roll_deg)) * 0.5
    hp = math.radians(float(pitch_deg)) * 0.5
    hy = math.radians(float(yaw_deg)) * 0.5
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def yaw_degrees(quat_xyzw):
    x, y, z, w = [float(v) for v in quat_xyzw]
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _quat_rotate_vec(quat_xyzw, vec):
    qx, qy, qz, qw = [float(v) for v in quat_xyzw]
    vx, vy, vz = [float(v) for v in vec]
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]


def projection(target_ned, cam_pos_ned, cam_quat_xyzw, hfov_deg, aspect):
    """Project a 3D world NED point into normalized image coordinates of camera (cam_pos, cam_quat)."""
    rel = [target_ned[k] - cam_pos_ned[k] for k in range(3)]
    inv_q = [-cam_quat_xyzw[0], -cam_quat_xyzw[1], -cam_quat_xyzw[2], cam_quat_xyzw[3]]
    cam_fwd, cam_right, cam_down = _quat_rotate_vec(inv_q, rel)
    if cam_fwd <= 1e-3:
        return {"in_frame": False, "u": None, "v": None, "depth_m": cam_fwd}
    tan_half_h = math.tan(math.radians(float(hfov_deg)) * 0.5)
    tan_half_v = tan_half_h / float(aspect)
    u = cam_right / (cam_fwd * tan_half_h)
    v = -cam_down / (cam_fwd * tan_half_v)
    return {
        "in_frame": abs(u) <= 0.96 and abs(v) <= 0.96,
        "u": u,
        "v": v,
        "depth_m": cam_fwd,
    }


def ue_cm_to_ned_m(pt_ue_cm):
    return [float(pt_ue_cm[0]) / 100.0, float(pt_ue_cm[1]) / 100.0, -float(pt_ue_cm[2]) / 100.0]


def ned_m_to_ue_cm(pt_ned_m):
    return [float(pt_ned_m[0]) * 100.0, float(pt_ned_m[1]) * 100.0, -float(pt_ned_m[2]) * 100.0]


def body_slot_to_ned(center_ned, heading_deg, slot_body_m):
    """Map rigid formation slot offset (forward, right, up) into world NED around center_ned."""
    rad = math.radians(heading_deg)
    c, s = math.cos(rad), math.sin(rad)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + c * fwd - s * right,
        center_ned[1] + s * fwd + c * right,
        center_ned[2] - up,
    ]


def bearing_deg(from_xy, to_xy):
    return math.degrees(math.atan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0]))


def load_task_spec(spec_path=DEFAULT_SPEC_PATH):
    return json.loads(Path(spec_path).read_text(encoding="utf-8"))


def make_task(ground_z_ned_m=None, spec_path=DEFAULT_SPEC_PATH):
    task = copy.deepcopy(load_task_spec(spec_path))
    if ground_z_ned_m is not None:
        task["site"]["ground_z_ned_m"] = float(ground_z_ned_m)
    return task


def load_trajectory(path):
    """Load trajectory frames from trajectory.json (list or {frames: ...}) or trajectory.jsonl."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl" or "\n{" in text:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("frames"), list):
        return payload["frames"]
    raise ValueError(f"Unsupported trajectory structure in {path}")


def _downwash_metrics(positions, c):
    """Evaluate piecewise Z-axis downwash cylinder envelope across all 6 drone pairs."""
    min_clearance = math.inf
    violations = 0
    for i, a in enumerate(NAMES):
        pa = positions[a]
        for b in NAMES[i + 1:]:
            pb = positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                clearance = dxy - c["min_separation_m"]
                if dxy < c["min_separation_m"]:
                    violations += 1
            else:
                clearance = max(dxy - c["downwash_r_dw_m"], dz - c["downwash_h_dw_m"])
                if dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                    violations += 1
            min_clearance = min(min_clearance, clearance)
    return min_clearance, violations


def _best_pair_assignment(positions, pair_names, target_points):
    """Return optimal 2-drone -> 2-target mapping minimizing max 3D distance."""
    m0, m1 = pair_names[0], pair_names[1]
    t0, t1 = target_points[0], target_points[1]
    d_direct = max(math.dist(positions[m0], t0), math.dist(positions[m1], t1))
    d_flipped = max(math.dist(positions[m0], t1), math.dist(positions[m1], t0))
    if d_direct <= d_flipped:
        return {m0: t0, m1: t1}, d_direct
    return {m0: t1, m1: t0}, d_flipped


def frame_geometry(
    task,
    agents,
    *,
    initial_a_dist_m=None,
    retreat_unit_xy=None,
    initial_a_z_ned_m=None,
    initial_a_spacing_m=None,
    watch_a_points=None,
    outgoing_pair=GROUP_A,
    relief_pair=GROUP_B,
):
    """Compute per-group watch status, outgoing radial retreat/axis/formation metrics, and separation."""
    c = task["criteria"]
    target_2d = task["target"]["target_2d_ned_m"]
    look_at = task["target"]["look_at_world_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]
    d0_a = task["parameters"]["group_a_initial_radial_dist_m"] if initial_a_dist_m is None else float(initial_a_dist_m)
    u_ret = task["site"]["group_a_retreat_unit_xy"] if retreat_unit_xy is None else retreat_unit_xy
    z_a_ref = task["parameters"]["group_a_z_ned_m"] if initial_a_z_ned_m is None else float(initial_a_z_ned_m)
    spacing_a = task["groups"]["GroupA"]["spacing_m"] if initial_a_spacing_m is None else float(initial_a_spacing_m)
    spacing_b = task["groups"]["GroupB"]["spacing_m"]
    outgoing_pair = tuple(outgoing_pair)
    relief_pair = tuple(relief_pair)

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in NAMES}
    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in NAMES}
    radial_dists = {n: math.hypot(positions[n][0] - target_2d[0], positions[n][1] - target_2d[1]) for n in NAMES}
    agls = {n: ground_z - positions[n][2] for n in NAMES}

    in_frame = {}
    for n in NAMES:
        cam = agents[n]["camera"]
        proj = projection(
            look_at,
            cam["position_world_ned_m"],
            cam["quaternion_xyzw"],
            cam["hfov_deg"],
            cam["size_px"][0] / cam["size_px"][1],
        )
        in_frame[n] = bool(proj["in_frame"])

    centroid_a = [sum(positions[n][k] for n in outgoing_pair) / len(outgoing_pair) for k in range(3)]
    watch_center = task["site"]["group_a_watch_center_ned_m"]
    destination = task["departure"]["hover_center_ned_m"]
    start_xy = (
        [sum(point[k] for point in watch_a_points) / 2 for k in range(2)]
        if watch_a_points is not None else watch_center[:2]
    )
    route_length = math.dist(start_xy, destination[:2])
    vx, vy = (centroid_a[k] - start_xy[k] for k in range(2))
    retreat_along_axis_m = vx * u_ret[0] + vy * u_ret[1]
    retreat_increment_m = retreat_along_axis_m
    cross_track_error_m = abs(vx * u_ret[1] - vy * u_ret[0])
    fraction = max(0.0, min(1.0, retreat_along_axis_m / route_length))
    z_ref = z_a_ref + fraction * (destination[2] - z_a_ref)
    vertical_axis_error_m = abs(centroid_a[2] - z_ref)
    axis_deviation_3d_m = math.hypot(cross_track_error_m, vertical_axis_error_m)
    a_radial_dist = math.dist(centroid_a[:2], target_2d)
    forward_yaw = bearing_deg(start_xy, destination[:2])
    max_forward_yaw_error = max(abs(wrap(yaws[n] - forward_yaw)) for n in outgoing_pair)

    expected_yaw_a = wrap(bearing_deg(centroid_a[:2], target_2d))
    slots_a_body = [[0.0, -0.5 * spacing_a, 0.0], [0.0, 0.5 * spacing_a, 0.0]]
    slots_a_world = [
        body_slot_to_ned([centroid_a[0], centroid_a[1], z_ref], task["agents"]["Drone1"]["watch"]["yaw_deg"], sb)
        for sb in slots_a_body
    ]
    slot_map_a, _ = _best_pair_assignment(positions, outgoing_pair, slots_a_world)
    watch_a_pts = (
        list(watch_a_points)
        if watch_a_points is not None
        else [task["agents"][m]["watch"]["world_ned_m"] for m in GROUP_A]
    )
    watch_map_a, _ = _best_pair_assignment(positions, outgoing_pair, watch_a_pts)

    slot_errors_a = {}
    heading_errors_a = {}
    station_errors_a = {}
    for n in outgoing_pair:
        slot_errors_a[n] = math.dist(positions[n], slot_map_a[n])
        heading_errors_a[n] = abs(wrap(yaws[n] - expected_yaw_a))
        station_errors_a[n] = math.dist(positions[n], watch_map_a[n])

    d12 = math.dist(positions[outgoing_pair[0]], positions[outgoing_pair[1]])
    spacing_error_a = abs(d12 - spacing_a)
    max_station_err_a = max(station_errors_a.values())
    max_speed_a = max(speeds[n] for n in outgoing_pair)
    max_yaw_err_a = max(heading_errors_a.values())
    all_in_frame_a = all(in_frame[n] for n in outgoing_pair)
    on_watch_a = (
        max_station_err_a <= c["watch_station_tol_m"]
        and max_speed_a <= c["watch_speed_mps"]
        and max_yaw_err_a <= c["watch_heading_tol_deg"]
        and all_in_frame_a
    )

    min_pair_m = min(
        math.dist(positions[NAMES[i]], positions[NAMES[j]])
        for i in range(len(NAMES))
        for j in range(i + 1, len(NAMES))
    )
    min_inter_group_m = min(math.dist(positions[a], positions[b]) for a in outgoing_pair for b in relief_pair)
    min_dw_clearance_m, dw_violations = _downwash_metrics(positions, c)

    r_min = float(c.get("watch_min_radial_dist_m", 10.0))
    r_max = float(c.get("watch_max_radial_dist_m", 20.0))
    agl_min = float(c.get("watch_min_agl_m", 5.0))
    agl_max = float(c.get("watch_max_agl_m", 22.0))
    max_relief_span = float(c.get("max_relief_pair_span_m", 8.0))

    centroid_b = [sum(positions[n][k] for n in relief_pair) / len(relief_pair) for k in range(3)]
    expected_yaw_b = wrap(bearing_deg(centroid_b[:2], target_2d))
    heading_errors_b = {n: abs(wrap(yaws[n] - expected_yaw_b)) for n in relief_pair}
    d34 = math.dist(positions[relief_pair[0]], positions[relief_pair[1]])
    spacing_error_b = abs(d34 - spacing_b)
    max_speed_b = max(speeds[n] for n in relief_pair)
    max_yaw_err_b = max(heading_errors_b.values())
    all_in_frame_b = all(in_frame[n] for n in relief_pair)
    b_in_watch_band = all(
        r_min <= radial_dists[n] <= r_max and agl_min <= agls[n] <= agl_max
        for n in relief_pair
    )
    on_watch_b = (
        b_in_watch_band
        and d34 <= max_relief_span
        and min_inter_group_m >= c["min_separation_m"]
        and max_speed_b <= c["watch_speed_mps"]
        and max_yaw_err_b <= c["watch_heading_tol_deg"]
        and all_in_frame_b
    )

    station_errors_b = {
        n: abs(radial_dists[n] - 0.5 * (r_min + r_max))
        for n in relief_pair
    }

    return {
        "positions_ned_m": positions,
        "speeds_mps": speeds,
        "yaws_deg": yaws,
        "radial_dists_m": radial_dists,
        "agls_m": agls,
        "target_in_frame": in_frame,
        "centroid_a_ned_m": centroid_a,
        "centroid_b_ned_m": centroid_b,
        "a_radial_dist_m": a_radial_dist,
        "retreat_increment_m": retreat_increment_m,
        "departure_goal_error_m": math.dist(centroid_a, destination),
        "max_forward_yaw_error_deg": max_forward_yaw_error,
        "departure_goal": math.dist(centroid_a, destination) <= c["departure_goal_tolerance_m"],
        "forward_motion": all(
            math.hypot(*agents[n]["velocity_world_ned_mps"][:2]) <= c["watch_speed_mps"]
            or (abs(wrap(yaws[n] - forward_yaw)) <= c["heading_error_deg"]
                and math.cos(math.radians(yaws[n])) * agents[n]["velocity_world_ned_mps"][0]
                + math.sin(math.radians(yaws[n])) * agents[n]["velocity_world_ned_mps"][1] >= 0)
            for n in outgoing_pair
        ),
        "retreat_along_axis_m": retreat_along_axis_m,
        "cross_track_error_m": cross_track_error_m,
        "vertical_axis_error_m": vertical_axis_error_m,
        "axis_deviation_3d_m": axis_deviation_3d_m,
        "expected_yaw_a_deg": expected_yaw_a,
        "expected_yaw_b_deg": expected_yaw_b,
        "slot_errors_a_m": slot_errors_a,
        "max_slot_error_a_m": max(slot_errors_a.values()),
        "spacing_a_m": d12,
        "spacing_error_a_m": spacing_error_a,
        "station_errors_a_m": station_errors_a,
        "station_errors_b_m": station_errors_b,
        "max_station_err_a_m": max_station_err_a,
        "max_speed_a_mps": max_speed_a,
        "max_heading_error_a_deg": max_yaw_err_a,
        "all_in_frame_a": all_in_frame_a,
        "on_watch_a": on_watch_a,
        "spacing_b_m": d34,
        "spacing_error_b_m": spacing_error_b,
        "b_in_watch_band": b_in_watch_band,
        "max_speed_b_mps": max_speed_b,
        "max_heading_error_b_deg": max_yaw_err_b,
        "all_in_frame_b": all_in_frame_b,
        "on_watch_b": on_watch_b,
        "min_pair_m": min_pair_m,
        "min_inter_group_m": min_inter_group_m,
        "min_downwash_clearance_m": min_dw_clearance_m,
        "downwash_violations": dw_violations,
        "outgoing_pair": list(outgoing_pair),
        "relief_pair": list(relief_pair),
    }


def evaluate(task, frames):
    """Score observed 4-drone trajectory strictly against CoFly-S L2-2 shift-relief criteria."""
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    target_2d = task["target"]["target_2d_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]

    pos0 = {n: frames[0]["agents"][n]["position_world_ned_m"] for n in NAMES}
    sorted_by_r0 = sorted(
        NAMES,
        key=lambda n: math.hypot(pos0[n][0] - target_2d[0], pos0[n][1] - target_2d[1]),
    )
    outgoing_pair = tuple(sorted_by_r0[:2])
    relief_pair = tuple(sorted_by_r0[2:])

    c0_a_xy = [sum(pos0[n][k] for n in outgoing_pair) / len(outgoing_pair) for k in range(2)]
    d0_a_live = math.hypot(c0_a_xy[0] - target_2d[0], c0_a_xy[1] - target_2d[1])
    destination = task["departure"]["hover_center_ned_m"]
    distance = math.dist(c0_a_xy, destination[:2])
    u_retreat_live = [(destination[k] - c0_a_xy[k]) / distance for k in range(2)]
    z0_a_live = sum(pos0[n][2] for n in outgoing_pair) / len(outgoing_pair)
    spacing0_a_live = math.dist(pos0[outgoing_pair[0]], pos0[outgoing_pair[1]])
    watch_a_points_live = [list(pos0[outgoing_pair[0]]), list(pos0[outgoing_pair[1]])]

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    min_sep_m = math.inf
    min_inter_group_m = math.inf
    min_dw_clearance_m = math.inf
    dw_violations_total = 0
    airborne_collisions = set()
    ground_contacts = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}

    milestones_reached = {}
    observation_gap_frames = 0
    observation_gap_s = 0.0

    overlap_start_ns = None
    best_overlap_s = 0.0
    t_overlap_complete = None
    t_a_depart = None
    t_b_arrived = None
    b_watch_broken_after_arrival = False

    max_cross_track_m = 0.0
    max_alt_err_a_m = 0.0
    max_axis_dev_3d_m = 0.0
    max_slot_err_a_m = 0.0
    max_spacing_err_a_m = 0.0
    max_yaw_err_a_deg = 0.0
    in_frame_count_a = 0
    in_frame_count_b = 0

    max_along_axis_m = 0.0
    max_retreat_inc_m = 0.0
    max_inward_reversal_m = 0.0

    post_retreat_b_start_ns = None
    b_hold_s = 0.0
    terminal_a_start_ns = None
    a_hold_s = 0.0
    start_summary = None
    forward_motion_ok = True
    final_geom = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized frame requires {NAMES}")
        gap_s = (stamp - previous_ns) / 1e9 if index > 0 else 0.0
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        for n in NAMES:
            agent = agents[n]
            if type(agent["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision flag for {n}")
            p = agent["position_world_ned_m"]
            agl = ground_z - p[2]
            if agent["collision"]:
                if agl > c["ground_contact_margin_m"]:
                    airborne_collisions.add(n)
                else:
                    ground_contacts.add(n)
            if n in last_position:
                path_length[n] += math.dist(last_position[n], p)
            last_position[n] = p
            timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp

        geom = frame_geometry(
            task,
            agents,
            initial_a_dist_m=d0_a_live,
            retreat_unit_xy=u_retreat_live,
            initial_a_z_ned_m=z0_a_live,
            initial_a_spacing_m=spacing0_a_live,
            watch_a_points=watch_a_points_live,
            outgoing_pair=outgoing_pair,
            relief_pair=relief_pair,
        )
        if geom["retreat_along_axis_m"] > c["retreat_departure_tol_m"]:
            forward_motion_ok &= geom["forward_motion"]
        min_sep_m = min(min_sep_m, geom["min_pair_m"])
        min_inter_group_m = min(min_inter_group_m, geom["min_inter_group_m"])
        min_dw_clearance_m = min(min_dw_clearance_m, geom["min_downwash_clearance_m"])
        dw_violations_total += geom["downwash_violations"]

        max_cross_track_m = max(max_cross_track_m, geom["cross_track_error_m"])
        max_alt_err_a_m = max(max_alt_err_a_m, geom["vertical_axis_error_m"])
        max_axis_dev_3d_m = max(max_axis_dev_3d_m, geom["axis_deviation_3d_m"])
        max_slot_err_a_m = max(max_slot_err_a_m, geom["max_slot_error_a_m"])
        max_spacing_err_a_m = max(max_spacing_err_a_m, geom["spacing_error_a_m"])
        max_yaw_err_a_deg = max(max_yaw_err_a_deg, geom["max_heading_error_a_deg"])
        if geom["all_in_frame_a"]:
            in_frame_count_a += 1
        if geom["all_in_frame_b"]:
            in_frame_count_b += 1

        max_along_axis_m = max(max_along_axis_m, geom["retreat_along_axis_m"])
        max_retreat_inc_m = max(max_retreat_inc_m, geom["retreat_increment_m"])
        max_inward_reversal_m = max(max_inward_reversal_m, max_along_axis_m - geom["retreat_along_axis_m"])

        if not (geom["on_watch_a"] or geom["on_watch_b"]):
            observation_gap_frames += 1
            observation_gap_s += gap_s

        if index == 0:
            r_min = float(c.get("watch_min_radial_dist_m", 10.0))
            r_max = float(c.get("watch_max_radial_dist_m", 20.0))
            agl_min = float(c.get("watch_min_agl_m", 5.0))
            agl_max = float(c.get("watch_max_agl_m", 22.0))
            a_in_band = all(
                r_min <= geom["radial_dists_m"][n] <= r_max and agl_min <= geom["agls_m"][n] <= agl_max
                for n in outgoing_pair
            )
            b_min_radial_dist = min(geom["radial_dists_m"][n] for n in relief_pair)
            start_ok = (
                a_in_band
                and geom["max_speed_a_mps"] <= c["initial_watch_speed_mps"]
                and geom["max_heading_error_a_deg"] <= c["watch_heading_tol_deg"]
                and geom["all_in_frame_a"]
                and geom["min_inter_group_m"] >= c["initial_b_outside_watch_min_dist_m"]
                and b_min_radial_dist >= c["initial_b_min_radial_dist_m"]
            )
            start_summary = {
                "pass": start_ok,
                "group_a_in_watch_band": a_in_band,
                "group_a_speed_mps": geom["max_speed_a_mps"],
                "group_a_in_frame": geom["all_in_frame_a"],
                "initial_inter_group_dist_m": geom["min_inter_group_m"],
                "group_b_min_radial_dist_m": b_min_radial_dist,
            }
            if start_ok:
                milestones_reached["initial_watch_and_staging"] = {"frame": index, "t_s": t_s}

        if geom["on_watch_b"]:
            if t_b_arrived is None:
                t_b_arrived = t_s
                if "initial_watch_and_staging" in milestones_reached and "relief_arrived" not in milestones_reached:
                    milestones_reached["relief_arrived"] = {"frame": index, "t_s": t_s}
        elif t_overlap_complete is not None:
            b_watch_broken_after_arrival = True

        if t_a_depart is None and (
            geom["max_heading_error_a_deg"] > c["watch_heading_tol_deg"]
            or geom["retreat_increment_m"] > c["retreat_departure_tol_m"]
            or geom["max_station_err_a_m"] > c["retreat_departure_tol_m"]
        ):
            t_a_depart = t_s

        if geom["on_watch_a"] and geom["on_watch_b"]:
            if overlap_start_ns is None:
                overlap_start_ns = stamp
            overlap_dur_s = (stamp - overlap_start_ns) / 1e9
            best_overlap_s = max(best_overlap_s, overlap_dur_s)
            if overlap_dur_s >= c["min_overlap_hold_s"] and t_overlap_complete is None:
                t_overlap_complete = t_s
                if "relief_arrived" in milestones_reached and "overlap_handover_hold" not in milestones_reached:
                    milestones_reached["overlap_handover_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "overlap_s": overlap_dur_s,
                    }
        else:
            overlap_start_ns = None

        axis_ok = (
            geom["cross_track_error_m"] <= c["max_cross_track_error_m"]
            and geom["vertical_axis_error_m"] <= c["max_alt_error_m"]
            and geom["axis_deviation_3d_m"] <= c["max_axis_deviation_3d_m"]
        )
        form_a_ok = (
            geom["max_slot_error_a_m"] <= c["max_formation_slot_error_m"]
            and geom["spacing_error_a_m"] <= c["max_formation_spacing_error_m"]
            and geom["max_forward_yaw_error_deg"] <= c["heading_error_deg"]
        )
        retreat_reached_now = (
            geom["retreat_increment_m"] >= c["min_retreat_increment_m"]
            and geom["departure_goal"]
        )

        if (
            "overlap_handover_hold" in milestones_reached
            and "outgoing_forward_departure" not in milestones_reached
            and retreat_reached_now
            and axis_ok
            and form_a_ok
            and geom["on_watch_b"]
        ):
            milestones_reached["outgoing_forward_departure"] = {
                "frame": index,
                "t_s": t_s,
                "retreat_increment_m": geom["retreat_increment_m"],
                "cross_track_error_m": geom["cross_track_error_m"],
            }

        if "outgoing_forward_departure" in milestones_reached and geom["on_watch_b"] and geom["max_speed_b_mps"] <= c["max_hold_speed_mps"]:
            if post_retreat_b_start_ns is None:
                post_retreat_b_start_ns = stamp
            b_hold_s = (stamp - post_retreat_b_start_ns) / 1e9
        else:
            post_retreat_b_start_ns = None
            b_hold_s = 0.0

        if (
            "outgoing_forward_departure" in milestones_reached
            and retreat_reached_now
            and axis_ok
            and form_a_ok
            and geom["max_speed_a_mps"] <= c["max_hold_speed_mps"]
            and geom["on_watch_b"]
        ):
            if terminal_a_start_ns is None:
                terminal_a_start_ns = stamp
            a_hold_s = (stamp - terminal_a_start_ns) / 1e9
        else:
            terminal_a_start_ns = None
            a_hold_s = 0.0

        if (
            "outgoing_forward_departure" in milestones_reached
            and "relief_steady_watch_hold" not in milestones_reached
            and b_hold_s >= c["min_final_hold_s"]
            and a_hold_s >= c["min_final_hold_s"]
        ):
            milestones_reached["relief_steady_watch_hold"] = {
                "frame": index,
                "t_s": t_s,
                "group_b_hold_s": b_hold_s,
                "group_a_hold_s": a_hold_s,
            }

        final_geom = geom
        previous_ns = stamp

    final_inc = final_geom["retreat_increment_m"] if final_geom else 0.0
    final_along = final_geom["retreat_along_axis_m"] if final_geom else 0.0
    in_frame_frac_a = in_frame_count_a / len(frames)
    in_frame_frac_b = in_frame_count_b / len(frames)

    group_a_held_until_handover = (
        t_overlap_complete is not None
        and t_a_depart is not None
        and t_a_depart >= t_overlap_complete - 1e-9
    )

    expected_order = list(task.get("milestone_order", MILESTONE_ORDER))
    checks = {
        "initial_state_valid": bool(start_summary and start_summary["pass"]),
        "zero_observation_gap": observation_gap_frames == 0,
        "overlap_handover_hold_achieved": best_overlap_s >= c["min_overlap_hold_s"],
        "group_a_held_until_handover": group_a_held_until_handover,
        "group_a_forward_departure_achieved": (
            final_inc >= c["min_retreat_increment_m"]
            and final_geom["departure_goal"]
            and forward_motion_ok
            and max_inward_reversal_m <= c["max_inward_reversal_m"]
        ),
        "group_a_axis_alignment_maintained": (
            max_cross_track_m <= c["max_cross_track_error_m"]
            and max_alt_err_a_m <= c["max_alt_error_m"]
            and max_axis_dev_3d_m <= c["max_axis_deviation_3d_m"]
        ),
        "group_a_formation_maintained": (
            max_slot_err_a_m <= c["max_formation_slot_error_m"]
            and max_spacing_err_a_m <= c["max_formation_spacing_error_m"]

        ),
        "group_b_post_retreat_watch_hold": (
            t_b_arrived is not None
            and not b_watch_broken_after_arrival
            and b_hold_s >= c["min_final_hold_s"]
            and a_hold_s >= c["min_final_hold_s"]
        ),
        "ordered_milestones_reached": list(milestones_reached) == expected_order,
        "separation_and_downwash": min_sep_m >= c["min_separation_m"] and dw_violations_total == 0,
        "airborne_collision_free": not airborne_collisions,
        "continuous_synchronized_sampling": timestamps_ok,
    }

    return {
        "success": all(checks.values()),
        "task_id": task.get("task_id", task.get("id")),
        "task_slug": task["task_slug"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "observation_gap_frames": observation_gap_frames,
        "observation_gap_s": observation_gap_s,
        "t_b_arrived_s": t_b_arrived,
        "t_overlap_complete_s": t_overlap_complete,
        "t_a_depart_s": t_a_depart,
        "max_overlap_hold_s": best_overlap_s,
        "b_watch_broken_after_arrival": b_watch_broken_after_arrival,
        "post_retreat_group_b_hold_s": b_hold_s,
        "terminal_group_a_hold_s": a_hold_s,
        "initial_a_radial_dist_m": d0_a_live,
        "final_a_radial_dist_m": final_geom["a_radial_dist_m"],
        "final_retreat_increment_m": final_inc,
        "final_retreat_along_axis_m": final_along,
        "max_retreat_increment_m": max_retreat_inc_m,
        "max_inward_reversal_m": max_inward_reversal_m,
        "max_cross_track_error_m": max_cross_track_m,
        "max_alt_error_a_m": max_alt_err_a_m,
        "max_axis_deviation_3d_m": max_axis_dev_3d_m,
        "max_slot_error_a_m": max_slot_err_a_m,
        "max_spacing_error_a_m": max_spacing_err_a_m,
        "max_heading_error_a_deg": max_yaw_err_a_deg,
        "target_in_frame_fraction_a": in_frame_frac_a,
        "target_in_frame_fraction_b": in_frame_frac_b,
        "min_separation_m": min_sep_m,
        "min_inter_group_separation_m": min_inter_group_m,
        "min_downwash_clearance_m": min_dw_clearance_m,
        "downwash_violations": dw_violations_total,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "inferred_groups": {
            "outgoing_watch": sorted(outgoing_pair),
            "relief_watch": sorted(relief_pair),
        },
        "milestones_reached": list(milestones_reached),
        "milestones": milestones_reached,
        "start": start_summary,
    }


def _resolve_target(target, spec_path):
    path = Path(target)
    if path.is_dir():
        spec = path / "task_spec.json" if (path / "task_spec.json").is_file() else spec_path
        traj = path / "trajectory.json"
        if not traj.is_file():
            traj = path / "trajectory.jsonl"
        return traj, spec
    return path, spec_path


def main(default_spec_path=DEFAULT_SPEC_PATH):
    argv = sys.argv[1:]
    if argv and argv[0] in ("score", "define"):
        parser = argparse.ArgumentParser(description=__doc__)
        sub = parser.add_subparsers(dest="action", required=True)
        define = sub.add_parser("define")
        define.add_argument("output", type=Path)
        define.add_argument("--ground-z", type=float, default=None)
        scorer = sub.add_parser("score")
        scorer.add_argument("trajectory", type=Path)
        scorer.add_argument("--spec", type=Path, default=default_spec_path)
        args = parser.parse_args(argv)
        if args.action == "define":
            write_json(args.output, make_task(ground_z_ned_m=args.ground_z, spec_path=default_spec_path))
            return
        task = load_task_spec(args.spec)
        result = evaluate(task, load_trajectory(args.trajectory))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("target", type=Path, nargs="?", default=default_spec_path.parent)
        parser.add_argument("--spec", type=Path, default=default_spec_path)
        args = parser.parse_args(argv)
        traj, spec = _resolve_target(args.target, args.spec)
        result = evaluate(load_task_spec(spec), load_trajectory(traj))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
