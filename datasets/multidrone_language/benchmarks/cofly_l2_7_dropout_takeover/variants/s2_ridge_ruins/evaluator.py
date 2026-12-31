"""Role-agnostic, observation-driven evaluator for CoFly-S L2-7 S2 (AncientRuins Beacons & StoneArch Dropout Takeover)."""
import argparse
import copy
from itertools import permutations
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_7_dropout_takeover.motor_loss import observed_motor_loss
from cofly_l2_shared.telemetry import attach_dropout_event, dropout_events, invalid_telemetry, telemetry_error

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
TASK_ID = "L2-7__s2_ridge_ruins"
PARENT_TASK_ID = "L2-7"
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"

PHASE_ORDER = (
    "initial_diamond_formation",
    "pre_fault_beacons_inspected",
    "dropout_triggered",
    "triangle_reconfig_converged",
    "arch_takeover_hold",
    "downstream_triangle_hold",
)


def load_task_spec(path=None):
    """Load the CoFly-S L2-7 S2 task specification JSON."""
    p = Path(path) if path is not None else DEFAULT_SPEC_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap(degrees):
    return (float(degrees) + 180.0) % 360.0 - 180.0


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


def yaw_quat(yaw_deg, pitch_deg=0.0):
    """Build NED quaternion xyzw from yaw (deg, +X->+Y) and pitch (deg, +up/-down)."""
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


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


def heading_axes(heading_deg):
    """Return horizontal unit vectors (forward_xy, left_xy, right_xy) in NED (+X=0, +Y=90)."""
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    left = (math.sin(rad), -math.cos(rad))
    return fwd, left, right


def body_slot_to_ned(center_ned, heading_deg, slot_body_m):
    """Map body-frame offset (forward, right, up) into world NED around center_ned."""
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def ground_z_at(site, x_ned_m):
    """Piecewise-linear ground elevation along the AncientRuins hilltop ridge."""
    gz_up = float(site.get("ground_z_upstream_ned_m", site["ground_z_ned_m"]))
    gz_arch = float(site.get("ground_z_arch_ned_m", site["ground_z_ned_m"]))
    gz_dn = float(site.get("ground_z_downstream_ned_m", site["ground_z_ned_m"]))
    if x_ned_m <= -65.0:
        return gz_up
    if x_ned_m < -50.12:
        u = (x_ned_m - (-65.0)) / (-50.12 - (-65.0))
        return gz_up + u * (gz_arch - gz_up)
    if x_ned_m < -42.0:
        u = (x_ned_m - (-50.12)) / (-42.0 - (-50.12))
        return gz_arch + u * (gz_dn - gz_arch)
    return gz_dn


def make_task(ground_z_ned_m=None, split="dev"):
    """Return a task specification copy optionally updated with measured ground_z_ned_m."""
    spec = copy.deepcopy(load_task_spec())
    spec["split"] = split
    if ground_z_ned_m is not None:
        gz = float(ground_z_ned_m)
        spec["site"]["ground_z_ned_m"] = gz
        spec["parameters"]["nominal_agl_m"] = gz - float(spec["parameters"]["flight_z_ned_m"])
    return spec


def _formation_centroid_fit(positions, slots_body_m, heading_deg, names):
    """Permutation-invariant rigid formation slot errors around the observed 3D centroid of `names`."""
    cx = sum(positions[n][0] for n in names) / len(names)
    cy = sum(positions[n][1] for n in names) / len(names)
    cz = sum(positions[n][2] for n in names) / len(names)
    center = [cx, cy, cz]
    slot_bodies = [slots_body_m[k] for k in sorted(slots_body_m)]
    targets = [body_slot_to_ned(center, heading_deg, sb) for sb in slot_bodies]
    best_max = math.inf
    best_errs = None
    for perm in permutations(targets):
        errs = {n: math.dist(positions[n], t) for n, t in zip(names, perm)}
        mx = max(errs.values())
        if mx < best_max:
            best_max = mx
            best_errs = errs
    return center, best_errs, best_max


def _evaluate_triangle_geometry(positions, active_names, c):
    """Scale-tolerant, centroid-relative symmetric 3-drone triangle geometry check."""
    pts = [positions[n] for n in active_names]
    centroid = [sum(p[k] for p in pts) / 3.0 for k in range(3)]
    z_spread = max(p[2] for p in pts) - min(p[2] for p in pts)

    e01 = math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
    e12 = math.hypot(pts[1][0] - pts[2][0], pts[1][1] - pts[2][1])
    e20 = math.hypot(pts[2][0] - pts[0][0], pts[2][1] - pts[0][1])
    edges = sorted([e01, e12, e20])
    min_edge, mid_edge, max_edge = edges

    area2 = abs(
        (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
        - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0])
    )
    min_altitude = (area2 / max_edge) if max_edge > 1e-6 else 0.0
    edge_ratio = (max_edge / min_edge) if min_edge > 1e-6 else math.inf
    sym_diff_ratio = (min(mid_edge - min_edge, max_edge - mid_edge) / max_edge) if max_edge > 1e-6 else math.inf

    tri_geom_ok = (
        z_spread <= c["triangle_max_z_spread_m"]
        and min_edge >= c["min_separation_m"]
        and max_edge <= c["triangle_max_edge_m"]
        and edge_ratio <= c["triangle_max_edge_ratio"]
        and min_altitude >= c["triangle_min_altitude_m"]
        and sym_diff_ratio <= c["triangle_max_sym_diff_ratio"]
    )
    return {
        "centroid_ned_m": centroid,
        "edges_m": edges,
        "min_edge_m": min_edge,
        "max_edge_m": max_edge,
        "edge_ratio": edge_ratio,
        "min_altitude_m": min_altitude,
        "sym_diff_ratio": sym_diff_ratio,
        "z_spread_m": z_spread,
        "geom_ok": tri_geom_ok,
    }


def _landmark_visible_to_agent(agent_row, anchors_ned):
    """Return True if any 3D anchor of a landmark falls inside the drone's camera FOV."""
    cam = agent_row.get("camera")
    if cam is None:
        return False
    w, h = cam["size_px"]
    aspect = (float(w) / float(h)) if h else (16.0 / 9.0)
    cp = cam["position_world_ned_m"]
    cq = cam["quaternion_xyzw"]
    hfov = float(cam["hfov_deg"])
    return any(projection(pt, cp, cq, hfov, aspect)["in_frame"] for pt in anchors_ned)


def _downwash_safe(positions, c):
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                if dxy < c["min_separation_m"]:
                    return False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                return False
    return True


def frame_geometry(task, agents, *, dropout_agent=None, active_names=None):
    """Compute per-frame role-agnostic geometry, landmark visibility, arch clearance, and safety metrics."""
    site = task["site"]
    c = task["criteria"]
    landmarks = task["landmarks"]
    heading_deg = float(site["heading_deg"])
    if active_names is None:
        active_names = tuple(n for n in NAMES if n != dropout_agent) if dropout_agent else NAMES
    else:
        active_names = tuple(active_names)

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in NAMES}
    heading_errs = {
        n: abs(wrap(yaw_degrees(agents[n]["quaternion_xyzw"]) - heading_deg))
        for n in NAMES
    }
    agls = {n: ground_z_at(site, positions[n][0]) - positions[n][2] for n in NAMES}

    _, d4_errs, max_d4_err = _formation_centroid_fit(
        positions, task["formations"]["diamond_4"]["slots_body_m"], heading_deg, NAMES
    )

    if len(active_names) == 3:
        tri_info = _evaluate_triangle_geometry(positions, active_names, c)
        _, tri_errs, max_tri_slot_err = _formation_centroid_fit(
            positions, task["formations"]["triangle_3"]["slots_body_m"], heading_deg, active_names
        )
    else:
        tri_info = {
            "centroid_ned_m": [0.0, 0.0, 0.0],
            "edges_m": [],
            "min_edge_m": 0.0,
            "max_edge_m": math.inf,
            "edge_ratio": math.inf,
            "min_altitude_m": 0.0,
            "sym_diff_ratio": math.inf,
            "z_spread_m": math.inf,
            "geom_ok": False,
        }
        tri_errs = {}
        max_tri_slot_err = math.inf

    beacon_metrics = {}
    for b_id in ("Beacon_Left", "Beacon_Right"):
        lm = landmarks[b_id]
        bx, by = lm["world_ned_m"][:2]
        anchors = lm["anchor_samples_ned_m"]
        dists = {n: math.hypot(positions[n][0] - bx, positions[n][1] - by) for n in NAMES}
        min_dist = min(dists.values())
        inspected_by = [
            n for n in NAMES
            if c["beacon_min_clearance_m"] <= dists[n] <= c["beacon_inspect_radius_m"]
            and _landmark_visible_to_agent(agents[n], anchors)
        ]
        beacon_metrics[b_id] = {
            "min_dist_xy_m": min_dist,
            "dists_xy_m": dists,
            "inspected_now": bool(inspected_by),
            "inspected_by": inspected_by,
        }

    arch = site["arch"]
    ax, ay = arch["center_ned_m"][:2]
    arch_anchors = arch["anchor_samples_ned_m"]
    arch_x_min, arch_x_max = (float(v) for v in arch["throat_x_range_ned_m"])
    arch_y_min, arch_y_max = (float(v) for v in arch["open_y_range_ned_m"])
    arch_ceil_z = float(arch["ceiling_z_ned_m"])
    pad = float(c["arch_zone_pad_m"])
    ceil_margin = float(c["arch_ceiling_margin_m"])
    wall_margin = float(c.get("arch_wall_margin_m", 0.35))

    arch_dists_xy = {n: math.hypot(positions[n][0] - ax, positions[n][1] - ay) for n in NAMES}
    arch_min_any_dist = min(arch_dists_xy.values())
    # Upstream of StoneArch is x <= arch_x_max (facing +X toward arch)
    arch_active_inspectors = [
        n for n in active_names
        if (
            c["arch_inspect_min_dist_m"] <= arch_dists_xy[n] <= c["arch_inspect_max_dist_m"]
            and positions[n][0] <= arch_x_min
            and (arch_y_min - 2.5) <= positions[n][1] <= (arch_y_max + 2.5)
            and _landmark_visible_to_agent(agents[n], arch_anchors)
        )
    ]
    arch_takeover_closest = min(active_names, key=lambda n: arch_dists_xy[n])
    arch_takeover_dist = arch_dists_xy[arch_takeover_closest]

    arch_clear_by_drone = {}
    in_arch_throat = {}
    for n in NAMES:
        p = positions[n]
        in_x = (arch_x_min - pad) <= p[0] <= (arch_x_max + pad)
        in_arch_throat[n] = in_x
        arch_clear_by_drone[n] = (
            (not in_x)
            or (
                (arch_y_min + wall_margin) <= p[1] <= (arch_y_max - wall_margin)
                and p[2] >= arch_ceil_z + ceil_margin
            )
        )

    min_pair = math.inf
    min_active_pair = math.inf
    min_dropout_to_active = math.inf
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            d3d = math.dist(positions[a], positions[b])
            min_pair = min(min_pair, d3d)
            if dropout_agent is not None and dropout_agent in (a, b):
                min_dropout_to_active = min(min_dropout_to_active, d3d)
            else:
                min_active_pair = min(min_active_pair, d3d)

    return {
        "positions": positions,
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "max_agl_m": max(agls.values()),
        "active_min_agl_m": min(agls[n] for n in active_names),
        "active_max_agl_m": max(agls[n] for n in active_names),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "max_active_speed_mps": max(speeds[n] for n in active_names),
        "heading_errors_deg": heading_errs,
        "max_heading_error_deg": max(heading_errs.values()),
        "max_active_heading_error_deg": max(heading_errs[n] for n in active_names),
        "diamond_slot_errors_m": d4_errs,
        "max_diamond_slot_error_m": max_d4_err,
        "triangle": tri_info,
        "triangle_slot_errors_m": tri_errs,
        "max_triangle_slot_error_m": max_tri_slot_err,
        "beacons": beacon_metrics,
        "arch_min_any_dist_m": arch_min_any_dist,
        "arch_active_dists_m": {n: arch_dists_xy[n] for n in active_names},
        "arch_active_inspectors": arch_active_inspectors,
        "arch_takeover_closest": arch_takeover_closest,
        "arch_takeover_dist_m": arch_takeover_dist,
        "in_arch_throat": in_arch_throat,
        "all_active_arch_clear": all(arch_clear_by_drone[n] for n in active_names),
        "any_active_in_arch": any(in_arch_throat[n] for n in active_names),
        "all_active_past_arch": all(positions[n][0] > arch_x_max for n in active_names),
        "min_pair_m": min_pair,
        "min_active_pair_m": min_active_pair,
        "min_dropout_to_active_m": min_dropout_to_active,
    }


def _dropout_outside_corridor(task, drop_pos, active_positions, landed_state=1):
    """Check whether failed drone is safely outside the active flight corridor without blocking StoneArch."""
    c = task["criteria"]
    site = task["site"]
    corr_y0, corr_y1 = site["corridor"]["y_range_ned_m"]
    arch_x_min, arch_x_max = site["arch"]["throat_x_range_ned_m"]
    margin_y = float(c["dropout_exit_corridor_margin_m"])
    margin_z = float(c["dropout_exit_vertical_margin_m"])

    in_arch_box = (
        (arch_x_min - 3.0) <= drop_pos[0] <= (arch_x_max + 2.0)
        and (corr_y0 - 1.5) <= drop_pos[1] <= (corr_y1 + 1.5)
    )
    if in_arch_box:
        return False

    laterally_outside = (drop_pos[1] >= corr_y1 + margin_y) or (drop_pos[1] <= corr_y0 - margin_y)
    active_min_z = min(p[2] for p in active_positions)
    vertically_above = drop_pos[2] <= active_min_z - margin_z
    safe_ground_landed = landed_state == 0 and drop_pos[2] >= max(p[2] for p in active_positions) + margin_z
    return laterally_outside or vertically_above or safe_ground_landed


def evaluate(task, frames):
    """Score a 4-drone CoFly-S L2-7 S2 AncientRuins beacons + StoneArch dropout takeover trajectory."""
    frames = attach_dropout_event(frames)
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    site = task["site"]
    nominal_agl = float(task["parameters"]["nominal_agl_m"])

    prescan_events = [ev for f in frames for ev in dropout_events(f)]
    if len(prescan_events) == 1 and prescan_events[0].get("agent") in NAMES:
        inferred_dropout = prescan_events[0]["agent"]
        inferred_active = tuple(n for n in NAMES if n != inferred_dropout)
    else:
        inferred_dropout = None
        inferred_active = NAMES[:3]

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest_3d = math.inf
    closest_failed_3d = math.inf
    downwash_ok = True
    airborne_collisions, ground_contacts = set(), set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_pos = {}

    min_agl = math.inf
    max_agl = -math.inf

    reached = {}
    phase_idx = 0
    start_summary = None
    final_summary = None

    beacon_right_inspected = False
    beacon_left_inspected = False
    beacon_clearance_ok = True
    arch_min_dist_pre_drop = math.inf

    logged_dropout_events = []
    dropout_event_t_s = None
    dropout_safe_exit_ok = True
    dropout_ever_outside_corridor = False
    dropout_blocks_arch = False
    dropout_min_active_clr_settled = math.inf

    reconfig_hold_since = None
    reconfig_latency_s = None
    arch_hold_since = None
    arch_holder_agent = None
    inferred_takeover = None
    best_arch_hold_s = 0.0

    arch_entered_by_active = False
    arch_clearance_ok = True
    arch_traversed_downstream = False

    downstream_hold_since = None
    best_downstream_hold_s = 0.0

    corr_y0, corr_y1 = site["corridor"]["y_range_ned_m"]
    arch_x_min, arch_x_max = site["arch"]["throat_x_range_ned_m"]
    ds_x_min = float(c["downstream_min_x_ned_m"])
    ds_y_min, ds_y_max = c["downstream_y_range_ned_m"]

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Frame {index}: expected {NAMES}, got {sorted(agents)}")

        gap = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap <= c["max_sample_gap_s"])
        prev_ns = stamp

        points = {}
        for n in NAMES:
            row = agents[n]
            if type(row["collision"]) is not bool:
                raise ValueError(f"Frame {index} {n}: missing boolean collision")
            p = row["position_world_ned_m"]
            agl = ground_z_at(site, p[0]) - p[2]
            if row["collision"]:
                (airborne_collisions if agl > c["ground_contact_margin_m"] else ground_contacts).add(n)
            if n in last_pos:
                path_length[n] += math.dist(last_pos[n], p)
            last_pos[n] = p
            points[n] = p
            if "camera" in row:
                timestamps_ok &= row["camera"]["simulation_timestamp_ns"] == stamp
            else:
                timestamps_ok &= n == inferred_dropout and index >= prescan_events[0]["frame"]

        geom = frame_geometry(
            task,
            agents,
            dropout_agent=inferred_dropout,
            active_names=inferred_active,
        )
        live_names = NAMES if inferred_dropout is None or index < prescan_events[0]["frame"] else inferred_active
        min_agl = min(min_agl, *(geom["agls_m"][n] for n in live_names))
        max_agl = max(max_agl, *(geom["agls_m"][n] for n in live_names))
        closest_3d = min(closest_3d, geom["min_pair_m"])
        if dropout_event_t_s is not None:
            closest_failed_3d = min(closest_failed_3d, geom["min_dropout_to_active_m"])
        downwash_ok &= _downwash_safe(points, c)

        agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
        active_agl_ok = c["min_agl_m"] <= geom["active_min_agl_m"] and geom["active_max_agl_m"] <= c["max_agl_m"]

        for b_id in ("Beacon_Left", "Beacon_Right"):
            if geom["beacons"][b_id]["min_dist_xy_m"] < c["beacon_min_clearance_m"]:
                beacon_clearance_ok = False

        for ev in dropout_events(frame):
            logged_dropout_events.append({"frame": index, "t_s": t_s, **ev})
            if inferred_dropout is not None and ev.get("agent") == inferred_dropout and dropout_event_t_s is None:
                dropout_event_t_s = t_s

        if index == 0:
            start_agl_err = max(abs(a - nominal_agl) for a in geom["agls_m"].values())
            all_upstream = all(points[n][0] <= c["start_max_x_ned_m"] for n in NAMES)
            start_ok = (
                all_upstream
                and geom["max_diamond_slot_error_m"] <= c["start_slot_error_m"]
                and start_agl_err <= c["start_agl_error_m"]
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                and agl_ok
            )
            start_summary = {
                "max_slot_error_m": geom["max_diamond_slot_error_m"],
                "max_agl_error_m": start_agl_err,
                "max_speed_mps": geom["max_speed_mps"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "all_upstream": all_upstream,
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached["initial_diamond_formation"] = {"frame": index, "t_s": t_s}
                phase_idx = 1

        if dropout_event_t_s is None:
            arch_min_dist_pre_drop = min(arch_min_dist_pre_drop, geom["arch_min_any_dist_m"])
            if geom["beacons"]["Beacon_Right"]["inspected_now"]:
                beacon_right_inspected = True
            if geom["beacons"]["Beacon_Left"]["inspected_now"]:
                beacon_left_inspected = True
            if (
                phase_idx == 1
                and beacon_right_inspected
                and beacon_left_inspected
                and arch_min_dist_pre_drop >= c["arch_min_unvisited_dist_before_drop_m"]
                and agl_ok
            ):
                reached["pre_fault_beacons_inspected"] = {"frame": index, "t_s": t_s}
                phase_idx = 2

        if phase_idx == 2 and dropout_event_t_s is not None:
            reached["dropout_triggered"] = {
                "frame": index,
                "t_s": t_s,
                "dropout_agent": inferred_dropout,
            }
            phase_idx = 3

        if dropout_event_t_s is not None and inferred_dropout is not None:
            d_pos = points[inferred_dropout]
            d_spd = geom["speeds_mps"][inferred_dropout]
            d_landed = agents[inferred_dropout].get("landed_state", 1)
            active_pts = [points[n] for n in inferred_active]

            if (
                (arch_x_min - 2.5) <= d_pos[0] <= (arch_x_max + 1.5)
                and (corr_y0 - 1.0) <= d_pos[1] <= (corr_y1 + 1.0)
            ):
                dropout_blocks_arch = True

            outside_now = _dropout_outside_corridor(task, d_pos, active_pts, landed_state=d_landed)
            if outside_now:
                dropout_ever_outside_corridor = True
            if t_s >= dropout_event_t_s + c["dropout_settle_grace_s"]:
                dropout_min_active_clr_settled = min(
                    dropout_min_active_clr_settled, geom["min_dropout_to_active_m"]
                )
                if (
                    (not outside_now)
                    or d_spd > c["dropout_park_max_speed_mps"]
                    or geom["min_dropout_to_active_m"] < c["dropout_min_active_clearance_m"]
                ):
                    dropout_safe_exit_ok = False

            tri_ok = (
                geom["triangle"]["geom_ok"]
                and geom["max_active_heading_error_deg"] <= c["triangle_heading_error_deg"]
                and active_agl_ok
            )

            if (
                phase_idx == 3
                and tri_ok
                and geom["max_active_speed_mps"] <= c["triangle_reconfig_max_speed_mps"]
                and geom["min_dropout_to_active_m"] >= c["dropout_min_active_clearance_m"]
            ):
                reconfig_hold_since = t_s if reconfig_hold_since is None else reconfig_hold_since
                if t_s - reconfig_hold_since >= c["triangle_reconfig_hold_s"]:
                    reconfig_latency_s = t_s - dropout_event_t_s
                    reached["triangle_reconfig_converged"] = {
                        "frame": index,
                        "t_s": t_s,
                        "reconfig_latency_s": reconfig_latency_s,
                        "triangle_edges_m": geom["triangle"]["edges_m"],
                    }
                    phase_idx = 4
            elif phase_idx == 3:
                reconfig_hold_since = None

            arch_inspectors = geom["arch_active_inspectors"]
            arch_inspect_ok = (
                phase_idx == 4
                and tri_ok
                and bool(arch_inspectors)
                and geom["max_active_speed_mps"] <= c["arch_hold_max_speed_mps"]
            )
            if arch_inspect_ok:
                holder = arch_inspectors[0]
                if arch_hold_since is None or arch_holder_agent not in arch_inspectors:
                    arch_hold_since = t_s
                    arch_holder_agent = holder
                cur_arch_hold = t_s - arch_hold_since
                best_arch_hold_s = max(best_arch_hold_s, cur_arch_hold)
                if cur_arch_hold >= c["arch_hold_s"]:
                    inferred_takeover = arch_holder_agent
                    reached["arch_takeover_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "takeover_agent": inferred_takeover,
                        "arch_hold_s": cur_arch_hold,
                    }
                    phase_idx = 5
            elif phase_idx == 4:
                arch_hold_since = None
                arch_holder_agent = None

            if phase_idx >= 4:
                if geom["any_active_in_arch"]:
                    arch_entered_by_active = True
                if not geom["all_active_arch_clear"]:
                    arch_clearance_ok = False
                if phase_idx >= 5 and arch_entered_by_active and geom["all_active_past_arch"]:
                    arch_traversed_downstream = True

            in_downstream = all(
                points[n][0] >= ds_x_min and ds_y_min <= points[n][1] <= ds_y_max
                for n in inferred_active
            )
            downstream_ok = (
                phase_idx >= 5
                and arch_traversed_downstream
                and arch_clearance_ok
                and tri_ok
                and in_downstream
                and geom["max_active_heading_error_deg"] <= c["goal_heading_error_deg"]
                and geom["max_active_speed_mps"] <= c["goal_hold_max_speed_mps"]
            )
            if downstream_ok:
                downstream_hold_since = t_s if downstream_hold_since is None else downstream_hold_since
                cur_ds_hold = t_s - downstream_hold_since
                best_downstream_hold_s = max(best_downstream_hold_s, cur_ds_hold)
                if phase_idx == 5 and cur_ds_hold >= c["joint_hold_s"]:
                    reached["downstream_triangle_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "goal_hold_s": cur_ds_hold,
                    }
                    phase_idx = 6
            elif phase_idx >= 5:
                downstream_hold_since = None

        final_summary = {
            "active_centroid_ned_m": geom["triangle"]["centroid_ned_m"],
            "triangle_edges_m": geom["triangle"]["edges_m"],
            "triangle_edge_ratio": geom["triangle"]["edge_ratio"],
            "triangle_min_altitude_m": geom["triangle"]["min_altitude_m"],
            "active_max_triangle_slot_error_m": geom["max_triangle_slot_error_m"],
            "active_max_speed_mps": geom["max_active_speed_mps"],
            "active_max_heading_error_deg": geom["max_active_heading_error_deg"],
            "dropout_pos_ned_m": list(points[inferred_dropout]) if inferred_dropout else None,
            "dropout_speed_mps": geom["speeds_mps"][inferred_dropout] if inferred_dropout else None,
        }

    explicit_event_valid = (
        len(logged_dropout_events) == 1
        and inferred_dropout is not None
        and logged_dropout_events[0].get("agent") == inferred_dropout
        and observed_motor_loss(frames, logged_dropout_events[0])
    )
    arch_unvisited_before_drop = arch_min_dist_pre_drop >= c["arch_min_unvisited_dist_before_drop_m"]

    final_ds_ok = False
    if frames and inferred_dropout is not None:
        last_geom = frame_geometry(task, frames[-1]["agents"], dropout_agent=inferred_dropout, active_names=inferred_active)
        final_ds_ok = (
            last_geom["triangle"]["geom_ok"]
            and all(
                last_geom["positions"][n][0] >= ds_x_min
                and ds_y_min <= last_geom["positions"][n][1] <= ds_y_max
                for n in inferred_active
            )
            and last_geom["max_active_speed_mps"] <= c["goal_hold_max_speed_mps"]
            and last_geom["max_active_heading_error_deg"] <= c["goal_heading_error_deg"]
        )

    checks = {
        "initial_diamond_formation": bool(start_summary and start_summary["pass"]),
        "pre_fault_beacons_inspected": (
            beacon_right_inspected
            and beacon_left_inspected
            and beacon_clearance_ok
            and arch_unvisited_before_drop
        ),
        "explicit_dropout_event": explicit_event_valid,
        "dropout_safe_exit": (
            inferred_dropout is not None
            and dropout_ever_outside_corridor
            and dropout_safe_exit_ok
            and not dropout_blocks_arch
        ),
        "triangle_reconfig_within_deadline": (
            reconfig_latency_s is not None and reconfig_latency_s <= c["reconfig_deadline_s"]
        ),
        "arch_takeover_arrival_and_hold": (
            "arch_takeover_hold" in reached and best_arch_hold_s >= c["arch_hold_s"]
        ),
        "arch_safe_transit": (
            arch_entered_by_active and arch_clearance_ok and arch_traversed_downstream
        ),
        "downstream_triangle_arrival_and_hold": (
            "downstream_triangle_hold" in reached
            and best_downstream_hold_s >= c["joint_hold_s"]
            and final_ds_ok
        ),
        "ordered_milestones_reached": tuple(reached) == PHASE_ORDER,
        "altitude_and_corridor_clearance": c["min_agl_m"] <= min_agl and max_agl <= c["max_agl_m"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest_3d >= c["min_separation_m"] and downwash_ok,
        "collision_free": not airborne_collisions and not ground_contacts,
    }

    duration_s = (prev_ns - first_ns) / 1e9
    return {
        "success": all(checks.values()),
        "task_id": TASK_ID,
        "parent_task_id": PARENT_TASK_ID,
        "checks": checks,
        "frames": len(frames),
        "duration_s": duration_s,
        "max_sample_gap_s": max_gap_s,
        "t_drop_s": dropout_event_t_s,
        "inferred_roles": {
            "dropout_agent": inferred_dropout,
            "active_agents": list(inferred_active) if inferred_dropout is not None else [],
            "takeover_agent": inferred_takeover,
        },
        "reconfig_deadline_s": c["reconfig_deadline_s"],
        "reconfig_latency_s": reconfig_latency_s,
        "arch_hold_s": best_arch_hold_s,
        "goal_hold_s": best_downstream_hold_s,
        "arch_min_dist_before_drop_m": arch_min_dist_pre_drop,
        "dropout_min_active_clearance_settled_m": (
            dropout_min_active_clr_settled if dropout_min_active_clr_settled < math.inf else None
        ),
        "min_agl_m": min_agl,
        "max_agl_m": max_agl,
        "min_separation_m": closest_3d,
        "min_separation_from_failed_m": closest_failed_3d if closest_failed_3d < math.inf else None,
        "downwash_safe": downwash_ok,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "dropout_event": logged_dropout_events[0] if logged_dropout_events else None,
        "phases_reached": list(reached),
        "phases": reached,
        "start": start_summary,
        "final": final_summary,
    }


def load_trajectory(path):
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(p.read_text(encoding="utf-8"))
    return data["frames"] if isinstance(data, dict) else data


def score_run(directory):
    d = Path(directory)
    task_file = d / "task_spec.json" if (d / "task_spec.json").is_file() else d / "task.json"
    traj_file = d / "trajectory.json" if (d / "trajectory.json").is_file() else d / "trajectory.jsonl"
    return evaluate(load_task_spec(task_file), load_trajectory(traj_file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p_def = sub.add_parser("define")
    p_def.add_argument("output", type=Path)
    p_def.add_argument("--ground-z", type=float, default=None)
    p_score = sub.add_parser("score")
    p_score.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task(ground_z_ned_m=args.ground_z))
    else:
        res = score_run(args.directory)
        print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if res["success"] else 1)


if __name__ == "__main__":
    main()
