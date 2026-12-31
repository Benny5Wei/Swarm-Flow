"""Purely behavioral, role-agnostic observed-state evaluator for CoFly-S L2-12 (Leapfrog Advance: Start -> Windows)."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[1])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "task_spec.json"


def load_task_spec(path=DEFAULT_SPEC_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap(degrees):
    return (float(degrees) + 180.0) % 360.0 - 180.0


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


def _unordered_2v2_partitions(names):
    """Return all 3 unordered 2v2 partitions of 4 drones as sorted 2-tuples."""
    seen = set()
    parts = []
    name_set = set(names)
    for pair in combinations(names, 2):
        p1 = tuple(sorted(pair))
        p2 = tuple(sorted(name_set - set(pair)))
        key = tuple(sorted((p1, p2)))
        if key not in seen:
            seen.add(key)
            parts.append((p1, p2))
    return parts


def _corridor_axes(task):
    """Compute normalized origin->destination forward unit vector and perpendicular lateral unit vector."""
    origin_xy = task["landmarks"]["start_landmark"]["center_world_ned_m"][:2]
    destination_xy = task["landmarks"]["dest_landmark"]["center_world_ned_m"][:2]
    dx = float(destination_xy[0]) - float(origin_xy[0])
    dy = float(destination_xy[1]) - float(origin_xy[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        raise ValueError("Start and destination landmarks must be distinct")
    u_fwd = (dx / norm, dy / norm)
    u_perp = (-u_fwd[1], u_fwd[0])
    return (float(origin_xy[0]), float(origin_xy[1])), u_fwd, u_perp


def _project_corridor(pos_ned, origin_xy, u_fwd, u_perp):
    dx = float(pos_ned[0]) - origin_xy[0]
    dy = float(pos_ned[1]) - origin_xy[1]
    return dx * u_fwd[0] + dy * u_fwd[1], dx * u_perp[0] + dy * u_perp[1]


def _downwash_metrics(positions, criteria):
    z_same = criteria["downwash_z_same_layer_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i in range(len(NAMES)):
        pa = positions[NAMES[i]]
        for j in range(i + 1, len(NAMES)):
            pb = positions[NAMES[j]]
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


def _drone_at_destination(task, ag):
    """Check whether a single drone is in the arched window standoff shell with destination in FOV."""
    c = task["criteria"]
    destination = task["landmarks"]["dest_landmark"]
    center = destination["center_world_ned_m"]
    anchors = destination["anchor_samples_ned_m"]
    ground_z_up = float(task["site"]["ground_z_up_m"])

    pos = ag["position_world_ned_m"]
    spd = math.hypot(*ag["velocity_world_ned_mps"])
    yaw = yaw_degrees(ag["quaternion_xyzw"])
    r_xy = math.hypot(pos[0] - center[0], pos[1] - center[1])
    alt_up = -float(pos[2])
    agl = alt_up - ground_z_up
    inward_yaw = math.degrees(math.atan2(center[1] - pos[1], center[0] - pos[0]))
    yaw_err = abs(wrap(yaw - inward_yaw))

    cam = ag["camera"]
    aspect = cam["size_px"][0] / cam["size_px"][1]
    vis = sum(
        int(projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
        for pt in anchors
    )

    in_band = (
        c["standoff_min_dist_xy_m"] <= r_xy <= c["standoff_max_dist_xy_m"]
        and c["standoff_min_alt_up_m"] <= alt_up <= c["standoff_max_alt_up_m"]
        and agl >= c["min_agl_m"]
    )
    at_destination = in_band and yaw_err <= c["standoff_heading_error_deg"] and vis >= c["min_visible_anchors"]
    return {
        "at_destination": at_destination,
        "in_band": in_band,
        "r_xy_m": r_xy,
        "alt_up_m": alt_up,
        "agl_m": agl,
        "inward_heading_error_deg": yaw_err,
        "visible_anchors": vis,
        "speed_mps": spd,
    }


def _abreast_formation_metrics(positions, yaws, c):
    """Evaluate free-centroid, rotation-invariant 4-drone line-abreast geometry."""
    pts = [positions[n] for n in NAMES]
    ys = [yaws[n] for n in NAMES]
    sx = sum(math.cos(math.radians(y)) for y in ys)
    sy = sum(math.sin(math.radians(y)) for y in ys)
    mean_yaw = math.degrees(math.atan2(sy, sx)) if math.hypot(sx, sy) > 1e-9 else ys[0]
    max_yaw_spread = max(abs(wrap(y - mean_yaw)) for y in ys)

    rad = math.radians(mean_yaw)
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)

    fwd_offs = [(p[0] - cx) * fwd[0] + (p[1] - cy) * fwd[1] for p in pts]
    right_offs = sorted((p[0] - cx) * right[0] + (p[1] - cy) * right[1] for p in pts)
    gaps = [right_offs[i + 1] - right_offs[i] for i in range(len(right_offs) - 1)]

    z_spread = max(p[2] for p in pts) - min(p[2] for p in pts)
    max_collinear_err = max(abs(v) for v in fwd_offs)
    min_gap = min(gaps)
    max_gap = max(gaps)
    gap_spread = max_gap - min_gap

    abreast_ok = (
        z_spread <= float(c["rally_max_alt_spread_m"])
        and max_yaw_spread <= float(c["rally_heading_spread_deg"])
        and max_collinear_err <= float(c["rally_collinearity_tol_m"])
        and min_gap >= float(c["min_separation_m"])
        and max_gap <= float(c["rally_max_spacing_m"])
        and gap_spread <= float(c["rally_spacing_spread_m"])
    )
    return {
        "abreast_ok": abreast_ok,
        "centroid_ned_m": [cx, cy, sum(p[2] for p in pts) / len(pts)],
        "mean_yaw_deg": mean_yaw,
        "max_yaw_spread_deg": max_yaw_spread,
        "z_spread_m": z_spread,
        "max_collinearity_error_m": max_collinear_err,
        "lateral_gaps_m": gaps,
        "min_gap_m": min_gap,
        "max_gap_m": max_gap,
        "gap_spread_m": gap_spread,
    }


def _pair_lane_metrics(positions, speeds, s_vals, p_vals, pair_a, pair_b, lane_sign=None):
    pa_s = [s_vals[n] for n in pair_a]
    pb_s = [s_vals[n] for n in pair_b]
    pa_p = [p_vals[n] for n in pair_a]
    pb_p = [p_vals[n] for n in pair_b]

    mean_sa = 0.5 * sum(pa_s)
    mean_sb = 0.5 * sum(pb_s)
    mean_pa = 0.5 * sum(pa_p)
    mean_pb = 0.5 * sum(pb_p)

    if lane_sign is None:
        lane_sign = 1.0 if mean_pb >= mean_pa else -1.0
    if lane_sign > 0:
        lane_gap = min(pb_p) - max(pa_p)
    else:
        lane_gap = min(pa_p) - max(pb_p)

    return {
        "lane_sign": lane_sign,
        "lane_gap_m": lane_gap,
        "mean_s": {pair_a: mean_sa, pair_b: mean_sb},
        "mean_perp": {pair_a: mean_pa, pair_b: mean_pb},
        "fwd_spread": {pair_a: abs(pa_s[0] - pa_s[1]), pair_b: abs(pb_s[0] - pb_s[1])},
        "max_speed": {pair_a: max(speeds[n] for n in pair_a), pair_b: max(speeds[n] for n in pair_b)},
    }


def frame_metrics(task, agents, pair_a=None, pair_b=None):
    """Compute per-frame corridor, safety, AGL, and destination-rally metrics."""
    c = task["criteria"]
    origin_xy, u_fwd, u_perp = _corridor_axes(task)
    ground_z_up = float(task["site"]["ground_z_up_m"])
    origin_xy = task["landmarks"]["start_landmark"]["center_world_ned_m"][:2]

    if pair_a is None or pair_b is None:
        pair_a = ("Drone1", "Drone2")
        pair_b = ("Drone3", "Drone4")
    else:
        pair_a = tuple(sorted(pair_a))
        pair_b = tuple(sorted(pair_b))

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in NAMES}
    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in NAMES}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c)
    abreast = _abreast_formation_metrics(positions, yaws, c)

    s_vals = {}
    p_vals = {}
    agls = {}
    destination_info = {}
    per_agent = {}
    for n in NAMES:
        pos = positions[n]
        sf, sp = _project_corridor(pos, origin_xy, u_fwd, u_perp)
        s_vals[n] = sf
        p_vals[n] = sp
        agl = (-float(pos[2])) - ground_z_up
        agls[n] = agl
        si = _drone_at_destination(task, agents[n])
        destination_info[n] = si
        per_agent[n] = {
            "s_fwd_m": sf,
            "s_perp_m": sp,
            "origin_dist_xy_m": math.hypot(pos[0] - origin_xy[0], pos[1] - origin_xy[1]),
            "destination_dist_xy_m": si["r_xy_m"],
            "destination_visible_anchors": si["visible_anchors"],
            "at_destination": si["at_destination"],
            "agl_m": agl,
            "speed_mps": speeds[n],
            "yaw_deg": yaws[n],
        }

    pm = _pair_lane_metrics(positions, speeds, s_vals, p_vals, pair_a, pair_b)
    sa = pm["mean_s"][pair_a]
    sb = pm["mean_s"][pair_b]
    if sa >= sb + c["overtake_lead_margin_m"]:
        leader = "Pair1"
    elif sb >= sa + c["overtake_lead_margin_m"]:
        leader = "Pair2"
    else:
        leader = None

    all_at_destination = all(destination_info[n]["at_destination"] for n in NAMES)
    all_in_destination_band = all(destination_info[n]["in_band"] for n in NAMES)
    rally_ok = all_at_destination and abreast["abreast_ok"]
    rally_steady = rally_ok and max(speeds.values()) <= c["max_hold_speed_mps"]

    return {
        "agents": per_agent,
        "pair_a": pair_a,
        "pair_b": pair_b,
        "lane_gap_m": pm["lane_gap_m"],
        "lane_sign": pm["lane_sign"],
        "pair_mean_s_m": {"Pair1": sa, "Pair2": sb},
        "pair_fwd_spread_m": {"Pair1": pm["fwd_spread"][pair_a], "Pair2": pm["fwd_spread"][pair_b]},
        "pair_max_speed_mps": {"Pair1": pm["max_speed"][pair_a], "Pair2": pm["max_speed"][pair_b]},
        "leader": leader,
        "abreast": abreast,
        "all_at_destination": all_at_destination,
        "all_in_destination_band": all_in_destination_band,
        "rally_ok": rally_ok,
        "rally_steady": rally_steady,
        "min_agl_m": min(agls.values()),
        "max_speed_mps": max(speeds.values()),
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def _evaluate_partition(task, frames, pair_a, pair_b, common_safety):
    """Run the purely behavioral leapfrog state machine for a candidate 2+2 partition."""
    c = task["criteria"]
    origin_xy, u_fwd, u_perp = _corridor_axes(task)
    origin_xy = task["landmarks"]["start_landmark"]["center_world_ned_m"][:2]
    ground_z_up = float(task["site"]["ground_z_up_m"])

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns

    milestones = {}
    start_metrics = None

    state = "step1"  # step1 -> overtake -> rally
    lane_sign = None
    s0_map = {}
    first_mover = None
    first_holder = None
    s_holder_anchor = None

    overwatch_pair = None
    overtaker_pair = None
    s_overwatch_anchor = None

    step1_cur_start_ns = None
    step1_best_hold_s = 0.0
    swap_cur_start_ns = None
    swap_hold_durations = []
    swap_count = 0
    leader_seq = []

    overwatch_hold_violation = False
    violation_reasons = []
    min_leapfrog_lane_gap_m = math.inf
    min_overtake_lane_gap_m = math.inf
    leapfrog_lanes_ok = True

    rally_cur_start_ns = None
    rally_best_hold_s = 0.0
    rally_last_start_ns = None

    def pair_tag(pair):
        return "Pair1" if pair == pair_a else "Pair2"

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        t_s = (stamp - first_ns) / 1e9

        positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
        speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in NAMES}
        s_vals = {}
        p_vals = {}
        for n in NAMES:
            s_vals[n], p_vals[n] = _project_corridor(positions[n], origin_xy, u_fwd, u_perp)

        pm = _pair_lane_metrics(positions, speeds, s_vals, p_vals, pair_a, pair_b, lane_sign=lane_sign)
        if lane_sign is None:
            lane_sign = pm["lane_sign"]

        sa = pm["mean_s"][pair_a]
        sb = pm["mean_s"][pair_b]
        spda = pm["max_speed"][pair_a]
        spdb = pm["max_speed"][pair_b]
        fwda = pm["fwd_spread"][pair_a]
        fwdb = pm["fwd_spread"][pair_b]
        lane_gap = pm["lane_gap_m"]

        all_in_destination_band = all(_drone_at_destination(task, agents[n])["in_band"] for n in NAMES)

        if index == 0:
            s0_map = {pair_a: sa, pair_b: sb}
            max_origin_dist = max(
                math.hypot(positions[n][0] - origin_xy[0], positions[n][1] - origin_xy[1]) for n in NAMES
            )
            max_spd0 = max(speeds.values())
            start_ok = (
                max_origin_dist <= c["start_origin_max_dist_xy_m"]
                and all(_drone_at_destination(task, agents[n])["visible_anchors"] >= c["min_visible_anchors"]
                        for n in NAMES)
                and max_spd0 <= c["max_start_speed_mps"]
                and lane_gap >= c["min_lane_separation_m"]
                and fwda <= c["max_pair_fwd_spread_m"]
                and fwdb <= c["max_pair_fwd_spread_m"]
            )
            start_metrics = {
                "pass": start_ok,
                "max_origin_dist_xy_m": max_origin_dist,
                "max_speed_mps": max_spd0,
                "lane_gap_m": lane_gap,
                "max_pair_fwd_spread_m": max(fwda, fwdb),
            }
            if start_ok:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

        if "initial_staging" in milestones:
            # Enforce parallel lane separation throughout overtakes (Step 1 + Swaps #1 & #2)
            if state != "rally":
                min_leapfrog_lane_gap_m = min(min_leapfrog_lane_gap_m, lane_gap)
                if lane_gap < c["min_lane_separation_m"]:
                    leapfrog_lanes_ok = False
                if state == "overtake" and abs(sa - sb) <= 6.0:
                    min_overtake_lane_gap_m = min(min_overtake_lane_gap_m, lane_gap)

            if state == "step1":
                a_moving = spda > c["max_hold_speed_mps"] or abs(sa - s0_map[pair_a]) > c["anchor_drift_tol_m"]
                b_moving = spdb > c["max_hold_speed_mps"] or abs(sb - s0_map[pair_b]) > c["anchor_drift_tol_m"]

                if first_mover is None:
                    if a_moving and b_moving:
                        overwatch_hold_violation = True
                        violation_reasons.append(f"t={t_s:.2f}s: both pairs advanced simultaneously from staging")
                    elif a_moving:
                        first_mover, first_holder = pair_a, pair_b
                        s_holder_anchor = s0_map[pair_b]
                    elif b_moving:
                        first_mover, first_holder = pair_b, pair_a
                        s_holder_anchor = s0_map[pair_a]

                if first_mover is not None:
                    s_m = pm["mean_s"][first_mover]
                    s_h = pm["mean_s"][first_holder]
                    spd_m = pm["max_speed"][first_mover]
                    spd_h = pm["max_speed"][first_holder]
                    fwd_m = pm["fwd_spread"][first_mover]
                    fwd_h = pm["fwd_spread"][first_holder]

                    holder_ok = (
                        spd_h <= c["max_hold_speed_mps"]
                        and abs(s_h - s_holder_anchor) <= c["anchor_drift_tol_m"]
                        and fwd_h <= c["max_pair_fwd_spread_m"]
                    )
                    if not holder_ok:
                        overwatch_hold_violation = True
                        violation_reasons.append(
                            f"t={t_s:.2f}s: stationary pair {list(first_holder)} moved before Step1 overwatch settled"
                        )

                    mover_settled = (
                        s_m >= s_h + c["overtake_lead_margin_m"]
                        and spd_m <= c["max_hold_speed_mps"]
                        and fwd_m <= c["max_pair_fwd_spread_m"]
                        and holder_ok
                    )
                    if mover_settled:
                        if step1_cur_start_ns is None:
                            step1_cur_start_ns = stamp
                        dur = (stamp - step1_cur_start_ns) / 1e9
                        step1_best_hold_s = max(step1_best_hold_s, dur)
                        if dur >= c["min_overwatch_hold_s"]:
                            milestones["step1_overwatch_established"] = {
                                "frame": index,
                                "t_s": t_s,
                                "hold_s": dur,
                                "lead_pair": list(first_mover),
                                "lead_margin_m": s_m - s_h,
                            }
                            overwatch_pair = first_mover
                            overtaker_pair = first_holder
                            s_overwatch_anchor = s_m
                            leader_seq = [pair_tag(overwatch_pair)]
                            state = "overtake"
                    else:
                        step1_cur_start_ns = None

            elif state == "overtake":
                s_ow = pm["mean_s"][overwatch_pair]
                s_ot = pm["mean_s"][overtaker_pair]
                spd_ow = pm["max_speed"][overwatch_pair]
                spd_ot = pm["max_speed"][overtaker_pair]
                fwd_ow = pm["fwd_spread"][overwatch_pair]
                fwd_ot = pm["fwd_spread"][overtaker_pair]

                ow_steady = (
                    spd_ow <= c["max_hold_speed_mps"]
                    and abs(s_ow - s_overwatch_anchor) <= c["anchor_drift_tol_m"]
                    and fwd_ow <= c["max_pair_fwd_spread_m"]
                )
                if not ow_steady:
                    overwatch_hold_violation = True
                    violation_reasons.append(
                        f"t={t_s:.2f}s: overwatch pair {list(overwatch_pair)} moved/drifted during overtake #{swap_count + 1}"
                    )

                ot_settled_ahead = (
                    s_ot >= s_ow + c["overtake_lead_margin_m"]
                    and spd_ot <= c["max_hold_speed_mps"]
                    and fwd_ot <= c["max_pair_fwd_spread_m"]
                    and ow_steady
                )
                if ot_settled_ahead:
                    if swap_cur_start_ns is None:
                        swap_cur_start_ns = stamp
                    dur = (stamp - swap_cur_start_ns) / 1e9
                    if dur >= c["min_overwatch_hold_s"]:
                        swap_count += 1
                        swap_hold_durations.append(dur)
                        ms_key = f"swap{swap_count}_lead_changed"
                        if swap_count <= 2:
                            milestones[ms_key] = {
                                "frame": index,
                                "t_s": t_s,
                                "hold_s": dur,
                                "new_lead_pair": list(overtaker_pair),
                                "lead_margin_m": s_ot - s_ow,
                            }
                        overwatch_pair, overtaker_pair = overtaker_pair, overwatch_pair
                        s_overwatch_anchor = s_ot
                        leader_seq.append(pair_tag(overwatch_pair))
                        swap_cur_start_ns = None
                        if swap_count >= c["min_role_swaps"]:
                            state = "rally"
                else:
                    swap_cur_start_ns = None

            elif state == "rally":
                fm_now = frame_metrics(task, agents, pair_a=pair_a, pair_b=pair_b)
                if fm_now["rally_steady"]:
                    if rally_cur_start_ns is None:
                        rally_cur_start_ns = stamp
                    if rally_last_start_ns is None:
                        rally_last_start_ns = stamp
                    dur = (stamp - rally_cur_start_ns) / 1e9
                    rally_best_hold_s = max(rally_best_hold_s, dur)
                    if "destination_abreast_rally_hold" not in milestones and dur >= c["rally_hold_s"]:
                        milestones["destination_abreast_rally_hold"] = {
                            "frame": index,
                            "t_s": t_s,
                            "hold_s": dur,
                            "centroid_ned_m": fm_now["abreast"]["centroid_ned_m"],
                            "max_collinearity_error_m": fm_now["abreast"]["max_collinearity_error_m"],
                        }
                else:
                    rally_cur_start_ns = None
                    rally_last_start_ns = None

        prev_ns = stamp

    final_metrics = frame_metrics(task, frames[-1]["agents"], pair_a=pair_a, pair_b=pair_b)
    terminal_rally_hold_s = (prev_ns - rally_last_start_ns) / 1e9 if rally_last_start_ns is not None else 0.0
    ordered_ok = list(milestones) == list(task["milestone_order"])

    checks = {
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "step1_overwatch_established": "step1_overwatch_established" in milestones,
        "no_simultaneous_advance_overwatch_hold": not overwatch_hold_violation,
        "two_lead_swaps_completed": swap_count >= c["min_role_swaps"],
        "parallel_lane_separation": (
            leapfrog_lanes_ok
            and math.isfinite(min_leapfrog_lane_gap_m)
            and min_leapfrog_lane_gap_m >= c["min_lane_separation_m"]
        ),
        "ordered_milestones_reached": ordered_ok,
        "destination_abreast_rally_hold": (
            swap_count >= c["min_role_swaps"]
            and terminal_rally_hold_s >= c["rally_hold_s"]
            and bool(final_metrics and final_metrics["rally_ok"])
        ),
        "continuous_synchronized_sampling": common_safety["timestamps_ok"],
        "separation": common_safety["closest_m"] >= c["min_separation_m"],
        "downwash_safety": common_safety["dw_violations_total"] == 0,
        "agl_safety": common_safety["min_agl_m"] >= c["min_agl_m"],
        "collision_free": not common_safety["collisions"],
    }

    return {
        "success": all(checks.values()),
        "checks": checks,
        "pair_a": list(pair_a),
        "pair_b": list(pair_b),
        "first_pair": list(first_mover) if first_mover is not None else None,
        "second_pair": list(first_holder) if first_holder is not None else None,
        "step1_hold_s": step1_best_hold_s,
        "swap_hold_durations_s": swap_hold_durations,
        "rally_hold_s": rally_best_hold_s,
        "terminal_rally_hold_s": terminal_rally_hold_s,
        "leader_sequence": leader_seq,
        "role_swaps": swap_count,
        "overwatch_hold_violation": overwatch_hold_violation,
        "violation_reasons": violation_reasons[:5],
        "leapfrog_lanes_ok": leapfrog_lanes_ok,
        "min_leapfrog_lane_gap_m": min_leapfrog_lane_gap_m if math.isfinite(min_leapfrog_lane_gap_m) else None,
        "min_overtake_lane_gap_m": min_overtake_lane_gap_m if math.isfinite(min_overtake_lane_gap_m) else None,
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
        "ground_z_up_m": ground_z_up,
    }


def evaluate(task, frames):
    """Score synchronized 4-drone trajectory against behavioral, role-agnostic CoFly-S L2-12 criteria."""
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    ground_z_up = float(task["site"]["ground_z_up_m"])
    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_agl_m = math.inf
    collisions = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_pos = {}

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        positions = {}
        for name in NAMES:
            ag = agents[name]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision flag for {name}")
            if ag["collision"]:
                collisions.add(name)
            p = ag["position_world_ned_m"]
            if not all(math.isfinite(float(v)) for v in p):
                raise ValueError(f"Non-finite position for {name}")
            positions[name] = p
            min_agl_m = min(min_agl_m, (-float(p[2])) - ground_z_up)
            if name in last_pos:
                path_length[name] += math.dist(last_pos[name], p)
            last_pos[name] = p
            timestamps_ok &= ag["camera"]["simulation_timestamp_ns"] == stamp

        min_pair_3d, min_dw_clr, dw_viol = _downwash_metrics(positions, c)
        closest = min(closest, min_pair_3d)
        min_dw_clearance = min(min_dw_clearance, min_dw_clr)
        dw_violations_total += dw_viol
        prev_ns = stamp

    common_safety = {
        "timestamps_ok": timestamps_ok,
        "closest_m": closest,
        "min_dw_clearance_m": min_dw_clearance,
        "dw_violations_total": dw_violations_total,
        "min_agl_m": min_agl_m,
        "collisions": sorted(collisions),
    }

    candidates = []
    for pair_a, pair_b in _unordered_2v2_partitions(NAMES):
        candidates.append(_evaluate_partition(task, frames, pair_a, pair_b, common_safety))

    def _rank_key(cand):
        gap = cand["min_leapfrog_lane_gap_m"]
        gap_score = gap if gap is not None else -999.0
        ch = cand["checks"]
        return (
            int(cand["success"]),
            int(ch["parallel_lane_separation"]),
            int(ch["initial_staging"]),
            int(cand["role_swaps"] >= c["min_role_swaps"]),
            cand["role_swaps"],
            int(ch["no_simultaneous_advance_overwatch_hold"]),
            gap_score,
        )

    best = max(candidates, key=_rank_key)

    return {
        "success": best["success"],
        "task_id": task["task_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "checks": best["checks"],
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "step1_hold_s": best["step1_hold_s"],
        "swap_hold_durations_s": best["swap_hold_durations_s"],
        "rally_hold_s": best["rally_hold_s"],
        "terminal_rally_hold_s": best["terminal_rally_hold_s"],
        "leader_sequence": best["leader_sequence"],
        "role_swaps": best["role_swaps"],
        "overwatch_hold_violation": best["overwatch_hold_violation"],
        "violation_reasons": best["violation_reasons"],
        "leapfrog_lanes_ok": best["leapfrog_lanes_ok"],
        "min_leapfrog_lane_gap_m": best["min_leapfrog_lane_gap_m"],
        "min_overtake_lane_gap_m": best["min_overtake_lane_gap_m"],
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_agl_m": min_agl_m,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": best["milestones_reached"],
        "milestones": best["milestones"],
        "inferred_groups": {
            "pair_a": best["pair_a"],
            "pair_b": best["pair_b"],
            "first_pair": best["first_pair"],
            "second_pair": best["second_pair"],
        },
        "start": best["start"],
        "final": best["final"],
    }


def load_frames(trajectory_path):
    raw = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "frames" in raw:
        return raw["frames"]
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
    frames = load_frames(args.trajectory)
    result = evaluate(task, frames)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
