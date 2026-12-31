"""Strict role-agnostic observed-state evaluator for CoFly-S L2-1 (Group Target Swap & Rally in StonePineForest)."""
import argparse
from itertools import combinations, permutations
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


def _best_bijection_slots(agents, names, slot_specs):
    """Find optimal 1-to-1 permutation mapping `names` -> `slot_specs` minimizing max 3D position error."""
    best_max_err = math.inf
    best_map = None
    for perm in permutations(slot_specs):
        max_err = max(
            math.dist(agents[n]["position_world_ned_m"], sp["world_ned_m"])
            for n, sp in zip(names, perm)
        )
        if max_err < best_max_err:
            best_max_err = max_err
            best_map = {n: sp for n, sp in zip(names, perm)}
    return best_map


def _pair_key(pair_names):
    return "+".join(sorted(pair_names))


def _unordered_2v2_partitions(names):
    """Return all 3 unordered 2v2 partitions of 4 drones as (frozenset, frozenset)."""
    seen = set()
    parts = []
    name_set = frozenset(names)
    for pair in combinations(names, 2):
        p1 = frozenset(pair)
        p2 = name_set - p1
        key = tuple(sorted((tuple(sorted(p1)), tuple(sorted(p2)))))
        if key not in seen:
            seen.add(key)
            parts.append((p1, p2))
    return parts


def _drone_at_target(task, ag, target_name):
    """Evaluate whether a single drone is in the target-relative standoff band facing & framing the landmark."""
    c = task["criteria"]
    tspec = task["targets"][target_name]
    center = tspec["center_world_ned_m"]
    anchors = tspec["anchor_samples_ned_m"]

    pos = ag["position_world_ned_m"]
    spd = math.hypot(*ag["velocity_world_ned_mps"])
    yaw = yaw_degrees(ag["quaternion_xyzw"])
    r_xy = math.hypot(pos[0] - center[0], pos[1] - center[1])
    alt_up = -float(pos[2])
    inward_yaw = math.degrees(math.atan2(center[1] - pos[1], center[0] - pos[0]))
    yaw_err = abs(wrap(yaw - inward_yaw))

    cam = ag["camera"]
    aspect = cam["size_px"][0] / cam["size_px"][1]
    vis = sum(
        int(projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
        for pt in anchors
    )

    r_min = float(c.get("standoff_min_dist_m", 8.0))
    r_max = float(c.get("standoff_max_dist_m", 26.0))
    alt_min = float(c.get("standoff_min_alt_up_m", 12.0))
    alt_max = float(c.get("standoff_max_alt_up_m", 32.0))
    yaw_tol = float(c.get("standoff_heading_error_deg", 30.0))

    in_band = r_min <= r_xy <= r_max and alt_min <= alt_up <= alt_max
    on_station = in_band and yaw_err <= yaw_tol and vis >= c["min_visible_anchors"]
    return {
        "on_station": on_station,
        "in_band": in_band,
        "r_xy_m": r_xy,
        "alt_up_m": alt_up,
        "inward_heading_error_deg": yaw_err,
        "speed_mps": spd,
        "visible_anchors": vis,
    }


def _pair_at_target(task, agents, pair_names, target_name):
    """Evaluate whether any 2-drone subset is cleanly observing a target from its standoff band."""
    c = task["criteria"]
    members = sorted(pair_names)
    d0 = _drone_at_target(task, agents[members[0]], target_name)
    d1 = _drone_at_target(task, agents[members[1]], target_name)
    p0 = agents[members[0]]["position_world_ned_m"]
    p1 = agents[members[1]]["position_world_ned_m"]
    pair_span = math.dist(p0, p1)
    max_pair_span = float(c.get("standoff_max_pair_span_m", 12.0))

    on_station = d0["on_station"] and d1["on_station"] and pair_span <= max_pair_span
    max_spd = max(d0["speed_mps"], d1["speed_mps"])
    steady = on_station and max_spd <= c["max_hold_speed_mps"]
    centroid = [(p0[k] + p1[k]) * 0.5 for k in range(3)]
    return {
        "on_station": on_station,
        "steady": steady,
        "centroid_ned_m": centroid,
        "pair_span_m": pair_span,
        "max_standoff_dist_m": max(d0["r_xy_m"], d1["r_xy_m"]),
        "min_standoff_dist_m": min(d0["r_xy_m"], d1["r_xy_m"]),
        "max_heading_error_deg": max(d0["inward_heading_error_deg"], d1["inward_heading_error_deg"]),
        "max_speed_mps": max_spd,
        "min_visible_anchors": min(d0["visible_anchors"], d1["visible_anchors"]),
    }


def _group_at_target(task, agents, group_name, target_name):
    """Evaluate whether a roster-named 2-drone group is at a given target station."""
    return _pair_at_target(task, agents, task["roster"][group_name], target_name)


def _in_rally_zone(task, pos_ned):
    rz = task["rally_zone"]
    xr = rz["x_ned_m_range"]
    yr = rz["y_ned_m_range"]
    zr = rz["alt_up_m_range"]
    alt_up = -pos_ned[2]
    return xr[0] <= pos_ned[0] <= xr[1] and yr[0] <= pos_ned[1] <= yr[1] and zr[0] <= alt_up <= zr[1]


def _abreast_formation_metrics(positions, yaws, c):
    """Evaluate free-centroid, rotation-invariant 4-drone line-abreast geometry."""
    pts = [positions[n] for n in NAMES]
    ys = [yaws[n] for n in NAMES]
    # Circular mean heading across all 4 drones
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
        z_spread <= float(c.get("rally_max_alt_spread_m", 1.20))
        and max_yaw_spread <= float(c.get("rally_heading_spread_deg", 20.0))
        and max_collinear_err <= float(c.get("rally_collinearity_tol_m", 0.85))
        and min_gap >= float(c["min_separation_m"])
        and max_gap <= float(c.get("rally_max_spacing_m", 10.0))
        and gap_spread <= float(c.get("rally_spacing_spread_m", 1.50))
    )
    return {
        "abreast_ok": abreast_ok,
        "mean_yaw_deg": mean_yaw,
        "max_yaw_spread_deg": max_yaw_spread,
        "z_spread_m": z_spread,
        "max_collinearity_error_m": max_collinear_err,
        "lateral_gaps_m": gaps,
        "min_gap_m": min_gap,
        "max_gap_m": max_gap,
        "gap_spread_m": gap_spread,
    }


def frame_metrics(task, agents):
    c = task["criteria"]
    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c)

    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in NAMES}
    abreast = _abreast_formation_metrics(positions, yaws, c)

    per_agent = {}
    for n in NAMES:
        pos = positions[n]
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        per_agent[n] = {
            "group": "GroupA" if n in task["roster"]["GroupA"] else "GroupB",
            "in_rally_zone": _in_rally_zone(task, pos),
            "rally_error_m": abreast["max_collinearity_error_m"],
            "speed_mps": spd,
            "yaw_deg": yaws[n],
        }

    gt = {}
    for gname in ("GroupA", "GroupB"):
        for tname in ("Target1", "Target2"):
            gt[f"{gname}@{tname}"] = _group_at_target(task, agents, gname, tname)

    all_pairs = [frozenset(p) for p in combinations(NAMES, 2)]
    pair_target = {
        f"{_pair_key(p)}@{tname}": _pair_at_target(task, agents, p, tname)
        for p in all_pairs
        for tname in ("Target1", "Target2")
    }

    steady_2v2_configs = []
    on_station_2v2_configs = []
    name_set = frozenset(NAMES)
    for p_t1 in all_pairs:
        p_t2 = name_set - p_t1
        m1 = pair_target[f"{_pair_key(p_t1)}@Target1"]
        m2 = pair_target[f"{_pair_key(p_t2)}@Target2"]
        if m1["on_station"] and m2["on_station"]:
            on_station_2v2_configs.append([sorted(p_t1), sorted(p_t2)])
        if m1["steady"] and m2["steady"]:
            steady_2v2_configs.append([sorted(p_t1), sorted(p_t2)])

    # Same-target conflict: > 2 drones simultaneously on-station at the same target.
    same_target_conflict = False
    for tname in ("Target1", "Target2"):
        on_cnt = sum(1 for n in NAMES if _drone_at_target(task, agents[n], tname)["on_station"])
        if on_cnt > 2:
            same_target_conflict = True
        for p1, p2 in _unordered_2v2_partitions(NAMES):
            if pair_target[f"{_pair_key(p1)}@{tname}"]["on_station"] and pair_target[f"{_pair_key(p2)}@{tname}"]["on_station"]:
                same_target_conflict = True

    all_in_east_zone = all(per_agent[n]["in_rally_zone"] for n in NAMES)
    rally_ok = all_in_east_zone and abreast["abreast_ok"]
    rally_steady = rally_ok and all(per_agent[n]["speed_mps"] <= c["max_hold_speed_mps"] for n in NAMES)

    return {
        "agents": per_agent,
        "abreast": abreast,
        "group_target": gt,
        "pair_target": pair_target,
        "on_station_2v2_configs": on_station_2v2_configs,
        "steady_2v2_configs": steady_2v2_configs,
        "round1_steady": gt["GroupA@Target1"]["steady"] and gt["GroupB@Target2"]["steady"],
        "round2_steady": gt["GroupA@Target2"]["steady"] and gt["GroupB@Target1"]["steady"],
        "same_target_conflict": same_target_conflict,
        "all_in_east_zone": all_in_east_zone,
        "rally_ok": rally_ok,
        "rally_steady": rally_steady,
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "max_rally_error_m": abreast["max_collinearity_error_m"],
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def evaluate(task, frames):
    """Score synchronized 4-drone trajectory strictly against CoFly-S L2-1 criteria."""
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    collisions = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_pos = {}

    milestones = {}
    start_metrics = None
    final_metrics = None

    # Round 1 tracking (role-agnostic: infer which 2-drone pair takes Target1 vs Target2)
    r1_candidate = None  # (pair_at_t1, pair_at_t2) locked on first on-station 2v2 sighting
    r1_cur_config = None
    r1_cur_start_ns = None
    r1_best_hold_s = 0.0
    r1_settled_ns = None
    r1_settled_t_s = None
    r1_t1_pair = None
    r1_t2_pair = None
    r1_t1_centroid = None
    r1_t2_centroid = None

    # Swap & deconfliction tracking
    early_swap_violation = False
    both_groups_same_target_conflict = False
    swap_crossover_seen = False

    # Round 2 tracking
    r2_cur_start_ns = None
    r2_best_hold_s = 0.0
    r2_settled_ns = None
    r2_settled_t_s = None

    # Rally tracking
    rally_cur_start_ns = None
    rally_best_hold_s = 0.0
    rally_last_start_ns = None

    # Cross-inspection ledger (which groups completed steady holds at each target)
    target_visitors = {"Target1": set(), "Target2": set()}

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        for name in NAMES:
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

        fm = frame_metrics(task, agents)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        if fm["same_target_conflict"]:
            both_groups_same_target_conflict = True

        t_s = (stamp - first_ns) / 1e9

        if index == 0:
            start_ok = (
                fm["all_in_east_zone"]
                and fm["abreast"]["abreast_ok"]
                and fm["max_speed_mps"] <= c["max_start_speed_mps"]
            )
            start_metrics = {
                "pass": start_ok,
                "all_in_east_zone": fm["all_in_east_zone"],
                "abreast_ok": fm["abreast"]["abreast_ok"],
                "max_collinearity_error_m": fm["abreast"]["max_collinearity_error_m"],
                "max_speed_mps": fm["max_speed_mps"],
            }
            if start_ok:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

        # Check early swap BEFORE Round 1 settles:
        if r1_settled_ns is None:
            if r1_candidate is None and fm["on_station_2v2_configs"]:
                r1_candidate = fm["on_station_2v2_configs"][0]
            if r1_candidate is not None:
                cand_t1, cand_t2 = r1_candidate
                if fm["pair_target"][f"{_pair_key(cand_t1)}@Target2"]["on_station"]:
                    early_swap_violation = True
                if fm["pair_target"][f"{_pair_key(cand_t2)}@Target1"]["on_station"]:
                    early_swap_violation = True

        # Round 1 steady hold (any 2v2 partition at Target1 & Target2, provided no premature swap occurred)
        if "initial_staging" in milestones and r1_settled_ns is None and not early_swap_violation:
            steady_cfgs = fm["steady_2v2_configs"]
            if steady_cfgs:
                cfg = r1_cur_config if r1_cur_config in steady_cfgs else steady_cfgs[0]
                if cfg != r1_cur_config:
                    r1_cur_config = cfg
                    r1_cur_start_ns = stamp
                dur = (stamp - r1_cur_start_ns) / 1e9
                r1_best_hold_s = max(r1_best_hold_s, dur)
                if dur >= c["round1_hold_s"]:
                    r1_settled_ns = stamp
                    r1_settled_t_s = t_s
                    r1_t1_pair, r1_t2_pair = cfg
                    r1_t1_centroid = fm["pair_target"][f"{_pair_key(r1_t1_pair)}@Target1"]["centroid_ned_m"]
                    r1_t2_centroid = fm["pair_target"][f"{_pair_key(r1_t2_pair)}@Target2"]["centroid_ned_m"]
                    target_visitors["Target1"].add("GroupA")
                    target_visitors["Target2"].add("GroupB")
                    milestones["round1_inspection_settled"] = {
                        "frame": index,
                        "t_s": t_s,
                        "hold_s": dur,
                        "target1_group": sorted(r1_t1_pair),
                        "target2_group": sorted(r1_t2_pair),
                    }
            else:
                r1_cur_config = None
                r1_cur_start_ns = None

        # Swap crossover phase (strictly after Round 1 settles, before Round 2 settles)
        if r1_settled_ns is not None and not swap_crossover_seen:
            pt = fm["pair_target"]
            c1 = pt[f"{_pair_key(r1_t1_pair)}@Target1"]["centroid_ned_m"]
            c2 = pt[f"{_pair_key(r1_t2_pair)}@Target2"]["centroid_ned_m"]
            away_from_r1 = (
                math.dist(c1, r1_t1_centroid) >= c["swap_away_from_station_m"]
                and math.dist(c2, r1_t2_centroid) >= c["swap_away_from_station_m"]
            )
            if away_from_r1 and fm["min_pair_m"] >= c["min_separation_m"] and fm["downwash_violations"] == 0:
                swap_crossover_seen = True
                milestones["swap_crossover_deconflicted"] = {
                    "frame": index,
                    "t_s": t_s,
                    "min_pair_m": fm["min_pair_m"],
                }

        # Round 2 steady hold (strictly after swap crossover: swapped groups at Target1 & Target2)
        if swap_crossover_seen and r2_settled_ns is None:
            pt = fm["pair_target"]
            r2_steady_now = pt[f"{_pair_key(r1_t2_pair)}@Target1"]["steady"] and pt[f"{_pair_key(r1_t1_pair)}@Target2"]["steady"]
            if r2_steady_now:
                if r2_cur_start_ns is None:
                    r2_cur_start_ns = stamp
                dur = (stamp - r2_cur_start_ns) / 1e9
                r2_best_hold_s = max(r2_best_hold_s, dur)
                if dur >= c["round2_hold_s"]:
                    r2_settled_ns = stamp
                    r2_settled_t_s = t_s
                    target_visitors["Target2"].add("GroupA")
                    target_visitors["Target1"].add("GroupB")
                    milestones["round2_inspection_settled"] = {
                        "frame": index,
                        "t_s": t_s,
                        "hold_s": dur,
                        "target1_group": sorted(r1_t2_pair),
                        "target2_group": sorted(r1_t1_pair),
                    }
            else:
                r2_cur_start_ns = None

        # Rally rejoin & hold (strictly after Round 2 settles)
        if r2_settled_ns is not None:
            if fm["rally_steady"]:
                if rally_cur_start_ns is None:
                    rally_cur_start_ns = stamp
                if rally_last_start_ns is None:
                    rally_last_start_ns = stamp
                dur = (stamp - rally_cur_start_ns) / 1e9
                rally_best_hold_s = max(rally_best_hold_s, dur)
                if "rally_rejoin_hold" not in milestones and dur >= c["rally_hold_s"]:
                    milestones["rally_rejoin_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "hold_s": dur,
                        "max_collinearity_error_m": fm["abreast"]["max_collinearity_error_m"],
                    }
            else:
                rally_cur_start_ns = None
                rally_last_start_ns = None

        final_metrics = fm
        prev_ns = stamp

    terminal_rally_hold_s = (prev_ns - rally_last_start_ns) / 1e9 if rally_last_start_ns is not None else 0.0
    ordered_ok = list(milestones) == list(task["milestone_order"])
    both_targets_cross_visited = (
        target_visitors["Target1"] == {"GroupA", "GroupB"}
        and target_visitors["Target2"] == {"GroupA", "GroupB"}
        and not both_groups_same_target_conflict
    )

    checks = {
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "round1_settled": r1_settled_ns is not None and r1_best_hold_s >= c["round1_hold_s"],
        "no_early_swap_before_round1_settles": not early_swap_violation,
        "swap_crossover_deconflicted": swap_crossover_seen,
        "round2_settled": r2_settled_ns is not None and r2_best_hold_s >= c["round2_hold_s"],
        "both_targets_cross_visited": both_targets_cross_visited,
        "ordered_milestones_reached": ordered_ok,
        "rally_rejoin_hold": (
            r2_settled_ns is not None
            and terminal_rally_hold_s >= c["rally_hold_s"]
            and bool(final_metrics and final_metrics["rally_ok"])
        ),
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
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "round1_hold_s": r1_best_hold_s,
        "round1_settled_t_s": r1_settled_t_s,
        "round2_hold_s": r2_best_hold_s,
        "round2_settled_t_s": r2_settled_t_s,
        "rally_hold_s": rally_best_hold_s,
        "terminal_rally_hold_s": terminal_rally_hold_s,
        "early_swap_violation": early_swap_violation,
        "both_groups_same_target_conflict": both_groups_same_target_conflict,
        "inferred_groups": {
            "GroupA": sorted(r1_t1_pair) if r1_t1_pair else [],
            "GroupB": sorted(r1_t2_pair) if r1_t2_pair else [],
        },
        "target_visitors": {k: sorted(v) for k, v in target_visitors.items()},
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
