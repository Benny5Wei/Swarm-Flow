"""Role-agnostic, observation-driven evaluator for CoFly-S L1-8a S2 (Under-Allocation Fan Array Inspection in Map_ChemicalPlant_1)."""
import argparse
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


def wrap(degrees):
    return (float(degrees) + 180.0) % 360.0 - 180.0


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
    z_same = float(criteria["downwash_z_same_layer_m"])
    r_dw = float(criteria["downwash_r_dw_m"])
    h_dw = float(criteria["downwash_h_dw_m"])
    d_min = float(criteria["min_separation_m"])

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


def _active_station_catalog(task):
    catalog = {}
    for tid, st in task.get("extra_stations", {}).items():
        catalog[tid] = st
    for tid, st in task.get("stations", {}).items():
        catalog[tid] = st
    return catalog


def _in_staging_zone(task, pos_ned):
    sz = task["staging_zone"]
    cx, cy = sz["center_xy_ned_m"]
    r_xy = math.hypot(pos_ned[0] - cx, pos_ned[1] - cy)
    alt_up = -float(pos_ned[2])
    in_zone = (
        r_xy <= float(sz["radius_m"])
        and float(sz["min_alt_up_m"]) <= alt_up <= float(sz["max_alt_up_m"])
    )
    return in_zone, r_xy, alt_up


def _drone_at_station(task, ag, st):
    c = task["criteria"]
    center = st["center_world_ned_m"]
    anchors = st["anchor_samples_ned_m"]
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

    r_min = float(st["standoff_min_dist_xy_m"])
    r_max = float(st["standoff_max_dist_xy_m"])
    alt_min = float(st["standoff_min_alt_up_m"])
    alt_max = float(st["standoff_max_alt_up_m"])
    occ_r = float(st["occupancy_radius_m"])
    yaw_tol = float(c["standoff_heading_error_deg"])

    in_occupancy = r_xy <= occ_r and alt_min <= alt_up <= alt_max
    in_band = r_min <= r_xy <= r_max and alt_min <= alt_up <= alt_max
    on_station = in_band and yaw_err <= yaw_tol and vis >= int(c["min_visible_anchors"])
    steady = on_station and spd <= float(c["max_hold_speed_mps"])
    return {
        "in_occupancy": in_occupancy,
        "in_band": in_band,
        "on_station": on_station,
        "steady": steady,
        "r_xy_m": r_xy,
        "alt_up_m": alt_up,
        "yaw_err": yaw_err,
        "visible_anchors": vis,
    }


def frame_metrics(task, agents, *, station_catalog=None):
    c = task["criteria"]
    ground_z_up = float(task["site"]["ground_z_up_m"])
    stations = _active_station_catalog(task) if station_catalog is None else station_catalog
    station_ids = tuple(stations)
    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c)

    occupancy = {tid: [] for tid in station_ids}
    inspecting = {}
    per_agent = {}

    for name in NAMES:
        ag = agents[name]
        pos = positions[name]
        spd = math.hypot(*ag["velocity_world_ned_mps"])
        yaw = yaw_degrees(ag["quaternion_xyzw"])
        in_staging, staging_dist_xy, alt_up = _in_staging_zone(task, pos)
        agl = alt_up - ground_z_up

        vis_by_tid = {}
        in_zones = []
        active_inspect = None
        nearest_tid = None
        nearest_d = math.inf
        for tid in station_ids:
            st = stations[tid]
            m = _drone_at_station(task, ag, st)
            if m["r_xy_m"] < nearest_d:
                nearest_d = m["r_xy_m"]
                nearest_tid = tid
            if m["in_occupancy"]:
                occupancy[tid].append(name)
                in_zones.append(tid)
            if m["steady"]:
                active_inspect = tid
            vis_by_tid[tid] = m

        inspecting[name] = active_inspect
        per_agent[name] = {
            "in_staging_zone": in_staging,
            "staging_xy_dist_m": staging_dist_xy,
            "alt_up_m": alt_up,
            "agl_m": agl,
            "speed_mps": spd,
            "yaw_deg": yaw,
            "nearest_station": nearest_tid,
            "nearest_r_xy_m": nearest_d,
            "in_station_zones": in_zones,
            "inspecting_station": active_inspect,
            "visibility_by_station": vis_by_tid,
        }

    concurrency_by_station = {tid: len(drones) for tid, drones in occupancy.items()}
    max_concurrency = max(concurrency_by_station.values()) if concurrency_by_station else 0
    return {
        "agents": per_agent,
        "occupancy_by_station": occupancy,
        "concurrency_by_station": concurrency_by_station,
        "max_concurrency": max_concurrency,
        "inspecting_by_agent": inspecting,
        "all_in_staging_zone": all(m["in_staging_zone"] for m in per_agent.values()),
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "min_agl_m": min(m["agl_m"] for m in per_agent.values()),
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def _match_rounds(inspections, frames, criteria, milestones):
    """Keep the earliest feasible first round for each station pair, including revisits."""
    if "initial_ready" not in milestones:
        return {}
    first_visits = {}
    rounds = {}
    for tid, name, index, t_s, duration in inspections:
        visit = {"frame": index, "t_s": t_s, "agent": name, "hold_s": duration}
        first_visits.setdefault((tid, name), visit)
        for (other, agent), earlier in first_visits.items():
            if other != tid and agent != name:
                pair = tuple(sorted((other, tid)))
                rounds.setdefault(pair, ({other: earlier, tid: visit}, index, {}))

        for first, end, second_visits in rounds.values():
            if tid in first or index <= end:
                continue
            # Count only samples strictly after both first-round inspections.
            elapsed = (frames[index]["simulation_timestamp_ns"] - frames[end + 1]["simulation_timestamp_ns"]) / 1e9
            if elapsed < criteria["required_hold_s"]:
                continue
            second = dict(visit, hold_s=min(duration, elapsed))
            for (other, agent), earlier in second_visits.items():
                if other != tid and agent != name:
                    return _record_rounds(milestones, [first, {other: earlier, tid: second}])
            second_visits.setdefault((tid, name), second)
    if rounds:
        return _record_rounds(milestones, [next(iter(rounds.values()))[0]])
    return {}


def _record_rounds(milestones, rounds):
    verified = {}
    for key, visits in zip(("batch1_dispatched_and_inspected", "batch2_reassigned_and_inspected"), rounds):
        last = max(visits.values(), key=lambda visit: visit["frame"])
        milestones[key] = {
            "frame": last["frame"],
            "t_s": last["t_s"],
            "stations": sorted(visits),
            "assignments": {tid: visit["agent"] for tid, visit in visits.items()},
        }
        verified.update(visits)
    return verified


def _start_report(fm, c):
    init_ok = (
        fm["all_in_staging_zone"]
        and fm["min_pair_m"] >= float(c["min_separation_m"])
        and fm["downwash_violations"] == 0
        and fm["min_agl_m"] >= float(c["min_agl_m"])
        and fm["max_speed_mps"] <= float(c["start_max_speed_mps"])
        and all(not m["in_station_zones"] for m in fm["agents"].values())
    )
    return {
        "pass": init_ok,
        "all_in_staging_zone": fm["all_in_staging_zone"],
        "min_pair_m": fm["min_pair_m"],
        "min_agl_m": fm["min_agl_m"],
        "max_speed_mps": fm["max_speed_mps"],
    }


def evaluate(task, frames):
    """Score observed 2-drone trajectory role-agnostically against L1-8a S2 (any 4 distinct fan arrays)."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    stations = _active_station_catalog(task)
    station_ids = tuple(stations)
    req_count = int(c.get("required_station_count", 4))

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_agl = math.inf
    max_concurrency_observed = 0
    concurrency_violations = 0
    collisions = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_pos = {}

    milestones_reached = {}
    start_report = None
    active_hold_start_ns = {n: {tid: None for tid in station_ids} for n in NAMES}
    best_hold_s = {tid: 0.0 for tid in station_ids}
    inspections = []
    final_fm = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}, got {sorted(agents)}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= float(c["max_sample_gap_s"]))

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

        fm = frame_metrics(task, agents, station_catalog=stations)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_agl = min(min_agl, fm["min_agl_m"])
        max_concurrency_observed = max(max_concurrency_observed, fm["max_concurrency"])
        if fm["max_concurrency"] > int(c["max_concurrency_per_site"]):
            concurrency_violations += 1

        if index == 0:
            start_report = _start_report(fm, c)
            if start_report["pass"]:
                milestones_reached["initial_ready"] = {"frame": 0, "t_s": t_s}

        for name, inspecting in fm["inspecting_by_agent"].items():
            for tid in station_ids:
                if inspecting != tid:
                    active_hold_start_ns[name][tid] = None
                    continue
                if active_hold_start_ns[name][tid] is None:
                    active_hold_start_ns[name][tid] = stamp
                duration = (stamp - active_hold_start_ns[name][tid]) / 1e9
                best_hold_s[tid] = max(best_hold_s[tid], duration)
                if duration >= c["required_hold_s"]:
                    inspections.append((tid, name, index, t_s, duration))

        final_fm = fm
        prev_ns = stamp

    station_verified_at = _match_rounds(inspections, frames, c, milestones_reached)
    completion_t_s = None
    if len(station_verified_at) == req_count:
        last = milestones_reached["batch2_reassigned_and_inspected"]
        completion_t_s = last["t_s"]
        if completion_t_s <= c["deadline_s"]:
            milestones_reached["all_stations_verified_within_deadline"] = {
                "frame": last["frame"], "t_s": completion_t_s, "deadline_s": c["deadline_s"],
            }
    ordered_ok = list(milestones_reached) == list(task["milestone_order"])
    checks = {
        "initial_ready": bool(start_report and start_report["pass"]),
        "ordered_milestones_reached": ordered_ok,
        "all_stations_inspected": len(station_verified_at) >= req_count,
        "within_deadline": completion_t_s is not None and completion_t_s <= float(c["deadline_s"]),
        "per_site_concurrency_cap": (
            concurrency_violations == 0 and max_concurrency_observed <= int(c["max_concurrency_per_site"])
        ),
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= float(c["min_separation_m"]),
        "downwash_safety": dw_violations_total == 0,
        "agl_safety": min_agl >= float(c["min_agl_m"]),
        "collision_free": not collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "parent_task_id": task.get("parent_task_id", "L1-8a"),
        "variant_id": task.get("variant_id", "s2_industrial_plant"),
        "scene_slot": task.get("scene_slot", "S2"),
        "scene_id": task.get("scene_id", "industrial_plant"),
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "completion_t_s": completion_t_s,
        "deadline_s": float(c["deadline_s"]),
        "max_concurrency_observed": max_concurrency_observed,
        "concurrency_violations": concurrency_violations,
        "station_verified": station_verified_at,
        "best_continuous_hold_s": {tid: v for tid, v in best_hold_s.items() if v > 0.0 or tid in task["stations"]},
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_agl_m": min_agl,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "milestones_reached": list(milestones_reached),
        "milestones": milestones_reached,
        "start": start_report,
        "final": {
            "max_speed_mps": final_fm["max_speed_mps"],
            "min_pair_m": final_fm["min_pair_m"],
            "min_agl_m": final_fm["min_agl_m"],
        } if final_fm else None,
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
