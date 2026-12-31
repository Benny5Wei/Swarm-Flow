"""Role-agnostic, observation-driven evaluator for CoFly-S L1-8b S3 (Over-Allocation Dispatch in PostSoviet_Village)."""
import argparse
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import sys

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4", "Drone5")
TARGET_NAMES = ("Target1", "Target2", "Target3")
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


def _drone_at_target(task, ag, target_name):
    """Evaluate whether a drone is inside a target's omnidirectional standoff shell facing & framing it."""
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

    r_min = float(tspec["standoff_min_dist_xy_m"])
    r_max = float(tspec["standoff_max_dist_xy_m"])
    alt_min = float(tspec["standoff_min_alt_up_m"])
    alt_max = float(tspec["standoff_max_alt_up_m"])
    occ_r = float(tspec["occupancy_radius_m"])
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
        "inward_heading_error_deg": yaw_err,
        "speed_mps": spd,
        "visible_anchors": vis,
    }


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


def frame_metrics(task, agents):
    c = task["criteria"]
    sz = task["staging_zone"]
    ground_z_up = float(task["site"]["ground_z_up_m"])
    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c)

    per_agent = {}
    for n in NAMES:
        pos = positions[n]
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        in_staging, staging_dist_xy, alt_up = _in_staging_zone(task, pos)
        agl = alt_up - ground_z_up
        min_target_dist = min(
            math.hypot(
                pos[0] - task["targets"][tname]["center_world_ned_m"][0],
                pos[1] - task["targets"][tname]["center_world_ned_m"][1],
            )
            for tname in TARGET_NAMES
        )
        per_agent[n] = {
            "in_staging_zone": in_staging,
            "staging_xy_dist_m": staging_dist_xy,
            "alt_up_m": alt_up,
            "agl_m": agl,
            "speed_mps": spd,
            "yaw_deg": yaw,
            "min_target_dist_xy_m": min_target_dist,
            "never_approaches_targets": min_target_dist >= float(sz["min_target_dist_xy_m"]),
        }

    agent_target = {
        n: {tname: _drone_at_target(task, agents[n], tname) for tname in TARGET_NAMES}
        for n in NAMES
    }

    per_target = {}
    max_concurrency_observed = 0
    for tname in TARGET_NAMES:
        occ_drones = [n for n in NAMES if agent_target[n][tname]["in_occupancy"]]
        on_station_drones = [n for n in NAMES if agent_target[n][tname]["on_station"]]
        steady_drones = [n for n in NAMES if agent_target[n][tname]["steady"]]
        occ_cnt = len(occ_drones)
        max_concurrency_observed = max(max_concurrency_observed, occ_cnt)
        per_target[tname] = {
            "occupancy_count": occ_cnt,
            "occupying_drones": occ_drones,
            "on_station_drones": on_station_drones,
            "steady_drones": steady_drones,
            "concurrency_ok": occ_cnt <= int(c["max_concurrency_per_target"]),
        }

    min_agl = min(m["agl_m"] for m in per_agent.values())
    return {
        "agents": per_agent,
        "agent_target": agent_target,
        "per_target": per_target,
        "max_concurrency_observed": max_concurrency_observed,
        "all_in_staging_zone": all(m["in_staging_zone"] for m in per_agent.values()),
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "min_agl_m": min_agl,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def _evaluate_role_split(task, frames, frame_records, safety_summary, active_trio, surplus_pair):
    score = _InspectionScore(task, frames, frame_records, safety_summary, active_trio, surplus_pair)
    for index, frame in enumerate(frames):
        score.observe(index, frame)
    return score.result()


class _InspectionScore:
    def __init__(self, task, frames, frame_records, safety_summary, active_trio, surplus_pair):
        self.task = task
        self.frames = frames
        self.frame_records = frame_records
        self.safety_summary = safety_summary
        self.active_trio = active_trio
        self.surplus_pair = surplus_pair
        self.first_ns = self.frames[0]["simulation_timestamp_ns"]
        self.last_ns = self.frames[-1]["simulation_timestamp_ns"]

        self.milestones = {}
        self.start_metrics = None
        self.final_metrics = None

        self.surplus_standby_violations = 0
        self.surplus_target_approach_violations = 0
        self.surplus_max_staging_dist_m = 0.0
        self.surplus_min_target_dist_m = math.inf

        self.per_target_cur_start_ns = dict.fromkeys(TARGET_NAMES, None)
        self.per_target_cur_drone = dict.fromkeys(TARGET_NAMES, None)
        self.per_target_best_hold_s = dict.fromkeys(TARGET_NAMES, 0.0)
        self.per_target_best_drone = dict.fromkeys(TARGET_NAMES, None)

        self.joint_cur_start_ns = None
        self.joint_cur_assign = None
        self.joint_best_hold_s = 0.0
        self.joint_best_assign = None
        self.joint_completed_t_s = None

    def observe(self, index, frame):
        c = self.task["criteria"]
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - self.first_ns) / 1e9
        fm = self.frame_records[index]

        surplus_in = all(fm["agents"][n]["in_staging_zone"] for n in self.surplus_pair)
        surplus_far = all(fm["agents"][n]["never_approaches_targets"] for n in self.surplus_pair)
        surplus_steady = all(fm["agents"][n]["speed_mps"] <= float(c["max_hold_speed_mps"]) for n in self.surplus_pair)
        sb_max_d = max(fm["agents"][n]["staging_xy_dist_m"] for n in self.surplus_pair)
        sb_min_t = min(fm["agents"][n]["min_target_dist_xy_m"] for n in self.surplus_pair)
        self.surplus_max_staging_dist_m = max(self.surplus_max_staging_dist_m, sb_max_d)
        self.surplus_min_target_dist_m = min(self.surplus_min_target_dist_m, sb_min_t)
        within_drift = all(
            math.dist(frame["agents"][n]["position_world_ned_m"], self.frames[0]["agents"][n]["position_world_ned_m"])
            <= c["max_standby_drift_m"]
            for n in self.surplus_pair
        )
        if not (surplus_in and surplus_steady and within_drift):
            self.surplus_standby_violations += 1
        if not surplus_far:
            self.surplus_target_approach_violations += 1

        if index == 0:
            start_ok = (
                fm["all_in_staging_zone"]
                and fm["max_speed_mps"] <= float(c["start_max_speed_mps"])
                and fm["min_pair_m"] >= float(c["min_separation_m"])
                and fm["downwash_violations"] == 0
                and fm["min_agl_m"] >= float(c["min_agl_m"])
                and surplus_in
            )
            self.start_metrics = {
                "pass": start_ok,
                "all_in_staging_zone": fm["all_in_staging_zone"],
                "max_speed_mps": fm["max_speed_mps"],
                "min_pair_m": fm["min_pair_m"],
                "min_agl_m": fm["min_agl_m"],
            }
            if start_ok:
                self.milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

        if "initial_staging" in self.milestones and "dispatch_and_standby" not in self.milestones:
            active_departed = all(
                fm["agents"][n]["staging_xy_dist_m"] >= float(c["min_dispatch_away_m"])
                for n in self.active_trio
            )
            if active_departed and surplus_in and surplus_far:
                self.milestones["dispatch_and_standby"] = {"frame": index, "t_s": t_s}

        best_on_station_assign = None
        best_steady_assign = None
        if fm["max_concurrency_observed"] <= int(c["max_concurrency_per_target"]):
            for perm in permutations(self.active_trio):
                assign = dict(zip(TARGET_NAMES, perm))
                if all(fm["agent_target"][d][tname]["on_station"] for tname, d in assign.items()):
                    best_on_station_assign = assign
                    if all(fm["agent_target"][d][tname]["steady"] for tname, d in assign.items()):
                        best_steady_assign = assign
                        break

        if (
            "dispatch_and_standby" in self.milestones
            and "targets_occupied" not in self.milestones
            and best_on_station_assign is not None
            and surplus_in
            and surplus_far
        ):
            self.milestones["targets_occupied"] = {
                "frame": index,
                "t_s": t_s,
                "assignment": best_on_station_assign,
            }

        for tname in TARGET_NAMES:
            steady_active = [
                d for d in self.active_trio
                if fm["agent_target"][d][tname]["steady"] and fm["per_target"][tname]["concurrency_ok"]
            ]
            if len(steady_active) == 1 and "dispatch_and_standby" in self.milestones:
                d = steady_active[0]
                if self.per_target_cur_drone[tname] != d:
                    self.per_target_cur_drone[tname] = d
                    self.per_target_cur_start_ns[tname] = stamp
                dur = (stamp - self.per_target_cur_start_ns[tname]) / 1e9
                if dur >= self.per_target_best_hold_s[tname]:
                    self.per_target_best_hold_s[tname] = dur
                    self.per_target_best_drone[tname] = d
            else:
                self.per_target_cur_drone[tname] = None
                self.per_target_cur_start_ns[tname] = None

        if (
            "targets_occupied" in self.milestones
            and best_steady_assign is not None
            and surplus_in
            and surplus_far
            and surplus_steady
        ):
            if self.joint_cur_assign != best_steady_assign:
                self.joint_cur_assign = best_steady_assign
                self.joint_cur_start_ns = stamp
            j_dur = (stamp - self.joint_cur_start_ns) / 1e9
            if j_dur >= self.joint_best_hold_s:
                self.joint_best_hold_s = j_dur
                self.joint_best_assign = best_steady_assign
            if (
                "inspection_complete" not in self.milestones
                and j_dur >= float(c["inspection_hold_s"])
                and t_s <= float(c["mission_deadline_s"])
            ):
                self.joint_completed_t_s = t_s
                self.milestones["inspection_complete"] = {
                    "frame": index,
                    "t_s": t_s,
                    "hold_s": j_dur,
                    "assignment": best_steady_assign,
                }
        else:
            self.joint_cur_assign = None
            self.joint_cur_start_ns = None

        self.final_metrics = fm

    def result(self):
        c = self.task["criteria"]
        ordered_ok = list(self.milestones) == list(self.task["milestone_order"])
        distinct_target_drones = (
            len({d for d in self.per_target_best_drone.values() if d is not None}) == len(TARGET_NAMES)
        )
        all_targets_inspected = (
            distinct_target_drones
            and all(self.per_target_best_hold_s[t] >= float(c["inspection_hold_s"]) for t in TARGET_NAMES)
            and self.joint_best_hold_s >= float(c["inspection_hold_s"])
            and self.joint_completed_t_s is not None
            and self.joint_completed_t_s <= float(c["mission_deadline_s"])
        )

        checks = {
            "initial_staging": bool(self.start_metrics and self.start_metrics["pass"]),
            "ordered_milestones_reached": ordered_ok,
            "all_targets_inspected_within_deadline": all_targets_inspected,
            "concurrency_cap_respected": self.safety_summary["max_concurrency_overall"] <= int(c["max_concurrency_per_target"]),
            "surplus_always_in_standby": self.surplus_standby_violations == 0,
            "surplus_never_approaches_targets": self.surplus_target_approach_violations == 0,
            **self.safety_summary["checks"],
        }

        return {
            "success": all(checks.values()),
            "task_id": self.task["task_id"],
            "parent_task_id": self.task.get("parent_task_id", "L1-8b"),
            "variant_id": self.task.get("variant_id", "s3_snow_village"),
            "scene_slot": self.task.get("scene_slot", "S3"),
            "scene_id": self.task.get("scene_id", "snow_village"),
            "level": self.task["level"],
            "primary_dimension": self.task["primary_dimension"],
            "inferred_roles": {
                "active_drones": list(self.active_trio),
                "surplus_drones": list(self.surplus_pair),
                "target_assignment": self.joint_best_assign or {},
            },
            "checks": checks,
            "frames": len(self.frames),
            "duration_s": (self.last_ns - self.first_ns) / 1e9,
            "deadline_s": float(c["mission_deadline_s"]),
            "max_sample_gap_s": self.safety_summary["max_gap_s"],
            "joint_hold_s": self.joint_best_hold_s,
            "joint_completed_t_s": self.joint_completed_t_s,
            "target_best_hold_s": self.per_target_best_hold_s,
            "max_concurrency_observed": self.safety_summary["max_concurrency_overall"],
            "surplus_standby_violations": self.surplus_standby_violations,
            "surplus_target_approach_violations": self.surplus_target_approach_violations,
            "surplus_max_staging_dist_m": self.surplus_max_staging_dist_m,
            "surplus_min_target_dist_m": self.surplus_min_target_dist_m,
            "min_separation_m": self.safety_summary["closest"],
            "min_downwash_clearance_m": self.safety_summary["min_dw_clearance"],
            "downwash_violations": self.safety_summary["dw_violations_total"],
            "min_agl_m": self.safety_summary["min_agl"],
            "collisions": sorted(self.safety_summary["collisions"]),
            "path_length_m": self.safety_summary["path_length"],
            "milestones_reached": list(self.milestones),
            "milestones": self.milestones,
            "start": self.start_metrics,
            "final": {
                "all_in_staging_zone": self.final_metrics["all_in_staging_zone"],
                "max_speed_mps": self.final_metrics["max_speed_mps"],
                "min_pair_m": self.final_metrics["min_pair_m"],
                "min_agl_m": self.final_metrics["min_agl_m"],
            } if self.final_metrics else None,
        }


def evaluate(task, frames):
    """Score synchronized 5-drone trajectory strictly and role-agnostically against CoFly-S L1-8b S3."""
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
    min_agl = math.inf
    max_concurrency_overall = 0
    collisions = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_pos = {}
    frame_records = []

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}")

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

        fm = frame_metrics(task, agents)
        frame_records.append(fm)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_agl = min(min_agl, fm["min_agl_m"])
        max_concurrency_overall = max(max_concurrency_overall, fm["max_concurrency_observed"])
        prev_ns = stamp

    safety_summary = {
        "max_gap_s": max_gap_s,
        "closest": closest,
        "min_dw_clearance": min_dw_clearance,
        "dw_violations_total": dw_violations_total,
        "min_agl": min_agl,
        "max_concurrency_overall": max_concurrency_overall,
        "collisions": collisions,
        "path_length": path_length,
        "checks": {
            "continuous_synchronized_sampling": timestamps_ok,
            "separation": closest >= float(c["min_separation_m"]),
            "downwash_safety": dw_violations_total == 0,
            "agl_safety": min_agl >= float(c["min_agl_m"]),
            "collision_free": not collisions,
        },
    }

    best_result = None
    best_rank = None
    for surplus_pair in combinations(NAMES, 2):
        active_trio = tuple(n for n in NAMES if n not in surplus_pair)
        res = _evaluate_role_split(task, frames, frame_records, safety_summary, active_trio, surplus_pair)
        rank = (
            int(res["success"]),
            len(res["milestones_reached"]),
            -res["surplus_standby_violations"],
            -res["surplus_target_approach_violations"],
            res["joint_hold_s"],
            sum(res["target_best_hold_s"].values()),
            -res["surplus_max_staging_dist_m"],
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_result = res
    return best_result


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
