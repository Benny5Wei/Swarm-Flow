"""Definition and offline scoring entry point for the M01 3-drone formation benchmark."""
import argparse
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees

NAMES = ("Drone1", "Drone2", "Drone3")
TASK_ID = "M01"
PHASE_ORDER = ("line_air", "triangle", "triangle_forward", "line_forward", "landed_line")
DEFAULT_HOME_XY_NED_M = [-118.0, 1.5]
DEFAULT_GROUND_Z_NED_M = 5.22
DEFAULT_SITE_ID = "CITYSAMPLE_PLAZA_XM118_Y1P5"
UE_ORIGIN_CM = [-72172.265625, -38796.578125, 599.999755859375]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def local_to_ned(site, local):
    """Site-local metres (forward +N, right +E, agl +Up) to common AirSim world NED."""
    dx, dy, agl = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    return [hx + dx, hy + dy, gz - agl]


def ned_to_local(site, world):
    """Common AirSim world NED metres to site-local (forward, right, agl)."""
    wx, wy, wz = world
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    return [wx - hx, wy - hy, gz - wz]


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, home_xy_ned_m=None):
    catalog = json.loads((DATA / "task_catalog/m01_line_triangle_forward_line.json").read_text(encoding="utf-8"))
    plan = catalog["semantic_plan"]
    spacing = float(plan["line_spacing_m"])
    half = spacing / 2.0
    takeoff_h = float(next(a["height_m"] for a in plan["actions"] if a["type"] == "takeoff"))
    forward_d = float(next(a["distance_m"] for a in plan["actions"] if a["type"] == "translate"))
    apex_lead = spacing  # 3.0 m apex lead matching collect_three_drone_dataset.py

    hx, hy = (home_xy_ned_m if home_xy_ned_m is not None else DEFAULT_HOME_XY_NED_M)
    site = {
        "site_id": DEFAULT_SITE_ID,
        "home_xy_ned_m": [float(hx), float(hy)],
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": 0.0,
        "local_axes": ["forward_north", "right_east", "agl_up"],
    }

    local_formations = {
        "line_ground": {
            "Drone1": [0.0, -spacing, 0.0],
            "Drone2": [0.0, 0.0, 0.0],
            "Drone3": [0.0, spacing, 0.0],
        },
        "line_air": {
            "Drone1": [0.0, -spacing, takeoff_h],
            "Drone2": [0.0, 0.0, takeoff_h],
            "Drone3": [0.0, spacing, takeoff_h],
        },
        "triangle": {
            "Drone1": [0.0, -half, takeoff_h],
            "Drone2": [apex_lead, 0.0, takeoff_h],
            "Drone3": [0.0, half, takeoff_h],
        },
        "triangle_forward": {
            "Drone1": [forward_d, -half, takeoff_h],
            "Drone2": [forward_d + apex_lead, 0.0, takeoff_h],
            "Drone3": [forward_d, half, takeoff_h],
        },
        "line_forward": {
            "Drone1": [forward_d, -spacing, takeoff_h],
            "Drone2": [forward_d, 0.0, takeoff_h],
            "Drone3": [forward_d, spacing, takeoff_h],
        },
        "landed_line": {
            "Drone1": [forward_d, -spacing, 0.0],
            "Drone2": [forward_d, 0.0, 0.0],
            "Drone3": [forward_d, spacing, 0.0],
        },
    }

    formations = {}
    for phase, slots in local_formations.items():
        formations[phase] = {
            name: {
                "local_m": pos,
                "world_ned_m": local_to_ned(site, pos),
                "yaw_deg": site["heading_deg"],
            }
            for name, pos in slots.items()
        }

    roles = {"Drone1": "left_wing", "Drone2": "center_apex", "Drone3": "right_wing"}
    agents = {
        name: {
            "role": roles[name],
            "start": formations["line_ground"][name],
            "goal": formations["landed_line"][name],
        }
        for name in NAMES
    }

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "title": catalog["title"],
        "map": "/Game/Map/Big_City_LVL",
        "instruction": catalog["instruction"],
        "normalized_instruction": catalog["normalized_instruction"],
        "semantic_plan": plan,
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
        },
        "site": site,
        "parameters": {
            "line_spacing_m": spacing,
            "takeoff_height_m": takeoff_h,
            "triangle_apex_lead_m": apex_lead,
            "forward_distance_m": forward_d,
        },
        "phase_order": list(PHASE_ORDER),
        "formations": formations,
        "agents": agents,
        "criteria": {
            "start_xy_error_m": 0.40,
            "waypoint_error_m": 0.50,
            "goal_xy_error_m": 0.50,
            "max_landed_agl_m": 0.45,
            "heading_error_deg": 15.0,
            "max_hold_speed_mps": 0.20,
            "joint_hold_s": 1.0,
            "max_sample_gap_s": 0.15,
            "min_separation_m": 2.0,
            "ground_contact_margin_m": 0.50,
        },
    }


def _agent_metrics(task, name, row, phase):
    site = task["site"]
    target = task["formations"][phase][name]
    c = task["criteria"]
    pos = row["position_world_ned_m"]
    local = ned_to_local(site, pos)
    vel = row["velocity_world_ned_mps"]
    speed = math.hypot(*vel)
    yaw = yaw_degrees(row["quaternion_xyzw"])
    yaw_error = abs(wrap(yaw - target["yaw_deg"]))
    pos_error = math.dist(pos, target["world_ned_m"])
    xy_error = math.hypot(pos[0] - target["world_ned_m"][0], pos[1] - target["world_ned_m"][1])
    agl = local[2]
    is_ground = phase in ("line_ground", "landed_line")
    if phase == "line_ground":
        ok = (xy_error <= c["start_xy_error_m"] and agl <= c["max_landed_agl_m"]
              and speed <= c["max_hold_speed_mps"])
    elif phase == "landed_line":
        ok = (xy_error <= c["goal_xy_error_m"] and agl <= c["max_landed_agl_m"]
              and speed <= c["max_hold_speed_mps"] and yaw_error <= c["heading_error_deg"])
    else:
        ok = pos_error <= c["waypoint_error_m"] and yaw_error <= c["heading_error_deg"]
    return {
        "position_error_m": pos_error,
        "xy_error_m": xy_error,
        "agl_m": agl,
        "local_pos_m": local,
        "speed_mps": speed,
        "yaw_deg": yaw,
        "heading_error_deg": yaw_error,
        "pass": ok,
    }


def formation_shape_metrics(task, agents):
    """Compute human-readable geometry metrics for the 3-drone formation."""
    site = task["site"]
    loc = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}
    d12 = math.dist(agents["Drone1"]["position_world_ned_m"], agents["Drone2"]["position_world_ned_m"])
    d23 = math.dist(agents["Drone2"]["position_world_ned_m"], agents["Drone3"]["position_world_ned_m"])
    d13 = math.dist(agents["Drone1"]["position_world_ned_m"], agents["Drone3"]["position_world_ned_m"])
    wing_mid_x = 0.5 * (loc["Drone1"][0] + loc["Drone3"][0])
    apex_lead = loc["Drone2"][0] - wing_mid_x
    wing_span_y = loc["Drone3"][1] - loc["Drone1"][1]
    mean_x = sum(loc[n][0] for n in NAMES) / 3.0
    mean_agl = sum(loc[n][2] for n in NAMES) / 3.0
    return {
        "mean_forward_m": mean_x,
        "mean_agl_m": mean_agl,
        "wing_span_y_m": wing_span_y,
        "apex_lead_x_m": apex_lead,
        "pairwise_m": {"Drone1-Drone2": d12, "Drone2-Drone3": d23, "Drone1-Drone3": d13},
        "min_pair_m": min(d12, d23, d13),
    }


def evaluate(task, frames):
    """Score simultaneous observed 3-drone samples for ordered M01 execution."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    site = task["site"]
    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    closest = math.inf
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}
    airborne_collisions = set()
    ground_contacts = set()

    phase_idx = 0
    reached_phases = {}
    hold_from = None
    start = None
    final = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires Drone1, Drone2, and Drone3")
        gap = (stamp - previous) / 1e9
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        if index == 0:
            start = {n: _agent_metrics(task, n, agents[n], "line_ground") for n in NAMES}

        # Advance strictly ordered phase checkpoints when all 3 drones satisfy the next phase.
        if phase_idx < len(PHASE_ORDER):
            phase_name = PHASE_ORDER[phase_idx]
            metrics = {n: _agent_metrics(task, n, agents[n], phase_name) for n in NAMES}
            if all(m["pass"] for m in metrics.values()):
                shape = formation_shape_metrics(task, agents)
                reached_phases[phase_name] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "max_position_error_m": max(m["position_error_m"] for m in metrics.values()),
                    "max_xy_error_m": max(m["xy_error_m"] for m in metrics.values()),
                    "max_heading_error_deg": max(m["heading_error_deg"] for m in metrics.values()),
                    "shape": shape,
                    "agents": metrics,
                }
                phase_idx += 1

        final = {n: _agent_metrics(task, n, agents[n], "landed_line") for n in NAMES}
        if phase_idx == len(PHASE_ORDER) and all(m["pass"] for m in final.values()):
            if hold_from is None:
                hold_from = stamp
        else:
            hold_from = None

        points = {}
        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            p = agent["position_world_ned_m"]
            agl = ned_to_local(site, p)[2]
            if agent["collision"]:
                if agl > c["ground_contact_margin_m"]:
                    airborne_collisions.add(name)
                else:
                    ground_contacts.add(name)
            if name in last_position:
                path_length[name] += math.dist(last_position[name], p)
            points[name] = p
            last_position[name] = p
            timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp

        for i, a in enumerate(NAMES):
            for b in NAMES[i + 1:]:
                closest = min(closest, math.dist(points[a], points[b]))
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    checks = {
        "initial_ground_line": all(v["pass"] for v in start.values()),
        "ordered_phases_reached": phase_idx == len(PHASE_ORDER),
        "joint_terminal_landed_hold": joint_s >= c["joint_hold_s"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= c["min_separation_m"],
        "airborne_collision_free": not airborne_collisions,
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "joint_terminal_hold_s": joint_s,
        "min_separation_m": closest,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "phases_reached": list(reached_phases),
        "phases": reached_phases,
        "start": start,
        "final": final,
    }


def score_run(directory):
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    return evaluate(task, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    define = sub.add_parser("define")
    define.add_argument("output", type=Path)
    define.add_argument("--ground-z", type=float, default=DEFAULT_GROUND_Z_NED_M)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task(ground_z_ned_m=args.ground_z))
    else:
        result = score_run(args.directory)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
