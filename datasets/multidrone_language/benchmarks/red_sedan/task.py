"""Definition and offline scoring entry point for the parked red sedan benchmark."""
import argparse
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees

NAMES = ("Drone1", "Drone2")
TASK_ID = "citysample_red_sedan_front_rear_v1"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def bearing(position, target):
    return math.degrees(math.atan2(target[1] - position[1], target[0] - position[0]))


def car_to_ned(car, local):
    """Actor-local metres (forward, right, up) to common AirSim world NED."""
    front, right, up = local
    angle = math.radians(car["yaw_deg"])
    x, y, z = car["pivot_world_ned_m"]
    return [x + front * math.cos(angle) - right * math.sin(angle),
            y + front * math.sin(angle) + right * math.cos(angle), z - up]


def ned_to_car(car, world):
    """Common AirSim world NED metres to actor-local (forward, right, up)."""
    wx, wy, wz = world
    angle = math.radians(car["yaw_deg"])
    x, y, z = car["pivot_world_ned_m"]
    dx, dy, dz = wx - x, wy - y, wz - z
    return [dx * math.cos(angle) + dy * math.sin(angle),
            -dx * math.sin(angle) + dy * math.cos(angle), -dz]


def make_task():
    survey = DATA / "system/two_junction_cars/verified.json"
    actor = next(row for row in json.loads(survey.read_text()) if row["label"] == "Junction_RedSedan")
    origin = [-72172.265625, -38796.578125, 599.999755859375]
    pivot = [(v - o) * s / 100 for v, o, s in zip(actor["position_ue_cm"], origin, (1, 1, -1))]
    yaw_deg = math.degrees(math.atan2(3882, 7618))
    yaw_rad = math.radians(yaw_deg)
    car = {
        "label": actor["label"], "body_mesh": actor["body"], "paint_material": "M_JunctionRed",
        "pivot_ue_cm": actor["position_ue_cm"], "pivot_world_ned_m": pivot,
        "yaw_deg": yaw_deg,
        "forward_unit_ned": [math.cos(yaw_rad), math.sin(yaw_rad), 0.0],
        "car_axes": ["front", "right", "up"],
        "anchor_samples_car_m": [[0, 0, 0.85], [1.45, 0, 0.60], [-1.45, 0, 0.60],
                                 [0, -0.60, 0.88], [0, 0.60, 0.88]],
    }
    aim = car_to_ned(car, car["anchor_samples_car_m"][0])
    agents = {}
    for name, role, sign in zip(NAMES, ("front", "rear"), (1, -1)):
        stations = {"role": role}
        for key, local in (("start", [sign * 3.0, -9.0, 3.2]), ("goal", [sign * 6.2, 0.0, 2.5])):
            world = car_to_ned(car, local)
            stations[key] = {"car_m": local, "world_ned_m": world, "yaw_deg": bearing(world, aim)}
        agents[name] = stations
    return {
        "id": TASK_ID, "map": "/Game/Map/Big_City_LVL",
        "instruction": "两架无人机从能看到同一辆红色轿车的位置出发。Drone1 飞到车头前方，Drone2 飞到车尾后方，两机朝向汽车并同时悬停。",
        "frame": {"world_axes": ["north", "east", "down"], "ue_origin_cm": origin,
                  "world_unit": "m", "yaw": "degrees from +north toward +east"},
        "car": car, "look_at_world_ned_m": aim, "agents": agents,
        "criteria": {"start_error_m": 0.35, "goal_error_m": 0.50, "heading_error_deg": 12.0,
                     "max_hold_speed_mps": 0.20, "joint_hold_s": 1.0, "max_sample_gap_s": 0.15,
                     "min_separation_m": 2.0, "min_visible_anchors": 3, "min_red_fraction": 0.002},
    }


def pose_metrics(task, name, row, station):
    target = task["look_at_world_ned_m"]
    agent = task["agents"][name]
    c = task["criteria"]
    position = row["position_world_ned_m"]
    camera = row["camera"]
    size = camera["size_px"]
    hits = camera["first_hit_actor"]
    anchors = task["car"]["anchor_samples_car_m"]
    if len(hits) != len(anchors):
        raise ValueError("Expected one scene trace per car anchor")
    visible = 0
    for local, hit in zip(anchors, hits):
        point = car_to_ned(task["car"], local)
        pixel = projection(point, camera["position_world_ned_m"], camera["quaternion_xyzw"],
                           camera["hfov_deg"], size[0] / size[1])
        visible += int(pixel["in_frame"] and hit == task["car"]["label"])
    red = camera["red_pixels_in_car_roi"] / (size[0] * size[1])
    yaw = yaw_degrees(row["quaternion_xyzw"])
    target_bearing = bearing(position, target)
    yaw_error = abs(wrap(yaw - target_bearing))
    facing_dot = math.cos(math.radians(yaw_error))
    car_local = ned_to_car(task["car"], position)
    distance_to_car = math.dist(position, target)
    error = math.dist(position, agent[station]["world_ned_m"])
    speed = math.hypot(*row["velocity_world_ned_mps"])
    seen = visible >= c["min_visible_anchors"] and red >= c["min_red_fraction"]
    return {"position_error_m": error, "heading_error_deg": yaw_error, "facing_dot": facing_dot,
            "yaw_deg": yaw, "target_bearing_deg": target_bearing,
            "car_local_pos_m": car_local, "distance_to_car_m": distance_to_car,
            "speed_mps": speed, "visible_anchors": visible, "red_fraction": red, "visible": seen,
            "pass": seen and error <= c[station + "_error_m"] and
                    yaw_error <= c["heading_error_deg"] and speed <= c["max_hold_speed_mps"]}


def evaluate(task, frames):
    """Score simultaneous *observed* samples. The final uninterrupted suffix is the hold."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    hold_from = None
    collisions = set()
    closest = math.inf
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}
    timestamps_ok = True
    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires both named aircraft")
        gap = (stamp - previous) / 1e9
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])
        if index == 0:
            start = {n: pose_metrics(task, n, agents[n], "start") for n in NAMES}
        final = {n: pose_metrics(task, n, agents[n], "goal") for n in NAMES}
        if all(v["pass"] for v in final.values()):
            if hold_from is None:
                hold_from = stamp
        else:
            hold_from = None
        points = []
        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            if agent["collision"]:
                collisions.add(name)
            p = agent["position_world_ned_m"]
            if name in last_position:
                path_length[name] += math.dist(last_position[name], p)
            points.append(p)
            last_position[name] = p
            timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp
        closest = min(closest, math.dist(*points))
        previous = stamp
    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    checks = {"initial_both": all(v["pass"] for v in start.values()),
              "joint_terminal_hold": joint_s >= c["joint_hold_s"],
              "continuous_synchronized_sampling": timestamps_ok,
              "separation": closest >= c["min_separation_m"], "collision_free": not collisions}
    return {"success": all(checks.values()), "checks": checks, "frames": len(frames),
            "duration_s": (previous - first_ns) / 1e9, "joint_terminal_hold_s": joint_s,
            "min_separation_m": closest, "collisions": sorted(collisions),
            "path_length_m": path_length, "start": start, "final": final}


def score_run(directory):
    task = json.loads((directory / "task.json").read_text())
    frames = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text().splitlines()]
    return evaluate(task, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    define = sub.add_parser("define")
    define.add_argument("output", type=Path)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task())
    else:
        result = score_run(args.directory)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
