"""Definition and strict observed-state evaluator for Swarm-Flow Bench L2 M01 (Fly to Target and Hold)."""
import argparse
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
TASK_ID = "M01"
LEVEL = "L2"
PRIMARY_DIMENSION = "fly_to_target_and_hold"
MILESTONE_ORDER = ("initial_formation", "takeoff_cruise", "approach_target", "target_hover_hold")

DEFAULT_SITE_ID = "CITYSAMPLE_JUNCTION_RED_SEDAN_APPROACH"
UE_ORIGIN_CM = [-72172.265625, -38796.578125, 599.999755859375]
DEFAULT_GROUND_Z_NED_M = 5.303073120117188
DEFAULT_START_STANDOFF_M = 24.0
DEFAULT_TARGET_STANDOFF_M = 8.0
DEFAULT_CRUISE_AGL_M = 3.6
DEFAULT_HOLD_DURATION_S = 5.0
DIAMOND_HALF_DIAG_M = 2.5

CAMERA_MOUNT_PITCH_DEG = -18.0
CAMERA_HFOV_DEG = 82.0
CAMERA_SIZE_PX = [1280, 720]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def bearing(position, target):
    return math.degrees(math.atan2(target[1] - position[1], target[0] - position[0]))


def car_to_ned(car, local):
    """Actor-local metres (front, right, up) to world NED metres."""
    front, right, up = local
    angle = math.radians(car["yaw_deg"])
    x, y, z = car["pivot_world_ned_m"]
    return [
        x + front * math.cos(angle) - right * math.sin(angle),
        y + front * math.sin(angle) + right * math.cos(angle),
        z - up,
    ]


def ned_to_car(car, world):
    """World NED metres to actor-local (front, right, up)."""
    wx, wy, wz = world
    angle = math.radians(car["yaw_deg"])
    x, y, z = car["pivot_world_ned_m"]
    dx, dy, dz = wx - x, wy - y, wz - z
    return [
        dx * math.cos(angle) + dy * math.sin(angle),
        -dx * math.sin(angle) + dy * math.cos(angle),
        -dz,
    ]


def local_to_ned(site, local):
    """Site-local metres (forward along heading_deg, right, agl up) to world NED metres."""
    fwd, right, agl = local
    angle = math.radians(site["heading_deg"])
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    return [
        hx + fwd * math.cos(angle) - right * math.sin(angle),
        hy + fwd * math.sin(angle) + right * math.cos(angle),
        gz - agl,
    ]


def ned_to_local(site, world):
    """World NED metres to site-local (forward along heading_deg, right, agl up)."""
    wx, wy, wz = world
    angle = math.radians(site["heading_deg"])
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    dx, dy = wx - hx, wy - hy
    return [
        dx * math.cos(angle) + dy * math.sin(angle),
        -dx * math.sin(angle) + dy * math.cos(angle),
        gz - wz,
    ]


def _load_red_sedan_actor():
    survey = DATA / "system/two_junction_cars/verified.json"
    actor = next(row for row in json.loads(survey.read_text(encoding="utf-8")) if row["label"] == "Junction_RedSedan")
    pivot = [(v - o) * s / 100.0 for v, o, s in zip(actor["position_ue_cm"], UE_ORIGIN_CM, (1.0, 1.0, -1.0))]
    yaw_deg = math.degrees(math.atan2(3882, 7618))
    yaw_rad = math.radians(yaw_deg)
    return {
        "label": actor["label"],
        "description": "the parked red sedan at the intersection",
        "body_mesh": actor["body"],
        "paint_material": "M_JunctionRed",
        "pivot_ue_cm": actor["position_ue_cm"],
        "pivot_world_ned_m": pivot,
        "yaw_deg": yaw_deg,
        "forward_unit_ned": [math.cos(yaw_rad), math.sin(yaw_rad), 0.0],
        "car_axes": ["front", "right", "up"],
        "anchor_samples_car_m": [
            [0.0, 0.0, 0.85],
            [1.45, 0.0, 0.60],
            [-1.45, 0.0, 0.60],
            [0.0, -0.60, 0.88],
            [0.0, 0.60, 0.88],
        ],
    }


def make_task(
    ground_z_ned_m=DEFAULT_GROUND_Z_NED_M,
    *,
    start_standoff_m=DEFAULT_START_STANDOFF_M,
    target_standoff_m=DEFAULT_TARGET_STANDOFF_M,
    cruise_agl_m=DEFAULT_CRUISE_AGL_M,
    hold_duration_s=DEFAULT_HOLD_DURATION_S,
):
    car = _load_red_sedan_actor()
    aim = car_to_ned(car, car["anchor_samples_car_m"][0])
    # Spawn on the open straight avenue ahead of the sedan, facing back toward it.
    approach_heading_deg = wrap(car["yaw_deg"] - 180.0)
    approach_rad = math.radians(approach_heading_deg)
    uf = [math.cos(approach_rad), math.sin(approach_rad)]
    home_xy = [
        car["pivot_world_ned_m"][0] - start_standoff_m * uf[0],
        car["pivot_world_ned_m"][1] - start_standoff_m * uf[1],
    ]
    site = {
        "site_id": DEFAULT_SITE_ID,
        "home_xy_ned_m": home_xy,
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": float(approach_heading_deg),
        "local_axes": ["forward_along_approach", "right", "agl_up"],
    }

    half_d = DIAMOND_HALF_DIAG_M
    neighbor_spacing = math.hypot(half_d, half_d)
    # Sec 2.3 Diamond Formation (N=4) offsets around group centroid [fwd, right, up]
    slot_offsets_m = {
        "Drone1": [half_d, 0.0, 0.0],
        "Drone2": [0.0, -half_d, 0.0],
        "Drone3": [0.0, half_d, 0.0],
        "Drone4": [-half_d, 0.0, 0.0],
    }
    roles = {
        "Drone1": "front_apex",
        "Drone2": "left_wing",
        "Drone3": "right_wing",
        "Drone4": "rear_tail",
    }
    adjacency_edges = [
        ["Drone1", "Drone2"],
        ["Drone1", "Drone3"],
        ["Drone2", "Drone4"],
        ["Drone3", "Drone4"],
    ]

    approach_travel_m = float(start_standoff_m - target_standoff_m)
    local_phases = {
        "ground_start": {
            n: [slot_offsets_m[n][0], slot_offsets_m[n][1], 0.0] for n in NAMES
        },
        "cruise_start": {
            n: [slot_offsets_m[n][0], slot_offsets_m[n][1], float(cruise_agl_m)] for n in NAMES
        },
        "target_hover": {
            n: [approach_travel_m + slot_offsets_m[n][0], slot_offsets_m[n][1], float(cruise_agl_m)] for n in NAMES
        },
    }

    formations = {}
    for phase, slots in local_phases.items():
        formations[phase] = {
            n: {
                "local_m": pos,
                "world_ned_m": local_to_ned(site, pos),
                "yaw_deg": float(approach_heading_deg),
            }
            for n, pos in slots.items()
        }

    agents = {
        n: {
            "role": roles[n],
            "slot_offset_m": slot_offsets_m[n],
            "start": formations["ground_start"][n],
            "goal": formations["target_hover"][n],
        }
        for n in NAMES
    }

    instruction = (
        f"Fly to {car['description']} in formation. Once the formation center is "
        f"{target_standoff_m:.1f} m away horizontally, hover there for {hold_duration_s:.1f} seconds."
    )

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "protocol_version": "swarm-flow-bench-v1",
        "title": "M01 飞抵目标后悬停 / Fly to Target and Hold",
        "map": "/Game/Map/Big_City_LVL",
        "instruction": instruction,
        "instruction_template": (
            "Fly to {target} in formation. Once the formation center is {standoff_m} m away horizontally, "
            "hover there for {duration_s} seconds."
        ),
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east (CCW semantic positive: -delta_yaw_ned)",
            "semantic_height": "h = -z_ned (agl_up = ground_z_ned_m - z_ned)",
        },
        "site": site,
        "target": car,
        "look_at_world_ned_m": aim,
        "formation_template": {
            "template_id": "diamond_4",
            "formation_name": "Diamond",
            "symbol": "◇",
            "team_size": len(NAMES),
            "half_diagonal_m": half_d,
            "neighbor_spacing_m": neighbor_spacing,
            "agent_to_slot": {n: roles[n] for n in NAMES},
            "slot_offsets_m": slot_offsets_m,
            "adjacency_edges": adjacency_edges,
        },
        "camera": {
            "type": "fixed_downward_front_rgb",
            "mount_pitch_deg": CAMERA_MOUNT_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
            "gimbal_pitch_enabled": False,
            "gt_auto_aim_enabled": False,
        },
        "parameters": {
            "start_standoff_m": float(start_standoff_m),
            "target_standoff_m": float(target_standoff_m),
            "approach_travel_m": approach_travel_m,
            "cruise_agl_m": float(cruise_agl_m),
            "hold_duration_s": float(hold_duration_s),
        },
        "milestone_order": list(MILESTONE_ORDER),
        "formations": formations,
        "agents": agents,
        "criteria": {
            "start_xy_error_m": 0.40,
            "max_landed_agl_m": 0.45,
            "cruise_agl_m": float(cruise_agl_m),
            "alt_error_m": 0.45,
            "formation_slot_error_m": 0.45,
            "world_slot_error_m": 0.50,
            "arrival_dist_error_m": 0.50,
            "takeoff_min_target_dist_m": 12.0,
            "heading_error_deg": 15.0,
            "max_hold_speed_mps": 0.20,
            "joint_hold_s": float(hold_duration_s),
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.0,
            "downwash_z_same_layer_m": 1.0,
            "downwash_r_dw_m": 1.5,
            "downwash_h_dw_m": 2.5,
            "ground_contact_margin_m": 0.50,
            "min_visible_anchors": 3,
            "min_red_fraction": 0.001,
        },
    }


def _agent_visibility(task, row):
    camera = row["camera"]
    size = camera["size_px"]
    anchors = task["target"]["anchor_samples_car_m"]
    hits = camera.get("first_hit_actor")
    if hits is None:
        raise ValueError("Missing first_hit_actor visibility trace on camera observation")
    if len(hits) != len(anchors):
        raise ValueError("Expected one scene trace per target anchor")
    visible = 0
    for local_pt, hit in zip(anchors, hits):
        world_pt = car_to_ned(task["target"], local_pt)
        px = projection(
            world_pt,
            camera["position_world_ned_m"],
            camera["quaternion_xyzw"],
            camera["hfov_deg"],
            size[0] / size[1],
        )
        visible += int(px["in_frame"] and hit == task["target"]["label"])
    red_px = camera.get("red_pixels_in_car_roi")
    red_fraction = (red_px / (size[0] * size[1])) if red_px is not None else None
    return visible, red_fraction


def _downwash_metrics(positions, criteria):
    """Evaluate Sec 2.3 piecewise Z-axis downwash safety envelope across all pairs."""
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
                # Forbidden cylinder: dxy < r_dw AND dz < h_dw
                clearance = max(dxy - r_dw, dz - h_dw)
                if dxy < r_dw and dz < h_dw:
                    violations += 1
            min_clearance = min(min_clearance, clearance)
    return min_pair_3d, min_clearance, violations


def frame_metrics(task, agents):
    """Compute observed-state geometry, formation, target arrival, visibility, and safety metrics for one frame."""
    c = task["criteria"]
    site = task["site"]
    target_xy = task["target"]["pivot_world_ned_m"][:2]
    offsets = task["formation_template"]["slot_offsets_m"]
    expected_yaw = float(site["heading_deg"])
    target_standoff = task["parameters"]["target_standoff_m"]

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    locals_m = {n: ned_to_local(site, positions[n]) for n in NAMES}
    centroid_ned = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    centroid_local = ned_to_local(site, centroid_ned)
    target_horiz_dist = math.hypot(centroid_ned[0] - target_xy[0], centroid_ned[1] - target_xy[1])
    arrival_dist_err = abs(target_horiz_dist - target_standoff)
    mean_agl = centroid_local[2]

    per_agent = {}
    for n in NAMES:
        pos = positions[n]
        loc = locals_m[n]
        vel = agents[n]["velocity_world_ned_mps"]
        speed = math.hypot(*vel)
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        yaw_err = abs(wrap(yaw - expected_yaw))

        # Relative slot around live centroid in site-local frame
        rel_local = [loc[k] - centroid_local[k] for k in range(3)]
        slot_err = math.dist(rel_local, offsets[n])
        hover_slot_err = math.dist(pos, task["formations"]["target_hover"][n]["world_ned_m"])
        start_xy_err = math.hypot(
            pos[0] - task["formations"]["ground_start"][n]["world_ned_m"][0],
            pos[1] - task["formations"]["ground_start"][n]["world_ned_m"][1],
        )
        vis_anchors, red_frac = _agent_visibility(task, agents[n])
        vis_ok = vis_anchors >= c["min_visible_anchors"] and (
            red_frac is None or red_frac >= c["min_red_fraction"]
        )
        per_agent[n] = {
            "local_pos_m": loc,
            "agl_m": loc[2],
            "speed_mps": speed,
            "yaw_deg": yaw,
            "heading_error_deg": yaw_err,
            "formation_slot_error_m": slot_err,
            "target_hover_slot_error_m": hover_slot_err,
            "start_xy_error_m": start_xy_err,
            "visible_anchors": vis_anchors,
            "red_fraction": red_frac,
            "visible": vis_ok,
        }

    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c)
    edge_lengths = {
        f"{a}-{b}": math.dist(positions[a], positions[b])
        for a, b in task["formation_template"]["adjacency_edges"]
    }
    max_form_err = max(m["formation_slot_error_m"] for m in per_agent.values())
    max_hover_slot_err = max(m["target_hover_slot_error_m"] for m in per_agent.values())
    max_yaw_err = max(m["heading_error_deg"] for m in per_agent.values())
    max_spd = max(m["speed_mps"] for m in per_agent.values())
    max_agl_err = max(abs(m["agl_m"] - c["cruise_agl_m"]) for m in per_agent.values())
    min_vis = min(m["visible_anchors"] for m in per_agent.values())
    all_vis = all(m["visible"] for m in per_agent.values())

    return {
        "centroid_world_ned_m": centroid_ned,
        "centroid_local_m": centroid_local,
        "mean_agl_m": mean_agl,
        "target_horiz_dist_m": target_horiz_dist,
        "arrival_dist_error_m": arrival_dist_err,
        "max_formation_slot_error_m": max_form_err,
        "max_target_hover_slot_error_m": max_hover_slot_err,
        "max_heading_error_deg": max_yaw_err,
        "max_speed_mps": max_spd,
        "max_agl_error_m": max_agl_err,
        "min_visible_anchors": min_vis,
        "all_visible": all_vis,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
        "edge_lengths_m": edge_lengths,
        "agents": per_agent,
    }


def _hover_station_ok(fm, criteria):
    return (
        fm["arrival_dist_error_m"] <= criteria["arrival_dist_error_m"]
        and fm["max_agl_error_m"] <= criteria["alt_error_m"]
        and fm["max_formation_slot_error_m"] <= criteria["formation_slot_error_m"]
        and fm["max_target_hover_slot_error_m"] <= criteria["world_slot_error_m"]
        and fm["max_heading_error_deg"] <= criteria["heading_error_deg"]
        and fm["all_visible"]
    )


def evaluate(task, frames):
    """Score simultaneous observed 4-drone samples strictly following L2 M01 spec."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    site = task["site"]
    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}
    airborne_collisions = set()
    ground_contacts = set()

    milestones_reached = {}
    t_arr_s = None
    cur_hold_start_ns = None
    cur_hold_positions = []
    best_hold_s = 0.0
    best_hold_window = None
    last_hold_start_ns = None
    start_metrics = None
    final_metrics = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}")
        gap = (stamp - previous) / 1e9
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])
        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision observation for {name}")
            p = agent["position_world_ned_m"]
            agl = ned_to_local(site, p)[2]
            if agent["collision"]:
                if agl > c["ground_contact_margin_m"]:
                    airborne_collisions.add(name)
                else:
                    ground_contacts.add(name)
            if name in last_position:
                path_length[name] += math.dist(last_position[name], p)
            last_position[name] = p
            timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp

        fm = frame_metrics(task, agents)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        t_s = (stamp - first_ns) / 1e9

        if index == 0:
            start_ok = (
                all(
                    m["start_xy_error_m"] <= c["start_xy_error_m"]
                    and m["agl_m"] <= c["max_landed_agl_m"]
                    and m["speed_mps"] <= c["max_hold_speed_mps"]
                    and m["heading_error_deg"] <= c["heading_error_deg"]
                    for m in fm["agents"].values()
                )
            )
            start_metrics = {
                "pass": start_ok,
                "max_start_xy_error_m": max(m["start_xy_error_m"] for m in fm["agents"].values()),
                "max_agl_m": max(m["agl_m"] for m in fm["agents"].values()),
                "max_speed_mps": fm["max_speed_mps"],
                "max_heading_error_deg": fm["max_heading_error_deg"],
                "target_horiz_dist_m": fm["target_horiz_dist_m"],
            }
            if start_ok:
                milestones_reached["initial_formation"] = {
                    "frame": index,
                    "t_s": t_s,
                    "target_horiz_dist_m": fm["target_horiz_dist_m"],
                    "max_formation_slot_error_m": fm["max_formation_slot_error_m"],
                    "mean_agl_m": fm["mean_agl_m"],
                }

        # Ordered milestone 2: takeoff_cruise (must occur outside target arrival zone)
        if "initial_formation" in milestones_reached and "takeoff_cruise" not in milestones_reached:
            if (
                fm["max_agl_error_m"] <= c["alt_error_m"]
                and fm["max_formation_slot_error_m"] <= c["formation_slot_error_m"]
                and fm["max_heading_error_deg"] <= c["heading_error_deg"]
                and fm["target_horiz_dist_m"] >= c["takeoff_min_target_dist_m"]
            ):
                milestones_reached["takeoff_cruise"] = {
                    "frame": index,
                    "t_s": t_s,
                    "target_horiz_dist_m": fm["target_horiz_dist_m"],
                    "max_formation_slot_error_m": fm["max_formation_slot_error_m"],
                    "mean_agl_m": fm["mean_agl_m"],
                }

        # Ordered milestone 3: approach_target -> defines t_arr
        station_ok = _hover_station_ok(fm, c)
        if "takeoff_cruise" in milestones_reached and "approach_target" not in milestones_reached:
            if station_ok:
                t_arr_s = t_s
                milestones_reached["approach_target"] = {
                    "frame": index,
                    "t_s": t_s,
                    "target_horiz_dist_m": fm["target_horiz_dist_m"],
                    "arrival_dist_error_m": fm["arrival_dist_error_m"],
                    "max_formation_slot_error_m": fm["max_formation_slot_error_m"],
                    "max_target_hover_slot_error_m": fm["max_target_hover_slot_error_m"],
                    "mean_agl_m": fm["mean_agl_m"],
                    "min_visible_anchors": fm["min_visible_anchors"],
                }

        # Ordered milestone 4: target_hover_hold strictly starting at or after t_arr
        hold_frame_ok = (
            "approach_target" in milestones_reached
            and station_ok
            and fm["max_speed_mps"] <= c["max_hold_speed_mps"]
        )
        if hold_frame_ok:
            if cur_hold_start_ns is None:
                cur_hold_start_ns = stamp
                cur_hold_positions = []
            if last_hold_start_ns is None:
                last_hold_start_ns = stamp
            cur_hold_positions.append({n: list(agents[n]["position_world_ned_m"]) for n in NAMES})
            dur_s = (stamp - cur_hold_start_ns) / 1e9
            if dur_s > best_hold_s:
                best_hold_s = dur_s
                ref_pos = cur_hold_positions[0]
                drift_m = max(
                    math.dist(pos_map[n], ref_pos[n])
                    for pos_map in cur_hold_positions
                    for n in NAMES
                )
                best_hold_window = {
                    "start_t_s": (cur_hold_start_ns - first_ns) / 1e9,
                    "end_t_s": t_s,
                    "duration_s": dur_s,
                    "max_drift_m": drift_m,
                }
            if "target_hover_hold" not in milestones_reached and dur_s >= c["joint_hold_s"]:
                milestones_reached["target_hover_hold"] = {
                    "frame": index,
                    "t_s": t_s,
                    "hold_start_t_s": (cur_hold_start_ns - first_ns) / 1e9,
                    "continuous_hold_s": dur_s,
                    "target_horiz_dist_m": fm["target_horiz_dist_m"],
                    "max_formation_slot_error_m": fm["max_formation_slot_error_m"],
                }
        else:
            cur_hold_start_ns = None
            cur_hold_positions = []
            last_hold_start_ns = None

        final_metrics = fm
        previous = stamp

    terminal_hold_s = (previous - last_hold_start_ns) / 1e9 if last_hold_start_ns is not None else 0.0
    ordered_ok = list(milestones_reached) == list(MILESTONE_ORDER)
    checks = {
        "initial_formation": bool(start_metrics and start_metrics["pass"]),
        "ordered_milestones_reached": ordered_ok,
        "target_arrival_reached": t_arr_s is not None,
        "joint_target_hover_hold": best_hold_s >= c["joint_hold_s"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= c["min_separation_m"],
        "downwash_safety": dw_violations_total == 0,
        "airborne_collision_free": not airborne_collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": TASK_ID,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "t_arr_s": t_arr_s,
        "max_continuous_hold_s": best_hold_s,
        "terminal_hold_s": terminal_hold_s,
        "best_hold_window": best_hold_window,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "milestones_reached": list(milestones_reached),
        "milestones": milestones_reached,
        "start": start_metrics,
        "final": final_metrics,
    }


def score_run(directory):
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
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
