"""Definition and observed-state evaluator for CoFly-S L1-4 (River Pier Left-Side Bypass)."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from city_pier import (
    FLIGHT_Z_NED_M as FLIGHT_ALTITUDE_Z_NED_M,
    GROUND_Z_NED_M as DEFAULT_GROUND_Z_NED_M,
    HEADING_DEG as DEFAULT_HEADING_DEG,
    MAP_ASSET,
    ORIGIN_UE_CM as UE_ORIGIN_CM,
    city_pier_site,
    overview_view,
    pier_coordinates,
)

from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

TASK_ID = "L1-4"
TASK_VERSION = "cofly-s-l1-4-bypass-triangle-v5"
LEVEL = "L1"
PRIMARY_DIMENSION = "landmark_side_bypass"
SCENARIO_FAMILY_ID = "citysample_curbside_pier_left_bypass"

PHASE_ORDER = (
    "initial_formation",
    "approach_pier",
    "pass_pier_left",
    "clear_pier_corridor",
    "cross_finish_line_hold",
)

PROMPT_ZH = "三机保持三角队形，从停车区旁第一根桥墩左侧绕过，在桥墩后方悬停。"

MILESTONES_ZH = [
    "1. 三机在桥墩前排成三角形。",
    "2. 保持航向，向桥墩左侧横移。",
    "3. 三机保持三角队形通过，距桥墩至少2米。",
    "4. 三机都越过桥墩后缘。",
    "5. 三机越过后缘至少2米后共同悬停1.5秒。",
]

BYPASS_SIDE = "left"

FORMATION_TEMPLATE_ID = "triangle"
SLOTS_BODY_M = {"Drone1": [-1.0, -2.0, 0.0], "Drone2": [2.0, 0.0, 0.0], "Drone3": [-1.0, 2.0, 0.0]}
NAMES = tuple(SLOTS_BODY_M)
ROLES = {"Drone1": "left", "Drone2": "front", "Drone3": "right"}


def pair_distances(positions):
    return {
        f"{a}-{b}": math.dist(positions[a], positions[b])
        for a, b in itertools.combinations(positions, 2)
    }


CAMERA_PITCH_DEG = -4.0
CAMERA_HFOV_DEG = 82.0
CAMERA_SIZE_PX = [1280, 720]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def yaw_quat(yaw_deg, pitch_deg=0.0):
    """Build NED quaternion xyzw from yaw (deg, +N->+E) and pitch (deg, +up/-down)."""
    hy = math.radians(yaw_deg) / 2.0
    hp = math.radians(pitch_deg) / 2.0
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def heading_axes(heading_deg):
    """Return horizontal unit vectors (forward_xy, left_xy, right_xy) in NED."""
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    left = (math.sin(rad), -math.cos(rad))
    return fwd, left, right


def body_slot_to_ned(center_ned, heading_deg, slot_body_m):
    """Map rigid formation slot offset (forward, right, up) into world NED around center_ned."""
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def patrol_progress(site, point_xy):
    """Return (forward_m, left_m) along the initial departure heading from start_center."""
    hx, hy = site["start_center_ned_m"][:2]
    dx, dy = point_xy[0] - hx, point_xy[1] - hy
    fwd_ax, left_ax, _ = heading_axes(site["heading_deg"])
    return dx * fwd_ax[0] + dy * fwd_ax[1], dx * left_ax[0] + dy * left_ax[1]


def pier_relative_coords(site, point_xy):
    along, right = pier_coordinates(site, point_xy)
    return along, -right, -right - site["pier"]["radius_m"]


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, split="dev"):
    site = city_pier_site()
    site["ground_z_ned_m"] = float(ground_z_ned_m)
    heading_deg = site["heading_deg"]

    def _slots_at(center_ned):
        return {
            name: {
                "body_m": list(SLOTS_BODY_M[name]),
                "world_ned_m": body_slot_to_ned(center_ned, heading_deg, SLOTS_BODY_M[name]),
                "yaw_deg": heading_deg,
            }
            for name in NAMES
        }

    milestones = {
        "initial_formation": _slots_at(site["start_center_ned_m"]),
        "approach_pier": _slots_at(site["approach_center_ned_m"]),
        "pass_pier_left": _slots_at(site["abreast_center_ned_m"]),
        "clear_pier_corridor": _slots_at(site["clear_pier_center_ned_m"]),
        "cross_finish_line_hold": _slots_at(site["goal_center_ned_m"]),
    }

    agents = {
        name: {
            "role": ROLES[name],
            "start": milestones["initial_formation"][name],
            "goal": milestones["cross_finish_line_hold"][name],
        }
        for name in NAMES
    }

    instruction = (
        "Keep three drones in a triangle at their initial heading. "
        "Pass the first bridge pier beside the parking area on its left with 2 m clearance. "
        "Hover for 1.5 seconds once the last drone is 2 m beyond the far edge."
    )

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "task_version": TASK_VERSION,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "scenario_family_id": SCENARIO_FAMILY_ID,
        "split": split,
        "title": "L1-4 绕经 — 临街桥墩左绕",
        "map": MAP_ASSET,
        "scene_id": "citysample",
        "backend": "airsim",
        "instruction": instruction,
        "prompt_zh": PROMPT_ZH,
        "public_rubric_zh": [
            "从障碍前以三角队形出发，起始平均航向与通道方向偏差≤25°，初始机位误差≤0.85米，航向误差≤12°，初速≤0.25米/秒。",
            "按出发航向从左侧通过，侧向净空≥2米，离地2.5–12米。航向误差≤15°，机位误差≤0.85米，邻机间距误差≤0.85米。",
            "全机越过障碍后缘至少2米，保持三角队形共同悬停≥1.5秒，速度≤0.25米/秒。",
            "同步采样间隔≤0.1秒，机距≥2米，全程无碰撞。高差不足0.8米时水平间距≥2米，高差在0.8米至不足2.5米时水平间距≥1.5米。",
        ],
        "milestones_zh": list(MILESTONES_ZH),
        "semantic_plan": {
            "task_id": TASK_ID,
            "formation_template": FORMATION_TEMPLATE_ID,
            "bypass_side": BYPASS_SIDE,
            "heading_reference": "initial_departure_heading",
            "departure_heading_deg": heading_deg,
            "pier_label": site["pier"]["label"],
            "pier_actor": site["pier"]["actor_name"],
        },
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
        },
        "site": site,
        "overview_camera": overview_view(site),
        "formation": {
            "template_id": FORMATION_TEMPLATE_ID,
            "slots_body_m": {k: list(v) for k, v in SLOTS_BODY_M.items()},
            "nominal_edges_m": pair_distances(SLOTS_BODY_M),
        },
        "camera_mount": {
            "pitch_deg": CAMERA_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
            "gimbal_pitch_controllable": False,
        },
        "parameters": {
            "bypass_side": BYPASS_SIDE,
            "flight_z_ned_m": FLIGHT_ALTITUDE_Z_NED_M,
            "nominal_agl_m": float(ground_z_ned_m - FLIGHT_ALTITUDE_Z_NED_M),
        },
        "phase_order": list(PHASE_ORDER),
        "milestones": milestones,
        "agents": agents,
        "criteria": {
            "start_slot_error_m": 0.85,
            "start_agl_error_m": 1.0,
            "start_speed_mps": 0.25,
            "max_slot_error_m": 0.85,
            "hold_slot_error_m": 0.85,
            "neighbor_spacing_error_m": 0.85,
            "heading_error_deg": 15.0,
            "start_heading_error_deg": 12.0,
            "min_agl_m": 2.5,
            "max_agl_m": 12.0,
            "min_pier_lateral_clearance_m": 2.00,
            "pier_zone_pad_m": 2.0,
            "max_hold_speed_mps": 0.25,
            "joint_hold_s": 1.5,
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.0,
            "downwash_same_layer_dz_m": 0.80,
            "downwash_r_dw_m": 1.50,
            "downwash_h_dw_m": 2.50,
            "ground_contact_margin_m": 0.50,
        },
    }


def _circular_mean_deg(angles_deg):
    sx = sum(math.cos(math.radians(a)) for a in angles_deg)
    sy = sum(math.sin(math.radians(a)) for a in angles_deg)
    return math.degrees(math.atan2(sy, sx))


def _derive_initial_reference(task, agents):
    """Derive rigid formation body slots, nominal edge lengths, heading, and Z from t=0."""
    names = tuple(task["agents"])
    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    yaws = [yaw_degrees(agents[n]["quaternion_xyzw"]) for n in names]
    heading0 = _circular_mean_deg(yaws)
    fwd_ax, _, right_ax = heading_axes(heading0)
    slots_body = {}
    for n in names:
        dx = positions[n][0] - centroid[0]
        dy = positions[n][1] - centroid[1]
        slots_body[n] = [
            dx * fwd_ax[0] + dy * fwd_ax[1],
            dx * right_ax[0] + dy * right_ax[1],
            0.0,
        ]
    nom_edges = pair_distances(slots_body)
    return heading0, centroid[2], slots_body, nom_edges


def frame_geometry(task, agents, *, ref_heading_deg=None, ref_z_ned=None, ref_slots_body=None, ref_nom_edges=None):
    """Compute observed centroid, rigid formation slot errors, pier-relative side & clearance, and exit status."""
    site = task["site"]
    ground_z = site["ground_z_ned_m"]
    heading_deg = float(site["heading_deg"] if ref_heading_deg is None else ref_heading_deg)
    slots_body = task["formation"]["slots_body_m"] if ref_slots_body is None else ref_slots_body
    nom = task["formation"]["nominal_edges_m"] if ref_nom_edges is None else ref_nom_edges
    radius = site["pier"]["radius_m"]
    pad = task["criteria"]["pier_zone_pad_m"]
    finish_along = site["finish_along_m"]

    names = tuple(task["agents"])
    positions = {n: agents[n]["position_world_ned_m"] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    centroid_agl = ground_z - centroid[2]
    centroid_fwd, centroid_left = patrol_progress(site, centroid[:2])

    slot_keys = list(names)
    slot_targets = {
        sk: body_slot_to_ned(
            [centroid[0], centroid[1], centroid[2]],
            heading_deg,
            slots_body[sk],
        )
        for sk in slot_keys
    }
    best_assign = None
    for perm in itertools.permutations(names):
        errs = {d: math.dist(positions[d], slot_targets[sk]) for d, sk in zip(perm, slot_keys)}
        max_e = max(errs.values())
        sum_sq = sum(e * e for e in errs.values())
        if best_assign is None or (max_e, sum_sq) < best_assign[0]:
            best_assign = ((max_e, sum_sq), perm, errs)
    _, best_perm, slot_errors = best_assign

    heading_errors = {}
    speeds = {}
    agls = {}
    pier_left_offsets = {}
    pier_clearances = {}
    in_pier_zone = {}
    past_pier = {}
    past_finish = {}

    for name in names:
        pos = positions[name]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        heading_errors[name] = abs(wrap(yaw - heading_deg))
        speeds[name] = math.hypot(*vel)
        agls[name] = ground_z - pos[2]
        along, left_c, left_clr = pier_relative_coords(site, pos[:2])
        pier_left_offsets[name] = left_c
        pier_clearances[name] = left_clr
        in_pier_zone[name] = abs(along) <= radius + pad
        past_pier[name] = along > radius
        past_finish[name] = along >= finish_along

    pairwise = pair_distances(positions)
    matched = {slot: positions[name] for slot, name in zip(slot_keys, best_perm, strict=True)}
    spacing_errors = {key: abs(distance - nom[key]) for key, distance in pair_distances(matched).items()}

    return {
        "centroid_ned_m": centroid,
        "centroid_agl_m": centroid_agl,
        "centroid_fwd_m": centroid_fwd,
        "centroid_along_m": pier_coordinates(site, centroid)[0],
        "centroid_cross_track_m": abs(centroid_left),
        "slot_errors_m": slot_errors,
        "max_slot_error_m": max(slot_errors.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "max_agl_m": max(agls.values()),
        "pier_left_offsets_m": pier_left_offsets,
        "pier_clearances_m": pier_clearances,
        "min_pier_clearance_m": min(pier_clearances.values()),
        "all_on_left_side": all(v > 0.0 for v in pier_left_offsets.values()),
        "in_pier_zone": in_pier_zone,
        "any_in_pier_zone": any(in_pier_zone.values()),
        "all_past_pier": all(past_pier.values()),
        "past_finish": past_finish,
        "all_past_finish": all(past_finish.values()),
        "finish_crossed_count": sum(1 for v in past_finish.values() if v),
        "pairwise_m": pairwise,
        "max_spacing_error_m": max(spacing_errors.values()),
        "min_pair_m": min(pairwise.values()),
    }


def _downwash_safe(positions, c):
    names = tuple(positions)
    safe = True
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                if dxy < c["min_separation_m"]:
                    safe = False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                safe = False
    return safe


def evaluate(task, frames):
    """Score synchronized formation telemetry for CoFly-S L1-4 left-side pier bypass."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    names = tuple(task["agents"])
    c = task["criteria"]
    site = task["site"]
    radius = site["pier"]["radius_m"]
    ref_heading_deg, ref_z_ned, ref_slots_body, ref_nom_edges = _derive_initial_reference(task, frames[0]["agents"])

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    downwash_ok = True
    airborne_collisions = set()
    ground_contacts = set()
    path_length = dict.fromkeys(names, 0.0)
    centroid_path_m = 0.0
    last_position = {}
    last_centroid = None

    reached_phases = {}
    phase_idx = 0
    max_slot_err_overall = 0.0
    max_spacing_err_overall = 0.0
    max_heading_err_overall = 0.0
    min_agl_overall = math.inf
    max_agl_overall = -math.inf
    min_pier_clearance_zone = math.inf
    left_side_always_ok = True
    pier_zone_visited = False
    ever_crossed_finish = dict.fromkeys(names, False)
    hold_from = None
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Every synchronized sample requires {names}")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(
            task,
            agents,
            ref_heading_deg=ref_heading_deg,
            ref_z_ned=ref_z_ned,
            ref_slots_body=ref_slots_body,
            ref_nom_edges=ref_nom_edges,
        )
        max_slot_err_overall = max(max_slot_err_overall, geom["max_slot_error_m"])
        max_spacing_err_overall = max(max_spacing_err_overall, geom["max_spacing_error_m"])
        max_heading_err_overall = max(max_heading_err_overall, geom["max_heading_error_deg"])
        min_agl_overall = min(min_agl_overall, geom["min_agl_m"])
        max_agl_overall = max(max_agl_overall, geom["max_agl_m"])

        if last_centroid is not None:
            centroid_path_m += math.dist(last_centroid, geom["centroid_ned_m"])
        last_centroid = geom["centroid_ned_m"]

        points = {}
        for name in names:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            p = agent["position_world_ned_m"]
            agl = site["ground_z_ned_m"] - p[2]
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
            if geom["past_finish"][name]:
                ever_crossed_finish[name] = True

            if geom["in_pier_zone"][name]:
                pier_zone_visited = True
                if geom["pier_left_offsets_m"][name] <= 0.0:
                    left_side_always_ok = False
                min_pier_clearance_zone = min(min_pier_clearance_zone, geom["pier_clearances_m"][name])

        if geom["any_in_pier_zone"] and not geom["all_on_left_side"]:
            left_side_always_ok = False

        closest = min(closest, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(points, c)

        agl_ok = (c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"])
        slot_ok = geom["max_slot_error_m"] <= c["max_slot_error_m"]
        spacing_ok = geom["max_spacing_error_m"] <= c["neighbor_spacing_error_m"]
        heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
        corridor_ok = agl_ok
        pier_left_ok = (
            geom["all_on_left_side"]
            and geom["min_pier_clearance_m"] >= c["min_pier_lateral_clearance_m"]
        )

        if index == 0:
            start_before_pier = all(pier_coordinates(site, points[n])[0] < -radius for n in names)
            start_downstream_ok = abs(wrap(ref_heading_deg - site["heading_deg"])) <= 25.0
            start_ok = (
                start_before_pier
                and start_downstream_ok
                and agl_ok
                and geom["max_slot_error_m"] <= c["start_slot_error_m"]
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                and geom["min_pair_m"] >= c["min_separation_m"]
            )
            start_summary = {
                "centroid_ned_m": geom["centroid_ned_m"],
                "centroid_agl_m": geom["centroid_agl_m"],
                "initial_heading_deg": ref_heading_deg,
                "max_slot_error_m": geom["max_slot_error_m"],
                "max_speed_mps": geom["max_speed_mps"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "min_pier_clearance_m": geom["min_pier_clearance_m"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_formation"] = {
                    "frame": index,
                    "t_s": 0.0,
                    "centroid_x_ned_m": geom["centroid_ned_m"][0],
                    "max_slot_error_m": geom["max_slot_error_m"],
                }
                phase_idx = 1

        t_s = (stamp - first_ns) / 1e9
        along = geom["centroid_along_m"]

        if phase_idx == 1 and along >= -radius - 2.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_left_ok:
            reached_phases["approach_pier"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "min_pier_clearance_m": geom["min_pier_clearance_m"],
            }
            phase_idx = 2

        if phase_idx == 2 and along >= 0.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_left_ok:
            reached_phases["pass_pier_left"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "min_pier_clearance_m": geom["min_pier_clearance_m"],
            }
            phase_idx = 3

        if phase_idx == 3 and geom["all_past_pier"] and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_left_ok:
            reached_phases["clear_pier_corridor"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "trailing_drone_along_m": min(pier_coordinates(site, points[n])[0] for n in names),
            }
            phase_idx = 4

        terminal_ok = (
            geom["all_past_finish"]
            and geom["max_slot_error_m"] <= c["hold_slot_error_m"]
            and spacing_ok
            and heading_ok
            and corridor_ok
            and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
        )
        if phase_idx == 4 and terminal_ok:
            reached_phases["cross_finish_line_hold"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "trailing_drone_along_m": min(pier_coordinates(site, points[n])[0] for n in names),
            }
            phase_idx = 5

        if phase_idx == len(PHASE_ORDER) and terminal_ok:
            if hold_from is None:
                hold_from = stamp
        else:
            hold_from = None

        final_summary = {
            "centroid_ned_m": geom["centroid_ned_m"],
            "centroid_agl_m": geom["centroid_agl_m"],
            "max_slot_error_m": geom["max_slot_error_m"],
            "max_spacing_error_m": geom["max_spacing_error_m"],
            "max_speed_mps": geom["max_speed_mps"],
            "max_heading_error_deg": geom["max_heading_error_deg"],
            "all_past_finish": geom["all_past_finish"],
        }
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    if not pier_zone_visited:
        min_pier_clearance_zone = 0.0

    checks = {
        "initial_formation": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "passed_on_left_side": (
            pier_zone_visited
            and left_side_always_ok
            and min_pier_clearance_zone >= c["min_pier_lateral_clearance_m"]
        ),
        "altitude_and_corridor_clearance": (
            min_agl_overall >= c["min_agl_m"]
            and max_agl_overall <= c["max_agl_m"]
        ),
        "formation_rigidity_maintained": (
            max_slot_err_overall <= c["max_slot_error_m"]
            and max_spacing_err_overall <= c["neighbor_spacing_error_m"]
            and max_heading_err_overall <= c["heading_error_deg"]
        ),
        "all_crossed_finish_line_and_hold": (
            all(ever_crossed_finish.values()) and joint_s >= c["joint_hold_s"]
        ),
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest >= c["min_separation_m"] and downwash_ok,
        "collision_free": not airborne_collisions and not ground_contacts,
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "min_pier_lateral_clearance_m": min_pier_clearance_zone,
        "min_agl_m": min_agl_overall,
        "max_agl_m": max_agl_overall,
        "max_slot_error_m": max_slot_err_overall,
        "max_spacing_error_m": max_spacing_err_overall,
        "max_heading_error_deg": max_heading_err_overall,
        "all_crossed_finish_line": all(ever_crossed_finish.values()),
        "joint_terminal_hold_s": joint_s,
        "min_separation_m": closest,
        "downwash_safe": downwash_ok,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "centroid_path_length_m": centroid_path_m,
        "path_length_m": path_length,
        "phases_reached": list(reached_phases),
        "phases": reached_phases,
        "start": start_summary,
        "final": final_summary,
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
