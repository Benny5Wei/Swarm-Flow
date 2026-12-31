"""Definition and observed-state evaluator for CoFly-S L1-2 (Radial Formation Retreat from Bridge Pier)."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

NAMES = ("Drone1", "Drone2", "Drone3")
TASK_ID = "L1-2"
TASK_VERSION = "cofly-s-l1-2-retreat-v1"
LEVEL = "L1"
PRIMARY_DIMENSION = "radial_formation_retreat"
SCENARIO_FAMILY_ID = "citysample_overpass_bridge_pier_retreat"
MILESTONE_ORDER = (
    "initial_formation",
    "radial_retreat_progress",
    "retreat_distance_reached",
    "terminal_retreat_hold",
)

PUBLIC_RUBRIC_ZH = [
    "起始横队距目标4–25米，离地≥1.5米，初始机位与高度误差均≤0.8米，初速≤0.25米/秒。",
    "沿初始轴后撤，经过7.5米，径向增距与轴向位移均为13–17米，径向不超17米，回退≤0.8米。",
    "横偏和高度偏差各≤1米，三维偏轴≤1.25米，机位和间距误差各≤0.8米，航向误差≤15°。",
    "三机同时拍到目标的帧占比≥90%，到位后共同悬停≥2秒，速度≤0.25米/秒。",
    "同步采样间隔≤0.1秒，机距≥2米，空中无碰撞。高差不足0.8米时水平间距≥2米，高差在0.8米至不足2.5米时水平间距≥1.5米。",
]

PROMPT_ZH = "三机保持横队，让前方高架桥圆柱桥墩持续入镜，直线后撤约15米后共同悬停2秒。"

MILESTONE_LABELS_ZH = {
    "initial_formation": "1. 三架无人机在前方高架桥圆柱桥墩前保持初始横队并面向桥墩稳定就位。",
    "radial_retreat_progress": "2. 全队保持初始横队队形与朝向沿直线向后平稳撤离，横向偏离与队形误差均不超限。",
    "retreat_distance_reached": "3. 编队中心相对初始位置向后撤离约十五米到达目标后撤区间。",
    "terminal_retreat_hold": "4. 到达后撤位置后连续稳定悬停达到规定时长，全程间距安全且无空中碰撞。",
}

MAP_ASSET = "/Game/Map/Big_City_LVL"
UE_ORIGIN_CM = [-72172.265625, -38796.578125, 599.999755859375]
DEFAULT_SITE_ID = "CITYSAMPLE_OVERPASS_PIER_XM233_Y72"
DEFAULT_HOME_XY_NED_M = [-206.8, 65.2]
DEFAULT_HEADING_DEG = 135.0
DEFAULT_GROUND_Z_NED_M = 5.42

# Concrete cylindrical bridge pier (FastGeoSurrogateActor0, diameter 2.40 m, height 5.50 m shaft + deck to 9.90 m).
PIER_LOCAL_M = [23.03, 13.72, 0.0]
PIER_RADIUS_M = 1.20
PIER_HEIGHT_M = 5.50
PIER_LOOK_AGL_M = 3.50

FORMATION_TEMPLATE_ID = "line_abreast"
FORMATION_SPACING_M = 2.2
INITIAL_RADIAL_DIST_M = 10.0
RETREAT_INCREMENT_M = 15.0
TERMINAL_RADIAL_DIST_M = INITIAL_RADIAL_DIST_M + RETREAT_INCREMENT_M
CRUISE_AGL_M = 3.5

CAMERA_PITCH_DEG = -10.0
CAMERA_HFOV_DEG = 82.0
CAMERA_SIZE_PX = [1280, 720]

SLOTS_BODY_M = {
    "Drone1": [0.0, -FORMATION_SPACING_M, 0.0],
    "Drone2": [0.0, 0.0, 0.0],
    "Drone3": [0.0, FORMATION_SPACING_M, 0.0],
}
ROLES = {
    "Drone1": "left_wing",
    "Drone2": "center",
    "Drone3": "right_wing",
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _axes(heading_deg):
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    return fwd, right


def local_to_ned(site, local):
    """Site-local metres (forward along heading_deg, right, agl_up) to world NED metres."""
    fwd_m, right_m, agl_m = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    fwd, right = _axes(site["heading_deg"])
    return [
        hx + fwd_m * fwd[0] + right_m * right[0],
        hy + fwd_m * fwd[1] + right_m * right[1],
        gz - agl_m,
    ]


def ned_to_local(site, world):
    """World NED metres to site-local (forward along heading_deg, right, agl_up)."""
    wx, wy, wz = world
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    dx, dy = wx - hx, wy - hy
    fwd, right = _axes(site["heading_deg"])
    return [
        dx * fwd[0] + dy * fwd[1],
        dx * right[0] + dy * right[1],
        gz - wz,
    ]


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


def radial_center_ned(target_2d, unit_retreat_xy, ground_z_ned_m, radial_dist_m, agl_m=CRUISE_AGL_M):
    """Compute world NED formation centroid along the exact tower -> initial-center radial vector."""
    return [
        target_2d[0] + radial_dist_m * unit_retreat_xy[0],
        target_2d[1] + radial_dist_m * unit_retreat_xy[1],
        ground_z_ned_m - agl_m,
    ]


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, split="dev"):
    site_base = {
        "site_id": DEFAULT_SITE_ID,
        "home_xy_ned_m": list(DEFAULT_HOME_XY_NED_M),
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": float(DEFAULT_HEADING_DEG),
        "local_axes": ["forward_along_avenue", "right_perpendicular", "agl_up"],
    }
    pier_ned = local_to_ned(site_base, PIER_LOCAL_M)
    target_2d = [pier_ned[0], pier_ned[1]]
    look_at = [pier_ned[0], pier_ned[1], float(ground_z_ned_m) - PIER_LOOK_AGL_M]

    # Exact radial retreat direction: from tower -> initial formation center (opposite to heading_deg).
    rad = math.radians(DEFAULT_HEADING_DEG)
    u_retreat = [-math.cos(rad), -math.sin(rad)]
    facing_yaw = float(DEFAULT_HEADING_DEG)

    start_center = radial_center_ned(target_2d, u_retreat, ground_z_ned_m, INITIAL_RADIAL_DIST_M)
    mid_center = radial_center_ned(
        target_2d, u_retreat, ground_z_ned_m, INITIAL_RADIAL_DIST_M + 0.5 * RETREAT_INCREMENT_M
    )
    goal_center = radial_center_ned(target_2d, u_retreat, ground_z_ned_m, TERMINAL_RADIAL_DIST_M)

    def _slots_for(center_ned):
        return {
            name: {
                "local_m": ned_to_local(site_base, body_slot_to_ned(center_ned, facing_yaw, SLOTS_BODY_M[name])),
                "body_m": list(SLOTS_BODY_M[name]),
                "world_ned_m": body_slot_to_ned(center_ned, facing_yaw, SLOTS_BODY_M[name]),
                "yaw_deg": facing_yaw,
            }
            for name in NAMES
        }

    milestones = {
        "initial_formation": _slots_for(start_center),
        "radial_retreat_progress": _slots_for(mid_center),
        "retreat_distance_reached": _slots_for(goal_center),
        "terminal_retreat_hold": _slots_for(goal_center),
    }

    agents = {
        name: {
            "role": ROLES[name],
            "slot_offset_m": list(SLOTS_BODY_M[name]),
            "start": milestones["initial_formation"][name],
            "goal": milestones["terminal_retreat_hold"][name],
        }
        for name in NAMES
    }

    instruction = (
        f"Maintain your 3-drone line-abreast formation facing the concrete bridge pier ahead, "
        f"retreat straight backward along the radial line by about {RETREAT_INCREMENT_M:.0f} m, then hover steadily."
    )

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "task_version": TASK_VERSION,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "scenario_family_id": SCENARIO_FAMILY_ID,
        "split": split,
        "title": "L1-2 远离 — 桥塔取景时编队后撤",
        "map": MAP_ASSET,
        "instruction": instruction,
        "prompt_zh": PROMPT_ZH,
        "public_rubric_zh": list(PUBLIC_RUBRIC_ZH),
        "milestones_zh": list(MILESTONE_LABELS_ZH.values()),
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
            "semantic_height": "agl_up = ground_z_ned_m - z_ned",
        },
        "site": {
            **site_base,
            "start_center_world_ned_m": start_center,
            "terminal_center_world_ned_m": goal_center,
            "retreat_unit_xy": u_retreat,
        },
        "target": {
            "label": "Overpass_Bridge_Pier_S23_R14",
            "actor_source": "FastGeoSurrogateActor0",
            "description": "concrete cylindrical highway bridge pier supporting the elevated overpass",
            "local_m": list(PIER_LOCAL_M),
            "target_2d_ned_m": target_2d,
            "look_at_world_ned_m": look_at,
            "pier_radius_m": PIER_RADIUS_M,
            "pier_shaft_height_m": PIER_HEIGHT_M,
        },
        "formation": {
            "template_id": FORMATION_TEMPLATE_ID,
            "spacing_m": FORMATION_SPACING_M,
            "slots_body_m": {k: list(v) for k, v in SLOTS_BODY_M.items()},
            "neighbor_edges": [["Drone1", "Drone2"], ["Drone2", "Drone3"]],
        },
        "camera_mount": {
            "type": "fixed_downward_front_rgb",
            "pitch_deg": CAMERA_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
            "gimbal_pitch_controllable": False,
        },
        "parameters": {
            "initial_radial_dist_m": INITIAL_RADIAL_DIST_M,
            "retreat_increment_m": RETREAT_INCREMENT_M,
            "terminal_radial_dist_m": TERMINAL_RADIAL_DIST_M,
            "cruise_agl_m": CRUISE_AGL_M,
            "formation_spacing_m": FORMATION_SPACING_M,
        },
        "milestone_order": list(MILESTONE_ORDER),
        "milestones": milestones,
        "agents": agents,
        "criteria": {
            "min_initial_radial_dist_m": 4.0,
            "max_initial_radial_dist_m": 25.0,
            "initial_slot_error_m": 0.80,
            "initial_agl_error_m": 0.80,
            "min_initial_agl_m": 1.50,
            "initial_speed_mps": 0.25,
            "retreat_dist_error_m": 2.00,
            "min_retreat_increment_m": RETREAT_INCREMENT_M - 2.00,
            "max_retreat_increment_m": RETREAT_INCREMENT_M + 2.00,
            "progress_halfway_m": 0.5 * RETREAT_INCREMENT_M,
            "max_inward_reversal_m": 0.80,
            "max_cross_track_error_m": 1.00,
            "max_alt_error_m": 1.00,
            "max_axis_deviation_3d_m": 1.25,
            "max_slot_error_m": 0.80,
            "max_spacing_error_m": 0.80,
            "heading_error_deg": 15.0,
            "max_hold_speed_mps": 0.25,
            "joint_hold_s": 2.0,
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.0,
            "downwash_same_layer_dz_m": 0.80,
            "downwash_r_dw_m": 1.50,
            "downwash_h_dw_m": 2.50,
            "ground_contact_margin_m": 0.50,
            "min_target_in_frame_fraction": 0.90,
        },
    }


def _derive_initial_formation(task, agents):
    """Derive nominal abreast slots, pairwise edge lengths, and cruise AGL from t=0."""
    target_2d = task["target"]["target_2d_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]
    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    centroid = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    c0_agl = ground_z - centroid[2]
    expected_yaw0 = wrap(bearing_deg(centroid[:2], target_2d))
    rad = math.radians(expected_yaw0)
    fwd_ax = (math.cos(rad), math.sin(rad))
    right_ax = (-math.sin(rad), math.cos(rad))
    body_offsets = {}
    for n in NAMES:
        dx = positions[n][0] - centroid[0]
        dy = positions[n][1] - centroid[1]
        body_offsets[n] = [
            dx * fwd_ax[0] + dy * fwd_ax[1],
            dx * right_ax[0] + dy * right_ax[1],
            0.0,
        ]
    ordered = sorted(NAMES, key=lambda n: body_offsets[n][1])
    slots_body = {slot_name: body_offsets[d] for slot_name, d in zip(NAMES, ordered)}
    ref_edges = (
        math.dist(slots_body[NAMES[0]], slots_body[NAMES[1]]),
        math.dist(slots_body[NAMES[1]], slots_body[NAMES[2]]),
        math.dist(slots_body[NAMES[0]], slots_body[NAMES[2]]),
    )
    return c0_agl, slots_body, ref_edges


def frame_geometry(
    task,
    agents,
    *,
    initial_dist_m=None,
    retreat_unit_xy=None,
    ref_agl_m=None,
    ref_slots_body=None,
    ref_edges=None,
):
    """Compute radial retreat distance, cross-track axis deviation, formation errors, and framing."""
    target_2d = task["target"]["target_2d_ned_m"]
    look_at = task["target"]["look_at_world_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]
    cruise_agl = task["parameters"]["cruise_agl_m"] if ref_agl_m is None else float(ref_agl_m)
    spacing = task["formation"]["spacing_m"]
    slots_body = task["formation"]["slots_body_m"] if ref_slots_body is None else ref_slots_body
    edges = (spacing, spacing, 2.0 * spacing) if ref_edges is None else ref_edges
    d0_ref = task["parameters"]["initial_radial_dist_m"] if initial_dist_m is None else float(initial_dist_m)
    u_ret = task["site"]["retreat_unit_xy"] if retreat_unit_xy is None else retreat_unit_xy

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    centroid = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    centroid_agl = ground_z - centroid[2]

    vx = centroid[0] - target_2d[0]
    vy = centroid[1] - target_2d[1]
    radial_dist_m = math.hypot(vx, vy)
    radial_proj_m = vx * u_ret[0] + vy * u_ret[1]
    retreat_increment_m = radial_dist_m - d0_ref
    retreat_along_axis_m = radial_proj_m - d0_ref
    cross_track_error_m = abs(vx * u_ret[1] - vy * u_ret[0])
    vertical_axis_error_m = abs(centroid_agl - cruise_agl)
    axis_deviation_3d_m = math.hypot(cross_track_error_m, vertical_axis_error_m)

    # Expected facing yaw points from centroid toward the pier center (or initial facing direction).
    expected_yaw = wrap(bearing_deg(centroid[:2], target_2d))

    slot_keys = list(NAMES)
    slot_targets = {
        sk: body_slot_to_ned(
            [centroid[0], centroid[1], ground_z - cruise_agl],
            expected_yaw,
            slots_body[sk],
        )
        for sk in slot_keys
    }
    best_assign = None
    for perm in itertools.permutations(NAMES):
        errs = {d: math.dist(positions[d], slot_targets[sk]) for d, sk in zip(perm, slot_keys)}
        max_e = max(errs.values())
        sum_sq = sum(e * e for e in errs.values())
        if best_assign is None or (max_e, sum_sq) < best_assign[0]:
            best_assign = ((max_e, sum_sq), perm, errs)
    _, best_perm, slot_errors = best_assign

    heading_errors = {}
    speeds = {}
    agls = {}
    in_frame = {}
    for name in NAMES:
        pos = positions[name]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        heading_errors[name] = abs(wrap(yaw - expected_yaw))
        speeds[name] = math.hypot(*vel)
        agls[name] = ground_z - pos[2]
        cam = agents[name]["camera"]
        proj = projection(
            look_at,
            cam["position_world_ned_m"],
            cam["quaternion_xyzw"],
            cam["hfov_deg"],
            cam["size_px"][0] / cam["size_px"][1],
        )
        in_frame[name] = bool(proj["in_frame"])

    d_left_center = math.dist(positions[best_perm[0]], positions[best_perm[1]])
    d_center_right = math.dist(positions[best_perm[1]], positions[best_perm[2]])
    d_left_right = math.dist(positions[best_perm[0]], positions[best_perm[2]])
    spacing_errors = {
        "left-center": abs(d_left_center - edges[0]),
        "center-right": abs(d_center_right - edges[1]),
        "left-right": abs(d_left_right - edges[2]),
    }

    return {
        "centroid_ned_m": centroid,
        "centroid_agl_m": centroid_agl,
        "radial_dist_m": radial_dist_m,
        "radial_proj_m": radial_proj_m,
        "retreat_increment_m": retreat_increment_m,
        "retreat_along_axis_m": retreat_along_axis_m,
        "cross_track_error_m": cross_track_error_m,
        "vertical_axis_error_m": vertical_axis_error_m,
        "axis_deviation_3d_m": axis_deviation_3d_m,
        "expected_yaw_deg": expected_yaw,
        "slot_errors_m": slot_errors,
        "max_slot_error_m": max(slot_errors.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "agls_m": agls,
        "max_agl_error_m": max(abs(a - cruise_agl) for a in agls.values()),
        "target_in_frame": in_frame,
        "all_target_in_frame": all(in_frame.values()),
        "pairwise_m": {
            "Drone1-Drone2": math.dist(positions["Drone1"], positions["Drone2"]),
            "Drone2-Drone3": math.dist(positions["Drone2"], positions["Drone3"]),
            "Drone1-Drone3": math.dist(positions["Drone1"], positions["Drone3"]),
        },
        "max_spacing_error_m": max(spacing_errors.values()),
        "min_pair_m": min(d_left_center, d_center_right, d_left_right),
    }


def _downwash_metrics(positions, c):
    """Evaluate Sec 2.3 piecewise Z-axis downwash safety envelope across all pairs."""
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


def evaluate(task, frames):
    """Score simultaneous observed 3-drone telemetry strictly against CoFly-S L1-2 spec."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    target_2d = task["target"]["target_2d_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]
    target_delta = task["parameters"]["retreat_increment_m"]

    # Derive the live radial axis & initial formation geometry/altitude from frame 0.
    pos0 = {n: frames[0]["agents"][n]["position_world_ned_m"] for n in NAMES}
    c0_xy = [sum(pos0[n][k] for n in NAMES) / len(NAMES) for k in range(2)]
    d0_live = math.hypot(c0_xy[0] - target_2d[0], c0_xy[1] - target_2d[1])
    u_retreat_live = (
        [(c0_xy[0] - target_2d[0]) / d0_live, (c0_xy[1] - target_2d[1]) / d0_live]
        if d0_live > 1e-6 else list(task["site"]["retreat_unit_xy"])
    )
    ref_agl_m, ref_slots_body, ref_edges = _derive_initial_formation(task, frames[0]["agents"])

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    airborne_collisions = set()
    ground_contacts = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}

    milestones_reached = {}
    max_cross_track_m = 0.0
    max_axis_dev_3d_m = 0.0
    max_slot_err_overall = 0.0
    max_spacing_err_overall = 0.0
    max_yaw_err_overall = 0.0
    max_agl_err_overall = 0.0
    max_retreat_inc_m = 0.0
    max_along_axis_m = 0.0
    max_inward_reversal_m = 0.0
    in_frame_count = 0

    cur_hold_start_ns = None
    best_hold_s = 0.0
    last_hold_start_ns = None
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        points = {}
        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision observation for {name}")
            p = agent["position_world_ned_m"]
            agl = ground_z - p[2]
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

        geom = frame_geometry(
            task,
            agents,
            initial_dist_m=d0_live,
            retreat_unit_xy=u_retreat_live,
            ref_agl_m=ref_agl_m,
            ref_slots_body=ref_slots_body,
            ref_edges=ref_edges,
        )
        closest = min(closest, geom["min_pair_m"])
        dw_clear, dw_viol = _downwash_metrics(points, c)
        min_dw_clearance = min(min_dw_clearance, dw_clear)
        dw_violations_total += dw_viol

        max_cross_track_m = max(max_cross_track_m, geom["cross_track_error_m"])
        max_axis_dev_3d_m = max(max_axis_dev_3d_m, geom["axis_deviation_3d_m"])
        max_slot_err_overall = max(max_slot_err_overall, geom["max_slot_error_m"])
        max_spacing_err_overall = max(max_spacing_err_overall, geom["max_spacing_error_m"])
        max_yaw_err_overall = max(max_yaw_err_overall, geom["max_heading_error_deg"])
        max_agl_err_overall = max(max_agl_err_overall, geom["max_agl_error_m"])
        if geom["all_target_in_frame"]:
            in_frame_count += 1

        max_along_axis_m = max(max_along_axis_m, geom["retreat_along_axis_m"])
        max_retreat_inc_m = max(max_retreat_inc_m, geom["retreat_increment_m"])
        reversal = max_along_axis_m - geom["retreat_along_axis_m"]
        max_inward_reversal_m = max(max_inward_reversal_m, reversal)

        t_s = (stamp - first_ns) / 1e9
        axis_ok = (
            geom["cross_track_error_m"] <= c["max_cross_track_error_m"]
            and geom["max_agl_error_m"] <= c["max_alt_error_m"]
            and geom["axis_deviation_3d_m"] <= c["max_axis_deviation_3d_m"]
        )
        form_ok = (
            geom["max_slot_error_m"] <= c["max_slot_error_m"]
            and geom["max_spacing_error_m"] <= c["max_spacing_error_m"]
            and geom["max_heading_error_deg"] <= c["heading_error_deg"]
        )
        dist_reached_now = (
            abs(geom["retreat_increment_m"] - target_delta) <= c["retreat_dist_error_m"]
            and abs(geom["retreat_along_axis_m"] - target_delta) <= c["retreat_dist_error_m"]
        )

        if index == 0:
            min_d0 = float(c.get("min_initial_radial_dist_m", 4.0))
            max_d0 = float(c.get("max_initial_radial_dist_m", 25.0))
            min_agl0 = float(c.get("min_initial_agl_m", 1.5))
            start_ok = (
                min_d0 <= d0_live <= max_d0
                and geom["centroid_agl_m"] >= min_agl0
                and geom["max_slot_error_m"] <= c["initial_slot_error_m"]
                and geom["max_agl_error_m"] <= c["initial_agl_error_m"]
                and geom["max_speed_mps"] <= c["initial_speed_mps"]
                and geom["max_heading_error_deg"] <= c["heading_error_deg"]
                and geom["min_pair_m"] >= c["min_separation_m"]
            )
            start_summary = {
                "pass": start_ok,
                "initial_radial_dist_m": d0_live,
                "centroid_agl_m": geom["centroid_agl_m"],
                "max_slot_error_m": geom["max_slot_error_m"],
                "max_speed_mps": geom["max_speed_mps"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
            }
            if start_ok:
                milestones_reached["initial_formation"] = {
                    "frame": index,
                    "t_s": t_s,
                    "radial_dist_m": geom["radial_dist_m"],
                    "max_slot_error_m": geom["max_slot_error_m"],
                }

        if "initial_formation" in milestones_reached and "radial_retreat_progress" not in milestones_reached:
            if geom["retreat_along_axis_m"] >= c["progress_halfway_m"] and axis_ok and form_ok:
                milestones_reached["radial_retreat_progress"] = {
                    "frame": index,
                    "t_s": t_s,
                    "retreat_increment_m": geom["retreat_increment_m"],
                    "cross_track_error_m": geom["cross_track_error_m"],
                }

        if "radial_retreat_progress" in milestones_reached and "retreat_distance_reached" not in milestones_reached:
            if dist_reached_now and axis_ok and form_ok:
                milestones_reached["retreat_distance_reached"] = {
                    "frame": index,
                    "t_s": t_s,
                    "radial_dist_m": geom["radial_dist_m"],
                    "retreat_increment_m": geom["retreat_increment_m"],
                    "cross_track_error_m": geom["cross_track_error_m"],
                }

        hold_ok = (
            "retreat_distance_reached" in milestones_reached
            and dist_reached_now
            and axis_ok
            and form_ok
            and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
        )
        if hold_ok:
            if cur_hold_start_ns is None:
                cur_hold_start_ns = stamp
            if last_hold_start_ns is None:
                last_hold_start_ns = stamp
            dur_s = (stamp - cur_hold_start_ns) / 1e9
            best_hold_s = max(best_hold_s, dur_s)
            if "terminal_retreat_hold" not in milestones_reached and dur_s >= c["joint_hold_s"]:
                milestones_reached["terminal_retreat_hold"] = {
                    "frame": index,
                    "t_s": t_s,
                    "hold_start_t_s": (cur_hold_start_ns - first_ns) / 1e9,
                    "continuous_hold_s": dur_s,
                    "retreat_increment_m": geom["retreat_increment_m"],
                }
        else:
            cur_hold_start_ns = None
            last_hold_start_ns = None

        final_summary = geom
        previous = stamp

    terminal_hold_s = (previous - last_hold_start_ns) / 1e9 if last_hold_start_ns is not None else 0.0
    in_frame_fraction = in_frame_count / len(frames)
    final_inc = final_summary["retreat_increment_m"] if final_summary else 0.0
    final_along = final_summary["retreat_along_axis_m"] if final_summary else 0.0

    checks = {
        "initial_formation": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": list(milestones_reached) == list(MILESTONE_ORDER),
        "retreat_distance_increment": (
            c["min_retreat_increment_m"] <= final_inc <= c["max_retreat_increment_m"]
            and c["min_retreat_increment_m"] <= final_along <= c["max_retreat_increment_m"]
            and max_retreat_inc_m <= c["max_retreat_increment_m"]
        ),
        "monotonic_outward_retreat": max_inward_reversal_m <= c["max_inward_reversal_m"],
        "cross_track_axis_deviation": (
            max_cross_track_m <= c["max_cross_track_error_m"]
            and max_agl_err_overall <= c["max_alt_error_m"]
            and max_axis_dev_3d_m <= c["max_axis_deviation_3d_m"]
        ),
        "formation_rigidity_maintained": (
            max_slot_err_overall <= c["max_slot_error_m"]
            and max_spacing_err_overall <= c["max_spacing_error_m"]
            and max_yaw_err_overall <= c["heading_error_deg"]
        ),
        "terminal_hold_achieved": best_hold_s >= c["joint_hold_s"],
        "target_in_frame": in_frame_fraction >= c["min_target_in_frame_fraction"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest >= c["min_separation_m"] and dw_violations_total == 0,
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
        "max_sample_gap_s": max_gap_s,
        "initial_radial_dist_m": d0_live,
        "final_radial_dist_m": final_summary["radial_dist_m"],
        "final_retreat_increment_m": final_inc,
        "final_retreat_along_axis_m": final_along,
        "max_retreat_increment_m": max_retreat_inc_m,
        "max_inward_reversal_m": max_inward_reversal_m,
        "max_cross_track_error_m": max_cross_track_m,
        "max_axis_deviation_3d_m": max_axis_dev_3d_m,
        "max_slot_error_m": max_slot_err_overall,
        "max_spacing_error_m": max_spacing_err_overall,
        "max_heading_error_deg": max_yaw_err_overall,
        "max_agl_error_m": max_agl_err_overall,
        "max_continuous_hold_s": best_hold_s,
        "terminal_hold_s": terminal_hold_s,
        "target_in_frame_fraction": in_frame_fraction,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "milestones_reached": list(milestones_reached),
        "milestones": milestones_reached,
        "start": start_summary,
        "final": final_summary,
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
