"""Definition and observed-state evaluator for the M03 3-drone formation 2D orbit benchmark."""
import argparse
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

NAMES = ("Drone1", "Drone2", "Drone3")
TASK_ID = "M03"
TASK_VERSION = "swarm-flow-bench-m03-v1"
LEVEL = "L2"
PRIMARY_DIMENSION = "formation_orbit_2d"
SCENARIO_FAMILY_ID = "citysample_junction_red_sedan_orbit"
PHASE_ORDER = (
    "initial_formation",
    "approach_orbit_entry",
    "orbit_90deg",
    "orbit_180deg",
    "orbit_270deg",
    "orbit_360deg_hold",
)

UE_ORIGIN_CM = [-72172.265625, -38796.578125, 599.999755859375]
TARGET_LABEL = "Junction_RedSedan"
TARGET_BODY_MESH = "SM_JunctionSedanBody"
TARGET_PAINT_MATERIAL = "M_JunctionRed"
TARGET_PIVOT_UE_CM = [-69397.0, -17949.0, 69.69244384765625]
TARGET_PIVOT_NED_M = [
    (v - o) * s / 100.0 for v, o, s in zip(TARGET_PIVOT_UE_CM, UE_ORIGIN_CM, (1.0, 1.0, -1.0))
]
TARGET_YAW_DEG = math.degrees(math.atan2(3882.0, 7618.0))
DEFAULT_GROUND_Z_NED_M = 5.38
DEFAULT_SITE_ID = "CITYSAMPLE_JUNCTION_REDSEDAN_ORBIT_V1"

FORMATION_TEMPLATE_ID = "line_abreast"
FORMATION_SPACING_M = 2.5
START_RADIUS_M = 15.0
ORBIT_RADIUS_M = 7.5
ORBIT_ALTITUDE_AGL_M = 4.0
ENTRY_AZIMUTH_NED_DEG = 180.0  # Start South of target, heading 0 deg (North) toward target.
ORBIT_DIRECTION = "counterclockwise"
TARGET_ORBIT_ANGLE_DEG = 360.0
CAMERA_PITCH_DEG = -22.0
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


def yaw_quat(yaw_deg, pitch_deg=0.0):
    """Build NED quaternion xyzw from yaw (deg, +N->+E) and pitch (deg, +up/-down)."""
    hy = math.radians(yaw_deg) / 2.0
    hp = math.radians(pitch_deg) / 2.0
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def centroid_orbit_polar(target_2d, center_xy):
    """Return horizontal radius (m) and NED azimuth (deg, +N=0, +E=90) from target 2D center."""
    dx = center_xy[0] - target_2d[0]
    dy = center_xy[1] - target_2d[1]
    return math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))


def inward_yaw_deg(target_2d, point_xy):
    """Bearing in NED degrees from point_xy inward to target_2d."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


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


def orbit_center_ned(target_2d, ground_z_ned_m, radius_m, orbit_angle_semantic_deg,
                     *, entry_az_ned_deg=ENTRY_AZIMUTH_NED_DEG, agl_m=ORBIT_ALTITUDE_AGL_M):
    """Compute world NED centroid on the orbit circle.

    Per Sec 2.3: semantic horizontal angle is positive counterclockwise (viewed from top),
    so az_NED = entry_az_NED - orbit_angle_semantic_deg.
    """
    az_rad = math.radians(entry_az_ned_deg - orbit_angle_semantic_deg)
    return [
        target_2d[0] + radius_m * math.cos(az_rad),
        target_2d[1] + radius_m * math.sin(az_rad),
        ground_z_ned_m - agl_m,
    ]


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, split="dev"):
    target_2d = [float(TARGET_PIVOT_NED_M[0]), float(TARGET_PIVOT_NED_M[1])]
    look_at = [target_2d[0], target_2d[1], float(ground_z_ned_m) - 0.85]
    start_center = orbit_center_ned(target_2d, ground_z_ned_m, START_RADIUS_M, 0.0)
    entry_center = orbit_center_ned(target_2d, ground_z_ned_m, ORBIT_RADIUS_M, 0.0)
    start_yaw = wrap(inward_yaw_deg(target_2d, start_center[:2]))
    entry_yaw = wrap(inward_yaw_deg(target_2d, entry_center[:2]))

    def _slots_for(center_ned, yaw_deg):
        return {
            name: {
                "body_m": list(SLOTS_BODY_M[name]),
                "world_ned_m": body_slot_to_ned(center_ned, yaw_deg, SLOTS_BODY_M[name]),
                "yaw_deg": yaw_deg,
            }
            for name in NAMES
        }

    milestones = {
        "initial_formation": _slots_for(start_center, start_yaw),
        "approach_orbit_entry": _slots_for(entry_center, entry_yaw),
        "orbit_90deg": _slots_for(
            orbit_center_ned(target_2d, ground_z_ned_m, ORBIT_RADIUS_M, 90.0),
            wrap(ENTRY_AZIMUTH_NED_DEG - 90.0 + 180.0),
        ),
        "orbit_180deg": _slots_for(
            orbit_center_ned(target_2d, ground_z_ned_m, ORBIT_RADIUS_M, 180.0),
            wrap(ENTRY_AZIMUTH_NED_DEG - 180.0 + 180.0),
        ),
        "orbit_270deg": _slots_for(
            orbit_center_ned(target_2d, ground_z_ned_m, ORBIT_RADIUS_M, 270.0),
            wrap(ENTRY_AZIMUTH_NED_DEG - 270.0 + 180.0),
        ),
        "orbit_360deg_hold": _slots_for(entry_center, entry_yaw),
    }

    agents = {
        name: {
            "role": ROLES[name],
            "start": milestones["initial_formation"][name],
            "goal": milestones["orbit_360deg_hold"][name],
        }
        for name in NAMES
    }

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "task_version": TASK_VERSION,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "scenario_family_id": SCENARIO_FAMILY_ID,
        "split": split,
        "title": "M03 飞抵目标后绕目标 2D 坐标整队绕飞",
        "map": "/Game/Map/Big_City_LVL",
        "instruction": (
            f"Fly to the parked red sedan in a 3-drone line-abreast formation, then orbit it "
            f"{ORBIT_DIRECTION} for {int(TARGET_ORBIT_ANGLE_DEG)} degrees while keeping the original "
            f"formation and its center at a horizontal radius of {ORBIT_RADIUS_M:.1f} m."
        ),
        "semantic_plan": {
            "task_id": TASK_ID,
            "formation_template": FORMATION_TEMPLATE_ID,
            "formation_spacing_m": FORMATION_SPACING_M,
            "orbit_direction": ORBIT_DIRECTION,
            "orbit_angle_deg": TARGET_ORBIT_ANGLE_DEG,
            "orbit_radius_m": ORBIT_RADIUS_M,
            "orbit_altitude_agl_m": ORBIT_ALTITUDE_AGL_M,
            "actions": [
                {"type": "approach", "from_radius_m": START_RADIUS_M, "to_radius_m": ORBIT_RADIUS_M},
                {"type": "formation_orbit", "direction": ORBIT_DIRECTION, "angle_deg": TARGET_ORBIT_ANGLE_DEG,
                 "radius_m": ORBIT_RADIUS_M},
            ],
        },
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
            "semantic_orbit_sign": "counterclockwise_positive (delta_psi_semantic = -delta_az_NED)",
        },
        "target": {
            "label": TARGET_LABEL,
            "body_mesh": TARGET_BODY_MESH,
            "paint_material": TARGET_PAINT_MATERIAL,
            "pivot_ue_cm": list(TARGET_PIVOT_UE_CM),
            "pivot_world_ned_m": list(TARGET_PIVOT_NED_M),
            "target_2d_ned_m": target_2d,
            "look_at_world_ned_m": look_at,
            "yaw_deg": TARGET_YAW_DEG,
        },
        "site": {
            "site_id": DEFAULT_SITE_ID,
            "ground_z_ned_m": float(ground_z_ned_m),
            "start_center_world_ned_m": start_center,
            "orbit_entry_center_world_ned_m": entry_center,
            "entry_azimuth_ned_deg": ENTRY_AZIMUTH_NED_DEG,
            "heading_deg": start_yaw,
        },
        "formation": {
            "template_id": FORMATION_TEMPLATE_ID,
            "spacing_m": FORMATION_SPACING_M,
            "slots_body_m": {k: list(v) for k, v in SLOTS_BODY_M.items()},
            "neighbor_edges": [["Drone1", "Drone2"], ["Drone2", "Drone3"]],
        },
        "camera_mount": {
            "pitch_deg": CAMERA_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
            "gimbal_pitch_controllable": False,
        },
        "parameters": {
            "start_radius_m": START_RADIUS_M,
            "orbit_radius_m": ORBIT_RADIUS_M,
            "orbit_altitude_agl_m": ORBIT_ALTITUDE_AGL_M,
            "formation_spacing_m": FORMATION_SPACING_M,
            "orbit_direction": ORBIT_DIRECTION,
            "target_orbit_angle_deg": TARGET_ORBIT_ANGLE_DEG,
        },
        "phase_order": list(PHASE_ORDER),
        "milestones": milestones,
        "agents": agents,
        "criteria": {
            "start_min_radius_m": 12.0,
            "start_slot_error_m": 0.40,
            "start_agl_error_m": 0.45,
            "start_speed_mps": 0.20,
            "entry_radius_error_m": 0.50,
            "orbit_radius_error_m": 0.75,
            "orbit_slot_error_m": 0.60,
            "neighbor_spacing_error_m": 0.60,
            "altitude_error_m": 0.55,
            "heading_error_deg": 15.0,
            "min_orbit_angle_deg": 360.0,
            "max_orbit_angle_deg": 375.0,
            "max_reverse_angle_deg": 5.0,
            "max_hold_speed_mps": 0.20,
            "joint_hold_s": 1.0,
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.0,
            "downwash_same_layer_dz_m": 0.80,
            "downwash_r_dw_m": 1.50,
            "downwash_h_dw_m": 2.50,
            "ground_contact_margin_m": 0.50,
            "min_target_in_frame_fraction": 0.85,
        },
    }


def frame_geometry(task, agents):
    """Compute observed centroid polar geometry and rigid formation slot metrics."""
    target_2d = task["target"]["target_2d_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]
    spacing = task["formation"]["spacing_m"]
    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    centroid = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    centroid_agl = ground_z - centroid[2]
    radius_m, az_ned_deg = centroid_orbit_polar(target_2d, centroid[:2])
    expected_yaw = wrap(inward_yaw_deg(target_2d, centroid[:2]))

    slot_errors = {}
    heading_errors = {}
    speeds = {}
    agls = {}
    in_frame = {}
    look_at = task["target"]["look_at_world_ned_m"]

    for name in NAMES:
        pos = positions[name]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        expected_slot = body_slot_to_ned(
            [centroid[0], centroid[1], ground_z - task["parameters"]["orbit_altitude_agl_m"]],
            expected_yaw,
            task["formation"]["slots_body_m"][name],
        )
        slot_errors[name] = math.dist(pos, expected_slot)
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

    d12 = math.dist(positions["Drone1"], positions["Drone2"])
    d23 = math.dist(positions["Drone2"], positions["Drone3"])
    d13 = math.dist(positions["Drone1"], positions["Drone3"])
    spacing_errors = {
        "Drone1-Drone2": abs(d12 - spacing),
        "Drone2-Drone3": abs(d23 - spacing),
        "Drone1-Drone3": abs(d13 - 2.0 * spacing),
    }
    return {
        "centroid_ned_m": centroid,
        "centroid_agl_m": centroid_agl,
        "centroid_radius_m": radius_m,
        "azimuth_ned_deg": az_ned_deg,
        "expected_inward_yaw_deg": expected_yaw,
        "slot_errors_m": slot_errors,
        "max_slot_error_m": max(slot_errors.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "agls_m": agls,
        "target_in_frame": in_frame,
        "all_target_in_frame": all(in_frame.values()),
        "pairwise_m": {"Drone1-Drone2": d12, "Drone2-Drone3": d23, "Drone1-Drone3": d13},
        "max_spacing_error_m": max(spacing_errors.values()),
        "min_pair_m": min(d12, d23, d13),
    }


def _downwash_safe(positions, c):
    """Check Sec 2.3 piecewise Z-axis downwash safety envelope across all drone pairs."""
    safe = True
    min_xy_same = math.inf
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                min_xy_same = min(min_xy_same, dxy)
                if dxy < c["min_separation_m"]:
                    safe = False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                safe = False
    return safe, min_xy_same


def evaluate(task, frames):
    """Score simultaneous observed 3-drone telemetry for M03 formation 2D orbit."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    target_r = task["parameters"]["orbit_radius_m"]
    target_agl = task["parameters"]["orbit_altitude_agl_m"]
    ground_z = task["site"]["ground_z_ned_m"]
    semantic_sign = 1.0 if task["parameters"]["orbit_direction"] == "counterclockwise" else -1.0

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    downwash_ok = True
    airborne_collisions = set()
    ground_contacts = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    centroid_path_m = 0.0
    last_position = {}
    last_centroid = None

    reached_phases = {}
    phase_idx = 0
    arrived = False
    prev_az_deg = None
    cum_orbit_deg = 0.0
    max_orbit_deg = 0.0
    max_reverse_deg = 0.0

    max_slot_err_overall = 0.0
    max_spacing_err_overall = 0.0
    max_orbit_radius_err = 0.0
    max_orbit_slot_err = 0.0
    in_frame_count = 0
    hold_from = None
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires Drone1, Drone2, and Drone3")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(task, agents)
        max_slot_err_overall = max(max_slot_err_overall, geom["max_slot_error_m"])
        max_spacing_err_overall = max(max_spacing_err_overall, geom["max_spacing_error_m"])
        if geom["all_target_in_frame"]:
            in_frame_count += 1

        if last_centroid is not None:
            centroid_path_m += math.dist(last_centroid, geom["centroid_ned_m"])
        last_centroid = geom["centroid_ned_m"]

        points = {}
        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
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

        closest = min(closest, geom["min_pair_m"])
        dw_ok, _ = _downwash_safe(points, c)
        downwash_ok &= dw_ok

        agl_err = max(abs(a - target_agl) for a in geom["agls_m"].values())
        slot_ok = geom["max_slot_error_m"] <= c["orbit_slot_error_m"]
        spacing_ok = geom["max_spacing_error_m"] <= c["neighbor_spacing_error_m"]
        heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
        alt_ok = agl_err <= c["altitude_error_m"]

        if index == 0:
            start_ok = (
                geom["centroid_radius_m"] >= c["start_min_radius_m"]
                and geom["max_slot_error_m"] <= c["start_slot_error_m"]
                and agl_err <= c["start_agl_error_m"]
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and heading_ok
            )
            start_summary = {
                "centroid_radius_m": geom["centroid_radius_m"],
                "centroid_agl_m": geom["centroid_agl_m"],
                "max_slot_error_m": geom["max_slot_error_m"],
                "max_speed_mps": geom["max_speed_mps"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_formation"] = {
                    "frame": index,
                    "t_s": 0.0,
                    "centroid_radius_m": geom["centroid_radius_m"],
                    "max_slot_error_m": geom["max_slot_error_m"],
                }
                phase_idx = 1

        if not arrived and phase_idx == 1:
            entry_r_err = abs(geom["centroid_radius_m"] - target_r)
            if entry_r_err <= c["entry_radius_error_m"] and slot_ok and spacing_ok and heading_ok and alt_ok:
                arrived = True
                prev_az_deg = geom["azimuth_ned_deg"]
                reached_phases["approach_orbit_entry"] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "centroid_radius_m": geom["centroid_radius_m"],
                    "max_slot_error_m": geom["max_slot_error_m"],
                    "max_heading_error_deg": geom["max_heading_error_deg"],
                }
                phase_idx = 2

        if arrived:
            d_az = wrap(geom["azimuth_ned_deg"] - prev_az_deg)
            prev_az_deg = geom["azimuth_ned_deg"]
            cum_orbit_deg += semantic_sign * (-d_az)
            max_orbit_deg = max(max_orbit_deg, cum_orbit_deg)
            max_reverse_deg = max(max_reverse_deg, max_orbit_deg - cum_orbit_deg)

            r_err = abs(geom["centroid_radius_m"] - target_r)
            max_orbit_radius_err = max(max_orbit_radius_err, r_err)
            max_orbit_slot_err = max(max_orbit_slot_err, geom["max_slot_error_m"])

            orbit_geom_ok = (
                r_err <= c["orbit_radius_error_m"]
                and slot_ok
                and spacing_ok
                and heading_ok
                and alt_ok
            )
            for milestone_name, deg_thresh in (
                ("orbit_90deg", 90.0),
                ("orbit_180deg", 180.0),
                ("orbit_270deg", 270.0),
            ):
                if phase_idx < len(PHASE_ORDER) and PHASE_ORDER[phase_idx] == milestone_name:
                    if cum_orbit_deg >= deg_thresh - 1e-6 and orbit_geom_ok:
                        reached_phases[milestone_name] = {
                            "frame": index,
                            "t_s": (stamp - first_ns) / 1e9,
                            "orbit_angle_deg": cum_orbit_deg,
                            "centroid_radius_m": geom["centroid_radius_m"],
                            "max_slot_error_m": geom["max_slot_error_m"],
                        }
                        phase_idx += 1

            terminal_ok = (
                cum_orbit_deg >= c["min_orbit_angle_deg"] - 1e-6
                and cum_orbit_deg <= c["max_orbit_angle_deg"]
                and abs(geom["centroid_radius_m"] - target_r) <= c["entry_radius_error_m"]
                and slot_ok
                and spacing_ok
                and heading_ok
                and alt_ok
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            )
            if phase_idx == 5 and PHASE_ORDER[phase_idx] == "orbit_360deg_hold" and terminal_ok:
                reached_phases["orbit_360deg_hold"] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "orbit_angle_deg": cum_orbit_deg,
                    "centroid_radius_m": geom["centroid_radius_m"],
                    "max_slot_error_m": geom["max_slot_error_m"],
                }
                phase_idx = 6

            if phase_idx == len(PHASE_ORDER) and terminal_ok:
                if hold_from is None:
                    hold_from = stamp
            else:
                hold_from = None

        final_summary = {
            "orbit_angle_deg": cum_orbit_deg,
            "centroid_radius_m": geom["centroid_radius_m"],
            "centroid_agl_m": geom["centroid_agl_m"],
            "max_slot_error_m": geom["max_slot_error_m"],
            "max_spacing_error_m": geom["max_spacing_error_m"],
            "max_speed_mps": geom["max_speed_mps"],
            "max_heading_error_deg": geom["max_heading_error_deg"],
        }
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    in_frame_fraction = in_frame_count / len(frames)
    checks = {
        "initial_formation": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "orbit_angle_completed": (c["min_orbit_angle_deg"] - 1e-6) <= cum_orbit_deg <= c["max_orbit_angle_deg"],
        "orbit_direction_monotonic": max_reverse_deg <= c["max_reverse_angle_deg"],
        "orbit_radius_maintained": arrived and max_orbit_radius_err <= c["orbit_radius_error_m"],
        "formation_rigidity_maintained": (
            max_slot_err_overall <= c["orbit_slot_error_m"]
            and max_spacing_err_overall <= c["neighbor_spacing_error_m"]
        ),
        "joint_terminal_hold": joint_s >= c["joint_hold_s"],
        "target_in_frame": in_frame_fraction >= c["min_target_in_frame_fraction"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest >= c["min_separation_m"] and downwash_ok,
        "airborne_collision_free": not airborne_collisions,
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "t_arr_s": reached_phases["approach_orbit_entry"]["t_s"] if "approach_orbit_entry" in reached_phases else None,
        "cumulative_orbit_angle_deg": cum_orbit_deg,
        "max_reverse_angle_deg": max_reverse_deg,
        "max_orbit_radius_error_m": max_orbit_radius_err,
        "max_slot_error_m": max_slot_err_overall,
        "max_orbit_slot_error_m": max_orbit_slot_err,
        "max_spacing_error_m": max_spacing_err_overall,
        "target_in_frame_fraction": in_frame_fraction,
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
