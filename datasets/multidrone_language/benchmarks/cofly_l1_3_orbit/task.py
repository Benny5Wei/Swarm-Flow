"""Definition and observed-state evaluator for CoFly-S L1-3 4-drone circular ring orbit around a tower."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
TASK_ID = "L1-3"
TASK_VERSION = "cofly-s-l1-3-orbit-v1"
LEVEL = "L1"
PRIMARY_DIMENSION = "circular_ring_orbit"
SCENARIO_FAMILY_ID = "forest_lookout_tower_ring_orbit"
MAP_PATH = "/Game/SwarmFlow/Field/Forest"
DEFAULT_SITE_ID = "FOREST_LOOKOUT_TOWER_ORBIT_V1"

PHASE_ORDER = (
    "initial_staging",
    "ring_deployment",
    "orbit_90deg",
    "orbit_180deg",
    "orbit_270deg",
    "orbit_360deg_hold",
)

PROMPT_ZH = "四机面向林间木质瞭望塔均匀散开，保持塔身入镜，等距逆时针绕飞一圈后悬停1.5秒。"

MILESTONES_ZH = [
    "1. 四架无人机在林间木质瞭望塔外围初始区域稳定就位并面向塔身。",
    "2. 四架无人机围绕瞭望塔在安全半径环形轨道上均匀散开并面向塔身进入绕飞状态。",
    "3. 全队保持环形半径、均匀角距与面向塔身朝向逆时针绕飞四分之一圈。",
    "4. 全队保持环形半径、均匀角距与面向塔身朝向逆时针绕飞半圈。",
    "5. 全队保持环形半径、均匀角距与面向塔身朝向逆时针绕飞四分之三圈。",
    "6. 全队完成整周逆时针绕飞并共同稳定悬停达到规定时长，全程间距安全且无碰撞。",
]

TARGET_LABEL = "ForestLookoutTower"
TARGET_ACTOR_PREFIX = "Roof"
TARGET_2D_NED_M = [46.0, 14.0]
DEFAULT_GROUND_Z_NED_M = -0.85
ORBIT_Z_NED_M = -10.50
LOOK_AT_Z_NED_M = -9.50

ORBIT_RADIUS_M = 8.0
ORBIT_DIRECTION = "counterclockwise"
TARGET_ORBIT_ANGLE_DEG = 360.0
IDEAL_ANGULAR_SPACING_DEG = 360.0 / len(NAMES)

CAMERA_PITCH_DEG = -6.0
CAMERA_HFOV_DEG = 82.0
CAMERA_SIZE_PX = [1280, 720]

# Open West glade staging positions in polar coordinates relative to TARGET_2D_NED_M: (radius_m, ned_az_deg).
# All four start cleanly outside the R=8.0m ring in the unobstructed glade approach.
STAGING_POLAR = {
    "Drone1": (12.0, 180.0),
    "Drone2": (11.5, 158.0),
    "Drone3": (11.5, -158.0),
    "Drone4": (15.5, -168.0),
}

# Initial evenly-spaced circular ring azimuths (deg, +N=0, +E=90) at orbit_angle = 0 deg.
# Ordered counterclockwise (decreasing NED azimuth): Drone1 (180) -> Drone2 (90) -> Drone3 (0) -> Drone4 (-90).
RING_START_AZ_DEG = {
    "Drone1": 180.0,
    "Drone2": 90.0,
    "Drone3": 0.0,
    "Drone4": -90.0,
}

ROLES = {
    "Drone1": "ring_west",
    "Drone2": "ring_east",
    "Drone3": "ring_north",
    "Drone4": "ring_south",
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


def polar_from_target(target_2d, point_xy):
    """Return horizontal radius (m) and NED azimuth (deg, +N=0, +E=90) from target 2D center."""
    dx = point_xy[0] - target_2d[0]
    dy = point_xy[1] - target_2d[1]
    return math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))


def inward_yaw_deg(target_2d, point_xy):
    """Bearing in NED degrees from point_xy inward toward target_2d."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def ring_point_ned(target_2d, radius_m, az_ned_deg, z_ned_m=ORBIT_Z_NED_M):
    """Convert polar offset around target_2d into world NED coordinates [x, y, z]."""
    rad = math.radians(az_ned_deg)
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def adjacent_angular_spacings(azimuths_deg):
    """Return sorted circular adjacent angular gaps (deg) and max deviation from ideal 90 deg."""
    ordered = sorted((az % 360.0) for az in azimuths_deg.values())
    gaps = [
        (ordered[(i + 1) % len(ordered)] - ordered[i]) % 360.0
        for i in range(len(ordered))
    ]
    max_err = max(abs(g - IDEAL_ANGULAR_SPACING_DEG) for g in gaps)
    return gaps, max_err


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, split="dev"):
    target_2d = [float(TARGET_2D_NED_M[0]), float(TARGET_2D_NED_M[1])]
    look_at = [target_2d[0], target_2d[1], float(LOOK_AT_Z_NED_M)]
    orbit_agl_m = float(ground_z_ned_m - ORBIT_Z_NED_M)

    def _ring_state(orbit_angle_deg):
        out = {}
        for name in NAMES:
            az = wrap(RING_START_AZ_DEG[name] - orbit_angle_deg)
            pos = ring_point_ned(target_2d, ORBIT_RADIUS_M, az, ORBIT_Z_NED_M)
            yaw = wrap(inward_yaw_deg(target_2d, pos[:2]))
            out[name] = {"world_ned_m": pos, "azimuth_ned_deg": az, "yaw_deg": yaw}
        return out

    staging = {}
    for name in NAMES:
        r0, az0 = STAGING_POLAR[name]
        pos = ring_point_ned(target_2d, r0, az0, ORBIT_Z_NED_M)
        yaw = wrap(inward_yaw_deg(target_2d, pos[:2]))
        staging[name] = {"world_ned_m": pos, "azimuth_ned_deg": az0, "yaw_deg": yaw}

    milestones = {
        "initial_staging": staging,
        "ring_deployment": _ring_state(0.0),
        "orbit_90deg": _ring_state(90.0),
        "orbit_180deg": _ring_state(180.0),
        "orbit_270deg": _ring_state(270.0),
        "orbit_360deg_hold": _ring_state(360.0),
    }

    agents = {
        name: {
            "role": ROLES[name],
            "start": milestones["initial_staging"][name],
            "ring_entry": milestones["ring_deployment"][name],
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
        "title": "L1-3 绕飞 — 水塔外壁多角度拍摄",
        "map": MAP_PATH,
        "instruction": (
            f"Spread the 4 drones evenly around the wooden forest lookout tower facing inward, "
            f"orbit it {ORBIT_DIRECTION} for one full revolution while maintaining a safe constant ring radius "
            f"and even angular spacing, then hover steadily."
        ),
        "prompt_zh": PROMPT_ZH,
        "public_rubric_zh": [
            "起始速度≤0.25米/秒，各机半径≥6.5米，最大角距偏差>20°，从非均布状态入轨。",
            "入轨平均半径6.5–11米，锁定平均半径和高度。入轨及绕飞时半径误差≤1米，角距90°±15°。",
            "平均高度应在世界原点上方5.5–16米，高度误差≤1米，朝向目标误差≤15°。",
            "全机同时拍到目标的帧占比≥85%。保持环上次序，逆时针依次经过四分之一、半圈和四分之三圈。",
            "每机净转角355–390°，反向回退≤8°，共同悬停≥1.5秒，速度≤0.25米/秒。",
            "同步采样间隔≤0.1秒，机距≥2.5米，空中无碰撞。高差不足0.8米时水平间距≥2.5米，高差在0.8米至不足2.5米时水平间距≥1.5米。",
        ],
        "milestones_zh": list(MILESTONES_ZH),
        "semantic_plan": {
            "task_id": TASK_ID,
            "orbit_mode": "circular_ring",
            "drone_count": len(NAMES),
            "orbit_direction": ORBIT_DIRECTION,
            "orbit_angle_deg": TARGET_ORBIT_ANGLE_DEG,
            "orbit_radius_m": ORBIT_RADIUS_M,
            "orbit_z_ned_m": ORBIT_Z_NED_M,
            "ideal_angular_spacing_deg": IDEAL_ANGULAR_SPACING_DEG,
            "actions": [
                {"type": "ring_deploy", "radius_m": ORBIT_RADIUS_M, "angular_spacing_deg": IDEAL_ANGULAR_SPACING_DEG},
                {"type": "ring_orbit", "direction": ORBIT_DIRECTION, "angle_deg": TARGET_ORBIT_ANGLE_DEG,
                 "radius_m": ORBIT_RADIUS_M},
            ],
        },
        "frame": {
            "world_axes": ["north", "east", "down"],
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
            "semantic_orbit_sign": "counterclockwise_positive (delta_psi_semantic = -delta_az_NED)",
        },
        "target": {
            "label": TARGET_LABEL,
            "actor_prefix": TARGET_ACTOR_PREFIX,
            "target_2d_ned_m": target_2d,
            "look_at_world_ned_m": look_at,
        },
        "site": {
            "site_id": DEFAULT_SITE_ID,
            "ground_z_ned_m": float(ground_z_ned_m),
            "orbit_z_ned_m": float(ORBIT_Z_NED_M),
            "orbit_agl_m": orbit_agl_m,
            "ring_start_az_deg": dict(RING_START_AZ_DEG),
        },
        "camera_mount": {
            "pitch_deg": CAMERA_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
            "gimbal_pitch_controllable": False,
        },
        "parameters": {
            "orbit_radius_m": ORBIT_RADIUS_M,
            "orbit_z_ned_m": ORBIT_Z_NED_M,
            "orbit_direction": ORBIT_DIRECTION,
            "target_orbit_angle_deg": TARGET_ORBIT_ANGLE_DEG,
            "ideal_angular_spacing_deg": IDEAL_ANGULAR_SPACING_DEG,
        },
        "phase_order": list(PHASE_ORDER),
        "milestones": milestones,
        "agents": agents,
        "criteria": {
            "start_pos_error_m": 1.0,
            "start_speed_mps": 0.25,
            "min_orbit_radius_m": 6.5,
            "max_orbit_radius_m": 11.0,
            "min_orbit_z_ned_m": -16.0,
            "max_orbit_z_ned_m": -5.5,
            "entry_radius_error_m": 1.0,
            "entry_spacing_error_deg": 15.0,
            "orbit_radius_error_m": 1.0,
            "orbit_spacing_error_deg": 15.0,
            "altitude_error_m": 1.0,
            "heading_error_deg": 15.0,
            "min_orbit_angle_deg": 355.0,
            "max_orbit_angle_deg": 390.0,
            "max_reverse_angle_deg": 8.0,
            "max_hold_speed_mps": 0.25,
            "joint_hold_s": 1.5,
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.5,
            "downwash_same_layer_dz_m": 0.80,
            "downwash_r_dw_m": 1.50,
            "downwash_h_dw_m": 2.50,
            "ground_contact_margin_m": 0.50,
            "min_target_in_frame_fraction": 0.85,
        },
    }


def frame_geometry(task, agents, *, ref_radius_m=None, ref_z_ned_m=None):
    """Compute per-drone polar radius/azimuth, inward heading error, and ring angular spacing."""
    target_2d = task["target"]["target_2d_ned_m"]
    look_at = task["target"]["look_at_world_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]

    radii = {}
    azimuths = {}
    zs = {}
    agls = {}
    heading_errors = {}
    speeds = {}
    in_frame = {}
    positions = {}

    for name in NAMES:
        pos = agents[name]["position_world_ned_m"]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        positions[name] = pos
        r_m, az_deg = polar_from_target(target_2d, pos[:2])
        exp_yaw = wrap(inward_yaw_deg(target_2d, pos[:2]))
        radii[name] = r_m
        azimuths[name] = az_deg
        zs[name] = pos[2]
        agls[name] = ground_z - pos[2]
        heading_errors[name] = abs(wrap(yaw - exp_yaw))
        speeds[name] = math.hypot(*vel)
        cam = agents[name]["camera"]
        proj = projection(
            look_at,
            cam["position_world_ned_m"],
            cam["quaternion_xyzw"],
            cam["hfov_deg"],
            cam["size_px"][0] / cam["size_px"][1],
        )
        in_frame[name] = bool(proj["in_frame"])

    mean_r = sum(radii.values()) / len(NAMES)
    mean_z = sum(zs.values()) / len(NAMES)
    target_r = mean_r if ref_radius_m is None else float(ref_radius_m)
    target_z = mean_z if ref_z_ned_m is None else float(ref_z_ned_m)
    radius_errors = {n: abs(radii[n] - target_r) for n in NAMES}
    z_errors = {n: abs(zs[n] - target_z) for n in NAMES}

    gaps_deg, max_spacing_err_deg = adjacent_angular_spacings(azimuths)
    min_pair_m = math.inf
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            min_pair_m = min(min_pair_m, math.dist(positions[a], positions[b]))

    return {
        "radii_m": radii,
        "mean_radius_m": mean_r,
        "radius_errors_m": radius_errors,
        "max_radius_error_m": max(radius_errors.values()),
        "azimuths_ned_deg": azimuths,
        "adjacent_gaps_deg": gaps_deg,
        "max_angular_spacing_error_deg": max_spacing_err_deg,
        "mean_z_ned_m": mean_z,
        "z_errors_m": z_errors,
        "max_z_error_m": max(z_errors.values()),
        "agls_m": agls,
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "target_in_frame": in_frame,
        "all_target_in_frame": all(in_frame.values()),
        "min_pair_m": min_pair_m,
    }


def _downwash_safe(positions, c):
    """Check piecewise Z-axis downwash safety envelope across all drone pairs."""
    safe = True
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                if dxy < c["min_separation_m"]:
                    safe = False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                safe = False
    return safe


def _ccw_ring_order_ok(azimuths_deg, ring_order=None):
    """Verify drones preserve their 90-degree counterclockwise ring cyclic order without overtaking."""
    if ring_order is None:
        ring_order = tuple(sorted(azimuths_deg, key=lambda n: azimuths_deg[n] % 360.0, reverse=True))
    n = len(ring_order)
    for i in range(n):
        a, b = ring_order[i], ring_order[(i + 1) % n]
        step = (azimuths_deg[a] - azimuths_deg[b]) % 360.0
        if abs(step - IDEAL_ANGULAR_SPACING_DEG) > 25.0:
            return False
    return True


def _best_initial_staging_error(task, points):
    slot_positions = [task["milestones"]["initial_staging"][s]["world_ned_m"] for s in NAMES]
    best = math.inf
    for perm in itertools.permutations(NAMES):
        err = max(math.dist(points[d], slot_positions[i]) for i, d in enumerate(perm))
        if err < best:
            best = err
    return best


def evaluate(task, frames):
    """Score simultaneous observed 4-drone telemetry for CoFly-S L1-3 circular ring orbit."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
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
    last_position = {}

    reached_phases = {}
    phase_idx = 0
    arrived = False
    locked_orbit_r = None
    locked_orbit_z = None
    ring_ccw_order = None
    prev_frame_az = {}
    prev_az = {}
    cum_deg = dict.fromkeys(NAMES, 0.0)
    max_deg = dict.fromkeys(NAMES, 0.0)
    max_reverse_deg = 0.0

    min_r_band = float(c.get("min_orbit_radius_m", 6.5))
    max_r_band = float(c.get("max_orbit_radius_m", 11.0))
    min_z_band = float(c.get("min_orbit_z_ned_m", -16.0))
    max_z_band = float(c.get("max_orbit_z_ned_m", -5.5))

    max_orbit_radius_err = 0.0
    max_orbit_spacing_err_deg = 0.0
    max_orbit_z_err = 0.0
    max_orbit_heading_err_deg = 0.0
    in_frame_count = 0
    hold_from = None
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires Drone1, Drone2, Drone3, and Drone4")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(task, agents, ref_radius_m=locked_orbit_r, ref_z_ned_m=locked_orbit_z)
        if geom["all_target_in_frame"]:
            in_frame_count += 1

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
        downwash_ok &= _downwash_safe(points, c)

        z_band_ok = min_z_band <= geom["mean_z_ned_m"] <= max_z_band
        z_ok = z_band_ok and geom["max_z_error_m"] <= c["altitude_error_m"]
        heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]

        if index == 0:
            start_pos_err = _best_initial_staging_error(task, points)
            not_predeployed = geom["max_angular_spacing_error_deg"] > 20.0
            start_ok = (
                not_predeployed
                and min(geom["radii_m"].values()) >= min_r_band
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and geom["min_pair_m"] >= c["min_separation_m"]
                and z_ok
                and heading_ok
            )
            start_summary = {
                "max_pos_error_m": start_pos_err,
                "max_speed_mps": geom["max_speed_mps"],
                "max_z_error_m": geom["max_z_error_m"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_staging"] = {
                    "frame": index,
                    "t_s": 0.0,
                    "max_pos_error_m": start_pos_err,
                }
                phase_idx = 1

        if not arrived and phase_idx == 1:
            r_in_band = min_r_band <= geom["mean_radius_m"] <= max_r_band
            non_reverse_entry = (
                geom["max_speed_mps"] <= 0.25
                or not prev_frame_az
                or all(
                    semantic_sign * (-wrap(geom["azimuths_ned_deg"][n] - prev_frame_az[n])) >= -0.05
                    for n in NAMES
                )
            )
            if (
                r_in_band
                and non_reverse_entry
                and geom["max_radius_error_m"] <= c["entry_radius_error_m"]
                and geom["max_angular_spacing_error_deg"] <= c["entry_spacing_error_deg"]
                and _ccw_ring_order_ok(geom["azimuths_ned_deg"])
                and z_ok
                and heading_ok
            ):
                arrived = True
                locked_orbit_r = geom["mean_radius_m"]
                locked_orbit_z = geom["mean_z_ned_m"]
                ring_ccw_order = tuple(
                    sorted(NAMES, key=lambda n: geom["azimuths_ned_deg"][n] % 360.0, reverse=True)
                )
                prev_az = dict(geom["azimuths_ned_deg"])
                reached_phases["ring_deployment"] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "orbit_radius_m": locked_orbit_r,
                    "orbit_z_ned_m": locked_orbit_z,
                    "max_radius_error_m": geom["max_radius_error_m"],
                    "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
                    "max_heading_error_deg": geom["max_heading_error_deg"],
                }
                phase_idx = 2

        if arrived:
            for name in NAMES:
                d_az = wrap(geom["azimuths_ned_deg"][name] - prev_az[name])
                prev_az[name] = geom["azimuths_ned_deg"][name]
                cum_deg[name] += semantic_sign * (-d_az)
                max_deg[name] = max(max_deg[name], cum_deg[name])
                max_reverse_deg = max(max_reverse_deg, max_deg[name] - cum_deg[name])

            max_orbit_radius_err = max(max_orbit_radius_err, geom["max_radius_error_m"])
            max_orbit_spacing_err_deg = max(max_orbit_spacing_err_deg, geom["max_angular_spacing_error_deg"])
            max_orbit_z_err = max(max_orbit_z_err, geom["max_z_error_m"])
            max_orbit_heading_err_deg = max(max_orbit_heading_err_deg, geom["max_heading_error_deg"])

            orbit_geom_ok = (
                geom["max_radius_error_m"] <= c["orbit_radius_error_m"]
                and geom["max_angular_spacing_error_deg"] <= c["orbit_spacing_error_deg"]
                and _ccw_ring_order_ok(geom["azimuths_ned_deg"], ring_ccw_order)
                and z_ok
                and heading_ok
            )
            min_orb = min(cum_deg.values())
            mean_orb = sum(cum_deg.values()) / len(NAMES)

            for milestone_name, deg_thresh in (
                ("orbit_90deg", 90.0),
                ("orbit_180deg", 180.0),
                ("orbit_270deg", 270.0),
            ):
                if phase_idx < len(PHASE_ORDER) and PHASE_ORDER[phase_idx] == milestone_name:
                    if min_orb >= deg_thresh - 1e-6 and orbit_geom_ok:
                        reached_phases[milestone_name] = {
                            "frame": index,
                            "t_s": (stamp - first_ns) / 1e9,
                            "min_orbit_angle_deg": min_orb,
                            "mean_orbit_angle_deg": mean_orb,
                            "max_radius_error_m": geom["max_radius_error_m"],
                            "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
                        }
                        phase_idx += 1

            terminal_ok = (
                all((c["min_orbit_angle_deg"] - 1e-6) <= v <= c["max_orbit_angle_deg"] for v in cum_deg.values())
                and geom["max_radius_error_m"] <= c["entry_radius_error_m"]
                and geom["max_angular_spacing_error_deg"] <= c["orbit_spacing_error_deg"]
                and _ccw_ring_order_ok(geom["azimuths_ned_deg"], ring_ccw_order)
                and z_ok
                and heading_ok
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            )
            if phase_idx == 5 and PHASE_ORDER[phase_idx] == "orbit_360deg_hold" and terminal_ok:
                reached_phases["orbit_360deg_hold"] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "min_orbit_angle_deg": min_orb,
                    "mean_orbit_angle_deg": mean_orb,
                    "max_radius_error_m": geom["max_radius_error_m"],
                    "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
                }
                phase_idx = 6

            if phase_idx == len(PHASE_ORDER) and terminal_ok:
                if hold_from is None:
                    hold_from = stamp
            else:
                hold_from = None

        final_summary = {
            "per_drone_orbit_angle_deg": dict(cum_deg),
            "mean_orbit_angle_deg": sum(cum_deg.values()) / len(NAMES),
            "radii_m": geom["radii_m"],
            "max_radius_error_m": geom["max_radius_error_m"],
            "adjacent_gaps_deg": geom["adjacent_gaps_deg"],
            "max_angular_spacing_error_deg": geom["max_angular_spacing_error_deg"],
            "max_z_error_m": geom["max_z_error_m"],
            "max_speed_mps": geom["max_speed_mps"],
            "max_heading_error_deg": geom["max_heading_error_deg"],
        }
        prev_frame_az = dict(geom["azimuths_ned_deg"])
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    in_frame_fraction = in_frame_count / len(frames)
    min_orbit_deg = min(cum_deg.values())
    max_orbit_deg = max(cum_deg.values())
    mean_orbit_deg = sum(cum_deg.values()) / len(NAMES)

    checks = {
        "initial_staging": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "orbit_angle_completed": (
            (c["min_orbit_angle_deg"] - 1e-6) <= min_orbit_deg
            and max_orbit_deg <= c["max_orbit_angle_deg"]
        ),
        "orbit_direction_monotonic": max_reverse_deg <= c["max_reverse_angle_deg"],
        "orbit_radius_maintained": arrived and max_orbit_radius_err <= c["orbit_radius_error_m"],
        "ring_angular_spacing_maintained": arrived and max_orbit_spacing_err_deg <= c["orbit_spacing_error_deg"],
        "altitude_and_inward_facing_maintained": (
            arrived and max_orbit_z_err <= c["altitude_error_m"]
            and max_orbit_heading_err_deg <= c["heading_error_deg"]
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
        "t_arr_s": reached_phases["ring_deployment"]["t_s"] if "ring_deployment" in reached_phases else None,
        "per_drone_orbit_angle_deg": dict(cum_deg),
        "min_orbit_angle_deg": min_orbit_deg,
        "mean_orbit_angle_deg": mean_orbit_deg,
        "max_reverse_angle_deg": max_reverse_deg,
        "max_orbit_radius_error_m": max_orbit_radius_err,
        "max_angular_spacing_error_deg": max_orbit_spacing_err_deg,
        "max_orbit_z_error_m": max_orbit_z_err,
        "max_orbit_heading_error_deg": max_orbit_heading_err_deg,
        "target_in_frame_fraction": in_frame_fraction,
        "joint_terminal_hold_s": joint_s,
        "min_separation_m": closest,
        "downwash_safe": downwash_ok,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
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
