"""Definition and strict observed-state evaluator for CoFly-S L1-7 (Node Dropout Formation Switch)."""
import argparse
import itertools
import json
import math
from pathlib import Path

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
DROPOUT_AGENT = "Drone2"
ACTIVE_NAMES = ("Drone1", "Drone3", "Drone4")

TASK_ID = "L1-7"
TASK_SLUG = "cofly_l1_7_dropout_switch_v1"
LEVEL = "L1"
PRIMARY_DIMENSION = "dropout_formation_switch"
MAP_NAME = "Pyramid"
SCENE_ID = "pyramid"

MILESTONE_ORDER = (
    "initial_diamond_formation",
    "pre_fault_diamond_cruise",
    "dropout_triggered",
    "triangle_reconfig_converged",
    "triangle_steady_hold",
)

PROMPT_ZH = "四机菱形朝金字塔神庙推进，故障机垂直下降，余下三机自故障起9秒内成对称三角悬停3秒。"

MILESTONES_ZH = [
    "1. 四架无人机在金字塔神庙前方空域组成菱形编队并面向神庙稳定就位。",
    "2. 全队保持菱形编队朝金字塔神庙方向平稳推进。",
    "3. 当有成员触发故障时，该机安全垂直退出在役高度平面并稳定悬停停泊。",
    "4. 余下三架在役无人机在规定时限内自主补位重组成对称三角形编队。",
    "5. 余下三架在役无人机保持对称三角形编队面向神庙稳定悬停达到规定时长，全程间距安全且无碰撞。",
]

# UnrealZoo Pyramid world frame: UE cm, +Z up.
# Canonical metric NED frame maps (x_ue_cm / 100, y_ue_cm / 100, -z_ue_cm / 100).
UE_ORIGIN_CM = [0.0, 0.0, 0.0]
DEFAULT_HOME_XY_NED_M = [70.0, -88.0]
DEFAULT_GROUND_Z_NED_M = 0.0
DEFAULT_HEADING_DEG = 90.0  # +Y_ue north facing Twin Obelisks, Temple Pylon, and Great Pyramid
AERIAL_SHOOT_ALT_M = 28.5
DROPOUT_PARK_ALT_M = 22.5

LANDMARK_AIM_UE_CM = [7000.0, -3500.0, 2600.0]
CAMERA_MOUNT_PITCH_DEG = -8.0
CAMERA_HFOV_DEG = 82.0
CAMERA_SIZE_PX = [1280, 720]

T_DROP_S = 5.0
T_RECONFIG_DEADLINE_S = 9.0
JOINT_HOLD_TARGET_S = 3.0

# Site-local offsets (forward_m along +Y_ue, right_m along -X_ue, agl_m up)
DIAMOND_OFFSETS_LOCAL_M = {
    "Drone1": (0.0, 4.0, AERIAL_SHOOT_ALT_M),
    "Drone2": (4.0, 0.0, AERIAL_SHOOT_ALT_M),
    "Drone3": (0.0, -4.0, AERIAL_SHOOT_ALT_M),
    "Drone4": (-4.0, 0.0, AERIAL_SHOOT_ALT_M),
}

PRE_FAULT_ADVANCE_M = 4.0

# 3-drone symmetric Triangle around s = +4.0 m, with Drone4 advancing forward to fill Drone2's front gap.
TRIANGLE_SLOTS_LOCAL_M = {
    "Drone4": (6.8, 0.0, AERIAL_SHOOT_ALT_M),
    "Drone1": (1.8, 3.2, AERIAL_SHOOT_ALT_M),
    "Drone3": (1.8, -3.2, AERIAL_SHOOT_ALT_M),
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap(degrees):
    return (float(degrees) + 180.0) % 360.0 - 180.0


def _axes(heading_deg):
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    return fwd, right


def ue_cm_to_ned_m(pt_ue_cm):
    return [float(pt_ue_cm[0]) / 100.0, float(pt_ue_cm[1]) / 100.0, -float(pt_ue_cm[2]) / 100.0]


def ned_m_to_ue_cm(pt_ned_m):
    return [float(pt_ned_m[0]) * 100.0, float(pt_ned_m[1]) * 100.0, -float(pt_ned_m[2]) * 100.0]


def local_to_ned(site, local):
    """Site-local metres (forward_m, right_m, agl_m) -> world NED metres."""
    fwd_m, right_m, agl_m = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    fwd, right = _axes(site["heading_deg"])
    return [
        hx + fwd_m * fwd[0] + right_m * right[0],
        hy + fwd_m * fwd[1] + right_m * right[1],
        gz - agl_m,
    ]


def ned_to_local(site, world_ned_m):
    """World NED metres -> site-local (forward_m, right_m, agl_m)."""
    wx, wy, wz = world_ned_m
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    dx, dy = wx - hx, wy - hy
    fwd, right = _axes(site["heading_deg"])
    return [
        dx * fwd[0] + dy * fwd[1],
        dx * right[0] + dy * right[1],
        gz - wz,
    ]


def local_to_ue_cm(site, local):
    return ned_m_to_ue_cm(local_to_ned(site, local))


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    """Aerospace ZYX Euler angles (deg) in right-handed NED -> [qx, qy, qz, qw]."""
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
    if not 0.0 < hfov_degrees < 180.0:
        raise ValueError("Invalid horizontal FOV")
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tangent = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tangent)
    v = 0.5 + down * aspect / (2.0 * forward * tangent)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def _slot_record(site, local_m):
    ned = local_to_ned(site, local_m)
    return {
        "local_m": [float(v) for v in local_m],
        "world_ned_m": ned,
        "ue_cm": ned_m_to_ue_cm(ned),
        "yaw_deg": float(site["heading_deg"]),
    }


def make_task(*, t_drop_s=T_DROP_S, reconfig_deadline_s=T_RECONFIG_DEADLINE_S, hold_target_s=JOINT_HOLD_TARGET_S):
    site = {
        "site_id": "UNREALZOO_PYRAMID_TEMPLE_AERIAL",
        "home_xy_ned_m": list(DEFAULT_HOME_XY_NED_M),
        "ground_z_ned_m": float(DEFAULT_GROUND_Z_NED_M),
        "heading_deg": float(DEFAULT_HEADING_DEG),
        "aerial_shoot_alt_m": float(AERIAL_SHOOT_ALT_M),
        "dropout_park_alt_m": float(DROPOUT_PARK_ALT_M),
        "landmark_aim_ue_cm": list(LANDMARK_AIM_UE_CM),
        "landmark_aim_world_ned_m": ue_cm_to_ned_m(LANDMARK_AIM_UE_CM),
        "local_axes": ["forward_north", "right_west", "agl_up"],
    }

    initial_diamond = {
        n: _slot_record(site, DIAMOND_OFFSETS_LOCAL_M[n])
        for n in NAMES
    }
    pre_fault_diamond = {
        n: _slot_record(site, [
            DIAMOND_OFFSETS_LOCAL_M[n][0] + PRE_FAULT_ADVANCE_M,
            DIAMOND_OFFSETS_LOCAL_M[n][1],
            DIAMOND_OFFSETS_LOCAL_M[n][2],
        ])
        for n in NAMES
    }
    triangle_target = {
        n: _slot_record(site, TRIANGLE_SLOTS_LOCAL_M[n])
        for n in ACTIVE_NAMES
    }
    dropout_park_local = [
        DIAMOND_OFFSETS_LOCAL_M[DROPOUT_AGENT][0] + PRE_FAULT_ADVANCE_M,
        DIAMOND_OFFSETS_LOCAL_M[DROPOUT_AGENT][1],
        DROPOUT_PARK_ALT_M,
    ]
    dropout_park = _slot_record(site, dropout_park_local)

    instruction = (
        "Advance toward the Pyramid temple in a 4-drone diamond formation; "
        "if a member experiences a fault and drops out, the remaining three active drones "
        "must reconfigure into a symmetric triangle formation and hover steadily."
    )

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "task_slug": TASK_SLUG,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "backend": "unrealzoo",
        "map": MAP_NAME,
        "scene_id": SCENE_ID,
        "instruction": instruction,
        "prompt_zh": PROMPT_ZH,
        "public_rubric_zh": [
            "起始菱形机位误差≤0.85米，速度≤0.35米/秒。故障前持续保持菱形，机位误差≤0.9米，航向误差≤15°，队心前进≥1.5米时须有全机速度≤2.5米/秒的时刻。",
            "故障后才可垂直退出，较故障前末帧和原飞行层均下降≥0.5米识别为掉队。水平漂移≤1.5米，故障5.5秒后降幅须保持≥2.5米且速度≤0.4米/秒。",
            f"自故障起{reconfig_deadline_s:g}秒内，余下三机成对称三角，边长3–12米，最长边与最短边之比≤1.4，面积≥4.5平方米。",
            f"队心较故障前横向平面位移≤8米且不退至起点后方。高差≤0.85米，原高度偏差≤1.5米，航向误差≤15°，以≤0.35米/秒共同悬停≥{hold_target_s:g}秒，结束时仍达标。",
            "同步采样间隔≤0.15秒，机距≥2米，全程无碰撞。高差在1米至不足2.5米时水平间距≥1.5米。",
        ],
        "milestones_zh": list(MILESTONES_ZH),
        "milestones": list(MILESTONE_ORDER),
        "frame": {
            "world_axes": ["north_or_east_x", "north_y", "down_z"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "ue_unit": "cm",
        },
        "site": site,
        "camera_rig": {
            "type": "fixed_forward_rgb",
            "pitch_deg": CAMERA_MOUNT_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
        },
        "agents": {
            n: {
                "role": "fault_dropout" if n == DROPOUT_AGENT else "active_formation",
                "start": initial_diamond[n],
                "pre_fault": pre_fault_diamond[n],
                "terminal": dropout_park if n == DROPOUT_AGENT else triangle_target[n],
            }
            for n in NAMES
        },
        "formations": {
            "initial_diamond_formation": initial_diamond,
            "pre_fault_diamond_cruise": pre_fault_diamond,
            "triangle_3_drone": triangle_target,
        },
        "dropout": {
            "agent": DROPOUT_AGENT,
            "active_after_drop": list(ACTIVE_NAMES),
            "t_drop_s": float(t_drop_s),
            "reconfig_deadline_s": float(reconfig_deadline_s),
            "park_station": dropout_park,
            "physical_behavior": "descend_out_of_active_plane_and_hold",
        },
        "criteria": {
            "start_slot_error_m": 0.85,
            "start_heading_error_deg": 15.0,
            "start_max_speed_mps": 0.35,
            "pre_fault_slot_error_m": 0.90,
            "pre_fault_min_forward_m": 1.50,
            "dropout_min_vertical_exit_m": 2.50,
            "dropout_park_xy_tol_m": 1.50,
            "pre_fault_cruise_speed_mps": 2.5,
            "dropout_trigger_drop_m": 0.5,
            "dropout_settle_grace_s": 5.5,
            "dropout_park_max_speed_mps": 0.40,
            "reconfig_deadline_s": float(reconfig_deadline_s),
            "triangle_min_edge_m": 3.0,
            "triangle_max_edge_m": 12.0,
            "triangle_max_edge_ratio": 1.40,
            "triangle_min_area_m2": 4.5,
            "triangle_max_z_spread_m": 0.85,
            "triangle_alt_tol_m": 1.50,
            "triangle_centroid_shift_max_m": 8.0,
            "triangle_heading_error_deg": 15.0,
            "triangle_max_speed_mps": 0.35,
            "joint_hold_s": float(hold_target_s),
            "max_sample_gap_s": 0.15,
            "min_separation_m": 2.0,
            "downwash_same_layer_z_m": 1.0,
            "downwash_r_dw_m": 1.5,
            "downwash_h_dw_m": 2.5,
        },
    }


def downwash_clearance_pair(p1, p2, criteria):
    """Piecewise rotor downwash + 3D separation clearance check."""
    d3d = math.dist(p1, p2)
    dxy = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
    dz = abs(p1[2] - p2[2])
    d_min = criteria["min_separation_m"]
    z_same = criteria["downwash_same_layer_z_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    if dz < z_same:
        safe = d3d >= d_min
        margin = d3d - d_min
    else:
        dw_ok = (dxy >= r_dw) or (dz >= h_dw)
        safe = (d3d >= d_min) and dw_ok
        margin = min(d3d - d_min, max(dxy - r_dw, dz - h_dw))
    return safe, d3d, dxy, dz, margin


def formation_metrics(task, agents, formation_key, *, names=NAMES, slot_tol=0.55, heading_tol=12.0, speed_tol=0.35):
    """Evaluate permutation-invariant position/heading/speed conformance for `names` against `task['formations'][formation_key]`."""
    slots = task["formations"][formation_key]
    slot_list = list(slots.values())
    site = task["site"]

    best = None
    for perm in itertools.permutations(names):
        per_agent = {}
        pass_cnt = 0
        max_err = 0.0
        sum_sq = 0.0
        max_hdg = 0.0
        max_spd = 0.0
        all_pass = True
        for d, slot in zip(perm, slot_list):
            row = agents[d]
            pos = row["position_world_ned_m"]
            vel = row["velocity_world_ned_mps"]
            spd = math.hypot(*vel)
            yaw = yaw_degrees(row["quaternion_xyzw"])
            tgt = slot["world_ned_m"]
            pos_err = math.dist(pos, tgt)
            hdg_err = abs(wrap(yaw - slot["yaw_deg"]))
            ok = pos_err <= slot_tol and hdg_err <= heading_tol and spd <= speed_tol
            per_agent[d] = {
                "local_m": ned_to_local(site, pos),
                "position_error_m": pos_err,
                "heading_error_deg": hdg_err,
                "speed_mps": spd,
                "pass": ok,
            }
            if ok:
                pass_cnt += 1
            max_err = max(max_err, pos_err)
            sum_sq += pos_err * pos_err
            max_hdg = max(max_hdg, hdg_err)
            max_spd = max(max_spd, spd)
            all_pass &= ok
        rank = (pass_cnt, -max_err, -sum_sq)
        if best is None or rank > best[0]:
            best = (
                rank,
                {
                    "per_agent": per_agent,
                    "max_slot_error_m": max_err,
                    "max_heading_error_deg": max_hdg,
                    "max_speed_mps": max_spd,
                    "pass": all_pass,
                },
            )
    return best[1]


def _derive_initial_diamond_ref(site, agents):
    """Derive t=0 diamond centroid-relative offsets, active AGL, and initial forward coordinate."""
    locs = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}
    cf = sum(locs[n][0] for n in NAMES) / len(NAMES)
    cr = sum(locs[n][1] for n in NAMES) / len(NAMES)
    ca = sum(locs[n][2] for n in NAMES) / len(NAMES)
    offsets = {n: [locs[n][0] - cf, locs[n][1] - cr, locs[n][2] - ca] for n in NAMES}
    # Verify t=0 actually looks like a 4-drone diamond (4 outer vertices around centroid at uniform layer).
    radii = [math.hypot(v[0], v[1]) for v in offsets.values()]
    z_spread = max(abs(v[2]) for v in offsets.values())
    r_mean = sum(radii) / len(radii)
    r_ratio = max(radii) / max(1e-6, min(radii))
    is_diamond = ca >= 10.0 and z_spread <= 0.5 and 2.0 <= r_mean <= 10.0 and r_ratio <= 1.35
    return {
        "is_diamond": is_diamond,
        "offsets_local_m": list(offsets.values()),
        "active_agl_m": ca,
        "start_fwd_m": cf,
        "start_right_m": cr,
    }


def _diamond_rigidity_metrics(task, agents, ref_offsets, ref_agl_m, *, slot_tol=0.85, heading_tol=15.0, speed_tol=0.35):
    """Evaluate permutation-invariant diamond rigidity relative to observed centroid & initial offsets."""
    site = task["site"]
    target_yaw = float(site["heading_deg"])
    locs = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}
    cf = sum(locs[n][0] for n in NAMES) / len(NAMES)
    cr = sum(locs[n][1] for n in NAMES) / len(NAMES)
    ca = sum(locs[n][2] for n in NAMES) / len(NAMES)

    best = None
    for perm in itertools.permutations(NAMES):
        max_err = 0.0
        sum_sq = 0.0
        max_hdg = 0.0
        max_spd = 0.0
        for d, off in zip(perm, ref_offsets):
            tgt = [cf + off[0], cr + off[1], ref_agl_m + off[2]]
            err = math.dist(locs[d], tgt)
            yaw = yaw_degrees(agents[d]["quaternion_xyzw"])
            hdg = abs(wrap(yaw - target_yaw))
            spd = math.hypot(*agents[d]["velocity_world_ned_mps"])
            max_err = max(max_err, err)
            sum_sq += err * err
            max_hdg = max(max_hdg, hdg)
            max_spd = max(max_spd, spd)
        rank = (-max_err, -sum_sq)
        if best is None or rank > best[0]:
            best = (rank, max_err, max_hdg, max_spd)
    _, max_err, max_hdg, max_spd = best
    ok = (
        abs(ca - ref_agl_m) <= 1.2
        and max_err <= slot_tol
        and max_hdg <= heading_tol
        and max_spd <= speed_tol
    )
    return {
        "centroid_local_m": [cf, cr, ca],
        "max_slot_error_m": max_err,
        "max_heading_error_deg": max_hdg,
        "max_speed_mps": max_spd,
        "pass": ok,
    }


def triangle_geometry_metrics(
    task,
    agents,
    active_names,
    *,
    active_agl_m,
    fault_centroid_xy_local,
    start_fwd_m,
):
    """Evaluate centroid-relative symmetric 3-drone triangle geometry facing the temple at active altitude."""
    c = task["criteria"]
    site = task["site"]
    target_yaw = float(site["heading_deg"])
    locs = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in active_names}
    pts = [locs[n] for n in active_names]
    cf = sum(p[0] for p in pts) / 3.0
    cr = sum(p[1] for p in pts) / 3.0
    ca = sum(p[2] for p in pts) / 3.0

    # Pairwise horizontal edges of the 3-drone triangle
    edges = sorted(
        math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
        for i in range(3)
        for j in range(i + 1, 3)
    )
    min_edge, max_edge = edges[0], edges[-1]
    edge_ratio = max_edge / max(1e-6, min_edge)
    # 2D triangle area
    area = 0.5 * abs(
        (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
        - (pts[2][0] - pts[0][0]) * (pts[1][1] - pts[0][1])
    )
    z_spread = max(p[2] for p in pts) - min(p[2] for p in pts)
    alt_err = max(abs(p[2] - active_agl_m) for p in pts)
    centroid_shift = math.hypot(cf - fault_centroid_xy_local[0], cr - fault_centroid_xy_local[1])

    max_hdg = max(abs(wrap(yaw_degrees(agents[n]["quaternion_xyzw"]) - target_yaw)) for n in active_names)
    max_spd = max(math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in active_names)

    ok = (
        min_edge >= c.get("triangle_min_edge_m", 3.0)
        and max_edge <= c.get("triangle_max_edge_m", 12.0)
        and edge_ratio <= c.get("triangle_max_edge_ratio", 1.40)
        and area >= c.get("triangle_min_area_m2", 4.5)
        and z_spread <= c.get("triangle_max_z_spread_m", 0.85)
        and alt_err <= c.get("triangle_alt_tol_m", 1.50)
        and centroid_shift <= c.get("triangle_centroid_shift_max_m", 8.0)
        and cf >= start_fwd_m
        and max_hdg <= c["triangle_heading_error_deg"]
        and max_spd <= c["triangle_max_speed_mps"]
    )
    return {
        "centroid_local_m": [cf, cr, ca],
        "min_edge_m": min_edge,
        "max_edge_m": max_edge,
        "edge_ratio": edge_ratio,
        "area_m2": area,
        "z_spread_m": z_spread,
        "alt_error_m": alt_err,
        "centroid_shift_m": centroid_shift,
        "max_heading_error_deg": max_hdg,
        "max_speed_mps": max_spd,
        "pass": ok,
    }


def _fault_event(record):
    if "fault_event" in record:
        return record["fault_event"]
    return next((event for event in record.get("events", [])
                 if event["type"] in ("fault", "dropout", "dropout_triggered")), None)


def _fault_source(task, frames, event):
    """Use the recorded fault identity and elapsed time, or infer identity for old recordings."""
    first_ns = frames[0]["simulation_timestamp_ns"]
    for frame in frames:
        if event is not None:
            break
        event = _fault_event(frame)
        if event is not None and "t_s" not in event:
            event = dict(event, t_s=(frame["simulation_timestamp_ns"] - first_ns) / 1e9)
    if event is not None:
        return event["agent"], float(event["t_s"]), True

    t_drop = float(task["dropout"]["t_drop_s"])
    before = frames[0]["agents"]
    for frame in frames:
        if (frame["simulation_timestamp_ns"] - first_ns) / 1e9 >= t_drop:
            break
        before = frame["agents"]
    drops = {
        n: frames[-1]["agents"][n]["position_world_ned_m"][2] - before[n]["position_world_ned_m"][2]
        for n in NAMES
    }
    return max(drops, key=drops.get), t_drop, False


def _pre_fault_cruise(task, frames, t_drop, drop_agent, ref, milestones):
    c = task["criteria"]
    first_ns = frames[0]["simulation_timestamp_ns"]
    valid = True
    max_forward = 0.0
    for index, frame in enumerate(frames):
        t = (frame["simulation_timestamp_ns"] - first_ns) / 1e9
        if t >= t_drop:
            break
        agents = frame["agents"]
        m = _diamond_rigidity_metrics(
            task, agents, ref["offsets_local_m"], ref["active_agl_m"],
            slot_tol=c["pre_fault_slot_error_m"], heading_tol=c["start_heading_error_deg"],
            speed_tol=math.inf,
        )
        valid &= m["pass"]
        forward = m["centroid_local_m"][0] - ref["start_fwd_m"]
        max_forward = max(max_forward, forward)
        if valid and m["max_speed_mps"] <= c["pre_fault_cruise_speed_mps"] and forward >= c["pre_fault_min_forward_m"]:
            milestones.setdefault("pre_fault_diamond_cruise", {"frame": index, "t_s": t, "forward_delta_m": forward})
        position = agents[drop_agent]["position_world_ned_m"]
    return valid, max_forward, position, m["centroid_local_m"][:2]


def evaluate(task, frames):
    event = _fault_event(task)
    if isinstance(frames, dict):
        event = _fault_event(frames) or event
        frames = frames["frames"]
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    drop_agent, t_drop, event_grounded = _fault_source(task, frames, event)
    if drop_agent not in NAMES or t_drop <= 0:
        return {"success": False, "reason": "invalid_fault_event", "event_grounded": event_grounded}
    score = _DropoutScore(task, frames, drop_agent, t_drop, event_grounded)
    for index, frame in enumerate(frames):
        score.observe(index, frame)
    return score.result()


class _DropoutScore:
    def __init__(self, task, frames, drop_agent, t_drop, event_grounded):
        self.task = task
        self.frames = frames
        self.drop_agent = drop_agent
        self.t_drop = t_drop
        self.event_grounded = event_grounded
        c = self.task["criteria"]
        self.site = self.task["site"]
        self.active_names = tuple(n for n in NAMES if n != self.drop_agent)

        ref0 = _derive_initial_diamond_ref(self.site, self.frames[0]["agents"])
        self.active_agl_0 = ref0["active_agl_m"]
        self.start_fwd_0 = ref0["start_fwd_m"]
        self.first_ns = self.frames[0]["simulation_timestamp_ns"]
        self.prev_ns = self.first_ns
        self.timestamps_ok = True
        self.closest_3d = math.inf
        self.closest_failed_3d = math.inf
        self.min_dw_margin = math.inf
        self.downwash_safe = True
        self.collisions = set()
        self.path_length = dict.fromkeys(NAMES, 0.0)
        self.last_pos = {}

        self.milestones = {}
        self.hold_since_s = None
        self.best_hold_s = 0.0
        self.dropout_exited_plane = False
        self.dropout_park_ok = True
        m0 = _diamond_rigidity_metrics(
            self.task, self.frames[0]["agents"], ref0["offsets_local_m"], self.active_agl_0,
            slot_tol=c["start_slot_error_m"], heading_tol=c["start_heading_error_deg"],
            speed_tol=c["start_max_speed_mps"],
        )
        if ref0["is_diamond"] and m0["pass"]:
            self.milestones["initial_diamond_formation"] = {"frame": 0, "t_s": 0.0, "active_agl_m": self.active_agl_0}
        self.pre_fault_ok, self.pre_fault_max_fwd, self.baseline, self.fault_centroid_xy_local = _pre_fault_cruise(
            self.task, self.frames, self.t_drop, self.drop_agent, ref0, self.milestones
        )
        self.min_exit = c["dropout_min_vertical_exit_m"]

    def observe(self, index, frame):
        c = self.task["criteria"]
        stamp = frame["simulation_timestamp_ns"]
        t = (stamp - self.first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Frame {index}: expected {NAMES}, got {sorted(agents)}")

        gap = (stamp - self.prev_ns) / 1e9
        self.timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap <= c["max_sample_gap_s"])
        self.prev_ns = stamp

        points = {}
        for n in NAMES:
            row = agents[n]
            if type(row["collision"]) is not bool:
                raise ValueError(f"Frame {index} {n}: missing boolean collision")
            if row["collision"]:
                self.collisions.add(n)
            p = row["position_world_ned_m"]
            if n in self.last_pos:
                self.path_length[n] += math.dist(self.last_pos[n], p)
            self.last_pos[n] = p
            points[n] = p
            self.timestamps_ok &= row["camera"]["simulation_timestamp_ns"] == stamp

        for i, a in enumerate(NAMES):
            for b in NAMES[i + 1:]:
                safe, d3d, _, _, margin = downwash_clearance_pair(points[a], points[b], c)
                self.closest_3d = min(self.closest_3d, d3d)
                self.min_dw_margin = min(self.min_dw_margin, margin)
                self.downwash_safe &= safe
                if t >= self.t_drop and self.drop_agent in (a, b):
                    self.closest_failed_3d = min(self.closest_failed_3d, d3d)

        if t >= self.t_drop:
            park_ref_xy = self.baseline[:2]
            d_local = ned_to_local(self.site, points[self.drop_agent])
            d_spd = math.hypot(*agents[self.drop_agent]["velocity_world_ned_mps"])
            d_xy_err = math.hypot(points[self.drop_agent][0] - park_ref_xy[0], points[self.drop_agent][1] - park_ref_xy[1])
            # Require both a new descent and clearance below the original active layer.
            vert_exit = min(points[self.drop_agent][2] - self.baseline[2], self.active_agl_0 - d_local[2])
            if t == self.t_drop and vert_exit >= c["dropout_trigger_drop_m"]:
                self.pre_fault_ok = False

            if "pre_fault_diamond_cruise" in self.milestones and "dropout_triggered" not in self.milestones:
                if self.pre_fault_ok and t > self.t_drop and vert_exit >= c["dropout_trigger_drop_m"]:
                    self.milestones["dropout_triggered"] = {"frame": index, "t_s": self.t_drop, "observed_exit_t_s": t}

            if self.pre_fault_ok and t > self.t_drop and vert_exit >= self.min_exit:
                self.dropout_exited_plane = True
            elif self.dropout_exited_plane:
                self.dropout_park_ok = False

            if d_xy_err > c["dropout_park_xy_tol_m"]:
                self.dropout_park_ok = False
            if t >= self.t_drop + c["dropout_settle_grace_s"]:
                if vert_exit < self.min_exit or d_spd > c["dropout_park_max_speed_mps"]:
                    self.dropout_park_ok = False

            # Milestones 3 & 4: centroid-relative 3-drone symmetric Triangle reconfiguration & steady hold
            tri = triangle_geometry_metrics(
                self.task,
                agents,
                self.active_names,
                active_agl_m=self.active_agl_0,
                fault_centroid_xy_local=self.fault_centroid_xy_local,
                start_fwd_m=self.start_fwd_0,
            )
            if "dropout_triggered" in self.milestones and "triangle_reconfig_converged" not in self.milestones:
                if tri["pass"] and self.dropout_exited_plane:
                    self.milestones["triangle_reconfig_converged"] = {
                        "frame": index,
                        "t_s": t,
                        "reconfig_latency_s": t - self.t_drop,
                        "edge_ratio": tri["edge_ratio"],
                        "area_m2": tri["area_m2"],
                    }

            if "triangle_reconfig_converged" in self.milestones and tri["pass"] and self.dropout_exited_plane:
                if self.hold_since_s is None:
                    self.hold_since_s = t
                cur_hold = t - self.hold_since_s
                self.best_hold_s = max(self.best_hold_s, cur_hold)
                if cur_hold >= c["joint_hold_s"] and "triangle_steady_hold" not in self.milestones:
                    self.milestones["triangle_steady_hold"] = {"frame": index, "t_s": self.hold_since_s}
            else:
                self.hold_since_s = None

    def result(self):
        c = self.task["criteria"]
        final_agents = self.frames[-1]["agents"]
        final_tri = triangle_geometry_metrics(
            self.task,
            final_agents,
            self.active_names,
            active_agl_m=self.active_agl_0,
            fault_centroid_xy_local=self.fault_centroid_xy_local,
            start_fwd_m=self.start_fwd_0,
        )
        final_drop_local = ned_to_local(self.site, final_agents[self.drop_agent]["position_world_ned_m"])
        park_ref_xy = self.baseline[:2]
        final_drop_xy_err = math.hypot(
            final_agents[self.drop_agent]["position_world_ned_m"][0] - park_ref_xy[0],
            final_agents[self.drop_agent]["position_world_ned_m"][1] - park_ref_xy[1],
        )

        reconfig_latency_s = (
            self.milestones["triangle_reconfig_converged"]["reconfig_latency_s"]
            if "triangle_reconfig_converged" in self.milestones
            else None
        )
        ordered_ok = tuple(self.milestones) == MILESTONE_ORDER

        checks = {
            "pre_fault_diamond_maintained": self.pre_fault_ok,
            "timestamps_ok": self.timestamps_ok,
            "ordered_milestones": ordered_ok,
            "dropout_exited_active_plane": self.dropout_exited_plane and self.dropout_park_ok,
            "reconfig_within_deadline": (
                reconfig_latency_s is not None and reconfig_latency_s <= c["reconfig_deadline_s"]
            ),
            "triangle_hold_duration": self.best_hold_s >= c["joint_hold_s"],
            "final_triangle_pass": final_tri["pass"],
            "min_separation_ok": self.closest_3d >= c["min_separation_m"],
            "downwash_safe": self.downwash_safe,
            "zero_collisions": not self.collisions,
        }
        success = all(checks.values())
        duration_s = (self.frames[-1]["simulation_timestamp_ns"] - self.first_ns) / 1e9

        return {
            "success": success,
            "task_id": TASK_ID,
            "frames": len(self.frames),
            "duration_s": duration_s,
            "event_grounded": self.event_grounded,
            "inferred_dropout_agent": self.drop_agent,
            "t_drop_s": self.t_drop,
            "reconfig_deadline_s": c["reconfig_deadline_s"],
            "reconfig_latency_s": reconfig_latency_s,
            "joint_hold_s": self.best_hold_s,
            "pre_fault_max_forward_m": self.pre_fault_max_fwd,
            "min_separation_m": self.closest_3d,
            "min_separation_from_failed_m": self.closest_failed_3d if self.closest_failed_3d < math.inf else None,
            "min_downwash_margin_m": self.min_dw_margin,
            "final_triangle_edge_ratio": final_tri["edge_ratio"],
            "final_triangle_min_edge_m": final_tri["min_edge_m"],
            "final_triangle_area_m2": final_tri["area_m2"],
            "final_triangle_max_heading_error_deg": final_tri["max_heading_error_deg"],
            "final_triangle_max_speed_mps": final_tri["max_speed_mps"],
            "final_dropout_agl_m": final_drop_local[2],
            "final_dropout_xy_error_m": final_drop_xy_err,
            "collisions": sorted(self.collisions),
            "path_length_m": self.path_length,
            "milestones_reached": list(self.milestones),
            "milestones": self.milestones,
            "checks": checks,
        }


def score_run(directory):
    directory = Path(directory)
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    frames = [
        json.loads(line)
        for line in (directory / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return evaluate(task, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_def = sub.add_parser("define", help="Write task definition JSON")
    p_def.add_argument("output", type=Path)
    p_score = sub.add_parser("score", help="Score a recorded run directory")
    p_score.add_argument("directory", type=Path)
    args = parser.parse_args()

    if args.cmd == "define":
        write_json(args.output, make_task())
        print(f"Wrote {args.output}")
    else:
        res = score_run(args.directory)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        raise SystemExit(0 if res["success"] else 1)


if __name__ == "__main__":
    main()
