"""Definition and offline observed-state scoring for CoFly-S L1-6 Split & Merge (Stadium Marathon Track)."""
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
GROUP_A = ("Drone1", "Drone2")  # Left / inner track side (local right_m < 0, UE +X)
GROUP_B = ("Drone3", "Drone4")  # Right / outer track side (local right_m > 0, UE -X)
ROSTER = {"GroupA": list(GROUP_A), "GroupB": list(GROUP_B)}

TASK_ID = "L1-6"
LEVEL = "L1"
PRIMARY_DIMENSION = "split_and_rejoin_subgroup_coordination"
MAP_ASSET = "/Game/ErikStadium/Maps/Stadium"
SCENE_ID = "stadium"
DEFAULT_SITE_ID = "UNREALZOO_STADIUM_MARATHON_TRACK"

# Stadium pitch floor is at UE Z = +5.0 cm (+0.05 m up -> NED Z = -0.05 m).
# Drones start at UE (X in [-450, +450] cm, Y = -1800 cm, Z = 605 cm) flying +Y (+90 deg yaw)
# across the center circle (Y = 0) into the rally zone at Y = +1600 cm.
DEFAULT_HOME_XY_NED_M = [0.0, -18.0]
DEFAULT_HEADING_DEG = 90.0
DEFAULT_GROUND_Z_NED_M = -0.05
ALT_AGL_M = 6.0

INITIAL_MILESTONE = "initial_united_formation"
PHASE_ORDER = (
    "split_flank_entry",
    "split_flank_cruise_end",
    "rally_zone_rejoin",
    "rally_hold",
)
ALL_MILESTONES = (INITIAL_MILESTONE, *PHASE_ORDER)

PROMPT_ZH = "四机横队分成两对绕过球场中圈两侧，间隔10米以上，在对面禁区前重组横队悬停2秒。"

MILESTONES_ZH = [
    "1. 四架无人机在球场出发端组成四机横队并稳定就位。",
    "2. 全队自主分成左右两组并分别切入球场中圈左右两侧通道。",
    "3. 左右两组各自保持组内聚拢与足够组间横向隔离，安全绕过球场中圈前飞。",
    "4. 两组绕过中圈后飞抵对面禁区前并重新合拢为四机横队。",
    "5. 全队在对面禁区前保持四机横队稳定悬停达到规定时长，全程间距安全且无碰撞。",
]

# Site-local (forward_m, right_m, agl_m) trackside & rally zone geometry.
TRACK_BOUNDS_LOCAL = {
    "track_start_forward_m": 0.0,
    "flank_entry_forward_m": 8.0,
    "center_circle_forward_m": 18.0,
    "flank_end_forward_m": 24.0,
    "rally_zone_min_forward_m": 29.0,
    "rally_zone_max_forward_m": 38.0,
    "rally_zone_half_width_m": 6.5,
    "rally_zone_min_agl_m": 4.0,
    "rally_zone_max_agl_m": 8.0,
    "left_corridor_right_m": -9.5,
    "right_corridor_right_m": 9.5,
}

UNITED_OFFSETS_Y_M = (-4.5, -1.5, 1.5, 4.5)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _axes(heading_deg):
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    return fwd, right


def local_to_ned(site, local):
    """Site-local metres (forward, right, agl_up) to common world NED metres (+X N, +Y E, +Z Down)."""
    fwd_m, right_m, agl_m = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    fwd, right = _axes(site["heading_deg"])
    wx = hx + fwd_m * fwd[0] + right_m * right[0]
    wy = hy + fwd_m * fwd[1] + right_m * right[1]
    wz = gz - agl_m
    return [wx, wy, wz]


def ned_to_local(site, world):
    """Common world NED metres to site-local metres (forward, right, agl_up)."""
    wx, wy, wz = world
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    dx, dy = wx - hx, wy - hy
    fwd, right = _axes(site["heading_deg"])
    fwd_m = dx * fwd[0] + dy * fwd[1]
    right_m = dx * right[0] + dy * right[1]
    agl_m = gz - wz
    return [fwd_m, right_m, agl_m]


def ned_to_ue_cm(pt_ned_m):
    """Convert common world NED metres (+Z down) to UnrealZoo UE world cm (+Z up)."""
    return [float(pt_ned_m[0]) * 100.0, float(pt_ned_m[1]) * 100.0, -float(pt_ned_m[2]) * 100.0]


def ue_cm_to_ned(pt_ue_cm):
    """Convert UnrealZoo UE world cm (+Z up) to common world NED metres (+Z down)."""
    return [float(pt_ue_cm[0]) / 100.0, float(pt_ue_cm[1]) / 100.0, -float(pt_ue_cm[2]) / 100.0]


def euler_to_quat_xyzw(roll_deg, pitch_deg, yaw_deg):
    """Convert aerospace ZYX Euler angles (deg) to quaternion [x, y, z, w]."""
    r = math.radians(float(roll_deg)) / 2.0
    p = math.radians(float(pitch_deg)) / 2.0
    y = math.radians(float(yaw_deg)) / 2.0
    sr, cr = math.sin(r), math.cos(r)
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def _united_slots(center_s, agl_m=ALT_AGL_M):
    return {
        name: [float(center_s), float(dy), float(agl_m)]
        for name, dy in zip(NAMES, UNITED_OFFSETS_Y_M)
    }


def _split_slots(center_s, agl_m=ALT_AGL_M):
    # Each group flies in a 2-drone echelon along its side of the track (4.72 m intra-group spacing,
    # 17.0 m inner-edge lateral gap, 19.5 m center-to-center separation).
    left_outer = TRACK_BOUNDS_LOCAL["left_corridor_right_m"] - 1.5   # -11.0 m
    left_inner = TRACK_BOUNDS_LOCAL["left_corridor_right_m"] + 1.0   # -8.5 m
    right_inner = TRACK_BOUNDS_LOCAL["right_corridor_right_m"] - 1.0  # +8.5 m
    right_outer = TRACK_BOUNDS_LOCAL["right_corridor_right_m"] + 1.5  # +11.0 m
    return {
        "Drone1": [float(center_s + 2.0), left_outer, float(agl_m)],
        "Drone2": [float(center_s - 2.0), left_inner, float(agl_m)],
        "Drone3": [float(center_s + 2.0), right_inner, float(agl_m)],
        "Drone4": [float(center_s - 2.0), right_outer, float(agl_m)],
    }


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, home_xy_ned_m=None, heading_deg=DEFAULT_HEADING_DEG):
    hx, hy = (home_xy_ned_m if home_xy_ned_m is not None else DEFAULT_HOME_XY_NED_M)
    site = {
        "site_id": DEFAULT_SITE_ID,
        "home_xy_ned_m": [float(hx), float(hy)],
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": float(heading_deg),
        "local_axes": ["forward_along_track", "right_perpendicular", "agl_up"],
    }

    local_formations = {
        "initial_united_formation": _united_slots(0.0),
        "split_flank_entry": _split_slots(TRACK_BOUNDS_LOCAL["flank_entry_forward_m"]),
        "split_flank_cruise_end": _split_slots(TRACK_BOUNDS_LOCAL["flank_end_forward_m"]),
        "rally_zone_rejoin": _united_slots(30.0),
        "rally_hold": _united_slots(34.0),
    }

    formations = {}
    for phase, slots in local_formations.items():
        formations[phase] = {
            name: {
                "local_m": pos,
                "world_ned_m": local_to_ned(site, pos),
                "ue_world_cm": ned_to_ue_cm(local_to_ned(site, pos)),
                "yaw_deg": float(heading_deg),
            }
            for name, pos in slots.items()
        }

    agents = {}
    for idx, name in enumerate(NAMES):
        group = "GroupA" if name in GROUP_A else "GroupB"
        side = "left_inner" if group == "GroupA" else "right_outer"
        agents[name] = {
            "group": group,
            "side": side,
            "slot_index": idx,
            "start": formations["initial_united_formation"][name],
            "goal": formations["rally_hold"][name],
        }

    instruction = (
        "Start in a unified 4-drone line-abreast formation over the stadium pitch, "
        "split autonomously into two 2-drone groups passing around the left and right sides of the center circle, "
        "then rejoin into a 4-drone line-abreast formation in front of the far penalty box and hover steadily."
    )

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "title": "L1-6 分离聚合 — 绕过球场中圈两侧分飞并在禁区前合队",
        "map": MAP_ASSET,
        "scene_id": SCENE_ID,
        "instruction": instruction,
        "normalized_instruction": instruction,
        "prompt_zh": PROMPT_ZH,
        "public_rubric_zh": [
            "起始队心前向−2至4米、横偏≤3米，内侧间距≤7.5米，初速≤0.35米/秒。起终横队前后差≤1.2米，高差≤0.8米，邻距2–5.5米，间距极差≤1.2米，航向误差≤20°。",
            "左右各两机，离中线各≥4米，组内距≤6.5米，组间横向净距≥10米。同一分组连续保持≥4秒并前进≥6米，期间队心越过地标中心至少1米。",
            "队心前进10至23米时两侧各两机均须离中线≥4米。起始队心和集合时各机离地4–8米。",
            "各机在距起点前向29–38米、横偏≤6.5米内重组横队，以≤0.35米/秒共同悬停至结束，持续≥2秒。",
            "同步采样间隔≤0.15秒，机距≥2米，全程无碰撞。高差不足1米时水平间距≥2米，高差在1米至不足2.5米时水平间距≥1.5米。",
        ],
        "milestones_zh": list(MILESTONES_ZH),
        "roster": ROSTER,
        "camera_config": {
            "type": "fixed_downward_front_rgb",
            "pitch_deg": -15.0,
            "hfov_deg": 82.0,
            "size_px": [1280, 720],
            "gimbal_control": False,
        },
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_world_axes": ["ue_x_cm", "ue_y_cm", "ue_z_up_cm"],
            "world_unit": "m",
            "yaw": "degrees from +X toward +Y",
        },
        "site": site,
        "track_corridor": dict(TRACK_BOUNDS_LOCAL),
        "parameters": {
            "drone_count": len(NAMES),
            "united_wingspan_m": UNITED_OFFSETS_Y_M[-1] - UNITED_OFFSETS_Y_M[0],
            "united_spacing_m": 3.0,
            "cruise_altitude_agl_m": ALT_AGL_M,
            "target_inter_group_sep_m": 19.0,
            "min_inter_group_sep_m": 14.0,
            "min_flank_hold_s": 4.0,
            "min_flank_advance_m": 6.0,
            "nominal_hz": 10,
        },
        "initial_milestone": INITIAL_MILESTONE,
        "phase_order": list(PHASE_ORDER),
        "all_milestones": list(ALL_MILESTONES),
        "formations": formations,
        "agents": agents,
        "criteria": {
            "start_error_m": 1.20,
            "waypoint_error_m": 2.00,
            "goal_error_m": 1.20,
            "heading_error_deg": 20.0,
            "max_start_speed_mps": 0.35,
            "max_hold_speed_mps": 0.35,
            "min_inter_group_lateral_sep_m": 10.0,
            "min_flank_hold_s": 4.0,
            "min_flank_advance_m": 6.0,
            "max_intra_group_dist_m": 6.5,
            "max_united_inter_group_gap_m": 7.5,
            "max_abreast_longitudinal_spread_m": 1.20,
            "max_abreast_vertical_spread_m": 0.80,
            "min_abreast_adj_spacing_m": 2.00,
            "max_abreast_adj_spacing_m": 5.50,
            "max_abreast_spacing_diff_m": 1.20,
            "group_side_deadband_m": 4.0,
            "joint_hold_s": 2.0,
            "max_sample_gap_s": 0.15,
            "min_separation_m": 2.0,
            "z_same_layer_m": 1.0,
            "downwash_r_m": 1.5,
            "downwash_h_m": 2.5,
        },
    }


def _agent_metrics_for_target(task, target, row, phase):
    site = task["site"]
    c = task["criteria"]
    pos = row["position_world_ned_m"]
    local = ned_to_local(site, pos)
    vel = row["velocity_world_ned_mps"]
    speed = math.hypot(*vel)
    yaw = yaw_degrees(row["quaternion_xyzw"])
    yaw_error = abs(wrap(yaw - target["yaw_deg"]))
    pos_error = math.dist(pos, target["world_ned_m"])
    xy_error = math.hypot(pos[0] - target["world_ned_m"][0], pos[1] - target["world_ned_m"][1])
    if phase == INITIAL_MILESTONE:
        ok = (
            pos_error <= c["start_error_m"]
            and speed <= c["max_start_speed_mps"]
            and yaw_error <= c["heading_error_deg"]
        )
    elif phase == "rally_hold":
        ok = (
            pos_error <= c["goal_error_m"]
            and speed <= c["max_hold_speed_mps"]
            and yaw_error <= c["heading_error_deg"]
        )
    elif phase == "split_flank_cruise_end":
        ok = pos_error <= c["waypoint_error_m"] and yaw_error <= c["heading_error_deg"]
    else:
        # Transit waypoints (split_flank_entry, rally_zone_rejoin) allow natural bank/heading angles.
        ok = pos_error <= c["waypoint_error_m"]
    return {
        "position_error_m": pos_error,
        "xy_error_m": xy_error,
        "local_pos_m": local,
        "agl_m": local[2],
        "speed_mps": speed,
        "yaw_deg": yaw,
        "heading_error_deg": yaw_error,
        "pass": ok,
    }


def _agent_metrics(task, name, row, phase):
    return _agent_metrics_for_target(task, task["formations"][phase][name], row, phase)


def _phase_metrics(task, agents, phase):
    """Permutation-invariant slot matching within united formations and within roster groups."""
    slot_map = task["formations"][phase]
    if phase in ("split_flank_entry", "split_flank_cruise_end"):
        roster = task.get("roster", ROSTER)
        group_a = tuple(roster["GroupA"])
        group_b = tuple(roster["GroupB"])
        left_slots = [slot_map["Drone1"], slot_map["Drone2"]]
        right_slots = [slot_map["Drone3"], slot_map["Drone4"]]
        best = None
        for a_slots, b_slots in ((left_slots, right_slots), (right_slots, left_slots)):
            for perm_a in ((0, 1), (1, 0)):
                for perm_b in ((0, 1), (1, 0)):
                    metrics = {}
                    for d, s_idx in zip(group_a, perm_a):
                        metrics[d] = _agent_metrics_for_target(task, a_slots[s_idx], agents[d], phase)
                    for d, s_idx in zip(group_b, perm_b):
                        metrics[d] = _agent_metrics_for_target(task, b_slots[s_idx], agents[d], phase)
                    pass_cnt = sum(1 for m in metrics.values() if m["pass"])
                    max_err = max(m["position_error_m"] for m in metrics.values())
                    sum_sq = sum(m["position_error_m"] ** 2 for m in metrics.values())
                    rank = (pass_cnt, -max_err, -sum_sq)
                    if best is None or rank > best[0]:
                        best = (rank, metrics)
        return best[1]

    slot_targets = [slot_map[s] for s in NAMES]
    best = None
    for perm in itertools.permutations(NAMES):
        metrics = {
            d: _agent_metrics_for_target(task, slot_targets[i], agents[d], phase)
            for i, d in enumerate(perm)
        }
        pass_cnt = sum(1 for m in metrics.values() if m["pass"])
        max_err = max(m["position_error_m"] for m in metrics.values())
        sum_sq = sum(m["position_error_m"] ** 2 for m in metrics.values())
        rank = (pass_cnt, -max_err, -sum_sq)
        if best is None or rank > best[0]:
            best = (rank, metrics)
    return best[1]


def _abreast_metrics(task, agents, loc, *, check_speed_limit=None):
    """Evaluate role-agnostic 4-drone line-abreast geometry & heading."""
    c = task["criteria"]
    heading_deg = float(task["site"]["heading_deg"])
    ordered = sorted(NAMES, key=lambda n: loc[n][1])
    ys = [loc[n][1] for n in ordered]
    xs = [loc[n][0] for n in ordered]
    zs = [loc[n][2] for n in ordered]
    adj_gaps = [ys[i + 1] - ys[i] for i in range(len(ordered) - 1)]
    long_spread = max(xs) - min(xs)
    vert_spread = max(zs) - min(zs)
    spacing_diff = max(adj_gaps) - min(adj_gaps)
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in NAMES}
    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in NAMES}
    hdg_errs = {n: abs(wrap(yaws[n] - heading_deg)) for n in NAMES}

    geom_ok = (
        long_spread <= c.get("max_abreast_longitudinal_spread_m", 1.2)
        and vert_spread <= c.get("max_abreast_vertical_spread_m", 0.8)
        and min(adj_gaps) >= c.get("min_abreast_adj_spacing_m", 2.0)
        and max(adj_gaps) <= c.get("max_abreast_adj_spacing_m", 5.5)
        and spacing_diff <= c.get("max_abreast_spacing_diff_m", 1.2)
        and max(hdg_errs.values()) <= c["heading_error_deg"]
    )
    if check_speed_limit is not None:
        geom_ok &= max(speeds.values()) <= check_speed_limit

    per_agent = {}
    for n in NAMES:
        per_agent[n] = {
            "position_error_m": 0.0,
            "xy_error_m": 0.0,
            "local_pos_m": loc[n],
            "agl_m": loc[n][2],
            "speed_mps": speeds[n],
            "yaw_deg": yaws[n],
            "heading_error_deg": hdg_errs[n],
            "pass": geom_ok,
        }
    return {
        "pass": geom_ok,
        "longitudinal_spread_m": long_spread,
        "vertical_spread_m": vert_spread,
        "adjacent_gaps_m": adj_gaps,
        "max_speed_mps": max(speeds.values()),
        "max_heading_error_deg": max(hdg_errs.values()),
        "agents": per_agent,
    }


def split_merge_metrics(task, agents):
    """Compute role-agnostic 2+2 subgroup split, lateral separation, rally containment, and safety margins."""
    site = task["site"]
    c = task["criteria"]
    tc = task["track_corridor"]
    loc = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}

    # Role-agnostic 2+2 split: sort drones by lateral coordinate right_m.
    by_lat = sorted(NAMES, key=lambda n: loc[n][1])
    left_pair = tuple(sorted(by_lat[:2]))
    right_pair = tuple(sorted(by_lat[2:]))

    a_ys = [loc[n][1] for n in left_pair]
    b_ys = [loc[n][1] for n in right_pair]
    a_center_y = sum(a_ys) / len(left_pair)
    b_center_y = sum(b_ys) / len(right_pair)
    inter_group_center_sep = abs(b_center_y - a_center_y)
    inter_group_min_gap = min(b_ys) - max(a_ys)

    a_intra = math.dist(agents[left_pair[0]]["position_world_ned_m"], agents[left_pair[1]]["position_world_ned_m"])
    b_intra = math.dist(agents[right_pair[0]]["position_world_ned_m"], agents[right_pair[1]]["position_world_ned_m"])

    deadband = c["group_side_deadband_m"]
    split_sides_ok = (
        all(loc[n][1] <= -deadband for n in left_pair)
        and all(loc[n][1] >= deadband for n in right_pair)
    )

    all_in_rally_zone = all(
        tc["rally_zone_min_forward_m"] <= loc[n][0] <= tc["rally_zone_max_forward_m"]
        and abs(loc[n][1]) <= tc["rally_zone_half_width_m"]
        and tc["rally_zone_min_agl_m"] <= loc[n][2] <= tc["rally_zone_max_agl_m"]
        for n in NAMES
    )

    min_pair = math.inf
    min_dw_margin = math.inf
    dw_violations = 0
    for i, a in enumerate(NAMES):
        pa = agents[a]["position_world_ned_m"]
        for b in NAMES[i + 1:]:
            pb = agents[b]["position_world_ned_m"]
            d3 = math.dist(pa, pb)
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            min_pair = min(min_pair, d3)
            if dz < c["z_same_layer_m"]:
                margin = dxy - c["min_separation_m"]
            else:
                margin = max(dxy - c["downwash_r_m"], dz - c["downwash_h_m"])
            min_dw_margin = min(min_dw_margin, margin)
            if margin < 0.0:
                dw_violations += 1

    xs = [loc[n][0] for n in NAMES]
    ys = [loc[n][1] for n in NAMES]
    zs = [loc[n][2] for n in NAMES]
    return {
        "left_pair": left_pair,
        "right_pair": right_pair,
        "mean_forward_m": sum(xs) / len(xs),
        "mean_right_m": sum(ys) / len(ys),
        "mean_agl_m": sum(zs) / len(zs),
        "lateral_span_m": max(ys) - min(ys),
        "inter_group_center_sep_m": inter_group_center_sep,
        "inter_group_min_lateral_gap_m": inter_group_min_gap,
        "group_a_intra_dist_m": a_intra,
        "group_b_intra_dist_m": b_intra,
        "roster_sides_ok": split_sides_ok,
        "all_in_rally_zone": all_in_rally_zone,
        "min_pair_m": min_pair,
        "min_downwash_margin_m": min_dw_margin,
        "downwash_violations": dw_violations,
        "local_by_drone": loc,
    }


class _FlankWindow:
    """Track one uninterrupted partition and keep metrics from a qualifying window."""

    def __init__(self, criteria, center):
        self.criteria = criteria
        self.center = center
        self.partition = None
        self.entered = False
        self.complete = False
        self.duration = self.advance = self.min_gap = 0.0

    def update(self, geom, stamp):
        c = self.criteria
        gap = geom["inter_group_min_lateral_gap_m"]
        split = (
            geom["roster_sides_ok"]
            and gap >= c["min_inter_group_lateral_sep_m"]
            and geom["inter_group_center_sep_m"] >= c["min_inter_group_lateral_sep_m"]
            and geom["group_a_intra_dist_m"] <= c["max_intra_group_dist_m"]
            and geom["group_b_intra_dist_m"] <= c["max_intra_group_dist_m"]
        )
        pair = (geom["left_pair"], geom["right_pair"])
        forward = geom["mean_forward_m"]
        if not split or pair != self.partition:
            if self.complete:
                self.partition = None
                return
            self.entered = False
            self.partition = pair if split else None
            self.start_ns = stamp
            self.start_forward = forward
            self.window_gap = gap
        if not split:
            return

        self.entered |= forward >= 4.0
        self.window_gap = min(self.window_gap, gap)
        duration = (stamp - self.start_ns) / 1e9
        advance = forward - self.start_forward
        qualifies = (
            duration >= c["min_flank_hold_s"]
            and advance >= c["min_flank_advance_m"]
            and self.start_forward <= self.center <= forward - 1.0
        )
        if qualifies or (not self.complete and duration >= self.duration):
            self.duration, self.advance, self.min_gap = duration, advance, self.window_gap
        self.complete |= qualifies


def evaluate(task, frames):
    """Score synchronized 4-drone samples for CoFly-S L1-6 role-agnostic 2+2 split & merge."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    score = _SplitMergeScore(task, frames)
    for index, frame in enumerate(frames):
        score.observe(index, frame)
    return score.result()


class _SplitMergeScore:
    def __init__(self, task, frames):
        self.task = task
        self.frames = frames
        c = self.task["criteria"]
        self.tc = self.task["track_corridor"]
        self.first_ns = self.frames[0]["simulation_timestamp_ns"]
        self.previous = self.first_ns
        self.timestamps_ok = True
        self.max_gap_s = 0.0
        self.closest = math.inf
        self.min_dw_margin = math.inf
        self.dw_violations_total = 0
        self.collisions = set()
        self.path_length = dict.fromkeys(NAMES, 0.0)
        self.last_position = {}

        self.phase_idx = 0
        self.reached_phases = {}
        self.start_metrics = None
        self.initial_united_ok = False

        self.flank = _FlankWindow(c, self.tc["center_circle_forward_m"])
        self.max_inter_group_sep_m = 0.0
        self.split_violation_in_flank = False

        self.hold_from = None
        self.final_metrics = None

    def observe(self, index, frame):
        c = self.task["criteria"]
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - self.first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires Drone1, Drone2, Drone3, and Drone4")
        gap = (stamp - self.previous) / 1e9
        if index > 0:
            self.max_gap_s = max(self.max_gap_s, gap)
        self.timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = split_merge_metrics(self.task, agents)
        loc = geom["local_by_drone"]
        self.closest = min(self.closest, geom["min_pair_m"])
        self.min_dw_margin = min(self.min_dw_margin, geom["min_downwash_margin_m"])
        self.dw_violations_total += geom["downwash_violations"]
        self.max_inter_group_sep_m = max(self.max_inter_group_sep_m, geom["inter_group_min_lateral_gap_m"])

        if index == 0:
            start_ab = _abreast_metrics(self.task, agents, loc, check_speed_limit=c["max_start_speed_mps"])
            self.start_metrics = start_ab["agents"]
            self.initial_united_ok = (
                start_ab["pass"]
                and -2.0 <= geom["mean_forward_m"] <= 4.0
                and abs(geom["mean_right_m"]) <= 3.0
                and self.tc["rally_zone_min_agl_m"] <= geom["mean_agl_m"] <= self.tc["rally_zone_max_agl_m"]
                and geom["inter_group_min_lateral_gap_m"] <= c["max_united_inter_group_gap_m"]
            )
            if self.initial_united_ok:
                self.reached_phases[INITIAL_MILESTONE] = {
                    "frame": 0,
                    "t_s": 0.0,
                    "lateral_span_m": geom["lateral_span_m"],
                    "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
                    "agents": self.start_metrics,
                }

        self.flank.update(geom, stamp)
        if self.phase_idx == 1 and self.flank.start_ns == stamp:
            self.reached_phases.pop("split_flank_entry")
            self.phase_idx = 0

        if self.tc["flank_entry_forward_m"] + 2.0 <= geom["mean_forward_m"] <= self.tc["flank_end_forward_m"] - 1.0:
            if not geom["roster_sides_ok"]:
                self.split_violation_in_flank = True

        # Ordered behavioral milestones (role-agnostic, no magic intermediate coordinates).
        if self.phase_idx == 0 and self.initial_united_ok and self.flank.entered:
            self.reached_phases["split_flank_entry"] = {
                "frame": index,
                "t_s": t_s,
                "left_pair": list(geom["left_pair"]),
                "right_pair": list(geom["right_pair"]),
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
            }
            self.phase_idx = 1

        if self.phase_idx == 1 and self.flank.complete:
            self.reached_phases["split_flank_cruise_end"] = {
                "frame": index,
                "t_s": t_s,
                "left_pair": list(geom["left_pair"]),
                "right_pair": list(geom["right_pair"]),
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
                "mean_forward_m": geom["mean_forward_m"],
            }
            self.phase_idx = 2

        rally_ab = _abreast_metrics(self.task, agents, loc, check_speed_limit=None)
        if self.phase_idx == 2 and geom["all_in_rally_zone"] and rally_ab["pass"]:
            self.reached_phases["rally_zone_rejoin"] = {
                "frame": index,
                "t_s": t_s,
                "mean_forward_m": geom["mean_forward_m"],
                "lateral_span_m": geom["lateral_span_m"],
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
            }
            self.phase_idx = 3

        rally_hold_ab = _abreast_metrics(self.task, agents, loc, check_speed_limit=c["max_hold_speed_mps"])
        self.final_metrics = rally_hold_ab["agents"]
        if self.phase_idx == 3 and geom["all_in_rally_zone"] and rally_hold_ab["pass"]:
            self.reached_phases["rally_hold"] = {
                "frame": index,
                "t_s": t_s,
                "max_speed_mps": rally_hold_ab["max_speed_mps"],
                "max_heading_error_deg": rally_hold_ab["max_heading_error_deg"],
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
            }
            self.phase_idx = 4

        if self.phase_idx == len(PHASE_ORDER) and geom["all_in_rally_zone"] and rally_hold_ab["pass"]:
            if self.hold_from is None:
                self.hold_from = stamp
        else:
            self.hold_from = None

        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            if agent["collision"]:
                self.collisions.add(name)
            p = agent["position_world_ned_m"]
            if name in self.last_position:
                self.path_length[name] += math.dist(self.last_position[name], p)
            self.last_position[name] = p
            self.timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp
        self.previous = stamp

    def result(self):
        c = self.task["criteria"]
        joint_s = (self.previous - self.hold_from) / 1e9 if self.hold_from is not None else 0.0
        final_geom = split_merge_metrics(self.task, self.frames[-1]["agents"])

        checks = {
            "initial_united_formation": self.initial_united_ok,
            "ordered_milestones_reached": self.phase_idx == len(PHASE_ORDER),
            "roster_side_membership": (
                not self.split_violation_in_flank
                and "split_flank_entry" in self.reached_phases
                and "split_flank_cruise_end" in self.reached_phases
            ),
            "inter_group_separation_hold": self.flank.complete,
            "rally_zone_rejoin_hold": joint_s >= c["joint_hold_s"] and final_geom["all_in_rally_zone"],
            "continuous_synchronized_sampling": self.timestamps_ok,
            "separation": self.closest >= c["min_separation_m"],
            "downwash_safe": self.dw_violations_total == 0 and self.min_dw_margin >= 0.0,
            "collision_free": not self.collisions,
        }
        return {
            "success": all(checks.values()),
            "checks": checks,
            "frames": len(self.frames),
            "duration_s": (self.previous - self.first_ns) / 1e9,
            "max_sample_gap_s": self.max_gap_s,
            "flank_split": {
                "max_continuous_hold_s": self.flank.duration,
                "required_hold_s": c["min_flank_hold_s"],
                "forward_advance_during_hold_m": self.flank.advance,
                "max_inter_group_lateral_gap_m": self.max_inter_group_sep_m,
                "min_inter_group_lateral_gap_during_hold_m": self.flank.min_gap,
                "split_violation_in_flank": self.split_violation_in_flank,
            },
            "joint_terminal_hold_s": joint_s,
            "milestones_reached": [m for m in ALL_MILESTONES if m in self.reached_phases],
            "milestones": self.reached_phases,
            "final_formation": {
                "all_in_rally_zone": final_geom["all_in_rally_zone"],
                "lateral_span_m": final_geom["lateral_span_m"],
                "inter_group_lateral_gap_m": final_geom["inter_group_min_lateral_gap_m"],
                "max_speed_mps": max(m["speed_mps"] for m in self.final_metrics.values()),
                "max_heading_error_deg": max(m["heading_error_deg"] for m in self.final_metrics.values()),
                "agents": self.final_metrics,
            },
            "min_separation_m": self.closest,
            "min_downwash_margin_m": self.min_dw_margin,
            "downwash_violations": self.dw_violations_total,
            "collisions": sorted(self.collisions),
            "path_length_m": self.path_length,
            "start": self.start_metrics,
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
