"""Definition and role-agnostic observed-state evaluator for CoFly-S L2-4 (Split Left/Right Pier Bypass & Downstream Rejoin)."""
import argparse
from itertools import permutations
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

_BENCHMARKS = str(Path(__file__).resolve().parents[1])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
GROUP_A = ("Drone1", "Drone2")  # Left channel (+Y for heading 180 deg)
GROUP_B = ("Drone3", "Drone4")  # Right channel (-Y for heading 180 deg)
ROSTER = {"GroupA": list(GROUP_A), "GroupB": list(GROUP_B)}

TASK_ID = "L2-4"
TASK_VERSION = "cofly-s-l2-4-split-bypass-v1"
LEVEL = "L2"
PRIMARY_DIMENSION = "split_opposite_bypass_and_rejoin"
SCENARIO_FAMILY_ID = "canyon_river_split_bypass_rejoin"
MAP_ASSET = "/Game/SwarmFlow/Field/Canyon"
DEFAULT_SITE_ID = "CANYON_PILLAR_X119_YM12_SPLIT_BYPASS_V1"

PHASE_ORDER = (
    "initial_united_formation",
    "split_entry",
    "opposite_side_bypass",
    "cross_finish_line",
    "rejoin_rally_hold",
)

# Canyon PlayerStart_0 is at UE (0, 0, 100 cm); AirSim NED origin is UE (0, 0, 100 cm).
UE_ORIGIN_CM = [0.0, 0.0, 100.0]
DEFAULT_GROUND_Z_NED_M = 0.5083997543852767  # Live UE measured dry riverbed average (~0.49 m UE Z)
DEFAULT_HEADING_DEG = 180.0    # Downstream -X along dry riverbed past Pillar toward StoneArch
FLIGHT_ALTITUDE_Z_NED_M = -5.5  # UE Z = +6.5 m (~6.4 m above nominal riverbed)

# Empirically probed StaticMeshActor_148 ("Pillar") standing in Canyon riverbed.
PIER = {
    "label": "Pillar",
    "actor_name": "StaticMeshActor_148",
    "center_ned_m": [119.0, -12.0],
    "bounds_x_ned_m": [106.67, 133.21],
    "bounds_y_ned_m": [-22.03, -2.90],
    "left_edge_y_ned_m": -2.90,
    "right_edge_y_ned_m": -22.03,
    "top_z_ue_m": 32.67,
}

# 4-drone unified line-abreast formation in body coordinates (forward, right, up) at heading 180 deg (-X).
# At heading 180 deg: +forward = -X, +right = -Y, +left = +Y.
FORMATION_TEMPLATE_ID = "line_abreast_4"
SLOTS_BODY_M = {
    "Drone1": [0.0, -4.5, 0.0],   # GroupA outer left
    "Drone2": [0.0, -1.5, 0.0],   # GroupA inner left
    "Drone3": [0.0, 1.5, 0.0],    # GroupB inner right
    "Drone4": [0.0, 4.5, 0.0],    # GroupB outer right
}
ROLES = {
    "Drone1": "group_a_left_outer",
    "Drone2": "group_a_left_inner",
    "Drone3": "group_b_right_inner",
    "Drone4": "group_b_right_outer",
}

START_CENTER_NED_M = [146.0, -12.0, FLIGHT_ALTITUDE_Z_NED_M]
FINISH_LINE_X_NED_M = 105.0  # Downstream past Pillar trailing edge (x_min = 106.67 m)
GOAL_CENTER_NED_M = [91.0, -3.0, FLIGHT_ALTITUDE_Z_NED_M]

RALLY_ZONE = {
    "x_min_ned_m": 58.0,
    "x_max_ned_m": 105.0,
    "y_min_ned_m": -28.0,
    "y_max_ned_m": 14.0,
    "min_agl_m": 3.0,
    "max_agl_m": 9.5,
}

CAMERA_PITCH_DEG = -12.0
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


def pier_relative_coords(site, point_xy):
    """Return (along_m_from_pier, left_offset_from_pier_center, left_clr_aabb, right_clr_aabb)."""
    px, py = site["pier"]["center_ned_m"]
    dx, dy = point_xy[0] - px, point_xy[1] - py
    fwd_ax, left_ax, _ = heading_axes(site["heading_deg"])
    along = dx * fwd_ax[0] + dy * fwd_ax[1]
    left_center = dx * left_ax[0] + dy * left_ax[1]
    left_edge_y = site["pier"]["left_edge_y_ned_m"]
    right_edge_y = site["pier"]["right_edge_y_ned_m"]
    # Positive when strictly on the designated side outside the Pillar AABB.
    left_clr = (point_xy[1] - left_edge_y) * left_ax[1] + (point_xy[0] - px) * left_ax[0]
    right_clr = (right_edge_y - point_xy[1]) * left_ax[1] - (point_xy[0] - px) * left_ax[0]
    return along, left_center, left_clr, right_clr


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, split="dev"):
    heading_deg = float(DEFAULT_HEADING_DEG)
    site = {
        "site_id": DEFAULT_SITE_ID,
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": heading_deg,
        "start_center_ned_m": list(START_CENTER_NED_M),
        "goal_center_ned_m": list(GOAL_CENTER_NED_M),
        "finish_line_x_ned_m": float(FINISH_LINE_X_NED_M),
        "rally_zone": dict(RALLY_ZONE),
        "pier": json.loads(json.dumps(PIER)),
    }

    def _slots_at(center_ned):
        return {
            name: {
                "body_m": list(SLOTS_BODY_M[name]),
                "world_ned_m": body_slot_to_ned(center_ned, heading_deg, SLOTS_BODY_M[name]),
                "yaw_deg": heading_deg,
            }
            for name in NAMES
        }

    split_bypass_slots = {
        "Drone1": {"world_ned_m": [119.0 + 1.5, 4.2, FLIGHT_ALTITUDE_Z_NED_M], "yaw_deg": heading_deg},
        "Drone2": {"world_ned_m": [119.0 - 1.5, 1.5, FLIGHT_ALTITUDE_Z_NED_M], "yaw_deg": heading_deg},
        "Drone3": {"world_ned_m": [119.0 + 1.5, -23.6, FLIGHT_ALTITUDE_Z_NED_M], "yaw_deg": heading_deg},
        "Drone4": {"world_ned_m": [119.0 - 1.5, -25.0, FLIGHT_ALTITUDE_Z_NED_M], "yaw_deg": heading_deg},
    }

    milestones = {
        "initial_united_formation": _slots_at(START_CENTER_NED_M),
        "opposite_side_bypass": split_bypass_slots,
        "rejoin_rally_hold": _slots_at(GOAL_CENTER_NED_M),
    }

    agents = {
        name: {
            "group": "GroupA" if name in GROUP_A else "GroupB",
            "bypass_side": "left" if name in GROUP_A else "right",
            "role": ROLES[name],
            "start": milestones["initial_united_formation"][name],
            "goal": milestones["rejoin_rally_hold"][name],
        }
        for name in NAMES
    }

    instruction = (
        "Four drones split into two 2-drone pairs to bypass the sandstone Pillar on opposite left and right sides, "
        "then reform a 4-drone line-abreast formation in the open downstream riverbed past the Pillar and hold steady."
    )
    prompt_zh = "四机分两队从前方砂岩柱左右两侧绕过，在柱后下游河道重新排成四机横队悬停。"
    milestones_zh = [
        "四架无人机在峡谷河道上游组成初始四机横队就位。",
        "四机自主拆分为两支双机小组分别进入砂岩柱左右两侧通道。",
        "两组保持安全净距分别从砂岩柱左右两侧绕过。",
        "全部无人机完全越过砂岩柱进入柱后下游河道。",
        "四机在柱后下游河道重新排成四机横队并稳定悬停。",
    ]

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "task_version": TASK_VERSION,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "scenario_family_id": SCENARIO_FAMILY_ID,
        "split": split,
        "title": "L2-4 分向绕经与汇合 — 峡谷河道分汊两侧绕经并下游复队",
        "map": MAP_ASSET,
        "instruction": instruction,
        "prompt_zh": prompt_zh,
        "milestones_zh": milestones_zh,
        "roster": ROSTER,
        "semantic_plan": {
            "task_id": TASK_ID,
            "formation_template": FORMATION_TEMPLATE_ID,
            "group_a_side": "left",
            "group_b_side": "right",
            "departure_heading_deg": heading_deg,
            "pier_label": PIER["label"],
            "pier_actor": PIER["actor_name"],
            "finish_line_x_ned_m": FINISH_LINE_X_NED_M,
        },
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
        },
        "site": site,
        "formation": {
            "template_id": FORMATION_TEMPLATE_ID,
            "slots_body_m": {k: list(v) for k, v in SLOTS_BODY_M.items()},
            "united_spacing_m": 3.0,
            "united_wingspan_m": 9.0,
        },
        "camera_mount": {
            "pitch_deg": CAMERA_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
            "gimbal_pitch_controllable": False,
        },
        "parameters": {
            "drone_count": len(NAMES),
            "flight_z_ned_m": FLIGHT_ALTITUDE_Z_NED_M,
            "nominal_agl_m": float(ground_z_ned_m - FLIGHT_ALTITUDE_Z_NED_M),
            "finish_line_x_ned_m": FINISH_LINE_X_NED_M,
        },
        "phase_order": list(PHASE_ORDER),
        "milestones": milestones,
        "agents": agents,
        "criteria": {
            "start_slot_error_m": 0.45,
            "start_agl_error_m": 0.70,
            "start_speed_mps": 0.30,
            "start_heading_error_deg": 12.0,
            "min_agl_m": 3.0,
            "max_agl_m": 9.5,
            "min_left_channel_clearance_m": 2.50,
            "min_right_channel_clearance_m": 1.20,
            "pier_zone_pad_m": 0.50,
            "max_intra_group_dist_m": 6.0,
            "hold_slot_error_m": 0.50,
            "max_abreast_z_spread_m": 1.0,
            "max_abreast_longitudinal_span_m": 1.0,
            "max_abreast_spacing_m": 8.0,
            "max_abreast_spacing_spread_m": 1.2,
            "hold_heading_error_deg": 15.0,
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


def _slot_errors_at(task, agents, center_ned):
    """Permutation-invariant 4-drone line-abreast slot fitting around `center_ned`."""
    heading_deg = task["site"]["heading_deg"]
    slot_bodies = [task["formation"]["slots_body_m"][n] for n in NAMES]
    targets = [body_slot_to_ned(center_ned, heading_deg, sb) for sb in slot_bodies]
    best_max = math.inf
    best_errs = None
    for perm in permutations(targets):
        errs = {n: math.dist(agents[n]["position_world_ned_m"], t) for n, t in zip(NAMES, perm)}
        mx = max(errs.values())
        if mx < best_max:
            best_max = mx
            best_errs = errs
    return best_errs


def _abreast_geometry(positions, heading_deg, agls, c):
    """Scale-tolerant 4-drone line-abreast check: collinear, uniform spacing >= min_sep, coplanar safe AGL."""
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    pts = [positions[n] for n in NAMES]
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    fwd_vals = [(p[0] - cx) * fwd_ax[0] + (p[1] - cy) * fwd_ax[1] for p in pts]
    right_vals = sorted((p[0] - cx) * right_ax[0] + (p[1] - cy) * right_ax[1] for p in pts)
    gaps = [right_vals[i + 1] - right_vals[i] for i in range(len(right_vals) - 1)]
    longitudinal_span = max(fwd_vals) - min(fwd_vals)
    z_spread = max(p[2] for p in pts) - min(p[2] for p in pts)
    min_gap = min(gaps)
    max_gap = max(gaps)
    gap_spread = max_gap - min_gap
    agl_ok = all(c["min_agl_m"] <= agls[n] <= c["max_agl_m"] for n in NAMES)
    abreast_ok = (
        agl_ok
        and z_spread <= float(c.get("max_abreast_z_spread_m", 1.0))
        and longitudinal_span <= float(c.get("max_abreast_longitudinal_span_m", 1.0))
        and min_gap >= float(c["min_separation_m"])
        and max_gap <= float(c.get("max_abreast_spacing_m", 8.0))
        and gap_spread <= float(c.get("max_abreast_spacing_spread_m", 1.2))
    )
    return {
        "abreast_ok": abreast_ok,
        "longitudinal_span_m": longitudinal_span,
        "z_spread_m": z_spread,
        "lateral_gaps_m": gaps,
        "min_gap_m": min_gap,
        "max_gap_m": max_gap,
        "gap_spread_m": gap_spread,
    }


def frame_geometry(task, agents):
    """Compute scale-tolerant abreast geometry, subgroup channels/clearances, rally containment, and safety metrics."""
    site = task["site"]
    c = task["criteria"]
    ground_z = site["ground_z_ned_m"]
    heading_deg = site["heading_deg"]
    target_z = task["parameters"]["flight_z_ned_m"]
    pier_x_min, pier_x_max = site["pier"]["bounds_x_ned_m"]
    pad = c["pier_zone_pad_m"]
    finish_x = site["finish_line_x_ned_m"]
    rz = site["rally_zone"]

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    centroid = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    centroid_agl = ground_z - centroid[2]

    start_slot_errs = _slot_errors_at(task, agents, [centroid[0], centroid[1], target_z])
    goal_slot_errs = _slot_errors_at(task, agents, [centroid[0], centroid[1], target_z])

    heading_errors = {}
    speeds = {}
    agls = {}
    left_clrs = {}
    right_clrs = {}
    left_offsets = {}
    in_pier_zone = {}
    past_pier = {}
    past_finish = {}
    in_rally = {}

    for name in NAMES:
        pos = positions[name]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        heading_errors[name] = abs(wrap(yaw - heading_deg))
        speeds[name] = math.hypot(*vel)
        agls[name] = ground_z - pos[2]
        _, left_c, l_clr, r_clr = pier_relative_coords(site, pos[:2])
        left_offsets[name] = left_c
        left_clrs[name] = l_clr
        right_clrs[name] = r_clr
        in_pier_zone[name] = (pier_x_min - pad) <= pos[0] <= (pier_x_max + pad)
        past_pier[name] = pos[0] < pier_x_min
        past_finish[name] = pos[0] <= finish_x
        in_rally[name] = (
            rz["x_min_ned_m"] <= pos[0] <= rz["x_max_ned_m"]
            and rz["y_min_ned_m"] <= pos[1] <= rz["y_max_ned_m"]
            and rz["min_agl_m"] <= agls[name] <= rz["max_agl_m"]
        )

    abreast = _abreast_geometry(positions, heading_deg, agls, c)

    left_group = tuple(n for n in NAMES if left_offsets[n] > 0.0)
    right_group = tuple(n for n in NAMES if left_offsets[n] < 0.0)
    split_2v2_ok = len(left_group) == 2 and len(right_group) == 2
    if split_2v2_ok:
        a_intra = math.dist(positions[left_group[0]], positions[left_group[1]])
        b_intra = math.dist(positions[right_group[0]], positions[right_group[1]])
        a_mean_y = sum(positions[n][1] for n in left_group) / 2.0
        b_mean_y = sum(positions[n][1] for n in right_group) / 2.0
        group_a_left = all(left_clrs[n] >= c["min_left_channel_clearance_m"] for n in left_group)
        group_b_right = all(right_clrs[n] >= c["min_right_channel_clearance_m"] for n in right_group)
        min_left_clr_val = min(left_clrs[n] for n in left_group)
        min_right_clr_val = min(right_clrs[n] for n in right_group)
        lateral_span_val = a_mean_y - b_mean_y
    else:
        a_intra = math.inf
        b_intra = math.inf
        group_a_left = False
        group_b_right = False
        min_left_clr_val = min(left_clrs.values())
        min_right_clr_val = min(right_clrs.values())
        lateral_span_val = 0.0

    min_pair = math.inf
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            min_pair = min(min_pair, math.dist(positions[a], positions[b]))

    return {
        "centroid_ned_m": centroid,
        "centroid_agl_m": centroid_agl,
        "abreast": abreast,
        "abreast_ok": abreast["abreast_ok"],
        "united_slot_errors_m": start_slot_errs,
        "max_united_slot_error_m": max(start_slot_errs.values()),
        "goal_slot_errors_m": goal_slot_errs,
        "max_goal_slot_error_m": max(goal_slot_errs.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "max_agl_m": max(agls.values()),
        "left_clearances_m": {n: left_clrs[n] for n in (left_group if split_2v2_ok else GROUP_A)},
        "right_clearances_m": {n: right_clrs[n] for n in (right_group if split_2v2_ok else GROUP_B)},
        "all_left_clearances_m": left_clrs,
        "all_right_clearances_m": right_clrs,
        "left_offsets_m": left_offsets,
        "left_group": left_group,
        "right_group": right_group,
        "split_2v2_ok": split_2v2_ok,
        "min_group_a_left_clr_m": min_left_clr_val,
        "min_group_b_right_clr_m": min_right_clr_val,
        "group_a_left_ok": group_a_left,
        "group_b_right_ok": group_b_right,
        "opposite_sides_ok": split_2v2_ok and group_a_left and group_b_right,
        "group_a_intra_dist_m": a_intra,
        "group_b_intra_dist_m": b_intra,
        "inter_group_lateral_span_m": lateral_span_val,
        "in_pier_zone": in_pier_zone,
        "any_in_pier_zone": any(in_pier_zone.values()),
        "all_past_pier": all(past_pier.values()),
        "past_finish": past_finish,
        "all_past_finish": all(past_finish.values()),
        "finish_crossed_count": sum(1 for v in past_finish.values() if v),
        "all_in_rally_zone": all(in_rally.values()),
        "min_pair_m": min_pair,
    }


def _downwash_safe(positions, c):
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                if dxy < c["min_separation_m"]:
                    return False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                return False
    return True


def evaluate(task, frames):
    """Score synchronized 4-drone telemetry for CoFly-S L2-4 split bypass and downstream rejoin."""
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    site = task["site"]
    pier_x_min, pier_x_max = site["pier"]["bounds_x_ned_m"]
    pier_cx = site["pier"]["center_ned_m"][0]
    nominal_agl = task["parameters"]["nominal_agl_m"]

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
    min_agl_overall = math.inf
    max_agl_overall = -math.inf

    left_pier_visitors = set()
    right_pier_visitors = set()
    side_switch_in_pier = False
    min_left_clr_zone = math.inf
    min_right_clr_zone = math.inf
    max_intra_in_pier = 0.0
    max_inter_group_span = 0.0
    ever_crossed_finish = dict.fromkeys(NAMES, False)
    hold_from = None
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires Drone1..Drone4")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(task, agents)
        min_agl_overall = min(min_agl_overall, geom["min_agl_m"])
        max_agl_overall = max(max_agl_overall, geom["max_agl_m"])
        max_inter_group_span = max(max_inter_group_span, geom["inter_group_lateral_span_m"])

        points = {}
        for name in NAMES:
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
                off = geom["left_offsets_m"][name]
                if off > 0.0:
                    left_pier_visitors.add(name)
                    min_left_clr_zone = min(min_left_clr_zone, geom["all_left_clearances_m"][name])
                elif off < 0.0:
                    right_pier_visitors.add(name)
                    min_right_clr_zone = min(min_right_clr_zone, geom["all_right_clearances_m"][name])
                else:
                    side_switch_in_pier = True

        if geom["any_in_pier_zone"]:
            if not geom["split_2v2_ok"]:
                max_intra_in_pier = math.inf
            else:
                max_intra_in_pier = max(max_intra_in_pier, geom["group_a_intra_dist_m"], geom["group_b_intra_dist_m"])

        closest = min(closest, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(points, c)

        agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
        intra_ok = max(geom["group_a_intra_dist_m"], geom["group_b_intra_dist_m"]) <= c["max_intra_group_dist_m"]

        if index == 0:
            start_before_pier = all(points[n][0] > pier_x_max for n in NAMES)
            start_ok = (
                start_before_pier
                and geom["abreast_ok"]
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
            )
            start_summary = {
                "centroid_ned_m": geom["centroid_ned_m"],
                "centroid_agl_m": geom["centroid_agl_m"],
                "abreast_ok": geom["abreast_ok"],
                "longitudinal_span_m": geom["abreast"]["longitudinal_span_m"],
                "max_speed_mps": geom["max_speed_mps"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_united_formation"] = {"frame": index, "t_s": 0.0}
                phase_idx = 1

        t_s = (stamp - first_ns) / 1e9
        cx = geom["centroid_ned_m"][0]

        if phase_idx == 1 and cx <= pier_x_max + 2.0 and geom["opposite_sides_ok"] and intra_ok and agl_ok:
            reached_phases["split_entry"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_x_ned_m": cx,
                "inter_group_lateral_span_m": geom["inter_group_lateral_span_m"],
            }
            phase_idx = 2

        if phase_idx == 2 and cx <= pier_cx and geom["opposite_sides_ok"] and intra_ok and agl_ok:
            reached_phases["opposite_side_bypass"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_x_ned_m": cx,
                "min_left_clearance_m": geom["min_group_a_left_clr_m"],
                "min_right_clearance_m": geom["min_group_b_right_clr_m"],
            }
            phase_idx = 3

        if phase_idx == 3 and geom["all_past_pier"] and geom["all_past_finish"] and agl_ok:
            reached_phases["cross_finish_line"] = {
                "frame": index,
                "t_s": t_s,
                "trailing_drone_x_ned_m": max(points[n][0] for n in NAMES),
            }
            phase_idx = 4

        terminal_ok = (
            geom["all_past_finish"]
            and geom["all_in_rally_zone"]
            and geom["abreast_ok"]
            and geom["max_heading_error_deg"] <= c["hold_heading_error_deg"]
            and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            and agl_ok
        )
        if phase_idx == 4 and terminal_ok:
            reached_phases["rejoin_rally_hold"] = {
                "frame": index,
                "t_s": t_s,
                "longitudinal_span_m": geom["abreast"]["longitudinal_span_m"],
                "gap_spread_m": geom["abreast"]["gap_spread_m"],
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
            "abreast_ok": geom["abreast_ok"],
            "longitudinal_span_m": geom["abreast"]["longitudinal_span_m"],
            "gap_spread_m": geom["abreast"]["gap_spread_m"],
            "max_speed_mps": geom["max_speed_mps"],
            "max_heading_error_deg": geom["max_heading_error_deg"],
            "all_past_finish": geom["all_past_finish"],
            "all_in_rally_zone": geom["all_in_rally_zone"],
        }
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    if not left_pier_visitors:
        min_left_clr_zone = 0.0
    if not right_pier_visitors:
        min_right_clr_zone = 0.0

    split_2v2_valid = (
        len(left_pier_visitors) == 2
        and len(right_pier_visitors) == 2
        and left_pier_visitors.isdisjoint(right_pier_visitors)
        and (left_pier_visitors | right_pier_visitors) == set(NAMES)
        and not side_switch_in_pier
    )

    checks = {
        "initial_united_formation": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "roster_split_integrity": (
            split_2v2_valid
            and max_intra_in_pier <= c["max_intra_group_dist_m"]
        ),
        "opposite_sides_bypass": split_2v2_valid,
        "channel_clearance": (
            split_2v2_valid
            and min_left_clr_zone >= c["min_left_channel_clearance_m"]
            and min_right_clr_zone >= c["min_right_channel_clearance_m"]
        ),
        "altitude_and_corridor": c["min_agl_m"] <= min_agl_overall and max_agl_overall <= c["max_agl_m"],
        "all_crossed_finish_line": all(ever_crossed_finish.values()),
        "downstream_rejoin_and_hold": (
            "rejoin_rally_hold" in reached_phases
            and bool(final_summary and final_summary["all_in_rally_zone"])
            and bool(final_summary and final_summary["abreast_ok"])
            and joint_s >= c["joint_hold_s"]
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
        "min_left_channel_clearance_m": min_left_clr_zone,
        "min_right_channel_clearance_m": min_right_clr_zone,
        "inferred_split": {
            "left_channel": sorted(left_pier_visitors),
            "right_channel": sorted(right_pier_visitors),
        },
        "max_inter_group_lateral_span_m": max_inter_group_span,
        "max_intra_group_dist_in_pier_m": max_intra_in_pier,
        "min_agl_m": min_agl_overall,
        "max_agl_m": max_agl_overall,
        "all_crossed_finish_line": all(ever_crossed_finish.values()),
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
    task_file = directory / "task.json"
    if not task_file.is_file():
        task_file = directory / "task_spec.json"
    task = json.loads(task_file.read_text(encoding="utf-8"))
    traj_jsonl = directory / "trajectory.jsonl"
    if traj_jsonl.is_file():
        frames = [json.loads(line) for line in traj_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        frames = json.loads((directory / "trajectory.json").read_text(encoding="utf-8"))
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
