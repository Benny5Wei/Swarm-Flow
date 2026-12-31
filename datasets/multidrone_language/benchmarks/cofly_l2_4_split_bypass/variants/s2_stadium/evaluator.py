"""Role-agnostic observed-state evaluator for CoFly-S L2-4 S2 (Stadium white goal Split Bypass & Rejoin)."""
import argparse
from itertools import permutations
import json
import math
from pathlib import Path
import sys

_BENCH_ROOT = Path(__file__).resolve().parents[4]
_SERVICE_DIR = _BENCH_ROOT / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

from landmark_framing import wrap, yaw_degrees  # noqa: E402

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
GROUP_A = ("Drone1", "Drone2")
GROUP_B = ("Drone3", "Drone4")
DEFAULT_SPEC_PATH = Path(__file__).with_name("task_spec.json")
PHASE_ORDER = (
    "initial_united_formation",
    "split_entry",
    "opposite_side_bypass",
    "cross_finish_line",
    "rejoin_rally_hold",
)


def load_task_spec(path=None):
    p = Path(path) if path is not None else DEFAULT_SPEC_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def ned_m_to_ue_cm(pt_ned):
    return [float(pt_ned[0]) * 100.0, float(pt_ned[1]) * 100.0, -float(pt_ned[2]) * 100.0]


def ue_cm_to_ned_m(pt_ue):
    return [float(pt_ue[0]) / 100.0, float(pt_ue[1]) / 100.0, -float(pt_ue[2]) / 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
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


def yaw_quat(yaw_deg, pitch_deg=0.0):
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


def heading_axes(heading_deg):
    """Return horizontal unit vectors (forward_xy, left_xy, right_xy) in NED."""
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    left = (math.sin(rad), -math.cos(rad))
    return fwd, left, right


def body_slot_to_ned(center_ned, heading_deg, slot_body_m):
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def pier_relative_coords(site, point_xy):
    """Return (along_m_from_pier, left_offset_m, left_clearance_m, right_clearance_m) in heading frame."""
    px, py = site["pier"]["center_ned_m"]
    dx, dy = point_xy[0] - px, point_xy[1] - py
    fwd_ax, left_ax, _ = heading_axes(site["heading_deg"])
    along = dx * fwd_ax[0] + dy * fwd_ax[1]
    left_center = dx * left_ax[0] + dy * left_ax[1]
    half_lat = float(site["pier"]["half_lateral_m"])
    left_clr = left_center - half_lat
    right_clr = -left_center - half_lat
    return along, left_center, left_clr, right_clr


def _slot_errors_at(task, agents, center_ned):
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
    site = task["site"]
    c = task["criteria"]
    ground_z = site["ground_z_ned_m"]
    heading_deg = site["heading_deg"]
    target_z = task["parameters"]["flight_z_ned_m"]
    half_along = float(site["pier"]["half_along_m"])
    pad = float(c["pier_zone_pad_m"])
    finish_along = float(site["finish_line_along_m"])
    rz = site["rally_zone"]

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    centroid = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    centroid_agl = ground_z - centroid[2]
    centroid_along, _, _, _ = pier_relative_coords(site, centroid[:2])

    start_slot_errs = _slot_errors_at(task, agents, [centroid[0], centroid[1], target_z])
    goal_slot_errs = _slot_errors_at(task, agents, [centroid[0], centroid[1], target_z])

    heading_errors = {}
    speeds = {}
    agls = {}
    along_vals = {}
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
        along, left_c, l_clr, r_clr = pier_relative_coords(site, pos[:2])
        along_vals[name] = along
        left_offsets[name] = left_c
        left_clrs[name] = l_clr
        right_clrs[name] = r_clr
        in_pier_zone[name] = (-half_along - pad) <= along <= (half_along + pad)
        past_pier[name] = along > half_along
        past_finish[name] = along >= finish_along
        in_rally[name] = (
            rz["along_min_m"] <= along <= rz["along_max_m"]
            and rz["lateral_min_m"] <= left_c <= rz["lateral_max_m"]
            and rz["min_agl_m"] <= agls[name] <= rz["max_agl_m"]
        )

    abreast = _abreast_geometry(positions, heading_deg, agls, c)

    left_group = tuple(n for n in NAMES if left_offsets[n] > 0.0)
    right_group = tuple(n for n in NAMES if left_offsets[n] < 0.0)
    split_2v2_ok = len(left_group) == 2 and len(right_group) == 2
    if split_2v2_ok:
        a_intra = math.dist(positions[left_group[0]], positions[left_group[1]])
        b_intra = math.dist(positions[right_group[0]], positions[right_group[1]])
        a_mean_l = sum(left_offsets[n] for n in left_group) / 2.0
        b_mean_l = sum(left_offsets[n] for n in right_group) / 2.0
        group_a_left = all(left_clrs[n] >= c["min_left_channel_clearance_m"] for n in left_group)
        group_b_right = all(right_clrs[n] >= c["min_right_channel_clearance_m"] for n in right_group)
        min_left_clr_val = min(left_clrs[n] for n in left_group)
        min_right_clr_val = min(right_clrs[n] for n in right_group)
        lateral_span_val = a_mean_l - b_mean_l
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
        "centroid_along_m": centroid_along,
        "along_m": along_vals,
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
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    site = task["site"]
    half_along = float(site["pier"]["half_along_m"])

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
    max_gate_spread = 0.0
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
            progress = geom["along_m"].values()
            max_gate_spread = max(max_gate_spread, max(progress) - min(progress))
            if not geom["split_2v2_ok"]:
                max_intra_in_pier = math.inf
            else:
                max_intra_in_pier = max(max_intra_in_pier, geom["group_a_intra_dist_m"], geom["group_b_intra_dist_m"])

        closest = min(closest, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(points, c)

        agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
        intra_ok = max(geom["group_a_intra_dist_m"], geom["group_b_intra_dist_m"]) <= c["max_intra_group_dist_m"]

        if index == 0:
            start_before_pier = all(geom["along_m"][n] < -half_along for n in NAMES)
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
        c_along = geom["centroid_along_m"]

        if phase_idx == 1 and c_along >= -half_along - 2.0 and geom["opposite_sides_ok"] and intra_ok and agl_ok:
            reached_phases["split_entry"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": c_along,
                "inter_group_lateral_span_m": geom["inter_group_lateral_span_m"],
            }
            phase_idx = 2

        if phase_idx == 2 and c_along >= 0.0 and geom["opposite_sides_ok"] and intra_ok and agl_ok:
            reached_phases["opposite_side_bypass"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": c_along,
                "min_left_clearance_m": geom["min_group_a_left_clr_m"],
                "min_right_clearance_m": geom["min_group_b_right_clr_m"],
            }
            phase_idx = 3

        if phase_idx == 3 and geom["all_past_pier"] and geom["all_past_finish"] and agl_ok:
            reached_phases["cross_finish_line"] = {
                "frame": index,
                "t_s": t_s,
                "trailing_along_m": min(geom["along_m"].values()),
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
        "roster_split_integrity": split_2v2_valid and max_intra_in_pier <= c["max_intra_group_dist_m"],
        "opposite_sides_bypass": split_2v2_valid,
        "parallel_gate_crossing": max_gate_spread <= c.get("max_gate_spread_m", math.inf),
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
        "task_id": task["task_id"],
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
        "max_gate_spread_m": max_gate_spread,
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


def _load_frames(directory):
    json_path = directory / "trajectory.json"
    jsonl_path = directory / "trajectory.jsonl"
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        return payload["frames"] if isinstance(payload, dict) else payload
    if jsonl_path.is_file():
        return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise FileNotFoundError(f"Neither trajectory.json nor trajectory.jsonl found in {directory}")


def score_run(directory, spec_path=None):
    directory = Path(directory)
    if spec_path is not None:
        task = load_task_spec(spec_path)
    elif (directory / "task_spec.json").is_file():
        task = load_task_spec(directory / "task_spec.json")
    else:
        task = load_task_spec()
    return evaluate(task, _load_frames(directory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    scorer.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()
    result = score_run(args.directory, spec_path=args.spec)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
