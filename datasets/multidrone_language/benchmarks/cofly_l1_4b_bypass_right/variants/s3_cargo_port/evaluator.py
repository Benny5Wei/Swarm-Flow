"""Role-agnostic, observation-driven evaluator for CoFly-S L1-4b S3 (container stack right bypass)."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
TASK_SPEC_PATH = BENCH_DIR / "task_spec.json"
PHASE_ORDER = (
    "initial_formation",
    "approach_landmark",
    "pass_landmark_right",
    "clear_landmark_corridor",
    "restore_initial_heading",
    "cross_finish_line_hold",
)


def write_json(path: Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def load_task_spec(path: Path = TASK_SPEC_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wrap(degrees: float) -> float:
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt: list[float]) -> list[float]:
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt: list[float]) -> list[float]:
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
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


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


def rotate_vec(q: list[float], v: list[float], inverse: bool = False) -> list[float]:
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


def yaw_degrees(q: list[float]) -> float:
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def projection(target_ned_m: list[float], camera_pos_ned_m: list[float], camera_q_xyzw: list[float], hfov_degrees: float, aspect: float = 16.0 / 9.0) -> dict:
    delta = [a - b for a, b in zip(target_ned_m, camera_pos_ned_m)]
    forward, right, down = rotate_vec(camera_q_xyzw, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tangent = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tangent)
    v = 0.5 + down * aspect / (2.0 * forward * tangent)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def heading_axes(heading_deg: float) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    left = (math.sin(rad), -math.cos(rad))
    return fwd, left, right


def body_slot_to_ned(center_ned: list[float], heading_deg: float, slot_body_m: list[float]) -> list[float]:
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def channel_center_y(site: dict, x_ned_m: float) -> float:
    curve = site["channel_curve"]
    x_start = curve["x_curve_start_ned_m"]
    x_end = curve["x_curve_end_ned_m"]
    y_up = curve["y_upstream_ned_m"]
    y_dn = curve["y_downstream_ned_m"]
    if x_ned_m >= x_start:
        return y_up
    if x_ned_m <= x_end:
        return y_dn
    u = (x_start - x_ned_m) / (x_start - x_end)
    return y_up + u * (y_dn - y_up)


def make_task(ground_z_ned_m: float | None = None, split: str = "dev", *, spec: dict | None = None) -> dict:
    spec = load_task_spec() if spec is None else copy.deepcopy(spec)
    spec["split"] = split
    if ground_z_ned_m is not None:
        gz = float(ground_z_ned_m)
        spec["site"]["ground_z_ned_m"] = gz
        spec["parameters"]["nominal_agl_m"] = gz - float(spec["parameters"]["flight_z_ned_m"])
    heading = float(spec["site"]["heading_deg"])
    slots = spec["formation"]["slots_body_m"]

    def _slots_at(center_ned):
        return {
            n: {
                "body_m": list(slots[n]),
                "world_ned_m": body_slot_to_ned(center_ned, heading, slots[n]),
                "yaw_deg": heading,
            }
            for n in slots
        }

    s = spec["site"]
    spec["milestones"] = {
        "initial_formation": _slots_at(s["start_center_ned_m"]),
        "approach_landmark": _slots_at(s["approach_center_ned_m"]),
        "pass_landmark_right": _slots_at(s["abreast_center_ned_m"]),
        "clear_landmark_corridor": _slots_at(s["clear_pier_center_ned_m"]),
        "restore_initial_heading": _slots_at(s["goal_center_ned_m"]),
        "cross_finish_line_hold": _slots_at(s["goal_center_ned_m"]),
    }
    roles = spec["formation"]["roles"]
    spec["agents"] = {
        n: {
            "role": roles[n],
            "start": spec["milestones"]["initial_formation"][n],
            "goal": spec["milestones"]["cross_finish_line_hold"][n],
        }
        for n in slots
    }
    return spec


def _aabb_axis_bounds(lm: dict, axis_xy: tuple[float, float]) -> tuple[float, float, float]:
    bx_min, bx_max = lm["bounds_x_ned_m"]
    by_min, by_max = lm["bounds_y_ned_m"]
    cx = 0.5 * (bx_min + bx_max)
    cy = 0.5 * (by_min + by_max)
    hx = 0.5 * (bx_max - bx_min)
    hy = 0.5 * (by_max - by_min)
    c_u = cx * axis_xy[0] + cy * axis_xy[1]
    r_u = hx * abs(axis_xy[0]) + hy * abs(axis_xy[1])
    return c_u - r_u, c_u + r_u, c_u


def _circular_mean_deg(angles_deg: list[float]) -> float:
    sx = sum(math.cos(math.radians(a)) for a in angles_deg)
    sy = sum(math.sin(math.radians(a)) for a in angles_deg)
    return math.degrees(math.atan2(sy, sx))


def _derive_initial_reference(agents: dict) -> tuple[float, float, dict[str, list[float]], dict[str, float]]:
    names = tuple(agents)
    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    yaws = [yaw_degrees(agents[n]["quaternion_xyzw"]) for n in names]
    heading0 = _circular_mean_deg(yaws)
    fwd_ax, _, right_ax = heading_axes(heading0)
    slots_body = {}
    for n in names:
        dx = positions[n][0] - centroid[0]
        dy = positions[n][1] - centroid[1]
        slots_body[n] = [dx * fwd_ax[0] + dy * fwd_ax[1], dx * right_ax[0] + dy * right_ax[1], 0.0]
    nom_edges = {f"{a}-{b}": math.dist(slots_body[a], slots_body[b])
                 for a, b in itertools.combinations(names, 2)}
    return heading0, centroid[2], slots_body, nom_edges


def frame_geometry(
    task: dict,
    agents: dict,
    *,
    ref_heading_deg: float | None = None,
    ref_z_ned: float | None = None,
    ref_slots_body: dict[str, list[float]] | None = None,
    ref_nom_edges: dict[str, float] | None = None,
) -> dict:
    names = tuple(task["formation"]["slots_body_m"])
    site = task["site"]
    ground_z = site["ground_z_ned_m"]
    heading_deg = float(site["heading_deg"] if ref_heading_deg is None else ref_heading_deg)
    target_z_ned = float(task["parameters"]["flight_z_ned_m"] if ref_z_ned is None else ref_z_ned)
    slots_body = task["formation"]["slots_body_m"] if ref_slots_body is None else ref_slots_body
    nom = task["formation"]["nominal_edges_m"] if ref_nom_edges is None else ref_nom_edges

    fwd_ax, _, right_ax = heading_axes(site['heading_deg'])
    squad_heading = _circular_mean_deg([yaw_degrees(agents[n]['quaternion_xyzw']) for n in names])
    lm = site["landmark"]
    along_lo, along_hi, along_center = _aabb_axis_bounds(lm, fwd_ax)
    _, right_hi, right_center = _aabb_axis_bounds(lm, right_ax)
    pad = float(task["criteria"]["landmark_zone_pad_m"])
    exit_margin = float(task["criteria"]["post_landmark_exit_margin_m"])
    exit_along = along_hi + exit_margin

    positions = {n: agents[n]["position_world_ned_m"] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    centroid_agl = ground_z - centroid[2]
    centroid_along = centroid[0] * fwd_ax[0] + centroid[1] * fwd_ax[1]
    centroid_right_offset = centroid[0] * right_ax[0] + centroid[1] * right_ax[1] - right_center

    slot_keys = list(names)
    slot_targets = {sk: body_slot_to_ned([centroid[0], centroid[1], centroid[2]], squad_heading, slots_body[sk]) for sk in slot_keys}
    best_assign = None
    for perm in itertools.permutations(names):
        errs = {d: math.dist(positions[d], slot_targets[sk]) for d, sk in zip(perm, slot_keys)}
        max_e = max(errs.values())
        sum_sq = sum(e * e for e in errs.values())
        if best_assign is None or (max_e, sum_sq) < best_assign[0]:
            best_assign = ((max_e, sum_sq), perm, errs)
    _, best_perm, slot_errors = best_assign

    heading_errors, speeds, agls = {}, {}, {}
    right_offsets, right_clearances = {}, {}
    in_zone, in_clr_span, past_landmark, past_exit = {}, {}, {}, {}

    for n in names:
        pos = positions[n]
        vel = agents[n]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        heading_errors[n] = abs(wrap(yaw - heading_deg))
        speeds[n] = math.hypot(*vel)
        agls[n] = ground_z - pos[2]
        along_p = pos[0] * fwd_ax[0] + pos[1] * fwd_ax[1]
        right_p = pos[0] * right_ax[0] + pos[1] * right_ax[1]
        right_offsets[n] = right_p - right_center
        right_clearances[n] = right_p - right_hi
        in_zone[n] = (along_lo - pad) <= along_p <= (along_hi + pad)
        in_clr_span[n] = along_lo <= along_p <= along_hi
        past_landmark[n] = along_p > along_hi
        past_exit[n] = along_p >= exit_along

    in_open_exit_area = True
    all_past_finish = all(past_exit.values())

    assignment = dict(zip(slot_keys, best_perm, strict=True))
    distances = {f"{a}-{b}": math.dist(positions[a], positions[b])
                 for a, b in itertools.combinations(names, 2)}
    spacing_errors = []
    for edge, distance in nom.items():
        a, b = edge.split("-")
        spacing_errors.append(abs(math.dist(positions[assignment[a]], positions[assignment[b]]) - distance))

    return {
        "centroid_ned_m": centroid,
        "centroid_agl_m": centroid_agl,
        "centroid_along_m": centroid_along,
        "along_lo_m": along_lo,
        "along_center_m": along_center,
        "along_hi_m": along_hi,
        "z_dev_from_ref_m": max(abs(positions[n][2] - target_z_ned) for n in names),
        "slot_errors_m": slot_errors,
        "max_slot_error_m": max(slot_errors.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "min_heading_error_deg": min(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "max_agl_m": max(agls.values()),
        "right_offsets_m": right_offsets,
        "right_clearances_m": right_clearances,
        "min_lateral_clearance_m": min(right_clearances.values()),
        "all_on_right_side": all(v > 0.0 for v in right_offsets.values()),
        "all_outside_aabb_right": all(v > 0.0 for v in right_clearances.values()),
        "in_landmark_zone": in_zone,
        "in_clr_span": in_clr_span,
        "all_past_landmark": all(past_landmark.values()),
        "past_finish": past_exit,
        "in_open_exit_area": in_open_exit_area,
        "all_past_finish": all_past_finish,
        "finish_crossed_count": sum(1 for v in past_exit.values() if v),
        "centroid_right_offset_m": centroid_right_offset,
        "max_spacing_error_m": max(spacing_errors),
        "min_pair_m": min(distances.values()),
    }


def _downwash_safe(positions: dict, c: dict) -> bool:
    for a, b in itertools.combinations(positions, 2):
        pa, pb = positions[a], positions[b]
        dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        dz = abs(pa[2] - pb[2])
        if dz < c["downwash_same_layer_dz_m"]:
            if dxy < c["min_separation_m"]:
                return False
        elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
            return False
    return True


def evaluate(task: dict, frames: list[dict]) -> dict:
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    names = tuple(task["formation"]["slots_body_m"])
    if set(frames[0]["agents"]) != set(names):
        raise ValueError(f"Every synchronized frame requires {names}")
    c = task["criteria"]
    site = task["site"]
    ref_heading_deg, ref_z_ned, ref_slots_body, ref_nom_edges = _derive_initial_reference(frames[0]["agents"])
    fwd_ax, _, _ = heading_axes(site["heading_deg"])
    along_lo, along_hi, along_center = _aabb_axis_bounds(site["landmark"], fwd_ax)

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    downwash_ok = True
    airborne_collisions, ground_contacts = set(), set()
    path_length = dict.fromkeys(names, 0.0)
    centroid_path_m = 0.0
    last_position, last_centroid = {}, None

    reached_phases = {}
    phase_idx = 0
    max_slot_err = 0.0
    max_spacing_err = 0.0
    max_heading_err = 0.0
    min_agl = math.inf
    max_agl = -math.inf
    min_clr_span = math.inf
    right_side_always_ok = True
    zone_visited = False
    clr_span_visited = False
    ever_exited_to_open = False
    hold_from = None
    turned_at_stack = False
    restored_before_exit = False
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError("Every synchronized sample requires the complete formation")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(
            task, agents,
            ref_heading_deg=ref_heading_deg, ref_z_ned=ref_z_ned,
            ref_slots_body=ref_slots_body, ref_nom_edges=ref_nom_edges,
        )
        max_slot_err = max(max_slot_err, geom["max_slot_error_m"])
        max_spacing_err = max(max_spacing_err, geom["max_spacing_error_m"])
        max_heading_err = max(max_heading_err, geom["max_heading_error_deg"])
        min_agl = min(min_agl, geom["min_agl_m"])
        max_agl = max(max_agl, geom["max_agl_m"])

        if last_centroid is not None:
            centroid_path_m += math.dist(last_centroid, geom["centroid_ned_m"])
        last_centroid = geom["centroid_ned_m"]

        points = {}
        for n in names:
            ag = agents[n]
            if type(ag["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            p = ag["position_world_ned_m"]
            agl = site["ground_z_ned_m"] - p[2]
            if ag["collision"]:
                (airborne_collisions if agl > c["ground_contact_margin_m"] else ground_contacts).add(n)
            if n in last_position:
                path_length[n] += math.dist(last_position[n], p)
            points[n] = p
            last_position[n] = p
            timestamps_ok &= int(ag["camera"]["simulation_timestamp_ns"]) == stamp
            if geom["in_landmark_zone"][n]:
                zone_visited = True
                if geom["right_offsets_m"][n] <= 0.0:
                    right_side_always_ok = False
            if geom["in_clr_span"][n]:
                clr_span_visited = True
                if geom["right_clearances_m"][n] <= 0.0:
                    right_side_always_ok = False
                min_clr_span = min(min_clr_span, geom["right_clearances_m"][n])

        if any(geom["in_clr_span"].values()) and geom["min_heading_error_deg"] >= c["min_departed_heading_deg"]:
            turned_at_stack = True
        heading_restored = geom["max_heading_error_deg"] <= c["restored_heading_error_deg"]
        if turned_at_stack and heading_restored and not geom["all_past_finish"]:
            restored_before_exit = True

        if geom["all_past_finish"]:
            ever_exited_to_open = True

        closest = min(closest, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(points, c)

        agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
        slot_ok = geom["max_slot_error_m"] <= c["max_slot_error_m"]
        spacing_ok = geom["max_spacing_error_m"] <= c["neighbor_spacing_error_m"]
        heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
        right_clr_ok = geom["all_on_right_side"] and geom["min_lateral_clearance_m"] >= c["min_lateral_clearance_m"]

        if index == 0:
            start_before_lm = all((points[n][0] * fwd_ax[0] + points[n][1] * fwd_ax[1]) < along_lo for n in names)
            start_heading_ok = abs(wrap(ref_heading_deg - site["heading_deg"])) <= 25.0
            expected = frame_geometry(task, agents) if task["formation"].get("verify_initial_template") else geom
            right_shape = (expected["max_slot_error_m"] <= c["start_slot_error_m"]
                           and expected["max_spacing_error_m"] <= c["neighbor_spacing_error_m"])
            start_ok = (
                start_before_lm
                and start_heading_ok
                and agl_ok
                and right_shape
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
                "min_lateral_clearance_m": geom["min_lateral_clearance_m"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_formation"] = {"frame": index, "t_s": 0.0}
                phase_idx = 1

        t_s = (stamp - first_ns) / 1e9
        c_along = geom["centroid_along_m"]

        if phase_idx == 1 and c_along >= along_lo - 2.0 and slot_ok and spacing_ok and heading_ok and agl_ok and right_clr_ok:
            reached_phases["approach_landmark"] = {"frame": index, "t_s": t_s, "min_lateral_clearance_m": geom["min_lateral_clearance_m"]}
            phase_idx = 2

        if phase_idx == 2 and c_along >= along_center and slot_ok and spacing_ok and heading_ok and agl_ok and right_clr_ok:
            reached_phases["pass_landmark_right"] = {"frame": index, "t_s": t_s, "min_lateral_clearance_m": geom["min_lateral_clearance_m"]}
            phase_idx = 3

        if phase_idx == 3 and geom["all_past_landmark"] and slot_ok and spacing_ok and heading_ok and agl_ok and geom["all_outside_aabb_right"]:
            reached_phases["clear_landmark_corridor"] = {"frame": index, "t_s": t_s}
            phase_idx = 4

        if phase_idx == 4 and geom["all_past_finish"] and turned_at_stack and heading_restored and not restored_before_exit:
            reached_phases["restore_initial_heading"] = {"frame": index, "t_s": t_s}
            phase_idx = 5

        terminal_ok = (
            geom["all_past_finish"]
            and heading_restored
            and geom["max_slot_error_m"] <= c["hold_slot_error_m"]
            and spacing_ok
            and heading_ok
            and agl_ok
            and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
        )
        if phase_idx == 5 and terminal_ok:
            reached_phases["cross_finish_line_hold"] = {"frame": index, "t_s": t_s}
            phase_idx = 6

        if phase_idx == len(PHASE_ORDER) and terminal_ok:
            hold_from = stamp if hold_from is None else hold_from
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
    if not clr_span_visited:
        min_clr_span = 0.0

    checks = {
        "initial_formation": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "passed_on_right_side": zone_visited and clr_span_visited and right_side_always_ok and min_clr_span >= c["min_lateral_clearance_m"],
        "altitude_and_corridor_clearance": min_agl >= c["min_agl_m"] and max_agl <= c["max_agl_m"],
        "formation_rigidity_maintained": max_slot_err <= c["max_slot_error_m"] and max_spacing_err <= c["neighbor_spacing_error_m"] and max_heading_err <= c["heading_error_deg"],
        "heading_restored_after_exit": "restore_initial_heading" in reached_phases,
        "all_crossed_finish_line_and_hold": ever_exited_to_open and joint_s >= c["joint_hold_s"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest >= c["min_separation_m"] and downwash_ok,
        "collision_free": not airborne_collisions and not ground_contacts,
    }
    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "task_slug": task["task_slug"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "min_lateral_clearance_m": min_clr_span,
        "min_agl_m": min_agl,
        "max_agl_m": max_agl,
        "max_slot_error_m": max_slot_err,
        "max_spacing_error_m": max_spacing_err,
        "max_heading_error_deg": max_heading_err,
        "all_crossed_finish_line": ever_exited_to_open,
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


def load_trajectory(path: Path) -> list[dict]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(p.read_text(encoding="utf-8"))
    return data["frames"] if isinstance(data, dict) else data


def score_run(directory: Path) -> dict:
    d = Path(directory)
    task_file = d / "task_spec.json" if (d / "task_spec.json").is_file() else d / "task.json"
    traj_file = d / "trajectory.json" if (d / "trajectory.json").is_file() else d / "trajectory.jsonl"
    return evaluate(load_task_spec(task_file), load_trajectory(traj_file))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Run directory or trajectory.json")
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH)
    args = parser.parse_args()
    traj = args.target if args.target.is_file() else (args.target / "trajectory.json")
    result = evaluate(load_task_spec(args.spec), load_trajectory(traj))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
