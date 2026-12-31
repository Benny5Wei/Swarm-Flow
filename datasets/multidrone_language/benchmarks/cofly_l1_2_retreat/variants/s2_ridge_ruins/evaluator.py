"""Role-agnostic, observation-driven evaluator for CoFly-S L1-2 S2 (AncientRuins Radial Formation Retreat)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC_PATH = HERE / "task_spec.json"


def load_task_spec(path: Path | None = None) -> dict:
    return json.loads((path or DEFAULT_SPEC_PATH).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap(degrees: float) -> float:
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt: list[float]) -> list[float]:
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt: list[float]) -> list[float]:
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def rotate_vec(q: list[float], v: list[float], inverse: bool = False) -> list[float]:
    x, y, z, w = [float(a) for a in q]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        raise ValueError("Invalid zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = [float(a) for a in v]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    ]


def yaw_degrees(q: list[float]) -> float:
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> list[float]:
    hr = math.radians(roll_deg) * 0.5
    hp = math.radians(pitch_deg) * 0.5
    hy = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def projection(
    target: list[float],
    camera_position: list[float],
    camera_q: list[float],
    hfov_degrees: float,
    aspect: float = 16.0 / 9.0,
) -> dict:
    delta = [a - b for a, b in zip(target, camera_position)]
    forward, right, down = rotate_vec(camera_q, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tan_half = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tan_half)
    v = 0.5 + down * aspect / (2.0 * forward * tan_half)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def bearing_deg(from_xy: list[float], to_xy: list[float]) -> float:
    return math.degrees(math.atan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0]))


def body_slot_to_ned(center_ned: list[float], heading_deg: float, slot_body_m: list[float]) -> list[float]:
    rad = math.radians(heading_deg)
    c, s = math.cos(rad), math.sin(rad)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + c * fwd - s * right,
        center_ned[1] + s * fwd + c * right,
        center_ned[2] - up,
    ]


def radial_center_ned(
    target_2d: list[float],
    unit_retreat_xy: list[float],
    ground_z_ned_m: float,
    radial_dist_m: float,
    agl_m: float,
) -> list[float]:
    return [
        target_2d[0] + radial_dist_m * unit_retreat_xy[0],
        target_2d[1] + radial_dist_m * unit_retreat_xy[1],
        ground_z_ned_m - agl_m,
    ]


def _derive_initial_formation(spec: dict, agents: dict) -> tuple[float, dict, tuple[float, float, float]]:
    names = list(spec["names"])
    target_2d = spec["target"]["target_2d_ned_m"]
    ground_z = spec["site"]["ground_z_ned_m"]
    positions = {n: agents[n]["position_world_ned_m"] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    c0_agl = ground_z - centroid[2]
    expected_yaw0 = wrap(bearing_deg(centroid[:2], target_2d))
    rad = math.radians(expected_yaw0)
    fwd_ax = (math.cos(rad), math.sin(rad))
    right_ax = (-math.sin(rad), math.cos(rad))
    body_offsets = {}
    for n in names:
        dx = positions[n][0] - centroid[0]
        dy = positions[n][1] - centroid[1]
        body_offsets[n] = [
            dx * fwd_ax[0] + dy * fwd_ax[1],
            dx * right_ax[0] + dy * right_ax[1],
            0.0,
        ]
    ordered = sorted(names, key=lambda n: body_offsets[n][1])
    slots_body = {slot_name: body_offsets[d] for slot_name, d in zip(names, ordered)}
    ref_edges = (
        math.dist(slots_body[names[0]], slots_body[names[1]]),
        math.dist(slots_body[names[1]], slots_body[names[2]]),
        math.dist(slots_body[names[0]], slots_body[names[2]]),
    )
    return c0_agl, slots_body, ref_edges


def frame_geometry(
    spec: dict,
    agents: dict,
    *,
    initial_dist_m: float | None = None,
    retreat_unit_xy: list[float] | None = None,
    ref_agl_m: float | None = None,
    ref_slots_body: dict | None = None,
    ref_edges: tuple[float, float, float] | None = None,
) -> dict:
    names = list(spec["names"])
    target_2d = spec["target"]["target_2d_ned_m"]
    look_at = spec["target"]["look_at_world_ned_m"]
    ground_z = spec["site"]["ground_z_ned_m"]
    cruise_agl = float(spec["parameters"]["cruise_agl_m"]) if ref_agl_m is None else float(ref_agl_m)
    spacing = float(spec["formation"]["spacing_m"])
    slots_body = spec["formation"]["slots_body_m"] if ref_slots_body is None else ref_slots_body
    edges = (spacing, spacing, 2.0 * spacing) if ref_edges is None else ref_edges
    d0_ref = float(spec["parameters"]["initial_radial_dist_m"]) if initial_dist_m is None else float(initial_dist_m)
    u_ret = spec["site"]["retreat_unit_xy"] if retreat_unit_xy is None else retreat_unit_xy

    positions = {n: agents[n]["position_world_ned_m"] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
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

    expected_yaw = wrap(bearing_deg(centroid[:2], target_2d))
    slot_keys = list(names)
    slot_targets = {
        sk: body_slot_to_ned([centroid[0], centroid[1], ground_z - cruise_agl], expected_yaw, slots_body[sk])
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

    heading_errors, speeds, agls, in_frame = {}, {}, {}, {}
    for name in names:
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

    d_lc = math.dist(positions[best_perm[0]], positions[best_perm[1]])
    d_cr = math.dist(positions[best_perm[1]], positions[best_perm[2]])
    d_lr = math.dist(positions[best_perm[0]], positions[best_perm[2]])
    spacing_errors = {
        "left-center": abs(d_lc - edges[0]),
        "center-right": abs(d_cr - edges[1]),
        "left-right": abs(d_lr - edges[2]),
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
        "max_spacing_error_m": max(spacing_errors.values()),
        "min_pair_m": min(d_lc, d_cr, d_lr),
    }


def _downwash_metrics(positions: dict, names: list[str], c: dict) -> tuple[float, int]:
    min_clearance = math.inf
    violations = 0
    for i, a in enumerate(names):
        pa = positions[a]
        for b in names[i + 1:]:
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


def evaluate(spec: dict, frames: list[dict]) -> dict:
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = spec["criteria"]
    names = list(spec["names"])
    target_2d = spec["target"]["target_2d_ned_m"]
    ground_z = spec["site"]["ground_z_ned_m"]
    target_delta = spec["parameters"]["retreat_increment_m"]

    pos0 = {n: frames[0]["agents"][n]["position_world_ned_m"] for n in names}
    c0_xy = [sum(pos0[n][k] for n in names) / len(names) for k in range(2)]
    d0_live = math.hypot(c0_xy[0] - target_2d[0], c0_xy[1] - target_2d[1])
    u_retreat_live = (
        [(c0_xy[0] - target_2d[0]) / d0_live, (c0_xy[1] - target_2d[1]) / d0_live]
        if d0_live > 1e-6 else list(spec["site"]["retreat_unit_xy"])
    )
    ref_agl_m, ref_slots_body, ref_edges = _derive_initial_formation(spec, frames[0]["agents"])

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    airborne_collisions: set[str] = set()
    ground_contacts: set[str] = set()
    path_length = dict.fromkeys(names, 0.0)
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
        stamp = int(frame["simulation_timestamp_ns"])
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Every synchronized sample requires {names}")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap <= float(c["max_sample_gap_s"]))

        points = {}
        for name in names:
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
            timestamps_ok &= int(agent["camera"]["simulation_timestamp_ns"]) == stamp

        geom = frame_geometry(
            spec,
            agents,
            initial_dist_m=d0_live,
            retreat_unit_xy=u_retreat_live,
            ref_agl_m=ref_agl_m,
            ref_slots_body=ref_slots_body,
            ref_edges=ref_edges,
        )
        closest = min(closest, geom["min_pair_m"])
        dw_clear, dw_viol = _downwash_metrics(points, names, c)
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
            start_ok = (
                c["min_initial_radial_dist_m"] <= d0_live <= c["max_initial_radial_dist_m"]
                and geom["centroid_agl_m"] >= c["min_initial_agl_m"]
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
        "ordered_milestones_reached": list(milestones_reached) == list(spec["milestone_order"]),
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
        "task_id": spec["task_id"],
        "parent_task_id": spec.get("parent_task_id", "L1-2"),
        "variant_id": spec.get("variant_id", ""),
        "scene_slot": spec.get("scene_slot", ""),
        "scene_id": spec.get("scene_id", ""),
        "task_slug": spec["task_slug"],
        "level": spec["level"],
        "primary_dimension": spec["primary_dimension"],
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
        "joint_terminal_hold_s": best_hold_s,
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


def load_frames(path: Path) -> list[dict]:
    if path.is_dir():
        if (path / "trajectory.json").is_file():
            path = path / "trajectory.json"
        else:
            path = path / "trajectory.jsonl"
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data["frames"] if isinstance(data, dict) and "frames" in data else data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Path to run directory or trajectory.json/jsonl")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH, help="Path to task_spec.json")
    parser.add_argument("--out", type=Path, help="Optional path to write metrics.json")
    args = parser.parse_args()

    spec = load_task_spec(args.spec)
    result = evaluate(spec, load_frames(args.trajectory))
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
