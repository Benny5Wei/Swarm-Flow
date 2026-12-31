"""Role-agnostic observed-state evaluator for CoFly-S L2-13 S2 (Retreat Then Enter in Fishing Village)."""
import argparse
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

BENCH_DIR = Path(__file__).resolve().parent
TASK_SPEC_PATH = BENCH_DIR / "task_spec.json"
DEFAULT_NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")


def load_task_spec(path=TASK_SPEC_PATH):
    """Load task_spec.json."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Write formatted JSON without NaN."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap_deg(degrees):
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt):
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt):
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    """Roll, pitch, yaw (degrees) -> [qx, qy, qz, qw]."""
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
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    ]


def yaw_degrees(q):
    """Extract heading yaw (deg, +X=0, +Y=90) from xyzw quaternion."""
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def yaw_quat(yaw_deg, pitch_deg=0.0):
    """Build xyzw quaternion from yaw and pitch (deg)."""
    hy = math.radians(float(yaw_deg)) * 0.5
    hp = math.radians(float(pitch_deg)) * 0.5
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def inward_yaw_deg(target_2d, point_xy):
    """Bearing in degrees from point_xy inward toward target_2d."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def projection(target_ned_m, camera_pos_ned_m, camera_q_xyzw, hfov_degrees, aspect=16.0 / 9.0):
    """Project a 3D point into normalized [0, 1]^2 camera coordinates."""
    delta = [a - b for a, b in zip(target_ned_m, camera_pos_ned_m)]
    forward, right, down = rotate_vec(camera_q_xyzw, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tangent = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tangent)
    v = 0.5 + down * aspect / (2.0 * forward * tangent)
    return {
        "in_front": True,
        "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0,
        "u": u,
        "v": v,
    }


def first_frame_framed(task, agents):
    """Check the jetty end and both edges of the rock group in each recorded view."""
    for agent in agents.values():
        cam = agent["camera"]
        for point in task["target"]["anchor_samples_ned_m"]:
            p = projection(point, cam["position_world_ned_m"], cam["quaternion_xyzw"],
                           cam["hfov_deg"], cam["size_px"][0] / cam["size_px"][1])
            if not p["in_frame"] or not (0.025 < p["u"] < 0.975 and 0.025 < p["v"] < 0.975):
                return False
    return True


def _downwash_metrics(positions, drone_names, criteria):
    z_same = criteria["downwash_z_same_layer_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i in range(len(drone_names)):
        pa = positions[drone_names[i]]
        for j in range(i + 1, len(drone_names)):
            pb = positions[drone_names[j]]
            d3 = math.dist(pa, pb)
            min_pair_3d = min(min_pair_3d, d3)
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < z_same:
                clearance = dxy - d_min
                if dxy < d_min:
                    violations += 1
            else:
                clearance = max(dxy - r_dw, dz - h_dw)
                if dxy < r_dw and dz < h_dw:
                    violations += 1
            min_clearance = min(min_clearance, clearance)
    return min_pair_3d, min_clearance, violations


def infer_teams_at_start(task, agents):
    """Dynamically infer outgoing (inside r_clear) vs incoming (outside r_clear) 2-drone pairs at t=0."""
    site = task["site"]
    target_2d = task["target"]["target_2d_ned_m"]
    r_clear = float(site.get("r_clear_m", site["r_excl_m"]))

    drone_names = tuple(sorted(agents.keys()))
    outgoing = []
    incoming = []
    buffer_drones = []
    radii = {}
    for n in drone_names:
        pos = agents[n]["position_world_ned_m"]
        r = math.hypot(pos[0] - target_2d[0], pos[1] - target_2d[1])
        radii[n] = r
        if r <= r_clear:
            outgoing.append(n)
        else:
            incoming.append(n)

    valid = (
        len(drone_names) == 4
        and len(outgoing) == 2
        and len(incoming) == 2
        and not buffer_drones
    )
    if not valid:
        return {
            "valid": False,
            "drone_names": drone_names,
            "outgoing": tuple(outgoing),
            "incoming": tuple(incoming),
            "buffer_drones": tuple(buffer_drones),
            "radii_m": radii,
            "retreat_unit_xy": None,
            "initial_centroid_radial_m": None,
            "initial_outgoing_spacing_m": None,
            "initial_outgoing_z_m": None,
        }

    p0 = agents[outgoing[0]]["position_world_ned_m"]
    p1 = agents[outgoing[1]]["position_world_ned_m"]
    cx = 0.5 * (p0[0] + p1[0]) - target_2d[0]
    cy = 0.5 * (p0[1] + p1[1]) - target_2d[1]
    r_c0 = math.hypot(cx, cy)
    z_out0 = 0.5 * (float(p0[2]) + float(p1[2]))
    if r_c0 < 1e-6:
        return {
            "valid": False,
            "drone_names": drone_names,
            "outgoing": tuple(outgoing),
            "incoming": tuple(incoming),
            "buffer_drones": tuple(buffer_drones),
            "radii_m": radii,
            "retreat_unit_xy": None,
            "initial_centroid_radial_m": 0.0,
            "initial_outgoing_spacing_m": math.dist(p0, p1),
            "initial_outgoing_z_m": z_out0,
        }

    return {
        "valid": True,
        "drone_names": drone_names,
        "outgoing": tuple(outgoing),
        "incoming": tuple(incoming),
        "buffer_drones": (),
        "radii_m": radii,
        "retreat_unit_xy": [cx / r_c0, cy / r_c0],
        "initial_centroid_radial_m": r_c0,
        "initial_outgoing_spacing_m": math.dist(p0, p1),
        "initial_outgoing_z_m": z_out0,
    }


def frame_metrics(task, agents, teams):
    """Compute role-agnostic per-frame radial zones, retreat geometry, filming station, and safety."""
    c = task["criteria"]
    site = task["site"]
    target_2d = task["target"]["target_2d_ned_m"]
    look_at = task["target"]["look_at_world_ned_m"]
    z_work = float(site["work_z_ned_m"])
    z_min = float(site.get("work_z_min_ned_m", z_work - c["station_alt_tol_m"]))
    z_max = float(site.get("work_z_max_ned_m", z_work + c["station_alt_tol_m"]))
    r_station_min = float(site["r_station_min_m"])
    r_clear = float(site.get("r_clear_m", site["r_excl_m"]))
    r_work = r_clear
    r_excl = r_clear
    ground_z = float(site["ground_z_ned_m"])

    drone_names = tuple(sorted(agents.keys()))
    positions = {n: agents[n]["position_world_ned_m"] for n in drone_names}
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in drone_names}
    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in drone_names}
    radial_dists = {n: math.hypot(positions[n][0] - target_2d[0], positions[n][1] - target_2d[1]) for n in drone_names}
    inward_yaws = {n: wrap_deg(inward_yaw_deg(target_2d, positions[n][:2])) for n in drone_names}
    heading_errs = {n: abs(wrap_deg(yaws[n] - inward_yaws[n])) for n in drone_names}

    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, drone_names, c)

    in_frame = {}
    for n in drone_names:
        cam = agents[n]["camera"]
        proj = projection(
            look_at,
            cam["position_world_ned_m"],
            cam["quaternion_xyzw"],
            cam["hfov_deg"],
            cam["size_px"][0] / cam["size_px"][1],
        )
        in_frame[n] = bool(proj["in_frame"])

    outgoing = teams["outgoing"]
    incoming = teams["incoming"]

    per_agent = {}
    for n in drone_names:
        role = "outgoing" if n in outgoing else ("incoming" if n in incoming else "unassigned")
        per_agent[n] = {
            "team": role,
            "radial_dist_m": radial_dists[n],
            "inside_work_zone": radial_dists[n] <= r_work,
            "outside_excl": radial_dists[n] >= r_excl,
            "z_error_m": abs(positions[n][2] - z_work),
            "in_alt_band": z_min <= positions[n][2] <= z_max,
            "speed_mps": speeds[n],
            "yaw_deg": yaws[n],
            "inward_heading_error_deg": heading_errs[n],
            "subject_in_frame": in_frame[n],
            "agl_m": ground_z - positions[n][2],
        }

    if not teams["valid"]:
        return {
            "teams_valid": False,
            "agents": per_agent,
            "max_speed_mps": max(speeds.values()),
            "min_pair_m": min_pair_3d,
            "min_downwash_clearance_m": min_dw_clearance,
            "downwash_violations": dw_violations,
        }

    out_p0, out_p1 = positions[outgoing[0]], positions[outgoing[1]]
    centroid_out = [0.5 * (out_p0[k] + out_p1[k]) for k in range(3)]
    vx_out = centroid_out[0] - target_2d[0]
    vy_out = centroid_out[1] - target_2d[1]
    out_centroid_r = math.hypot(vx_out, vy_out)
    out_retreat_inc = out_centroid_r - teams["initial_centroid_radial_m"]
    u_ret = teams["retreat_unit_xy"]
    out_cross_track = abs(vx_out * u_ret[1] - vy_out * u_ret[0])
    z_out_ref = float(teams.get("initial_outgoing_z_m", z_work))
    out_alt_err = max(abs(positions[n][2] - z_out_ref) for n in outgoing)
    out_in_alt_band = all(z_min <= positions[n][2] <= z_max for n in outgoing)
    out_spacing_m = math.dist(out_p0, out_p1)
    out_spacing_err = abs(out_spacing_m - teams["initial_outgoing_spacing_m"])
    out_max_yaw_err = max(heading_errs[n] for n in outgoing)
    out_retreat_form_ok = (
        out_cross_track <= c["retreat_cross_track_tol_m"]
        and out_in_alt_band
        and out_alt_err <= c["retreat_alt_tol_m"]
        and out_spacing_err <= c["retreat_spacing_tol_m"]
        and out_max_yaw_err <= c["retreat_heading_tol_deg"]
    )

    out_min_r = min(radial_dists[n] for n in outgoing)
    out_max_r = max(radial_dists[n] for n in outgoing)
    in_min_r = min(radial_dists[n] for n in incoming)
    in_max_r = max(radial_dists[n] for n in incoming)

    out_all_in_work = all(r_station_min <= radial_dists[n] <= r_work for n in outgoing)
    out_any_inside_excl = out_min_r < r_excl
    out_all_cleared_excl = out_min_r >= r_excl
    out_steady_outside = out_all_cleared_excl and max(speeds[n] for n in outgoing) <= c["max_hold_speed_mps"]

    in_any_inside_excl = in_min_r < r_excl
    in_all_outside_excl = in_min_r >= r_excl
    in_all_in_work = in_max_r <= r_work
    in_all_in_filming_ring = all(r_station_min <= radial_dists[n] <= r_work for n in incoming)
    in_max_alt_err = max(abs(positions[n][2] - z_work) for n in incoming)
    in_in_alt_band = all(z_min <= positions[n][2] <= z_max for n in incoming)
    in_max_yaw_err = max(heading_errs[n] for n in incoming)
    in_max_spd = max(speeds[n] for n in incoming)
    in_spacing_m = math.dist(positions[incoming[0]], positions[incoming[1]])
    in_subject_visible = all(in_frame[n] for n in incoming)

    in_on_station = (
        in_all_in_filming_ring
        and in_in_alt_band
        and in_max_yaw_err <= c["heading_error_deg"]
        and in_spacing_m >= c["min_separation_m"]
        and in_subject_visible
    )
    in_steady_station = in_on_station and in_max_spd <= c["max_hold_speed_mps"]

    return {
        "teams_valid": True,
        "outgoing_team": list(outgoing),
        "incoming_team": list(incoming),
        "agents": per_agent,
        "out_centroid_radial_m": out_centroid_r,
        "out_retreat_increment_m": out_retreat_inc,
        "out_cross_track_error_m": out_cross_track,
        "out_alt_error_m": out_alt_err,
        "out_spacing_m": out_spacing_m,
        "out_spacing_error_m": out_spacing_err,
        "out_max_yaw_error_deg": out_max_yaw_err,
        "out_retreat_formation_ok": out_retreat_form_ok,
        "out_min_radial_m": out_min_r,
        "out_max_radial_m": out_max_r,
        "out_all_in_work": out_all_in_work,
        "out_any_inside_excl": out_any_inside_excl,
        "out_all_cleared_excl": out_all_cleared_excl,
        "out_steady_outside": out_steady_outside,
        "in_min_radial_m": in_min_r,
        "in_max_radial_m": in_max_r,
        "in_any_inside_excl": in_any_inside_excl,
        "in_all_outside_excl": in_all_outside_excl,
        "in_all_in_work": in_all_in_work,
        "in_all_in_filming_ring": in_all_in_filming_ring,
        "in_max_alt_error_m": in_max_alt_err,
        "in_max_yaw_error_deg": in_max_yaw_err,
        "in_max_speed_mps": in_max_spd,
        "in_spacing_m": in_spacing_m,
        "in_subject_visible": in_subject_visible,
        "in_on_station": in_on_station,
        "in_steady_station": in_steady_station,
        "zone_overlap_now": out_any_inside_excl and in_any_inside_excl,
        "max_speed_mps": max(speeds.values()),
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def evaluate(task, trajectory):
    """Score synchronized 4-drone trajectory strictly and role-agnostically against L2-13 S2 criteria."""
    frames = trajectory["frames"] if isinstance(trajectory, dict) and "frames" in trajectory else list(trajectory)
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = task["criteria"]
    teams = infer_teams_at_start(task, frames[0]["agents"])
    drone_names = teams["drone_names"]

    first_ns = frames[0]["simulation_timestamp_ns"]
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    collisions = set()
    ground_contacts = set()
    path_length = dict.fromkeys(drone_names, 0.0)
    last_pos = {}

    milestones = {}
    start_metrics = None
    final_metrics = None

    t_out_all_cleared_s = None
    t_in_enter_s = None
    overlap_frames = 0
    premature_entry_frames = 0
    out_reentered_after_clear = False
    out_retreat_formation_ok_all = True
    max_out_cross_track_m = 0.0
    max_out_alt_err_m = 0.0
    max_out_spacing_err_m = 0.0
    max_out_retreat_inc_m = 0.0

    in_hold_start_ns = None
    terminal_hold_s = 0.0

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(drone_names):
            raise ValueError(f"Every synchronized sample requires {drone_names}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        for name in drone_names:
            ag = agents[name]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision flag for {name}")
            if ag["collision"]:
                collisions.add(name)
            p = ag["position_world_ned_m"]
            if not all(math.isfinite(float(v)) for v in p):
                raise ValueError(f"Non-finite position for {name}")
            if name in last_pos:
                path_length[name] += math.dist(last_pos[name], p)
            last_pos[name] = p
            timestamps_ok &= ag["camera"]["simulation_timestamp_ns"] == stamp

        fm = frame_metrics(task, agents, teams)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        for name in drone_names:
            if fm["agents"][name]["agl_m"] < c["min_agl_m"]:
                ground_contacts.add(name)

        t_s = (stamp - first_ns) / 1e9

        if index == 0:
            if not teams["valid"]:
                start_metrics = {
                    "pass": False,
                    "teams_valid": False,
                    "outgoing": list(teams["outgoing"]),
                    "incoming": list(teams["incoming"]),
                    "buffer_drones": list(teams["buffer_drones"]),
                    "radii_m": teams["radii_m"],
                }
            else:
                out_ok = all(
                    fm["agents"][n]["in_alt_band"]
                    and fm["agents"][n]["inward_heading_error_deg"] <= c["heading_error_deg"]
                    and fm["agents"][n]["subject_in_frame"]
                    for n in teams["outgoing"]
                )
                all_spd_ok = fm["max_speed_mps"] <= c["max_start_speed_mps"]
                sep_ok = fm["min_pair_m"] >= c["min_separation_m"]
                start_ok = (
                    fm["out_all_in_work"]
                    and fm["in_all_outside_excl"]
                    and out_ok
                    and first_frame_framed(task, agents)
                    and all_spd_ok
                    and sep_ok
                )
                start_metrics = {
                    "pass": start_ok,
                    "teams_valid": True,
                    "outgoing": list(teams["outgoing"]),
                    "incoming": list(teams["incoming"]),
                    "max_speed_mps": fm["max_speed_mps"],
                    "out_max_radial_m": fm["out_max_radial_m"],
                    "in_min_radial_m": fm["in_min_radial_m"],
                    "out_max_yaw_error_deg": max(fm["agents"][n]["inward_heading_error_deg"] for n in teams["outgoing"]),
                    "out_subject_visible": all(fm["agents"][n]["subject_in_frame"] for n in teams["outgoing"]),
                    "min_separation_m": fm["min_pair_m"],
                }
                if start_ok:
                    milestones["initial_positions_verified"] = {"frame": 0, "t_s": 0.0}

        if teams["valid"]:
            if fm["zone_overlap_now"]:
                overlap_frames += 1

            if t_out_all_cleared_s is None:
                max_out_cross_track_m = max(max_out_cross_track_m, fm["out_cross_track_error_m"])
                max_out_alt_err_m = max(max_out_alt_err_m, fm["out_alt_error_m"])
                max_out_spacing_err_m = max(max_out_spacing_err_m, fm["out_spacing_error_m"])
                max_out_retreat_inc_m = max(max_out_retreat_inc_m, fm["out_retreat_increment_m"])
                out_retreat_formation_ok_all &= fm["out_retreat_formation_ok"]
                if fm["in_any_inside_excl"]:
                    premature_entry_frames += 1
                if "initial_positions_verified" in milestones and fm["out_all_cleared_excl"]:
                    t_out_all_cleared_s = t_s
                    milestones["outgoing_cleared_exclusion"] = {
                        "frame": index,
                        "t_s": t_s,
                        "out_min_radial_m": fm["out_min_radial_m"],
                        "in_min_radial_m": fm["in_min_radial_m"],
                    }
            else:
                max_out_retreat_inc_m = max(max_out_retreat_inc_m, fm["out_retreat_increment_m"])
                if fm["out_any_inside_excl"]:
                    out_reentered_after_clear = True

            if t_in_enter_s is None and fm["in_any_inside_excl"]:
                t_in_enter_s = t_s
                if t_out_all_cleared_s is None or t_in_enter_s <= t_out_all_cleared_s:
                    premature_entry_frames += 1

            if (
                t_out_all_cleared_s is not None
                and "incoming_entered_work_zone" not in milestones
                and fm["in_all_in_work"]
                and not out_reentered_after_clear
            ):
                milestones["incoming_entered_work_zone"] = {
                    "frame": index,
                    "t_s": t_s,
                    "in_max_radial_m": fm["in_max_radial_m"],
                    "out_min_radial_m": fm["out_min_radial_m"],
                }

            if "incoming_entered_work_zone" in milestones:
                if fm["in_steady_station"] and fm["out_steady_outside"]:
                    if in_hold_start_ns is None:
                        in_hold_start_ns = stamp
                    dur = (stamp - in_hold_start_ns) / 1e9
                    terminal_hold_s = dur
                    if "incoming_station_hold" not in milestones and dur >= c["station_hold_s"]:
                        milestones["incoming_station_hold"] = {
                            "frame": index,
                            "t_s": t_s,
                            "hold_s": dur,
                            "in_max_radial_m": fm["in_max_radial_m"],
                            "out_min_radial_m": fm["out_min_radial_m"],
                        }
                else:
                    in_hold_start_ns = None
                    terminal_hold_s = 0.0

        final_metrics = fm
        prev_ns = stamp

    ordered_ok = list(milestones) == list(task["milestone_order"])
    exclusive_gating_ok = (
        teams["valid"]
        and t_out_all_cleared_s is not None
        and t_in_enter_s is not None
        and t_in_enter_s > t_out_all_cleared_s
        and t_in_enter_s - t_out_all_cleared_s >= c.get("min_vacancy_s", 0.0)
        and overlap_frames == 0
        and premature_entry_frames == 0
        and not out_reentered_after_clear
    )

    checks = {
        "initial_positions_verified": bool(start_metrics and start_metrics["pass"]),
        "outgoing_radial_retreat_formation": (
            teams["valid"]
            and out_retreat_formation_ok_all
            and max_out_retreat_inc_m >= c["retreat_min_increment_m"]
        ),
        "outgoing_cleared_exclusion": (
            teams["valid"]
            and t_out_all_cleared_s is not None
            and not out_reentered_after_clear
        ),
        "exclusive_gating_zero_overlap": exclusive_gating_ok,
        "incoming_entered_work_zone": "incoming_entered_work_zone" in milestones,
        "incoming_station_hold": (
            teams["valid"]
            and "incoming_station_hold" in milestones
            and terminal_hold_s >= c["station_hold_s"]
            and bool(final_metrics and final_metrics.get("in_on_station") and final_metrics.get("out_all_cleared_excl"))
        ),
        "ordered_milestones_reached": ordered_ok,
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= c["min_separation_m"],
        "downwash_safety": dw_violations_total == 0,
        "collision_free": not collisions and not ground_contacts,
    }

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "parent_task_id": task["parent_task_id"],
        "variant_id": task["variant_id"],
        "scene_slot": task["scene_slot"],
        "scene_id": task["scene_id"],
        "level": task["level"],
        "primary_dimension": task["primary_dimension"],
        "inferred_teams": {
            "valid": teams["valid"],
            "outgoing": list(teams["outgoing"]),
            "incoming": list(teams["incoming"]),
        },
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "t_outgoing_cleared_s": t_out_all_cleared_s,
        "t_incoming_enter_s": t_in_enter_s,
        "clearance_margin_s": (
            round(t_in_enter_s - t_out_all_cleared_s, 4)
            if (t_out_all_cleared_s is not None and t_in_enter_s is not None)
            else None
        ),
        "overlap_frames": overlap_frames,
        "premature_entry_frames": premature_entry_frames,
        "outgoing_reentered_after_clear": out_reentered_after_clear,
        "max_outgoing_retreat_increment_m": max_out_retreat_inc_m,
        "max_outgoing_cross_track_error_m": max_out_cross_track_m,
        "max_outgoing_alt_error_m": max_out_alt_err_m,
        "max_outgoing_spacing_error_m": max_out_spacing_err_m,
        "incoming_station_hold_s": terminal_hold_s,
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "collisions": sorted(collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
    }


def load_frames(trajectory_path):
    raw = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "frames" in raw:
        return raw["frames"]
    if isinstance(raw, list):
        return raw
    raise ValueError(f"Unsupported trajectory JSON structure in {trajectory_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Path to trajectory.json")
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH, help="Path to task_spec.json")
    parser.add_argument("--out", type=Path, help="Optional path to write metrics.json")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    frames = load_frames(args.trajectory)
    result = evaluate(task, frames)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
