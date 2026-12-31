"""Strict role-agnostic observed-state evaluator for CoFly-S L2-3 segmented cooperative orbit."""
import argparse
import copy
from itertools import permutations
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
NAMES = ("Drone1", "Drone2", "Drone3")


def load_spec(path=TASK_SPEC_PATH):
    """Load task_spec.json and derive agent start/endpoint metadata."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    return spec


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap_deg(degrees):
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def wrap_360(degrees):
    """Wrap angle to [0, 360)."""
    return float(degrees) % 360.0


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
    forward = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(forward[1], forward[0]))


def yaw_quat(yaw_deg, pitch_deg=0.0):
    hy = math.radians(yaw_deg) / 2.0
    hp = math.radians(pitch_deg) / 2.0
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def projection(target, camera_position, camera_q, hfov_degrees, aspect=16.0 / 9.0):
    delta = [a - b for a, b in zip(target, camera_position)]
    forward, right, down = rotate_vec(camera_q, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tan_half = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tan_half)
    v = 0.5 + down * aspect / (2.0 * forward * tan_half)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def polar_from_target(target_2d, point_xy):
    dx = point_xy[0] - target_2d[0]
    dy = point_xy[1] - target_2d[1]
    return math.hypot(dx, dy), wrap_360(math.degrees(math.atan2(dy, dx)))


def inward_yaw_deg(target_2d, point_xy):
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def ring_point_ned(target_2d, radius_m, az_ned_deg, z_ned_m):
    rad = math.radians(az_ned_deg)
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def ue_cm_to_ned_m(pt_ue_cm):
    return [float(pt_ue_cm[0]) / 100.0, float(pt_ue_cm[1]) / 100.0, -float(pt_ue_cm[2]) / 100.0]


def ned_m_to_ue_cm(pt_ned_m):
    return [float(pt_ned_m[0]) * 100.0, float(pt_ned_m[1]) * 100.0, -float(pt_ned_m[2]) * 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    hr = math.radians(float(roll_deg)) * 0.5
    hp = math.radians(float(pitch_deg)) * 0.5
    hy = math.radians(float(yaw_deg)) * 0.5
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def build_task_manifest(spec=None, ground_z_ned_m=None):
    """Build complete task manifest dictionary including explicit staging/sector waypoints."""
    task = copy.deepcopy(spec if spec is not None else load_spec())
    if ground_z_ned_m is not None:
        task["site"]["ground_z_ned_m"] = float(ground_z_ned_m)
    t2d = task["target"]["target_2d_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    z_ned = task["parameters"]["orbit_z_ned_m"]

    staging = {}
    sector_start = {}
    sector_end = {}
    agents = {}
    for name in NAMES:
        sec = task["sectors"][name]
        r0, az0 = sec["staging_polar"]
        p0 = ring_point_ned(t2d, r0, az0, z_ned)
        y0 = wrap_deg(inward_yaw_deg(t2d, p0[:2]))
        staging[name] = {"world_ned_m": p0, "azimuth_deg": wrap_360(az0), "yaw_deg": y0}

        p_start = ring_point_ned(t2d, r_orb, sec["start_az_deg"], z_ned)
        y_start = wrap_deg(inward_yaw_deg(t2d, p_start[:2]))
        sector_start[name] = {
            "world_ned_m": p_start,
            "azimuth_deg": wrap_360(sec["start_az_deg"]),
            "yaw_deg": y_start,
        }

        p_end = ring_point_ned(t2d, r_orb, sec["end_az_deg"], z_ned)
        y_end = wrap_deg(inward_yaw_deg(t2d, p_end[:2]))
        sector_end[name] = {
            "world_ned_m": p_end,
            "azimuth_deg": wrap_360(sec["end_az_deg"]),
            "yaw_deg": y_end,
        }
        agents[name] = {
            "role": sec["role"],
            "start": staging[name],
            "sector_start": sector_start[name],
            "sector_end": sector_end[name],
            "target_arc_deg": sec["target_arc_deg"],
        }
    task["milestones"] = {
        "initial_staging": staging,
        "sector_start_arrival": sector_start,
        "full_coverage_and_hold": sector_end,
    }
    task["agents"] = agents
    return task


def merge_circle_intervals(intervals):
    """Merge [start, end] intervals inside [0, 360] and compute covered deg + uncovered gaps."""
    clean = []
    for a, b in intervals:
        a_c = max(0.0, min(360.0, float(a)))
        b_c = max(0.0, min(360.0, float(b)))
        if b_c > a_c + 1e-9:
            clean.append((a_c, b_c))
    if not clean:
        return [], 0.0, [(0.0, 360.0)], 360.0
    clean.sort()
    merged = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-6:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    covered = sum(b - a for a, b in merged)
    gaps = []
    cursor = 0.0
    for a, b in merged:
        if a > cursor + 1e-6:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < 360.0 - 1e-6:
        gaps.append((cursor, 360.0))
    uncovered = max(0.0, 360.0 - covered)
    return merged, covered, gaps, uncovered


def add_arc_interval(intervals, az_start_deg, signed_delta_deg):
    """Split a directed circular step into [0, 360] segments and append to intervals."""
    if abs(signed_delta_deg) <= 1e-9:
        return
    if signed_delta_deg < 0:
        az_start_deg = az_start_deg + signed_delta_deg
        signed_delta_deg = -signed_delta_deg
    a0 = wrap_360(az_start_deg)
    rem = min(360.0, signed_delta_deg)
    while rem > 1e-9:
        take = min(rem, 360.0 - a0)
        intervals.append((a0, a0 + take))
        rem -= take
        a0 = 0.0


def frame_geometry(task, agents):
    """Compute per-drone polar radius/azimuth, inward heading error, and separation."""
    target_2d = task["target"]["target_2d_ned_m"]
    target_r = task["parameters"]["orbit_radius_m"]
    target_z = task["parameters"]["orbit_z_ned_m"]
    look_at = task["target"]["look_at_world_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]

    radii = {}
    radius_errors = {}
    azimuths = {}
    start_az_errors = {}
    end_az_errors = {}
    z_errors = {}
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
        exp_yaw = wrap_deg(inward_yaw_deg(target_2d, pos[:2]))
        sec = task["sectors"][name]
        radii[name] = r_m
        radius_errors[name] = abs(r_m - target_r)
        azimuths[name] = az_deg
        start_az_errors[name] = abs(wrap_deg(az_deg - sec["start_az_deg"]))
        end_az_errors[name] = abs(wrap_deg(az_deg - sec["end_az_deg"]))
        z_errors[name] = abs(pos[2] - target_z)
        agls[name] = ground_z - pos[2]
        heading_errors[name] = abs(wrap_deg(yaw - exp_yaw))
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

    min_pair_m = math.inf
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            min_pair_m = min(min_pair_m, math.dist(positions[a], positions[b]))

    sorted_az = sorted(azimuths.values())
    sector_gaps_deg = [
        sorted_az[1] - sorted_az[0],
        sorted_az[2] - sorted_az[1],
        360.0 + sorted_az[0] - sorted_az[2],
    ]
    min_sector_spacing_deg = min(sector_gaps_deg)

    return {
        "radii_m": radii,
        "radius_errors_m": radius_errors,
        "max_radius_error_m": max(radius_errors.values()),
        "azimuths_deg": azimuths,
        "min_sector_spacing_deg": min_sector_spacing_deg,
        "sector_gaps_deg": sector_gaps_deg,
        "start_az_errors_deg": start_az_errors,
        "max_start_az_error_deg": max(start_az_errors.values()),
        "end_az_errors_deg": end_az_errors,
        "max_end_az_error_deg": max(end_az_errors.values()),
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
    """Evaluate observed 3-drone segmented cooperative orbit trajectory."""
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    if "milestones" not in task:
        task = build_task_manifest(task)
    c = task["criteria"]
    ground_z = task["site"]["ground_z_ned_m"]
    orbit_sign = 1.0 if task["parameters"]["orbit_direction"] == "clockwise" else -1.0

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
    ref_r = {}
    ref_z = {}
    prev_radii = None
    prev_z_map = None
    prev_az_all = None
    prev_az = {}
    cum_deg = dict.fromkeys(NAMES, 0.0)
    max_deg = dict.fromkeys(NAMES, 0.0)
    max_reverse_deg = 0.0
    swept_intervals = []
    per_drone_intervals = {n: [] for n in NAMES}

    r_min = float(c.get("orbit_min_radius_m", 7.0))
    r_max = float(c.get("orbit_max_radius_m", 11.5))
    agl_min = float(c.get("orbit_min_agl_m", 6.0))
    agl_max = float(c.get("orbit_max_agl_m", 15.0))
    max_radial_rate = float(c.get("entry_max_radial_rate_mps", 0.60))
    max_vertical_rate = float(c.get("entry_max_vertical_rate_mps", 0.50))

    max_orbit_radius_err = 0.0
    max_orbit_z_err = 0.0
    max_orbit_heading_err_deg = 0.0
    in_frame_count = 0
    hold_from = None
    start_summary = None
    start_sector_err = None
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
        agl_band_ok = all(agl_min <= geom["agls_m"][n] <= agl_max for n in NAMES)
        ring_band_ok = all(r_min <= geom["radii_m"][n] <= r_max for n in NAMES)
        heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]

        if index == 0:
            min_stg_r = min(geom["radii_m"].values())
            start_ok = (
                min_stg_r >= c["min_staging_radius_m"]
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and agl_band_ok
                and heading_ok
            )
            start_summary = {
                "min_staging_radius_m": min_stg_r,
                "max_speed_mps": geom["max_speed_mps"],
                "min_agl_m": min(geom["agls_m"].values()),
                "max_agl_m": max(geom["agls_m"].values()),
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "pass": start_ok,
            }
            if start_ok:
                reached_phases["initial_staging"] = {
                    "frame": index,
                    "t_s": 0.0,
                    "min_staging_radius_m": min_stg_r,
                }
                phase_idx = 1

        if not arrived and phase_idx == 1 and index > 0 and gap > 1e-9:
            min_sector_spacing_req = c.get("min_start_sector_spacing_deg", 70.0)
            radial_rates = {
                n: abs(geom["radii_m"][n] - prev_radii[n]) / gap for n in NAMES
            }
            vertical_rates = {
                n: abs(points[n][2] - prev_z_map[n]) / gap for n in NAMES
            }
            signed_steps = {
                n: orbit_sign * wrap_deg(geom["azimuths_deg"][n] - prev_az_all[n]) for n in NAMES
            }
            at_start_sectors = (
                ring_band_ok
                and agl_band_ok
                and geom["min_sector_spacing_deg"] >= min_sector_spacing_req
                and heading_ok
                and max(radial_rates.values()) <= max_radial_rate
                and max(vertical_rates.values()) <= max_vertical_rate
                and min(signed_steps.values()) >= -0.15
            )
            if at_start_sectors:
                arrived = True
                ref_r = dict(geom["radii_m"])
                ref_z = {n: float(points[n][2]) for n in NAMES}
                prev_az = dict(prev_az_all) if all(
                    r_min <= prev_radii[n] <= r_max and abs(geom["radii_m"][n] - prev_radii[n]) <= c["orbit_radius_error_m"]
                    for n in NAMES
                ) else dict(geom["azimuths_deg"])
                start_sector_err = dict(geom["start_az_errors_deg"])
                reached_phases["sector_start_arrival"] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "orbit_radii_m": dict(ref_r),
                    "orbit_z_ned_m": dict(ref_z),
                    "min_sector_spacing_deg": geom["min_sector_spacing_deg"],
                    "start_azimuths_deg": dict(prev_az),
                    "max_heading_error_deg": geom["max_heading_error_deg"],
                }
                phase_idx = 2

        if arrived:
            self_r_errs = {n: abs(geom["radii_m"][n] - ref_r[n]) for n in NAMES}
            self_z_errs = {n: abs(points[n][2] - ref_z[n]) for n in NAMES}
            max_self_r_err = max(self_r_errs.values())
            max_self_z_err = max(self_z_errs.values())
            for name in NAMES:
                az_prev = prev_az[name]
                az_curr = geom["azimuths_deg"][name]
                d_az = wrap_deg(az_curr - az_prev)
                prev_az[name] = az_curr
                step_signed = orbit_sign * d_az
                cum_deg[name] += step_signed
                max_deg[name] = max(max_deg[name], cum_deg[name])
                max_reverse_deg = max(max_reverse_deg, max_deg[name] - cum_deg[name])

                # Count swept angle toward facade coverage when within self-consistent ring & tower-visible altitude
                if (
                    step_signed > 0.0
                    and geom["target_in_frame"][name]
                    and geom["heading_errors_deg"][name] <= c["heading_error_deg"]
                    and r_min <= geom["radii_m"][name] <= r_max
                    and agl_min <= geom["agls_m"][name] <= agl_max
                    and self_r_errs[name] <= c["orbit_radius_error_m"]
                    and self_z_errs[name] <= c["altitude_error_m"]
                ):
                    add_arc_interval(swept_intervals, az_prev, d_az)
                    add_arc_interval(per_drone_intervals[name], az_prev, d_az)

            max_orbit_radius_err = max(max_orbit_radius_err, max_self_r_err)
            max_orbit_z_err = max(max_orbit_z_err, max_self_z_err)
            max_orbit_heading_err_deg = max(max_orbit_heading_err_deg, geom["max_heading_error_deg"])

            orbit_geom_ok = (
                ring_band_ok
                and agl_band_ok
                and max_self_r_err <= c["orbit_radius_error_m"]
                and max_self_z_err <= c["altitude_error_m"]
                and heading_ok
            )
            min_arc = min(cum_deg.values())
            mean_arc = sum(cum_deg.values()) / len(NAMES)

            if phase_idx == 2 and min_arc >= 60.0 - 1e-6 and orbit_geom_ok:
                reached_phases["arc_mid_sweep"] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "min_arc_deg": min_arc,
                    "mean_arc_deg": mean_arc,
                    "max_radius_error_m": max_self_r_err,
                }
                phase_idx = 3

            _, covered_now, _, gap_now = merge_circle_intervals(swept_intervals)
            terminal_ok = (
                all(v >= (c["min_arc_deg"] - 1e-6) for v in cum_deg.values())
                and gap_now <= c["max_uncovered_gap_deg"]
                and orbit_geom_ok
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            )
            if phase_idx == 3 and terminal_ok:
                reached_phases["full_coverage_and_hold"] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "min_arc_deg": min_arc,
                    "covered_union_deg": covered_now,
                    "uncovered_gap_deg": gap_now,
                }
                phase_idx = 4

            if phase_idx == 4 and terminal_ok:
                if hold_from is None:
                    hold_from = stamp
            else:
                hold_from = None

        final_summary = {
            "per_drone_arc_deg": dict(cum_deg),
            "mean_arc_deg": sum(cum_deg.values()) / len(NAMES),
            "radii_m": geom["radii_m"],
            "azimuths_deg": geom["azimuths_deg"],
            "max_radius_error_m": max_orbit_radius_err,
            "max_z_error_m": max_orbit_z_err,
            "max_speed_mps": geom["max_speed_mps"],
            "max_heading_error_deg": geom["max_heading_error_deg"],
        }
        prev_radii = dict(geom["radii_m"])
        prev_z_map = {n: float(points[n][2]) for n in NAMES}
        prev_az_all = dict(geom["azimuths_deg"])
        previous = stamp

    merged_union, covered_union_deg, uncovered_intervals, uncovered_gap_deg = merge_circle_intervals(
        swept_intervals
    )
    per_drone_covered = {
        n: merge_circle_intervals(per_drone_intervals[n])[1] for n in NAMES
    }
    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    in_frame_fraction = in_frame_count / len(frames)
    min_arc_deg = min(cum_deg.values())
    max_arc_deg = max(cum_deg.values())
    mean_arc_deg = sum(cum_deg.values()) / len(NAMES)

    checks = {
        "initial_staging": bool(start_summary and start_summary["pass"]),
        "distinct_start_sectors": (
            arrived
            and "sector_start_arrival" in reached_phases
            and reached_phases["sector_start_arrival"]["min_sector_spacing_deg"] >= c.get("min_start_sector_spacing_deg", 70.0)
        ),
        "ordered_milestones_reached": phase_idx == len(task["phase_order"]),
        "assigned_arcs_completed": (
            arrived
            and (c["min_arc_deg"] - 1e-6) <= min_arc_deg
            and all(v >= c["min_arc_deg"] - 1e-6 for v in per_drone_covered.values())
        ),
        "full_360_coverage": uncovered_gap_deg <= c["max_uncovered_gap_deg"],
        "coverage_without_large_overlap": sum(per_drone_covered.values()) - covered_union_deg <= c["max_repeated_coverage_deg"],
        "orbit_direction_monotonic": arrived and max_reverse_deg <= c["max_reverse_angle_deg"],
        "orbit_radius_maintained": arrived and max_orbit_radius_err <= c["orbit_radius_error_m"],
        "altitude_and_inward_facing_maintained": (
            arrived
            and max_orbit_z_err <= c["altitude_error_m"]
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
        "task_id": task["task_id"],
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "t_arr_s": reached_phases["sector_start_arrival"]["t_s"] if "sector_start_arrival" in reached_phases else None,
        "start_sector_errors_deg": start_sector_err,
        "per_drone_arc_deg": dict(cum_deg),
        "per_drone_covered_deg": per_drone_covered,
        "min_arc_deg": min_arc_deg,
        "mean_arc_deg": mean_arc_deg,
        "covered_union_deg": covered_union_deg,
        "uncovered_gap_deg": uncovered_gap_deg,
        "merged_coverage_intervals_deg": merged_union,
        "uncovered_intervals_deg": uncovered_intervals,
        "max_reverse_angle_deg": max_reverse_deg,
        "max_orbit_radius_error_m": max_orbit_radius_err,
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


def load_frames(trajectory_path):
    """Load frames from either trajectory.json ({frames: [...]}) or trajectory.jsonl."""
    path = Path(trajectory_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict) and "frames" in data:
        return data["frames"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported trajectory format in {path}")


def score_directory(directory, spec_path=TASK_SPEC_PATH):
    path = Path(directory)
    if path.is_file():
        task = build_task_manifest(load_spec(spec_path))
        return evaluate(task, load_frames(path))
    task = build_task_manifest(load_spec(path / "task_spec.json" if (path / "task_spec.json").is_file() else spec_path))
    traj_path = path / "trajectory.json"
    if not traj_path.is_file():
        traj_path = path / "trajectory.jsonl"
    return evaluate(task, load_frames(traj_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH)
    args = parser.parse_args()
    result = score_directory(args.directory, args.spec)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
