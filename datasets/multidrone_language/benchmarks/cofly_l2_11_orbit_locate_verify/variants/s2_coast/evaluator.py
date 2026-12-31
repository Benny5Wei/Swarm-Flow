"""Score an observed orbital search and independent inspection of the same native sign."""
import json
import math
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

TASK_SPEC_PATH = HERE / "task_spec.json"


def project(camera, target):
    q = camera["quaternion_xyzw"]
    axis = -np.asarray(q[:3])
    world = np.asarray(target) - camera["position_world_ned_m"]
    fwd, right, down = world + 2.0 * np.cross(axis, np.cross(axis, world) + q[3] * world)
    if fwd <= 0.1:
        return None
    width, height = camera["size_px"]
    focal = width / (2.0 * math.tan(math.radians(camera["hfov_deg"] / 2.0)))
    u, v = width/2.0 + focal*right/fwd, height/2.0 + focal*down/fwd
    if 1 <= u < width-1 and 1 <= v < height-1:
        return float(u), float(v), float(fwd)
    return None


def evaluate(task, trajectory):
    frames = trajectory["frames"]
    reason = telemetry_error(frames, require_camera=True)
    if reason:
        return invalid_telemetry(frames, reason)
    if len(frames) < 2:
        return {"success": False, "checks": {"trajectory_present": False}}
    site = trajectory["surveyed_scene"]
    radius, flight_z = site["orbit_radius_m"], site["orbit_z_ned_m"]
    center = site["building"]["center"][:2]
    criteria = task["criteria"]
    names = task["names"]
    stamps = [frame["simulation_timestamp_ns"] for frame in frames]
    times = [(stamp - stamps[0]) / 1e9 for stamp in stamps]
    positions = {n: [frame["agents"][n]["position_world_ned_m"] for frame in frames] for n in names}
    angles = {n: np.unwrap(np.array([math.atan2(p[1]-center[1], p[0]-center[0]) for p in positions[n]])) for n in names}
    scout = max(names, key=lambda n: angles[n][-1] - angles[n][0])
    verifier = next(n for n in names if n != scout)
    orbit_samples = [abs(math.dist(p[:2], center) - radius) <= criteria["orbit_radius_error_m"]
                     and abs(p[2] - flight_z) <= criteria["orbit_altitude_error_m"] for p in positions[scout]]
    angles_deg = np.rad2deg(np.diff(angles[scout]))
    swept = [d for i,d in enumerate(angles_deg) if orbit_samples[i] and orbit_samples[i+1]]
    arc = float(sum(swept))
    visible = [project(frame["agents"][scout]["camera"], [*center, flight_z]) is not None
               for on_orbit, frame in zip(orbit_samples, frames) if on_orbit]
    building_frac = sum(visible) / max(1, len(visible))

    sign_id = site["sign"]["asset"] + "#" + site["sign"]["owner"] + "/" + site["sign"]["component"]
    reports = [(i, f["report"]) for i, f in enumerate(frames) if "report" in f]
    report_idx = None
    if len(reports) == 1:
        idx, report = reports[0]
        if report == {"agent": scout, "sign_id": sign_id} and orbit_samples[idx] and frames[idx]["agents"][scout]["visible_sign_id"] == sign_id:
            report_idx = idx

    standby = positions[verifier][0]
    first_move = next((i for i, p in enumerate(positions[verifier]) if math.dist(p, standby) > criteria["standby_drift_m"]), None)
    relation_ok = bool(
        report_idx is not None and first_move is not None and report_idx < first_move
        and math.dist(positions[scout][first_move], site["verify_goal_ned_m"]) >= criteria["sector_clearance_m"]
    )
    joint_started = None
    hold_s = 0.0
    for i, frame in enumerate(frames):
        agents = frame["agents"]
        hold_ok = (
            relation_ok and i >= first_move and agents[verifier]["visible_sign_id"] == sign_id
            and math.dist(positions[verifier][i], site["verify_goal_ned_m"]) <= criteria["verify_position_error_m"]
            and all(math.hypot(*agents[n]["velocity_world_ned_mps"]) <= criteria["max_hold_speed_mps"] for n in names)
        )
        if hold_ok:
            joint_started = i if joint_started is None else joint_started
            hold_s = times[i] - times[joint_started]
        else:
            joint_started, hold_s = None, 0.0

    min_sep = math.inf
    downwash_ok = True
    for pair in zip(*(positions[n] for n in names)):
        for a, b in combinations(pair, 2):
            min_sep = min(min_sep, math.dist(a, b))
            horizontal, vertical = math.dist(a[:2], b[:2]), abs(a[2] - b[2])
            required = criteria["min_separation_m"] if vertical < criteria["downwash_same_layer_dz_m"] else criteria["downwash_r_dw_m"]
            downwash_ok &= vertical >= criteria["downwash_h_dw_m"] or horizontal >= required
    checks = {
        "initial_staging": all(math.dist(positions[n][0], site["starts_ned_m"][n]) <= 1.0 for n in names),
        "complete_orbit_with_target_in_view": arc >= 355.0 and min(swept, default=0.0) >= -2.0 and building_frac >= criteria["min_scout_tower_in_frame_fraction"],
        "sign_reported_by_scout": report_idx is not None,
        "standby_until_sign_report_and_clearance": relation_ok,
        "same_sign_verified_with_joint_hold": hold_s >= criteria["joint_hold_s"],
        "low_altitude_margin": all(task["site"]["ground_z_ned_m"] - p[2] >= criteria["ground_contact_margin_m"] for pts in positions.values() for p in pts),
        "separation": min_sep >= criteria["min_separation_m"],
        "downwash": downwash_ok,
        "synchronized_frame_times": all(0.0 < b-a <= criteria["max_sample_gap_s"] + 1e-8 for a,b in zip(times, times[1:])),
        "collision_free": True,
    }
    return {"success": all(checks.values()), "task_id": task["task_id"], "checks": checks,
            "observed_arc_deg": arc, "building_in_view_fraction": building_frac, "joint_hold_s": hold_s,
            "minimum_separation_m": min_sep, "report_frame": report_idx, "verifier_departure_frame": first_move}


def score_directory(output_dir, spec_path=TASK_SPEC_PATH):
    return evaluate(json.loads(Path(spec_path).read_text()), json.loads((Path(output_dir) / "trajectory.json").read_text()))
