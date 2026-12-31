"""Observation-driven, role-agnostic evaluator for CoFly-S L2-11 orbit-locate-and-verify."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[1])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

BENCH_DIR = Path(__file__).resolve().parent
TASK_SPEC_PATH = BENCH_DIR / "task_spec.json"
SCOUT_NAME = "Drone1"
VERIFIER_NAME = "Drone2"
NAMES = (SCOUT_NAME, VERIFIER_NAME)


def load_spec(path=TASK_SPEC_PATH):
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


def compute_marker_geometry(spec, azimuth_deg=None, deck_z_ned_m=None):
    """Compute exact 3D pose of the red anomaly marker mounted flush on a flat tower exterior wall."""
    t2d = spec["target"]["target_2d_ned_m"]
    m_cfg = spec["marker"]
    req_az = wrap_360(
        azimuth_deg
        if azimuth_deg is not None
        else m_cfg.get("azimuth_deg", spec["parameters"].get("marker_azimuth_deg", 270.0))
    )
    deck_z = float(deck_z_ned_m if deck_z_ned_m is not None else spec["site"]["deck_z_ned_m"])
    z_marker = deck_z - float(m_cfg.get("z_offset_above_deck_m", 0.70))
    half_wall = float(m_cfg.get("wall_half_extent_m", 3.88))
    half_frame = float(m_cfg.get("frame_half_extent_m", 3.80))
    max_tan = float(m_cfg.get("max_wall_tangent_m", 2.2))

    rad = math.radians(req_az)
    ca, sa = math.cos(rad), math.sin(rad)
    if abs(ca) >= abs(sa):
        sgn = 1.0 if ca >= 0.0 else -1.0
        wall_face = "north" if sgn > 0.0 else "south"
        normal = [sgn, 0.0, 0.0]
        wall_yaw_deg = 0.0 if sgn > 0.0 else 180.0
        t_off = max(-max_tan, min(max_tan, half_wall * (sa / max(abs(ca), 1e-6))))
        center = [float(t2d[0] + sgn * half_wall), float(t2d[1] + t_off), z_marker]
        frame_center = [float(t2d[0] + sgn * half_frame), float(t2d[1] + t_off), z_marker]
    else:
        sgn = 1.0 if sa >= 0.0 else -1.0
        wall_face = "east" if sgn > 0.0 else "west"
        normal = [0.0, sgn, 0.0]
        wall_yaw_deg = 90.0 if sgn > 0.0 else -90.0
        t_off = max(-max_tan, min(max_tan, half_wall * (ca / max(abs(sa), 1e-6))))
        center = [float(t2d[0] + t_off), float(t2d[1] + sgn * half_wall), z_marker]
        frame_center = [float(t2d[0] + t_off), float(t2d[1] + sgn * half_frame), z_marker]

    _, actual_az = polar_from_target(t2d, center[:2])
    return {
        "actor_name": m_cfg.get("actor_name", "TowerRedMarker"),
        "frame_actor_name": m_cfg.get("frame_actor_name", "TowerRedMarkerFrame"),
        "asset_name": m_cfg.get("asset_name", "Cube"),
        "color_label": m_cfg.get("color_label", "red"),
        "wall_face": wall_face,
        "requested_azimuth_deg": req_az,
        "azimuth_deg": actual_az,
        "wall_yaw_deg": wall_yaw_deg,
        "center_world_ned_m": center,
        "frame_center_world_ned_m": frame_center,
        "normal_ned": normal,
        "size_m": [float(v) for v in m_cfg.get("size_m", [0.22, 2.2, 1.24])],
        "frame_size_m": [float(v) for v in m_cfg.get("frame_size_m", [0.10, 2.48, 1.48])],
        "spawned": True,
    }


def derive_verify_station(task, marker_info=None):
    """Derive nominal close-up head-on verification station directly in front of the 3D red marker."""
    marker = marker_info if marker_info is not None else task["marker_geometry"]
    t2d = task["target"]["target_2d_ned_m"]
    standoff = float(task["parameters"].get("verify_standoff_m", 2.62))
    z_ver = float(task["parameters"]["verify_z_ned_m"])
    mc = marker["center_world_ned_m"]
    mn = marker["normal_ned"]
    pos = [
        float(mc[0] + standoff * mn[0]),
        float(mc[1] + standoff * mn[1]),
        z_ver,
    ]
    r_m, az_deg = polar_from_target(t2d, pos[:2])
    yaw_deg = wrap_deg(math.degrees(math.atan2(mc[1] - pos[1], mc[0] - pos[0])))
    return {
        "world_ned_m": pos,
        "radius_m": r_m,
        "azimuth_deg": az_deg,
        "yaw_deg": yaw_deg,
        "standoff_m": math.dist(pos, mc),
    }


def build_task_manifest(spec=None, ground_z_ned_m=None, deck_z_ned_m=None, marker_azimuth_deg=None):
    """Build complete task manifest including 3D red marker pose, staging, and nominal verify station."""
    task = copy.deepcopy(spec if spec is not None else load_spec())
    if ground_z_ned_m is not None:
        task["site"]["ground_z_ned_m"] = float(ground_z_ned_m)
    if deck_z_ned_m is not None:
        task["site"]["deck_z_ned_m"] = float(deck_z_ned_m)
    if marker_azimuth_deg is not None:
        task["marker"]["azimuth_deg"] = wrap_360(marker_azimuth_deg)
        task["parameters"]["marker_azimuth_deg"] = wrap_360(marker_azimuth_deg)

    marker_geom = compute_marker_geometry(task)
    task["marker_geometry"] = marker_geom

    t2d = task["target"]["target_2d_ned_m"]
    r_orb = float(task["parameters"]["orbit_radius_m"])
    z_orb = float(task["parameters"]["orbit_z_ned_m"])

    staging = {}
    agents = {}
    for name in NAMES:
        role_cfg = task["roles"][name]
        r0, az0 = role_cfg["staging_polar"]
        p0 = ring_point_ned(t2d, r0, az0, z_orb)
        y0 = wrap_deg(inward_yaw_deg(t2d, p0[:2]))
        staging[name] = {"world_ned_m": p0, "azimuth_deg": wrap_360(az0), "yaw_deg": y0}
        agents[name] = {"role": role_cfg["role"], "start": staging[name]}

    start_az = float(task["parameters"]["orbit_start_az_deg"])
    p_entry = ring_point_ned(t2d, r_orb, start_az, z_orb)
    orbit_entry = {
        "world_ned_m": p_entry,
        "azimuth_deg": wrap_360(start_az),
        "yaw_deg": wrap_deg(inward_yaw_deg(t2d, p_entry[:2])),
    }
    agents[SCOUT_NAME]["orbit_entry"] = orbit_entry
    agents[VERIFIER_NAME]["standby"] = staging[VERIFIER_NAME]
    agents[VERIFIER_NAME]["nominal_verify_station"] = derive_verify_station(task, marker_geom)
    task["milestones"] = {
        "staging": staging,
        "orbit_entry": {SCOUT_NAME: orbit_entry, VERIFIER_NAME: staging[VERIFIER_NAME]},
    }
    task["agents"] = agents
    return task


def marker_visibility(camera, marker_info):
    """Evaluate 3D camera visibility, FOV centering, distance, and front-face viewing cosine of the marker."""
    mc = marker_info["center_world_ned_m"]
    mn = marker_info["normal_ned"]
    cam_pos = camera["position_world_ned_m"]
    cam_q = camera["quaternion_xyzw"]
    hfov = float(camera["hfov_deg"])
    aspect = float(camera["size_px"][0]) / float(camera["size_px"][1])
    proj = projection(mc, cam_pos, cam_q, hfov, aspect)
    dist_m = math.dist(cam_pos, mc)
    if dist_m > 1e-6:
        vx, vy, vz = (cam_pos[i] - mc[i] for i in range(3))
        front_cos = (vx * mn[0] + vy * mn[1] + vz * mn[2]) / dist_m
    else:
        front_cos = 0.0
    return {
        "in_front": bool(proj["in_front"]),
        "in_frame": bool(proj["in_frame"]),
        "u": proj["u"],
        "v": proj["v"],
        "dist_m": dist_m,
        "front_cos": front_cos,
    }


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


def _infer_roles(task, frames):
    """Role-agnostically infer (scout, verifier, standby_pos) purely from trajectory motion."""
    t2d = task["target"]["target_2d_ned_m"]

    def _orbit_coverage_score(name):
        intervals = []
        prev_az = None
        path_len = 0.0
        prev_pos = None
        for f in frames:
            pos = f["agents"][name]["position_world_ned_m"]
            r_m, az = polar_from_target(t2d, pos[:2])
            if prev_pos is not None:
                path_len += math.dist(prev_pos, pos)
            if prev_az is not None and r_m >= 4.0:
                add_arc_interval(intervals, prev_az, wrap_deg(az - prev_az))
            prev_az = az
            prev_pos = pos
        _, covered, _, _ = merge_circle_intervals(intervals)
        return (covered, path_len)

    scout = max(NAMES, key=_orbit_coverage_score)
    verifier = next(n for n in NAMES if n != scout)
    standby_pos = list(frames[0]["agents"][verifier]["position_world_ned_m"])
    return scout, verifier, standby_pos


def _resolve_marker(task, trajectory):
    """Resolve active 3D red marker from trajectory scene_objects (live UE readback) or task manifest."""
    if isinstance(trajectory, dict) and "scene_objects" in trajectory:
        scene_objs = trajectory["scene_objects"]
        if not isinstance(scene_objs, dict) or "red_anomaly_marker" not in scene_objs:
            return None, False
        raw = scene_objs["red_anomaly_marker"]
        if not isinstance(raw, dict) or raw.get("spawned") is False:
            return None, False
        if (
            isinstance(raw.get("center_world_ned_m"), list)
            and len(raw["center_world_ned_m"]) == 3
            and isinstance(raw.get("normal_ned"), list)
            and len(raw["normal_ned"]) == 3
        ):
            marker = copy.deepcopy(raw)
            if "azimuth_deg" not in marker:
                _, marker["azimuth_deg"] = polar_from_target(
                    task["target"]["target_2d_ned_m"], marker["center_world_ned_m"][:2]
                )
            return marker, _validate_marker_mount(task, marker)
        return None, False

    marker = task.get("marker_geometry")
    if marker is None:
        return None, False
    return copy.deepcopy(marker), _validate_marker_mount(task, marker)


def _validate_marker_mount(task, marker):
    """Verify the 3D red marker is physically mounted on the tower exterior wall."""
    if not marker or marker.get("spawned") is False:
        return False
    t2d = task["target"]["target_2d_ned_m"]
    mc = marker.get("center_world_ned_m")
    mn = marker.get("normal_ned")
    if not (isinstance(mc, list) and len(mc) == 3 and isinstance(mn, list) and len(mn) == 3):
        return False
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in mc + mn):
        return False
    norm_len = math.hypot(*mn)
    if abs(norm_len - 1.0) > 0.05:
        return False
    r_m = math.hypot(mc[0] - t2d[0], mc[1] - t2d[1])
    if not (3.0 <= r_m <= 5.2):
        return False
    # Outward normal must point away from tower center
    out_dot = (mc[0] - t2d[0]) * mn[0] + (mc[1] - t2d[1]) * mn[1]
    return out_dot > 0.5


def frame_geometry(task, agents, scout=SCOUT_NAME, verifier=VERIFIER_NAME, standby_pos=None, marker_info=None):
    """Compute per-drone polar radius/azimuth, tower & 3D marker FOV visibility, and separation."""
    target_2d = task["target"]["target_2d_ned_m"]
    look_at = task["target"]["look_at_world_ned_m"]
    ground_z = float(task["site"]["ground_z_ned_m"])
    if standby_pos is None:
        standby_pos = task["agents"][VERIFIER_NAME]["standby"]["world_ned_m"]
    if marker_info is None:
        marker_info = task["marker_geometry"]

    radii = {}
    azimuths = {}
    agls = {}
    heading_errors = {}
    speeds = {}
    tower_in_frame = {}
    marker_vis = {}
    positions = {}

    for name in NAMES:
        pos = agents[name]["position_world_ned_m"]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        positions[name] = pos
        r_m, az_deg = polar_from_target(target_2d, pos[:2])
        exp_yaw = wrap_deg(inward_yaw_deg(target_2d, pos[:2]))
        radii[name] = r_m
        azimuths[name] = az_deg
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
        tower_in_frame[name] = bool(proj["in_frame"])
        marker_vis[name] = marker_visibility(cam, marker_info) if marker_info is not None else None

    verifier_standby_err = math.dist(positions[verifier], standby_pos)
    min_pair_m = math.dist(positions[scout], positions[verifier])

    return {
        "positions": positions,
        "radii_m": radii,
        "azimuths_deg": azimuths,
        "verifier_standby_error_m": verifier_standby_err,
        "agls_m": agls,
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "target_in_frame": tower_in_frame,
        "all_target_in_frame": all(tower_in_frame.values()),
        "marker_visibility": marker_vis,
        "min_pair_m": min_pair_m,
    }


def _downwash_safe(positions, c):
    pa, pb = positions[SCOUT_NAME], positions[VERIFIER_NAME]
    dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
    dz = abs(pa[2] - pb[2])
    if dz < c["downwash_same_layer_dz_m"]:
        return dxy >= c["min_separation_m"]
    if dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
        return False
    return True


def _extract_frames(trajectory):
    if isinstance(trajectory, dict):
        return trajectory.get("frames", [])
    return list(trajectory)


def evaluate(task, trajectory):
    """Evaluate 2-drone orbit-locate-and-verify purely from observed 3D trajectory + camera FOV."""
    frames = _extract_frames(trajectory)
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    if "marker_geometry" not in task:
        task = build_task_manifest(task)
    c = task["criteria"]
    ground_z = float(task["site"]["ground_z_ned_m"])

    marker_info, marker_grounded = _resolve_marker(task, trajectory)
    nominal_verify = derive_verify_station(task, marker_info) if marker_grounded else None
    marker_az = wrap_360(marker_info["azimuth_deg"]) if marker_grounded else None

    scout_name, verifier_name, standby_pos = _infer_roles(task, frames)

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

    prev_orbit_az = None
    net_orbit_deg = 0.0
    cw_max_deg = 0.0
    cw_rev_deg = 0.0
    ccw_min_deg = 0.0
    ccw_rev_deg = 0.0
    swept_intervals = []
    scout_orbit_frames = 0
    scout_orbit_tower_in_frame = 0
    all_target_in_frame_count = 0

    obs_since_ns = None
    obs_streak_frames = 0
    marker_observed_idx = None
    marker_observed_info = None
    post_obs_arc_deg = 0.0

    sector_cleared_idx = None
    sector_cleared_info = None

    waited_until_observed_ok = True
    waited_until_cleared_ok = True
    standby_max_err_before_clear_m = 0.0
    min_verifier_r_before_clear_m = math.inf

    verify_hold_since = None
    best_verify_hold_s = 0.0
    min_verify_marker_dist_m = math.inf
    best_verify_front_cos = -1.0
    joint_hold_since = None
    cur_joint = 0.0
    final_at_verify = False

    start_summary = None
    final_summary = None

    uv_margin = float(c["scout_marker_uv_margin"])

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires Drone1 and Drone2")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(
            task,
            agents,
            scout=scout_name,
            verifier=verifier_name,
            standby_pos=standby_pos,
            marker_info=marker_info if marker_grounded else None,
        )
        if geom["all_target_in_frame"]:
            all_target_in_frame_count += 1

        points = geom["positions"]
        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            p = points[name]
            agl = ground_z - p[2]
            if agent["collision"]:
                if agl > c["ground_contact_margin_m"]:
                    airborne_collisions.add(name)
                else:
                    ground_contacts.add(name)
            if name in last_position:
                path_length[name] += math.dist(last_position[name], p)
            last_position[name] = p
            timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp

        closest = min(closest, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(points, c)

        scout_pos = points[scout_name]
        ver_pos = points[verifier_name]
        scout_r = geom["radii_m"][scout_name]
        ver_r = geom["radii_m"][verifier_name]
        scout_az = geom["azimuths_deg"][scout_name]
        ver_az = geom["azimuths_deg"][verifier_name]
        scout_alt_ok = c["alt_min_ned_m"] <= scout_pos[2] <= c["alt_max_ned_m"]
        ver_alt_ok = c["alt_min_ned_m"] <= ver_pos[2] <= c["alt_max_ned_m"]

        # Phase 1: Initial staging (safe outside tower, low speed, tower altitude band)
        if index == 0:
            min_stg_r = min(geom["radii_m"].values())
            start_ok = (
                min_stg_r >= c["min_staging_radius_m"]
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and scout_alt_ok
                and ver_alt_ok
            )
            start_summary = {
                "min_staging_radius_m": min_stg_r,
                "max_speed_mps": geom["max_speed_mps"],
                "scout_z_ned_m": scout_pos[2],
                "verifier_z_ned_m": ver_pos[2],
                "pass": start_ok,
            }
            if start_ok:
                reached_phases["staging"] = {"frame": 0, "t_s": 0.0, "min_staging_radius_m": min_stg_r}
                phase_idx = 1

        # Orbit tracking (role-, direction-, and entry-azimuth-agnostic)
        in_orbit_band = (c["orbit_r_min_m"] <= scout_r <= c["orbit_r_max_m"]) and scout_alt_ok
        step_d_az = 0.0
        if in_orbit_band:
            scout_orbit_frames += 1
            if geom["target_in_frame"][scout_name]:
                scout_orbit_tower_in_frame += 1
            if prev_orbit_az is not None:
                step_d_az = wrap_deg(scout_az - prev_orbit_az)
                net_orbit_deg += step_d_az
                cw_max_deg = max(cw_max_deg, net_orbit_deg)
                cw_rev_deg = max(cw_rev_deg, cw_max_deg - net_orbit_deg)
                ccw_min_deg = min(ccw_min_deg, net_orbit_deg)
                ccw_rev_deg = max(ccw_rev_deg, net_orbit_deg - ccw_min_deg)
                if geom["target_in_frame"][scout_name]:
                    add_arc_interval(swept_intervals, prev_orbit_az, step_d_az)
            prev_orbit_az = scout_az
        else:
            prev_orbit_az = None

        # Phase 2: Scout visually observes the 3D red marker in camera FOV while orbiting
        s_vis = geom["marker_visibility"][scout_name]
        if marker_grounded and marker_observed_idx is None and s_vis is not None:
            scout_sees_marker = (
                in_orbit_band
                and s_vis["in_frame"]
                and uv_margin <= s_vis["u"] <= (1.0 - uv_margin)
                and uv_margin <= s_vis["v"] <= (1.0 - uv_margin)
                and s_vis["front_cos"] >= c["scout_marker_min_front_cos"]
                and s_vis["dist_m"] <= c["scout_marker_max_dist_m"]
            )
            if scout_sees_marker:
                if obs_since_ns is None:
                    obs_since_ns = stamp
                    obs_streak_frames = 1
                else:
                    obs_streak_frames += 1
                obs_dur = (stamp - obs_since_ns) / 1e9
                if obs_dur >= c["scout_marker_min_obs_s"] - 1e-6 or (obs_streak_frames >= 2 and obs_dur >= 0.099):
                    marker_observed_idx = index
                    marker_observed_info = {
                        "frame": index,
                        "t_s": t,
                        "scout_azimuth_deg": scout_az,
                        "marker_dist_m": s_vis["dist_m"],
                        "front_cos": s_vis["front_cos"],
                        "uv": [s_vis["u"], s_vis["v"]],
                    }
                    if phase_idx == 1:
                        reached_phases["marker_observed"] = dict(marker_observed_info)
                        phase_idx = 2
            else:
                obs_since_ns = None
                obs_streak_frames = 0

        # Phase 3: Scout flies past the marker and clears its side/sector AFTER visually observing it
        if marker_grounded and marker_observed_idx is not None and sector_cleared_idx is None and index > marker_observed_idx:
            post_obs_arc_deg += step_d_az
            orbit_dir = 1.0 if post_obs_arc_deg >= 0.0 else -1.0
            signed_past_marker = orbit_dir * wrap_deg(scout_az - marker_az)
            dist_to_verify_zone = math.dist(scout_pos, nominal_verify["world_ned_m"])
            if (
                abs(post_obs_arc_deg) >= 15.0
                and signed_past_marker >= c["vacate_sector_deg"]
                and dist_to_verify_zone >= c["vacate_radius_m"]
            ):
                sector_cleared_idx = index
                sector_cleared_info = {
                    "frame": index,
                    "t_s": t,
                    "scout_azimuth_deg": scout_az,
                    "sector_clearance_deg": signed_past_marker,
                    "scout_dist_to_verify_zone_m": dist_to_verify_zone,
                }
                if phase_idx == 2:
                    reached_phases["sector_cleared"] = dict(sector_cleared_info)
                    phase_idx = 3

        # Causal gating on Verifier: hold standby outside tower until marker observed AND sector cleared
        ver_standby_ok = (
            geom["verifier_standby_error_m"] <= c["standby_hold_tol_m"]
            and ver_r >= c["min_standby_radius_m"]
        )
        if marker_observed_idx is None or index < marker_observed_idx:
            if not ver_standby_ok:
                waited_until_observed_ok = False
        if sector_cleared_idx is None or index <= sector_cleared_idx:
            standby_max_err_before_clear_m = max(
                standby_max_err_before_clear_m, geom["verifier_standby_error_m"]
            )
            min_verifier_r_before_clear_m = min(min_verifier_r_before_clear_m, ver_r)
            if not ver_standby_ok:
                waited_until_cleared_ok = False

        # Phase 4: Post-clearance close-up head-on verification & full 360 orbit completion + joint hold
        v_vis = geom["marker_visibility"][verifier_name]
        at_verify = False
        if marker_grounded and sector_cleared_idx is not None and index > sector_cleared_idx and v_vis is not None:
            min_verify_marker_dist_m = min(min_verify_marker_dist_m, v_vis["dist_m"])
            if v_vis["in_frame"]:
                best_verify_front_cos = max(best_verify_front_cos, v_vis["front_cos"])
            at_verify = (
                c["verify_min_dist_m"] <= v_vis["dist_m"] <= c["verify_max_dist_m"]
                and v_vis["in_frame"]
                and abs(v_vis["u"] - 0.5) <= c["verify_fov_center_u_tol"]
                and abs(v_vis["v"] - 0.5) <= c["verify_fov_center_v_tol"]
                and v_vis["front_cos"] >= c["verify_min_front_cos"]
                and ver_alt_ok
                and geom["speeds_mps"][verifier_name] <= c["verify_hold_speed_mps"]
            )
            if at_verify:
                if verify_hold_since is None:
                    verify_hold_since = stamp
                best_verify_hold_s = max(best_verify_hold_s, (stamp - verify_hold_since) / 1e9)
            else:
                verify_hold_since = None

            _, _, _, gap_now = merge_circle_intervals(swept_intervals)
            scout_orbit_done = (
                abs(net_orbit_deg) >= c["min_orbit_arc_deg"] - 1e-6
                and gap_now <= c["max_uncovered_gap_deg"]
                and scout_alt_ok
                and geom["speeds_mps"][scout_name] <= c["max_hold_speed_mps"]
                and math.dist(scout_pos, nominal_verify["world_ned_m"]) >= c["scout_terminal_clear_m"]
            )
            if at_verify and scout_orbit_done:
                if joint_hold_since is None:
                    joint_hold_since = stamp
                cur_joint = (stamp - joint_hold_since) / 1e9
                if (
                    phase_idx == 3
                    and best_verify_hold_s >= c["verify_hold_s"] - 1e-6
                    and cur_joint >= c["joint_hold_s"] - 1e-6
                ):
                    reached_phases["verify_and_orbit_complete"] = {
                        "frame": index,
                        "t_s": t,
                        "verify_marker_dist_m": v_vis["dist_m"],
                        "verify_marker_uv": [v_vis["u"], v_vis["v"]],
                        "verify_front_cos": v_vis["front_cos"],
                        "verify_hold_s": best_verify_hold_s,
                        "joint_hold_s": cur_joint,
                    }
                    phase_idx = 4
            else:
                joint_hold_since = None
                cur_joint = 0.0

        final_at_verify = at_verify
        final_summary = {
            "scout_orbit_arc_deg": abs(net_orbit_deg),
            "orbit_direction_observed": "clockwise" if net_orbit_deg >= 0.0 else "counterclockwise",
            "radii_m": geom["radii_m"],
            "azimuths_deg": geom["azimuths_deg"],
            "verifier_marker_dist_m": v_vis["dist_m"] if v_vis is not None else None,
            "verifier_marker_uv": [v_vis["u"], v_vis["v"]] if (v_vis is not None and v_vis["in_frame"]) else None,
            "verifier_marker_front_cos": v_vis["front_cos"] if v_vis is not None else None,
            "verifier_at_verify": at_verify,
            "max_speed_mps": geom["max_speed_mps"],
        }
        previous = stamp

    merged_union, covered_union_deg, uncovered_intervals, uncovered_gap_deg = merge_circle_intervals(
        swept_intervals
    )
    abs_orbit_arc_deg = abs(net_orbit_deg)
    orbit_dir_observed = "clockwise" if net_orbit_deg >= 0.0 else "counterclockwise"
    max_reverse_deg = cw_rev_deg if net_orbit_deg >= 0.0 else ccw_rev_deg
    scout_tower_in_frame_frac = (
        scout_orbit_tower_in_frame / scout_orbit_frames if scout_orbit_frames > 0 else 0.0
    )
    in_frame_fraction = all_target_in_frame_count / len(frames)

    checks = {
        "marker_3d_grounded": marker_grounded,
        "initial_staging": bool(start_summary and start_summary["pass"]),
        "scout_observed_red_marker": marker_observed_idx is not None,
        "verifier_waited_until_observed": waited_until_observed_ok and marker_observed_idx is not None,
        "scout_cleared_marker_sector": sector_cleared_idx is not None,
        "verifier_waited_until_cleared": waited_until_cleared_ok and sector_cleared_idx is not None,
        "verifier_closeup_centered_hold": (
            best_verify_hold_s >= c["verify_hold_s"] - 1e-6 and final_at_verify
        ),
        "scout_orbit_completed": (
            abs_orbit_arc_deg >= c["min_orbit_arc_deg"] - 1e-6
            and uncovered_gap_deg <= c["max_uncovered_gap_deg"]
            and max_reverse_deg <= c["max_reverse_angle_deg"]
            and scout_tower_in_frame_frac >= c["min_scout_tower_in_frame_fraction"]
        ),
        "joint_terminal_hold": cur_joint >= c["joint_hold_s"] - 1e-6,
        "ordered_milestones_reached": phase_idx == len(task["phase_order"]),
        "tower_in_frame": in_frame_fraction >= c["min_target_in_frame_fraction"],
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
        "inferred_roles": {"scout": scout_name, "verifier": verifier_name},
        "marker": marker_info,
        "marker_observed": marker_observed_info,
        "sector_cleared": sector_cleared_info,
        "standby_max_err_before_clear_m": standby_max_err_before_clear_m,
        "min_verifier_r_before_clear_m": (
            min_verifier_r_before_clear_m if math.isfinite(min_verifier_r_before_clear_m) else None
        ),
        "orbit_direction_observed": orbit_dir_observed,
        "scout_orbit_arc_deg": abs_orbit_arc_deg,
        "covered_union_deg": covered_union_deg,
        "uncovered_gap_deg": uncovered_gap_deg,
        "merged_coverage_intervals_deg": merged_union,
        "uncovered_intervals_deg": uncovered_intervals,
        "max_reverse_angle_deg": max_reverse_deg,
        "scout_tower_in_frame_fraction": scout_tower_in_frame_frac,
        "target_in_frame_fraction": in_frame_fraction,
        "min_verify_marker_dist_m": (
            min_verify_marker_dist_m if math.isfinite(min_verify_marker_dist_m) else None
        ),
        "best_verify_front_cos": best_verify_front_cos if best_verify_front_cos > -1.0 else None,
        "best_verify_hold_s": best_verify_hold_s,
        "joint_terminal_hold_s": cur_joint,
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


def load_trajectory(trajectory_path):
    """Load trajectory dict or frames list from trajectory.json or trajectory.jsonl."""
    path = Path(trajectory_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict) and "frames" in data:
        return data
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported trajectory format in {path}")


def score_directory(directory, spec_path=TASK_SPEC_PATH):
    directory = Path(directory)
    task = build_task_manifest(
        load_spec(directory / "task_spec.json" if (directory / "task_spec.json").is_file() else spec_path)
    )
    traj_path = directory / "trajectory.json"
    if not traj_path.is_file():
        traj_path = directory / "trajectory.jsonl"
    return evaluate(task, load_trajectory(traj_path))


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
