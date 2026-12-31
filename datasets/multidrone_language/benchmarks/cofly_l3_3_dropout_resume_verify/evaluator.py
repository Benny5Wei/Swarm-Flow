"""Observation-driven, role-agnostic evaluator for CoFly-S L3-3 dropout-resume-verify."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
TASK_SPEC_PATH = BENCH_DIR / "task_spec.json"
DEFAULT_SPEC_PATH = TASK_SPEC_PATH
NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")


def load_spec(path: Path | None = None) -> dict:
    """Load task_spec.json."""
    return json.loads(Path(path or TASK_SPEC_PATH).read_text(encoding="utf-8"))


load_task_spec = load_spec


def write_json(path: Path, value: object) -> None:
    """Write deterministic formatted UTF-8 JSON without NaN."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def wrap_deg(degrees: float) -> float:
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


wrap = wrap_deg


def wrap_360(degrees: float) -> float:
    """Wrap angle to [0, 360)."""
    return float(degrees) % 360.0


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
    forward = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(forward[1], forward[0]))


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    """Build NED quaternion xyzw from yaw (deg, +N->+E) and pitch (deg, +up/-down)."""
    hy = math.radians(float(yaw_deg)) / 2.0
    hp = math.radians(float(pitch_deg)) / 2.0
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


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


def polar_from_target(target_2d: list[float], point_xy: list[float]) -> tuple[float, float]:
    """Return horizontal radius (m) and NED azimuth in [0, 360) deg (+N=0, +E=90)."""
    dx = point_xy[0] - target_2d[0]
    dy = point_xy[1] - target_2d[1]
    return math.hypot(dx, dy), wrap_360(math.degrees(math.atan2(dy, dx)))


def inward_yaw_deg(target_2d: list[float], point_xy: list[float]) -> float:
    """Return NED yaw (deg) pointing inward from point_xy toward target_2d."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def ring_point_ned(target_2d: list[float], radius_m: float, az_ned_deg: float, z_ned_m: float) -> list[float]:
    """Convert polar offset around target_2d into world NED coordinates [x, y, z]."""
    rad = math.radians(float(az_ned_deg))
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _smooth01(t: float) -> float:
    f = _clamp01(t)
    return f * f * (3.0 - 2.0 * f)


def coast_surface_z_ned(x: float, y: float) -> float:
    """Return CoastTerrain / Sea surface elevation in NED m (matching build_ue.py coast)."""
    shore = -38.0 + 22.0 * math.sin(0.031 * x) + 4.0 * math.sin(0.11 * x)
    d = y - shore
    land = _smooth01((d + 8.0) / 21.0)
    hummocks = (
        2.8 * math.sin(x * 0.064) * math.cos(y * 0.088)
        + 1.5 * math.cos(0.08 * x + 0.13 * y)
        + 0.34 * math.sin(0.36 * x + 0.2 * y)
    )
    height_ue = -5.0 + land * (
        5.0
        + _smooth01((math.hypot(x, y) - 24.0) / 36.0)
        * (
            hummocks
            + _smooth01((d - 39.0) / 88.0) * (12.0 + 7.0 * math.sin(x * 0.069))
            + _smooth01((d - 125.0) / 176.0) * (48.0 + 19.0 * math.cos(x * 0.042) + 11.0 * math.sin(y * 0.023))
        )
    )
    # Sea plane sits at z_ue = -2.5m -> z_ned = +2.5m
    return min(-height_ue, 2.5)


def _wall_face_label(az_deg: float) -> str:
    dirs = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")
    idx = int((wrap_360(az_deg) + 22.5) // 45.0) % 8
    return dirs[idx]


def compute_marker_geometry(
    spec: dict,
    azimuth_deg: float | None = None,
    z_ned_m: float | None = None,
    wall_radius_m: float | None = None,
) -> dict:
    """Compute exact 3D pose of the orange-red anomaly marker mounted flush on CoastLighthouse cylinder."""
    t2d = spec["target"]["target_2d_ned_m"]
    m_cfg = spec["marker"]
    req_az = wrap_360(
        azimuth_deg
        if azimuth_deg is not None
        else m_cfg.get("azimuth_deg", spec["parameters"].get("marker_azimuth_deg", 285.0))
    )
    r_wall = float(wall_radius_m if wall_radius_m is not None else m_cfg.get("wall_radius_m", 2.88))
    z_marker = float(z_ned_m if z_ned_m is not None else m_cfg.get("z_ned_m", spec["site"]["beacon_k2_z_ned_m"]))
    r_frame = float(m_cfg.get("frame_center_radius_m", r_wall - 0.09))
    r_marker = float(m_cfg.get("marker_center_radius_m", r_wall + 0.08))

    rad = math.radians(req_az)
    ca, sa = math.cos(rad), math.sin(rad)
    normal = [ca, sa, 0.0]
    wall_yaw_deg = wrap_deg(req_az)
    center = [float(t2d[0] + r_marker * ca), float(t2d[1] + r_marker * sa), z_marker]
    frame_center = [float(t2d[0] + r_frame * ca), float(t2d[1] + r_frame * sa), z_marker]

    return {
        "actor_name": m_cfg.get("actor_name", "TowerRedMarker"),
        "frame_actor_name": m_cfg.get("frame_actor_name", "TowerRedMarkerFrame"),
        "asset_name": m_cfg.get("asset_name", "Cube"),
        "color_label": m_cfg.get("color_label", "orange_red"),
        "wall_face": _wall_face_label(req_az),
        "requested_azimuth_deg": req_az,
        "azimuth_deg": req_az,
        "wall_yaw_deg": wall_yaw_deg,
        "wall_radius_m": r_wall,
        "center_world_ned_m": center,
        "frame_center_world_ned_m": frame_center,
        "normal_ned": normal,
        "size_m": [float(v) for v in m_cfg.get("size_m", [0.16, 1.96, 1.20])],
        "frame_size_m": [float(v) for v in m_cfg.get("frame_size_m", [0.30, 2.28, 1.48])],
        "spawned": True,
    }


def derive_verify_station(task: dict, marker_info: dict | None = None) -> dict:
    """Derive nominal close-up head-on verification station directly in front of the 3D marker."""
    marker = marker_info if marker_info is not None else task["marker_geometry"]
    t2d = task["target"]["target_2d_ned_m"]
    params = task["parameters"]
    standoff = float(params.get("verify_standoff_m", 4.0))
    z_ver = float(params.get("verify_z_ned_m", marker["center_world_ned_m"][2] - 0.42))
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


def build_task_manifest(
    spec: dict | None = None,
    ground_z_ned_m: float | None = None,
    marker_z_ned_m: float | None = None,
    wall_radius_m: float | None = None,
    marker_azimuth_deg: float | None = None,
) -> dict:
    """Build complete task manifest including 3D marker geometry and nominal controller staging."""
    task = copy.deepcopy(spec if spec is not None else load_spec())
    if ground_z_ned_m is not None:
        task["site"]["ground_z_ned_m"] = float(ground_z_ned_m)
    if marker_z_ned_m is not None:
        task["site"]["beacon_k2_z_ned_m"] = float(marker_z_ned_m)
        task["marker"]["z_ned_m"] = float(marker_z_ned_m)
    if wall_radius_m is not None:
        task["site"]["beacon_k2_radius_m"] = float(wall_radius_m)
        task["marker"]["wall_radius_m"] = float(wall_radius_m)
        task["marker"]["frame_center_radius_m"] = float(wall_radius_m) - 0.09
        task["marker"]["marker_center_radius_m"] = float(wall_radius_m) + 0.08
    if marker_azimuth_deg is not None:
        az_c = wrap_360(marker_azimuth_deg)
        task["marker"]["azimuth_deg"] = az_c
        task["parameters"]["marker_azimuth_deg"] = az_c

    marker_geom = compute_marker_geometry(task)
    task["marker_geometry"] = marker_geom

    t2d = task["target"]["target_2d_ned_m"]
    params = task["parameters"]
    r_orb = float(params["orbit_radius_m"])
    z_orb = float(params["orbit_z_ned_m"])
    r_stg = float(params.get("staging_radius_m", 22.0))
    r_stby = float(params.get("standby_radius_m", 23.5))
    az_m = marker_geom["azimuth_deg"]

    # Default nominal sector layout centered cleanly around marker_azimuth_deg (at 285 -> 0/120/240 & 255)
    az_d3 = wrap_360(az_m - 45.0)
    az_d2 = wrap_360(az_d3 - 120.0)
    az_d1 = wrap_360(az_d2 - 120.0)
    az_d4 = wrap_360(az_m + float(params.get("standby_offset_deg", -30.0)))
    dropout_az = wrap_360(az_m + float(params.get("dropout_offset_deg", 10.0)))

    nominal_starts = {
        "Drone1": (r_stg, az_d1, az_d1, az_d1 + 122.0),
        "Drone2": (r_stg, az_d2, az_d2, az_d2 + 121.5),
        "Drone3": (r_stg, az_d3, az_d3, az_d3 + 120.0),
    }

    agents = {}
    for name in ("Drone1", "Drone2", "Drone3"):
        r0, stg_az, start_az, end_az = nominal_starts[name]
        p0 = ring_point_ned(t2d, r0, stg_az, z_orb)
        y0 = wrap_deg(inward_yaw_deg(t2d, p0[:2]))
        p_ent = ring_point_ned(t2d, r_orb, start_az, z_orb)
        agents[name] = {
            "role": task["roles"][name]["role"],
            "staging_polar": [r0, stg_az],
            "start": {"world_ned_m": p0, "azimuth_deg": stg_az, "yaw_deg": y0},
            "orbit_entry": {
                "world_ned_m": p_ent,
                "azimuth_deg": start_az,
                "yaw_deg": wrap_deg(inward_yaw_deg(t2d, p_ent[:2])),
            },
            "start_az_deg": start_az,
            "end_az_deg": end_az,
            "resume_end_az_deg": az_d3 + 121.5 if name == "Drone2" else None,
        }

    p4 = ring_point_ned(t2d, r_stby, az_d4, z_orb)
    y4 = wrap_deg(inward_yaw_deg(t2d, p4[:2]))
    agents["Drone4"] = {
        "role": task["roles"]["Drone4"]["role"],
        "staging_polar": [r_stby, az_d4],
        "start": {"world_ned_m": p4, "azimuth_deg": az_d4, "yaw_deg": y4},
        "standby": {"world_ned_m": p4, "azimuth_deg": az_d4, "yaw_deg": y4},
        "nominal_verify_station": derive_verify_station(task, marker_geom),
    }
    task["nominal_dropout"] = {
        "agent": "Drone3",
        "resume_agent": "Drone2",
        "verifier_agent": "Drone4",
        "dropout_az_deg": dropout_az,
        "park_radius_m": float(params.get("park_radius_m", 27.5)),
        "park_z_ned_m": float(params.get("park_z_ned_m", z_orb)),
    }
    task["agents"] = agents
    return task


def initial_staging_positions(task: dict) -> dict[str, list[float]]:
    """Return initial outer staging world NED positions for all drones."""
    if "agents" not in task:
        task = build_task_manifest(task)
    return {n: list(task["agents"][n]["start"]["world_ned_m"]) for n in task["names"]}


def marker_visibility(camera: dict, marker_info: dict) -> dict:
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


def merge_circle_intervals(
    intervals: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], float, list[tuple[float, float]], float]:
    """Merge [start, end] intervals inside [0, 360] and compute covered deg + uncovered gaps."""
    clean: list[tuple[float, float]] = []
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
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for a, b in merged:
        if a > cursor + 1e-6:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < 360.0 - 1e-6:
        gaps.append((cursor, 360.0))
    uncovered = max(0.0, 360.0 - covered)
    return merged, covered, gaps, uncovered


def add_arc_interval(intervals: list[tuple[float, float]], az_start_deg: float, signed_delta_deg: float) -> None:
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


def interval_covers_arc(merged_intervals: list[tuple[float, float]], start_deg: float, signed_delta_deg: float) -> bool:
    """Return True if merged_intervals completely cover the directed arc [start_deg, start_deg + signed_delta_deg]."""
    req: list[tuple[float, float]] = []
    add_arc_interval(req, start_deg, signed_delta_deg)
    if not req:
        return True
    for ra, rb in req:
        covered_piece = any(ma <= ra + 1e-3 and mb >= rb - 1e-3 for ma, mb in merged_intervals)
        if not covered_piece:
            return False
    return True


def interval_intersection(
    a_intervals: list[tuple[float, float]], b_intervals: list[tuple[float, float]]
) -> tuple[list[tuple[float, float]], float]:
    """Compute merged overlap intervals and total overlap degrees between two interval sets."""
    ma, _, _, _ = merge_circle_intervals(a_intervals)
    mb, _, _, _ = merge_circle_intervals(b_intervals)
    overlaps: list[tuple[float, float]] = []
    for a0, a1 in ma:
        for b0, b1 in mb:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo + 1e-6:
                overlaps.append((lo, hi))
    merged, total_deg, _, _ = merge_circle_intervals(overlaps)
    return merged, total_deg


def compute_seam_overlaps(per_drone_intervals: dict[str, list[tuple[float, float]]]) -> dict:
    """Compute pairwise overlap segments across orbiters, collapsing 0/360 wrap seams."""
    orbit_agents = list(per_drone_intervals.keys())
    all_overlaps: list[tuple[float, float]] = []
    pair_totals: dict[str, float] = {}
    for i, a in enumerate(orbit_agents):
        for b in orbit_agents[i + 1:]:
            ov, tot = interval_intersection(per_drone_intervals[a], per_drone_intervals[b])
            pair_totals[f"{a}&{b}"] = tot
            all_overlaps.extend(ov)
    merged_ov, total_ov_deg, _, _ = merge_circle_intervals(all_overlaps)
    seam_spans = list(merged_ov)
    if len(seam_spans) >= 2 and abs(seam_spans[0][0] - 0.0) < 1e-5 and abs(seam_spans[-1][1] - 360.0) < 1e-5:
        wrapped_len = (seam_spans[0][1] - seam_spans[0][0]) + (seam_spans[-1][1] - seam_spans[-1][0])
        other_max = max((b - a for a, b in seam_spans[1:-1]), default=0.0)
        max_single = max(wrapped_len, other_max)
    else:
        max_single = max((b - a for a, b in seam_spans), default=0.0)
    return {
        "pair_totals_deg": pair_totals,
        "merged_overlap_intervals_deg": merged_ov,
        "total_seam_overlap_deg": total_ov_deg,
        "max_single_seam_overlap_deg": max_single,
    }


def _downwash_safe(positions: dict[str, list[float]], names: list[str], c: dict) -> bool:
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                if dxy < c["min_separation_m"]:
                    return False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                return False
    return True


def _validate_marker_mount(task: dict, marker: dict | None) -> bool:
    """Verify the 3D orange-red marker is physically mounted on the CoastLighthouse exterior wall."""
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
    if not (2.2 <= r_m <= 3.6):
        return False
    if not (-16.5 <= mc[2] <= -2.0):
        return False
    out_dot = (mc[0] - t2d[0]) * mn[0] + (mc[1] - t2d[1]) * mn[1]
    return out_dot > 0.5


def _resolve_marker(task: dict, payload: list[dict] | dict) -> tuple[dict | None, bool]:
    """Resolve active 3D marker from trajectory scene_objects (live UE readback) or task manifest."""
    if isinstance(payload, dict) and "scene_objects" in payload:
        scene_objs = payload["scene_objects"]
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


def frame_geometry(task: dict, agents: dict, marker_info: dict | None = None) -> dict:
    """Compute per-drone polar radius/azimuth, tower & 3D marker FOV visibility, AGL, and separation."""
    names = sorted(agents.keys())
    target_2d = task["target"]["target_2d_ned_m"]
    look_at = task["target"]["look_at_world_ned_m"]
    if marker_info is None:
        marker_info = task.get("marker_geometry")

    positions: dict[str, list[float]] = {}
    radii: dict[str, float] = {}
    azimuths: dict[str, float] = {}
    agls: dict[str, float] = {}
    heading_errors: dict[str, float] = {}
    speeds: dict[str, float] = {}
    tower_in_frame: dict[str, bool] = {}
    marker_vis: dict[str, dict | None] = {}

    for name in names:
        pos = [float(v) for v in agents[name]["position_world_ned_m"]]
        vel = [float(v) for v in agents[name]["velocity_world_ned_mps"]]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        positions[name] = pos
        r_m, az_deg = polar_from_target(target_2d, pos[:2])
        exp_yaw = wrap_deg(inward_yaw_deg(target_2d, pos[:2]))
        radii[name] = r_m
        azimuths[name] = az_deg
        agls[name] = coast_surface_z_ned(pos[0], pos[1]) - pos[2]
        heading_errors[name] = abs(wrap_deg(yaw - exp_yaw))
        speeds[name] = math.hypot(*vel)
        cam = agents[name].get("camera")
        if cam:
            proj = projection(
                look_at,
                cam["position_world_ned_m"],
                cam["quaternion_xyzw"],
                cam["hfov_deg"],
                cam["size_px"][0] / cam["size_px"][1],
            )
            tower_in_frame[name] = bool(proj["in_frame"])
            marker_vis[name] = marker_visibility(cam, marker_info) if marker_info is not None else None
        else:
            tower_in_frame[name] = False
            marker_vis[name] = None

    min_pair = math.inf
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            min_pair = min(min_pair, math.dist(positions[a], positions[b]))

    return {
        "positions": positions,
        "radii_m": radii,
        "azimuths_deg": azimuths,
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "target_in_frame": tower_in_frame,
        "marker_visibility": marker_vis,
        "min_pair_m": min_pair,
    }


def _infer_roles(task: dict, frames: list[dict], marker_info: dict | None) -> tuple[list[str], str, str, list[str], list[float]]:
    """Role-agnostically infer (orbit_drones, standby_verifier, dropout_agent, active_orbiters, standby_pos)."""
    names = sorted(frames[0]["agents"].keys())
    t2d = task["target"]["target_2d_ned_m"]
    c = task["criteria"]
    r_min, r_max = float(c["orbit_r_min_m"]), float(c["orbit_r_max_m"])
    alt_min, alt_max = float(c["alt_min_ned_m"]), float(c["alt_max_ned_m"])

    orbit_arc = dict.fromkeys(names, 0.0)
    verify_close_frames = dict.fromkeys(names, 0)
    prev_az: dict[str, float | None] = dict.fromkeys(names, None)

    for f in frames:
        for n in names:
            ag = f["agents"][n]
            pos = ag["position_world_ned_m"]
            r_m, az = polar_from_target(t2d, pos[:2])
            in_band = (r_min <= r_m <= r_max) and (alt_min <= pos[2] <= alt_max)
            if in_band:
                if prev_az[n] is not None:
                    d_az = abs(wrap_deg(az - prev_az[n]))
                    if d_az <= c["max_step_az_deg"]:
                        orbit_arc[n] += d_az
                prev_az[n] = az
            else:
                prev_az[n] = None

            if marker_info is not None and ag.get("camera"):
                vis = marker_visibility(ag["camera"], marker_info)
                if vis["in_frame"] and vis["dist_m"] <= c["verify_max_dist_m"] and vis["front_cos"] >= 0.7:
                    verify_close_frames[n] += 1

    final_r = {n: polar_from_target(t2d, frames[-1]["agents"][n]["position_world_ned_m"][:2])[0] for n in names}

    # Verifier spends minimal arc sweeping the orbit ring and/or closes in on the 3D marker
    verifier_agent = min(names, key=lambda n: (round(orbit_arc[n], 2), -verify_close_frames[n]))
    orbit_drones = [n for n in names if n != verifier_agent]
    # Dropout orbiter exits radially outward to park at the largest terminal radius among orbiters
    dropout_agent = max(orbit_drones, key=lambda n: final_r[n])
    active_orbiters = [n for n in orbit_drones if n != dropout_agent]
    standby_pos = [float(v) for v in frames[0]["agents"][verifier_agent]["position_world_ned_m"]]
    return orbit_drones, verifier_agent, dropout_agent, active_orbiters, standby_pos


def _detect_kinematic_dropout(task: dict, frames: list[dict], dropout_agent: str) -> dict | None:
    """Detect mid-orbit radial fault exit of `dropout_agent` purely from observed 3D trajectory."""
    t2d = task["target"]["target_2d_ned_m"]
    c = task["criteria"]
    r_min, r_max = float(c["orbit_r_min_m"]), float(c["orbit_r_max_m"])
    alt_min, alt_max = float(c["alt_min_ned_m"]), float(c["alt_max_ned_m"])
    first_ns = int(frames[0]["simulation_timestamp_ns"])

    radii = []
    azimuths = []
    in_band_flags = []
    for f in frames:
        pos = f["agents"][dropout_agent]["position_world_ned_m"]
        r_m, az = polar_from_target(t2d, pos[:2])
        radii.append(r_m)
        azimuths.append(az)
        in_band_flags.append((r_min <= r_m <= r_max) and (alt_min <= pos[2] <= alt_max))

    first_band_idx = next((i for i, ok in enumerate(in_band_flags) if ok), None)
    if first_band_idx is None:
        return None

    # Find sustained exit past orbit band
    pre_band_radii = []
    exit_confirm_idx = None
    for i in range(first_band_idx, len(frames)):
        if in_band_flags[i]:
            pre_band_radii.append(radii[i])
        if pre_band_radii:
            r_med = sorted(pre_band_radii)[len(pre_band_radii) // 2]
            exit_thresh = max(r_max + 0.5, r_med + 2.5)
            if radii[i] >= exit_thresh and all(radii[k] >= r_med + 1.8 for k in range(i, len(frames))):
                exit_confirm_idx = i
                break

    if exit_confirm_idx is None:
        return None

    pre_slice = sorted(radii[j] for j in range(first_band_idx, exit_confirm_idx) if in_band_flags[j])
    r_orbit_ref = pre_slice[len(pre_slice) // 2] if pre_slice else radii[first_band_idx]

    # Walk backward from exit_confirm_idx to find the moment radial departure began
    dropout_idx = exit_confirm_idx
    for j in range(exit_confirm_idx, first_band_idx - 1, -1):
        if radii[j] <= r_orbit_ref + 0.45:
            dropout_idx = j
            break

    # Require it actually orbited before dropping out
    if radii[-1] < max(float(c["min_outer_park_radius_m"]), r_orbit_ref + float(c["min_dropout_exit_delta_r_m"])):
        park_ok_r = False
    else:
        park_ok_r = True

    stamp = int(frames[dropout_idx]["simulation_timestamp_ns"])
    return {
        "frame": dropout_idx,
        "t_s": (stamp - first_ns) / 1e9,
        "dropout_az_deg": azimuths[dropout_idx],
        "r_orbit_ref_m": r_orbit_ref,
        "final_radius_m": radii[-1],
        "park_radius_ok": park_ok_r,
    }


def _extract_frames(payload: list[dict] | dict) -> list[dict]:
    if isinstance(payload, dict):
        return list(payload.get("frames", []))
    return list(payload)


def evaluate(task: dict, payload: list[dict] | dict) -> dict:
    """Evaluate 4-drone dropout-resume-verify purely from observed 3D trajectory, FOV, and 3D marker."""
    frames = _extract_frames(payload)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    if "marker_geometry" not in task:
        task = build_task_manifest(task)

    c = task["criteria"]
    phase_order = list(task["phase_order"])
    names = sorted(frames[0]["agents"].keys())
    if len(names) != 4:
        return {"success": False, "reason": f"expected_4_drones_got_{len(names)}"}

    marker_info, marker_grounded = _resolve_marker(task, payload)
    nominal_verify = derive_verify_station(task, marker_info) if marker_grounded else None
    marker_az = wrap_360(marker_info["azimuth_deg"]) if marker_grounded else None

    orbit_drones, verifier_agent, dropout_agent, active_orbiters, standby_pos = _infer_roles(
        task, frames, marker_info if marker_grounded else None
    )
    dropout_info = _detect_kinematic_dropout(task, frames, dropout_agent)
    dropout_idx = dropout_info["frame"] if dropout_info is not None else None
    dropout_az_obs = dropout_info["dropout_az_deg"] if dropout_info is not None else None
    r_orbit_ref = dropout_info["r_orbit_ref_m"] if dropout_info is not None else float(task["parameters"]["orbit_radius_m"])

    # Determine dominant orbit direction (+1 CW / -1 CCW) purely from net signed sweep
    t2d = task["target"]["target_2d_ned_m"]
    r_min, r_max = float(c["orbit_r_min_m"]), float(c["orbit_r_max_m"])
    alt_min, alt_max = float(c["alt_min_ned_m"]), float(c["alt_max_ned_m"])
    net_signed_total = 0.0
    prev_dir_az: dict[str, float | None] = dict.fromkeys(orbit_drones, None)
    for idx, f in enumerate(frames):
        for n in orbit_drones:
            if n == dropout_agent and dropout_idx is not None and idx > dropout_idx:
                prev_dir_az[n] = None
                continue
            pos = f["agents"][n]["position_world_ned_m"]
            r_m, az = polar_from_target(t2d, pos[:2])
            if r_min <= r_m <= r_max and alt_min <= pos[2] <= alt_max:
                if prev_dir_az[n] is not None:
                    d_az = wrap_deg(az - prev_dir_az[n])
                    if abs(d_az) <= c["max_step_az_deg"]:
                        net_signed_total += d_az
                prev_dir_az[n] = az
            else:
                prev_dir_az[n] = None
    orbit_dir = 1.0 if net_signed_total >= 0.0 else -1.0
    orbit_dir_label = "clockwise" if orbit_dir > 0.0 else "counterclockwise"

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest_sep = math.inf
    min_agl_obs = math.inf
    downwash_ok = True
    airborne_collisions: set[str] = set()
    ground_contacts: set[str] = set()
    path_length = dict.fromkeys(names, 0.0)
    last_pos: dict[str, list[float]] = {}

    reached_phases: dict[str, dict] = {}
    phase_idx = 0

    prev_orbit_az: dict[str, float | None] = dict.fromkeys(orbit_drones, None)
    cum_signed_arc = dict.fromkeys(orbit_drones, 0.0)
    peak_dir_arc = dict.fromkeys(orbit_drones, 0.0)
    max_reverse_by_drone = dict.fromkeys(orbit_drones, 0.0)
    per_drone_intervals: dict[str, list[tuple[float, float]]] = {n: [] for n in orbit_drones}
    swept_intervals: list[tuple[float, float]] = []
    post_dropout_intervals: dict[str, list[tuple[float, float]]] = {n: [] for n in active_orbiters}

    orbit_frames_total = 0
    orbit_tower_in_frame_total = 0
    active_in_frame_count = 0

    obs_since_ns: int | None = None
    obs_streak = 0
    obs_cand_agent: str | None = None
    marker_observed_idx: int | None = None
    marker_observed_info: dict | None = None

    dropout_exited_idx: int | None = None
    dropout_exited_info: dict | None = None
    sector_cleared_idx: int | None = None
    sector_cleared_info: dict | None = None

    waited_until_observed_ok = True
    waited_until_cleared_ok = True
    standby_max_err_before_clear_m = 0.0

    verify_hold_since: int | None = None
    best_verify_hold_s = 0.0
    min_verify_marker_dist_m = math.inf
    best_verify_front_cos = -1.0
    joint_hold_since: int | None = None
    best_joint_hold_s = 0.0
    final_at_verify = False

    start_summary = None
    final_summary = None
    uv_margin = float(c["scout_marker_uv_margin"])

    for idx, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Frame {idx}: expected {names}, got {sorted(agents)}")

        gap_s = (stamp - prev_ns) / 1e9
        if idx > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (idx == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        geom = frame_geometry(task, agents, marker_info=marker_info if marker_grounded else None)
        min_agl_obs = min(min_agl_obs, geom["min_agl_m"])

        for n in names:
            ag = agents[n]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"{n}: missing bool collision observation")
            pos = geom["positions"][n]
            if ag["collision"]:
                (airborne_collisions if geom["agls_m"][n] > c["ground_contact_margin_m"] else ground_contacts).add(n)
            if n in last_pos:
                path_length[n] += math.dist(last_pos[n], pos)
            last_pos[n] = pos
            cam = ag.get("camera")
            if cam is not None:
                timestamps_ok &= int(cam["simulation_timestamp_ns"]) == stamp

        closest_sep = min(closest_sep, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(geom["positions"], names, c)

        # Active in-frame tracking: active orbiters + dropout before exit + verifier post-clear
        frame_ok = all(geom["target_in_frame"][n] for n in active_orbiters)
        if dropout_idx is None or idx <= dropout_idx:
            frame_ok &= geom["target_in_frame"][dropout_agent]
        if sector_cleared_idx is not None and idx > sector_cleared_idx:
            frame_ok &= geom["target_in_frame"][verifier_agent]
        if frame_ok:
            active_in_frame_count += 1

        # Phase 0: Initial outer staging
        if idx == 0:
            min_stg_r = min(geom["radii_m"].values())
            alts_ok = all(alt_min <= geom["positions"][n][2] <= alt_max for n in names)
            start_ok = (
                min_stg_r >= c["min_staging_radius_m"]
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and alts_ok
                and geom["min_agl_m"] >= c["min_agl_m"]
            )
            start_summary = {
                "min_staging_radius_m": min_stg_r,
                "max_speed_mps": geom["max_speed_mps"],
                "min_agl_m": geom["min_agl_m"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["staging"] = {"frame": 0, "t_s": 0.0, "min_staging_radius_m": min_stg_r}
                phase_idx = 1

        # Orbit arc accumulation across the 3 orbiters (dropout stops at dropout_idx)
        in_band_now: dict[str, bool] = {}
        for n in orbit_drones:
            pos = geom["positions"][n]
            r_n = geom["radii_m"][n]
            az_n = geom["azimuths_deg"][n]
            on_ring = (r_min <= r_n <= r_max) and (alt_min <= pos[2] <= alt_max)
            in_band_now[n] = on_ring
            if n == dropout_agent and dropout_idx is not None and idx > dropout_idx:
                prev_orbit_az[n] = None
                continue
            if on_ring:
                orbit_frames_total += 1
                if geom["target_in_frame"][n]:
                    orbit_tower_in_frame_total += 1
                if prev_orbit_az[n] is not None:
                    d_az = wrap_deg(az_n - prev_orbit_az[n])
                    if abs(d_az) <= c["max_step_az_deg"]:
                        step_dir = orbit_dir * d_az
                        cum_signed_arc[n] += step_dir
                        peak_dir_arc[n] = max(peak_dir_arc[n], cum_signed_arc[n])
                        max_reverse_by_drone[n] = max(max_reverse_by_drone[n], peak_dir_arc[n] - cum_signed_arc[n])
                        if step_dir > 0.0 and geom["target_in_frame"][n]:
                            add_arc_interval(swept_intervals, prev_orbit_az[n], d_az)
                            add_arc_interval(per_drone_intervals[n], prev_orbit_az[n], d_az)
                            if dropout_idx is not None and idx > dropout_idx and n in post_dropout_intervals:
                                add_arc_interval(post_dropout_intervals[n], prev_orbit_az[n], d_az)
                prev_orbit_az[n] = az_n
            else:
                prev_orbit_az[n] = None

        # Phase 1: An orbiting drone visually observes the 3D orange-red marker in camera FOV
        if marker_grounded and marker_observed_idx is None:
            best_obs = None
            for n in orbit_drones:
                if n == dropout_agent and dropout_idx is not None and idx > dropout_idx:
                    continue
                vis = geom["marker_visibility"][n]
                if (
                    in_band_now[n]
                    and vis is not None
                    and vis["in_frame"]
                    and uv_margin <= vis["u"] <= (1.0 - uv_margin)
                    and uv_margin <= vis["v"] <= (1.0 - uv_margin)
                    and vis["front_cos"] >= c["scout_marker_min_front_cos"]
                    and vis["dist_m"] <= c["scout_marker_max_dist_m"]
                ):
                    if best_obs is None or vis["front_cos"] > best_obs[1]["front_cos"]:
                        best_obs = (n, vis)
            if best_obs is not None:
                n_obs, v_obs = best_obs
                if obs_cand_agent == n_obs and obs_since_ns is not None:
                    obs_streak += 1
                else:
                    obs_cand_agent = n_obs
                    obs_since_ns = stamp
                    obs_streak = 1
                obs_dur = (stamp - obs_since_ns) / 1e9
                if obs_dur >= c["scout_marker_min_obs_s"] - 1e-6 or (obs_streak >= 2 and obs_dur >= 0.099):
                    marker_observed_idx = idx
                    marker_observed_info = {
                        "frame": idx,
                        "t_s": t_s,
                        "observer_agent": n_obs,
                        "observer_azimuth_deg": geom["azimuths_deg"][n_obs],
                        "marker_dist_m": v_obs["dist_m"],
                        "front_cos": v_obs["front_cos"],
                        "uv": [v_obs["u"], v_obs["v"]],
                    }
                    if phase_idx == 1:
                        reached_phases["marker_observed"] = dict(marker_observed_info)
                        phase_idx = 2
            else:
                obs_cand_agent = None
                obs_since_ns = None
                obs_streak = 0

        # Phase 2: Dropout orbiter aborts mid-orbit and exits radially beyond orbit ring
        if (
            marker_grounded
            and dropout_idx is not None
            and idx > dropout_idx
            and dropout_exited_idx is None
            and geom["radii_m"][dropout_agent] >= max(r_max, r_orbit_ref + 4.0)
        ):
            dropout_exited_idx = idx
            dropout_exited_info = {
                "frame": idx,
                "t_s": t_s,
                "dropout_agent": dropout_agent,
                "dropout_az_deg": dropout_az_obs,
                "exit_radius_m": geom["radii_m"][dropout_agent],
            }
            if phase_idx == 2:
                reached_phases["dropout_exited"] = dict(dropout_exited_info)
                phase_idx = 3

        # Phase 3: Marker sector cleared (dropout exited, marker wedge swept, all orbiters clear of marker zone)
        merged_now, covered_now, _, gap_now = merge_circle_intervals(swept_intervals)
        if (
            marker_grounded
            and marker_observed_idx is not None
            and dropout_exited_idx is not None
            and sector_cleared_idx is None
            and idx > marker_observed_idx
            and idx >= dropout_exited_idx
        ):
            dp_pos = geom["positions"][dropout_agent]
            dp_clear = (
                math.dist(dp_pos, nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                and math.dist(dp_pos, marker_info["center_world_ned_m"]) >= c["vacate_radius_m"]
            )
            peers_clear = all(
                math.dist(geom["positions"][n], nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                and math.dist(geom["positions"][n], marker_info["center_world_ned_m"]) >= c["vacate_radius_m"]
                and abs(wrap_deg(geom["azimuths_deg"][n] - marker_az)) >= c["vacate_sector_deg"]
                for n in active_orbiters
            )
            wedge_swept = interval_covers_arc(merged_now, marker_az, orbit_dir * c["vacate_sector_deg"])
            if dp_clear and peers_clear and wedge_swept:
                sector_cleared_idx = idx
                sector_cleared_info = {
                    "frame": idx,
                    "t_s": t_s,
                    "dropout_radius_m": geom["radii_m"][dropout_agent],
                    "active_orbiter_azimuths_deg": {n: geom["azimuths_deg"][n] for n in active_orbiters},
                }
                if phase_idx == 3:
                    reached_phases["sector_cleared"] = dict(sector_cleared_info)
                    phase_idx = 4

        # Strict causal gating on standby verifier before observation and before sector clear
        stby_err_now = math.dist(geom["positions"][verifier_agent], standby_pos)
        ver_standby_ok = (
            stby_err_now <= c["standby_hold_tol_m"]
            and geom["radii_m"][verifier_agent] >= c["min_standby_radius_m"]
        )
        if marker_observed_idx is None or idx < marker_observed_idx:
            if not ver_standby_ok:
                waited_until_observed_ok = False
        if sector_cleared_idx is None or idx <= sector_cleared_idx:
            standby_max_err_before_clear_m = max(standby_max_err_before_clear_m, stby_err_now)
            if not ver_standby_ok:
                waited_until_cleared_ok = False

        # Phase 4: Post-clear close-up centered FOV verify hold + full 360 coverage + joint terminal hold
        v_vis = geom["marker_visibility"][verifier_agent]
        at_verify = False
        if marker_grounded and sector_cleared_idx is not None and idx > sector_cleared_idx and v_vis is not None:
            min_verify_marker_dist_m = min(min_verify_marker_dist_m, v_vis["dist_m"])
            if v_vis["in_frame"]:
                best_verify_front_cos = max(best_verify_front_cos, v_vis["front_cos"])
            ver_alt_ok = alt_min <= geom["positions"][verifier_agent][2] <= alt_max
            at_verify = (
                c["verify_min_dist_m"] <= v_vis["dist_m"] <= c["verify_max_dist_m"]
                and v_vis["in_frame"]
                and abs(v_vis["u"] - 0.5) <= c["verify_fov_center_u_tol"]
                and abs(v_vis["v"] - 0.5) <= c["verify_fov_center_v_tol"]
                and v_vis["front_cos"] >= c["verify_min_front_cos"]
                and ver_alt_ok
                and geom["speeds_mps"][verifier_agent] <= c["verify_hold_speed_mps"]
            )
            if at_verify:
                if verify_hold_since is None:
                    verify_hold_since = stamp
                best_verify_hold_s = max(best_verify_hold_s, (stamp - verify_hold_since) / 1e9)
            else:
                verify_hold_since = None

            orbiters_settled = (
                covered_now >= c["min_target_coverage_deg"]
                and gap_now <= c["max_uncovered_gap_deg"]
                and all(
                    r_min <= geom["radii_m"][n] <= r_max
                    and alt_min <= geom["positions"][n][2] <= alt_max
                    and geom["speeds_mps"][n] <= c["max_hold_speed_mps"]
                    and math.dist(geom["positions"][n], nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                    for n in active_orbiters
                )
                and (
                    dropout_info is not None
                    and geom["radii_m"][dropout_agent] >= max(c["min_outer_park_radius_m"], r_orbit_ref + c["min_dropout_exit_delta_r_m"])
                    and alt_min <= geom["positions"][dropout_agent][2] <= alt_max
                    and geom["speeds_mps"][dropout_agent] <= c["dropout_park_max_speed_mps"]
                )
            )
            if at_verify and orbiters_settled:
                if joint_hold_since is None:
                    joint_hold_since = stamp
                cur_joint = (stamp - joint_hold_since) / 1e9
                best_joint_hold_s = max(best_joint_hold_s, cur_joint)
                if (
                    phase_idx == 4
                    and best_verify_hold_s >= c["verify_hold_s"] - 1e-6
                    and cur_joint >= c["joint_hold_s"] - 1e-6
                ):
                    reached_phases["verify_and_coverage_complete"] = {
                        "frame": idx,
                        "t_s": t_s,
                        "covered_union_deg": covered_now,
                        "uncovered_gap_deg": gap_now,
                        "verify_marker_dist_m": v_vis["dist_m"],
                        "verify_marker_uv": [v_vis["u"], v_vis["v"]],
                        "verify_front_cos": v_vis["front_cos"],
                        "verify_hold_s": best_verify_hold_s,
                        "joint_hold_s": cur_joint,
                    }
                    phase_idx = 5
            else:
                joint_hold_since = None

        final_at_verify = at_verify
        final_summary = {
            "radii_m": geom["radii_m"],
            "azimuths_deg": geom["azimuths_deg"],
            "speeds_mps": geom["speeds_mps"],
            "verifier_marker_dist_m": v_vis["dist_m"] if v_vis is not None else None,
            "verifier_marker_uv": [v_vis["u"], v_vis["v"]] if (v_vis is not None and v_vis["in_frame"]) else None,
            "verifier_marker_front_cos": v_vis["front_cos"] if v_vis is not None else None,
            "verifier_at_verify": at_verify,
        }
        prev_ns = stamp

    merged_union, covered_union_deg, uncovered_intervals, uncovered_gap_deg = merge_circle_intervals(swept_intervals)
    seam_stats = compute_seam_overlaps(per_drone_intervals)
    max_reverse_deg = max(max_reverse_by_drone.values())
    orbit_tower_in_frame_frac = orbit_tower_in_frame_total / orbit_frames_total if orbit_frames_total > 0 else 0.0
    active_in_frame_frac = active_in_frame_count / len(frames)

    # Identify resume agent purely from post-dropout arc coverage past dropout_az_obs
    inferred_resume_agent = None
    takeover_arc_deg = 0.0
    if dropout_info is not None and dropout_az_obs is not None:
        takeover_deg = float(c["min_post_dropout_takeover_arc_deg"])
        for n in active_orbiters:
            m_post, cov_post, _, _ = merge_circle_intervals(post_dropout_intervals[n])
            if interval_covers_arc(m_post, dropout_az_obs, orbit_dir * takeover_deg) and cov_post > takeover_arc_deg:
                inferred_resume_agent = n
                takeover_arc_deg = cov_post

    dropout_arc_abs = abs(cum_signed_arc[dropout_agent])
    dropout_safe_exit_ok = (
        dropout_info is not None
        and dropout_info["park_radius_ok"]
        and dropout_exited_idx is not None
        and c["min_dropout_pre_arc_deg"] <= dropout_arc_abs <= c["max_dropout_arc_deg"]
        and final_summary["speeds_mps"][dropout_agent] <= c["dropout_park_max_speed_mps"]
        and alt_min <= frames[-1]["agents"][dropout_agent]["position_world_ned_m"][2] <= alt_max
    )

    all_orbiters_swept_ok = all(
        abs(cum_signed_arc[n]) >= c["min_orbit_drones_arc_deg"] - 1e-6 for n in orbit_drones
    )
    seamless_takeover_ok = (
        dropout_info is not None
        and inferred_resume_agent is not None
        and uncovered_gap_deg <= c["max_uncovered_gap_deg"]
    )

    checks = {
        "marker_3d_grounded": marker_grounded,
        "initial_staging": bool(start_summary and start_summary["pass"]),
        "orbiter_observed_red_marker": marker_observed_idx is not None,
        "verifier_waited_until_observed": waited_until_observed_ok and marker_observed_idx is not None,
        "dropout_safe_exit": dropout_safe_exit_ok,
        "sector_cleared": sector_cleared_idx is not None,
        "verifier_waited_until_cleared": waited_until_cleared_ok and sector_cleared_idx is not None,
        "seamless_dropout_takeover": seamless_takeover_ok,
        "full_coverage_zero_gap": (
            all_orbiters_swept_ok
            and covered_union_deg >= c["min_target_coverage_deg"]
            and uncovered_gap_deg <= c["max_uncovered_gap_deg"]
            and max_reverse_deg <= c["max_reverse_angle_deg"]
            and orbit_tower_in_frame_frac >= c["min_orbit_tower_in_frame_fraction"]
        ),
        "verifier_closeup_centered_hold": (
            best_verify_hold_s >= c["verify_hold_s"] - 1e-6 and final_at_verify
        ),
        "joint_terminal_hold": best_joint_hold_s >= c["joint_hold_s"] - 1e-6,
        "ordered_milestones_reached": phase_idx == len(phase_order),
        "tower_in_frame": active_in_frame_frac >= c["min_active_in_frame_fraction"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest_sep >= c["min_separation_m"] and downwash_ok,
        "safe_agl_and_collision_free": (
            min_agl_obs >= c["min_agl_m"] and not airborne_collisions and not ground_contacts
        ),
    }

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "task_slug": task["task_slug"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "orbit_direction_observed": orbit_dir_label,
        "inferred_roles": {
            "orbit_drones": orbit_drones,
            "dropout_agent": dropout_agent,
            "resume_agent": inferred_resume_agent,
            "verifier_agent": verifier_agent,
        },
        "marker": marker_info,
        "marker_observed": marker_observed_info,
        "dropout": dropout_info,
        "dropout_exited": dropout_exited_info,
        "sector_cleared": sector_cleared_info,
        "standby_max_err_before_clear_m": standby_max_err_before_clear_m,
        "covered_union_deg": covered_union_deg,
        "uncovered_gap_deg": uncovered_gap_deg,
        "merged_coverage_intervals_deg": merged_union,
        "uncovered_intervals_deg": uncovered_intervals,
        "per_drone_arc_deg": {n: abs(cum_signed_arc[n]) for n in orbit_drones},
        "seam_overlaps": seam_stats,
        "takeover_post_dropout_arc_deg": takeover_arc_deg,
        "max_reverse_angle_deg": max_reverse_deg,
        "orbit_tower_in_frame_fraction": orbit_tower_in_frame_frac,
        "active_in_frame_fraction": active_in_frame_frac,
        "min_verify_marker_dist_m": min_verify_marker_dist_m if math.isfinite(min_verify_marker_dist_m) else None,
        "best_verify_front_cos": best_verify_front_cos if best_verify_front_cos > -1.0 else None,
        "best_verify_hold_s": best_verify_hold_s,
        "joint_terminal_hold_s": best_joint_hold_s,
        "min_separation_m": closest_sep,
        "downwash_safe": downwash_ok,
        "min_agl_m": min_agl_obs,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "phases_reached": list(reached_phases),
        "phases": reached_phases,
        "start": start_summary,
        "final": final_summary,
    }


def load_frames(path: Path) -> list[dict] | dict:
    """Load trajectory frames from a directory or trajectory.json / trajectory.jsonl file."""
    path = Path(path)
    if path.is_dir():
        path = (path / "trajectory.json") if (path / "trajectory.json").is_file() else (path / "trajectory.jsonl")
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def score_directory(directory: Path, spec_path: Path = TASK_SPEC_PATH) -> dict:
    directory = Path(directory)
    task = build_task_manifest(
        load_spec(directory / "task_spec.json" if (directory / "task_spec.json").is_file() else spec_path)
    )
    return evaluate(task, load_frames(directory))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, nargs="?", default=BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH)
    args = parser.parse_args()
    target = Path(args.target)
    if target.is_dir():
        result = score_directory(target, args.spec)
    else:
        result = evaluate(build_task_manifest(load_spec(args.spec)), load_frames(target))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
