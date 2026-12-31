"""Role-agnostic trajectory + FOV evaluator for CoFly-S L2-14 (Cross-Group Reinforcement & Rally)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC_PATH = HERE / "task_spec.json"


def load_task_spec(path: Path | None = None) -> dict:
    """Load the L2-14 JSON task specification."""
    return json.loads((path or DEFAULT_SPEC_PATH).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Write deterministic formatted UTF-8 JSON."""
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap_deg(degrees: float) -> float:
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def ue_cm_to_ned_m(pt: list[float]) -> list[float]:
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def ned_m_to_ue_cm(pt: list[float]) -> list[float]:
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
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


def rotate_vec(q: list[float], v: list[float], inverse: bool = False) -> list[float]:
    """Rotate 3D vector `v` by quaternion `q` (xyzw)."""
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
    """Extract horizontal yaw angle (deg, +X=0, +Y=90) from xyzw quaternion."""
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    """Build quaternion xyzw from yaw (deg) and pitch (deg, +up/-down)."""
    hy = math.radians(yaw_deg) / 2.0
    hp = math.radians(pitch_deg) / 2.0
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def inward_yaw_deg(target_2d: list[float], point_xy: list[float]) -> float:
    """Return horizontal yaw (deg) pointing from `point_xy` toward `target_2d`."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def projection(
    target: list[float],
    camera_position: list[float],
    camera_q: list[float],
    hfov_degrees: float,
    aspect: float = 16.0 / 9.0,
) -> dict:
    """Project 3D world point into normalized image coordinates [0, 1]^2."""
    delta = [a - b for a, b in zip(target, camera_position)]
    forward, right, down = rotate_vec(camera_q, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tan_half = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tan_half)
    v = 0.5 + down * aspect / (2.0 * forward * tan_half)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def _count_visible_anchors(cam: dict | None, anchors: list[list[float]]) -> int:
    if cam is None:
        return 0
    aspect = cam["size_px"][0] / cam["size_px"][1]
    return sum(
        int(projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"])
        for pt in anchors
    )


def _downwash_metrics(positions: dict[str, list[float]], names: list[str], criteria: dict) -> tuple[float, float, int]:
    z_same = float(criteria.get("downwash_z_same_layer_m", 1.0))
    r_dw = float(criteria.get("downwash_r_dw_m", 1.5))
    h_dw = float(criteria.get("downwash_h_dw_m", 2.5))
    d_min = float(criteria["min_separation_m"])

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i, a in enumerate(names):
        pa = positions[a]
        for b in names[i + 1:]:
            pb = positions[b]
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


def _local_ground_z_ned(spec: dict, x: float, y: float) -> float:
    ref_pts: list[tuple[float, float, float]] = []
    stg = spec.get("staging", {})
    if "ground_z_ned_m" in stg:
        for cl in stg.get("clusters", []):
            cx, cy = cl["center_ned_m"][:2]
            ref_pts.append((float(cx), float(cy), float(stg["ground_z_ned_m"])))
    for tspec in spec["targets"].values():
        tx, ty = tspec["center_2d_ned_m"]
        ref_pts.append((float(tx), float(ty), float(tspec["ground_z_ned_m"])))
    if not ref_pts:
        return float(spec["criteria"].get("default_ground_z_ned_m", 0.0))

    num = 0.0
    den = 0.0
    for rx, ry, rz in ref_pts:
        w = 1.0 / ((x - rx) ** 2 + (y - ry) ** 2 + 25.0)
        num += w * rz
        den += w
    return num / den


def _discover_teams_at_t0(spec: dict, agents_t0: dict) -> dict[str, tuple[str, str]]:
    names = list(spec["names"])
    if len(names) != 4:
        raise ValueError(f"Expected 4 drones, got {len(names)}")
    pos = {n: [float(v) for v in agents_t0[n]["position_world_ned_m"]] for n in names}
    partitions = [
        ((names[0], names[1]), (names[2], names[3])),
        ((names[0], names[2]), (names[1], names[3])),
        ((names[0], names[3]), (names[1], names[2])),
    ]
    best_part = min(
        partitions,
        key=lambda p: math.dist(pos[p[0][0]], pos[p[0][1]]) + math.dist(pos[p[1][0]], pos[p[1][1]]),
    )
    pair_a, pair_b = best_part
    cy_a = 0.5 * (pos[pair_a[0]][1] + pos[pair_a[1]][1])
    cy_b = 0.5 * (pos[pair_b[0]][1] + pos[pair_b[1]][1])
    if cy_a <= cy_b:
        return {"Team_0": tuple(sorted(pair_a)), "Team_1": tuple(sorted(pair_b))}
    return {"Team_0": tuple(sorted(pair_b)), "Team_1": tuple(sorted(pair_a))}


def _check_staging_permutation_invariant(spec: dict, agents_t0: dict, teams: dict[str, tuple[str, str]]) -> dict:
    c = spec["criteria"]
    names = list(spec["names"])
    slots = spec["staging"]["slots"]

    pos = {n: [float(v) for v in agents_t0[n]["position_world_ned_m"]] for n in names}
    spd = {n: math.hypot(*agents_t0[n]["velocity_world_ned_mps"]) for n in names}
    yaw = {n: yaw_degrees(agents_t0[n]["quaternion_xyzw"]) for n in names}

    best_pos_err = math.inf
    best_yaw_err = math.inf
    for perm in itertools.permutations(range(len(names))):
        p_err = max(math.dist(pos[names[i]], slots[perm[i]]["world_ned_m"]) for i in range(len(names)))
        y_err = max(abs(wrap_deg(yaw[names[i]] - float(slots[perm[i]]["yaw_deg"]))) for i in range(len(names)))
        if (p_err, y_err) < (best_pos_err, best_yaw_err):
            best_pos_err = p_err
            best_yaw_err = y_err

    t0_pair = teams["Team_0"]
    t1_pair = teams["Team_1"]
    intra_max = max(math.dist(pos[t0_pair[0]], pos[t0_pair[1]]), math.dist(pos[t1_pair[0]], pos[t1_pair[1]]))
    inter_min = min(math.dist(pos[a], pos[b]) for a in t0_pair for b in t1_pair)
    max_spd = max(spd.values())

    ok = (
        best_pos_err <= float(c["start_pos_error_m"])
        and max_spd <= float(c["max_start_speed_mps"])
        and best_yaw_err <= float(c["heading_error_deg"])
        and intra_max <= float(c.get("max_team_pair_dist_m", 8.0))
        and inter_min >= float(c.get("min_inter_team_dist_m", 8.0))
    )
    return {
        "pass": ok,
        "max_start_error_m": best_pos_err,
        "max_speed_mps": max_spd,
        "max_heading_error_deg": best_yaw_err,
        "max_intra_team_dist_m": intra_max,
        "min_inter_team_dist_m": inter_min,
        "teams": {k: list(v) for k, v in teams.items()},
    }


def _semantic_target_sets(spec: dict) -> tuple[str, set[str]]:
    """Resolve the single primary target ID ('small' subset) and the 5 secondary target IDs ('large' subset)."""
    targets = spec["targets"]
    small = [tid for tid, t in targets.items() if t.get("initial_subset") == "small"]
    large = [tid for tid, t in targets.items() if t.get("initial_subset") == "large"]
    if len(small) != 1 or not large:
        raise ValueError(f"Expected 1 small target and >=1 large targets, got small={small}, large={large}")
    return small[0], set(large)


def _drone_at_target(spec: dict, ag: dict, tid: str) -> dict:
    c = spec["criteria"]
    tspec = spec["targets"][tid]
    t2d = tspec["center_2d_ned_m"]
    anchors = tspec["anchor_samples_ned_m"]
    tower_gz = float(tspec["ground_z_ned_m"])

    pos = [float(v) for v in ag["position_world_ned_m"]]
    spd = math.hypot(*ag["velocity_world_ned_mps"])
    yaw = yaw_degrees(ag["quaternion_xyzw"])
    r_xy = math.hypot(pos[0] - t2d[0], pos[1] - t2d[1])
    tower_agl = tower_gz - pos[2]
    yaw_err = abs(wrap_deg(yaw - inward_yaw_deg(t2d, pos[:2])))
    vis = _count_visible_anchors(ag.get("camera"), anchors)

    r_min = float(c.get("standoff_min_radius_m", 10.0))
    r_max = float(c.get("standoff_max_radius_m", 26.0))
    agl_min = float(c.get("standoff_min_tower_agl_m", 4.0))
    agl_max = float(c.get("standoff_max_tower_agl_m", 18.0))
    yaw_tol = float(c.get("standoff_heading_error_deg", 25.0))
    engage_yaw_tol = float(c.get("standoff_engage_heading_deg", 40.0))
    min_vis = int(c.get("min_visible_anchors", 2))

    in_band = r_min <= r_xy <= r_max and agl_min <= tower_agl <= agl_max
    on_station = in_band and yaw_err <= yaw_tol and vis >= min_vis
    engaging = in_band and yaw_err <= engage_yaw_tol and vis >= 1
    return {
        "in_band": in_band,
        "on_station": on_station,
        "engaging": engaging,
        "r_xy_m": r_xy,
        "tower_agl_m": tower_agl,
        "yaw_error_deg": yaw_err,
        "speed_mps": spd,
        "visible_anchors": vis,
    }


def _team_at_target(spec: dict, agents: dict, members: tuple[str, str], tid: str) -> dict:
    c = spec["criteria"]
    tspec = spec["targets"][tid]
    mast_occ_r = float(tspec.get("mast_occupancy_radius_m", c.get("mast_occupancy_radius_m", 8.5)))
    max_pair_span = float(c.get("standoff_max_pair_span_m", 12.0))
    d_min = float(c.get("min_separation_m", 2.0))

    d0 = _drone_at_target(spec, agents[members[0]], tid)
    d1 = _drone_at_target(spec, agents[members[1]], tid)
    p0 = agents[members[0]]["position_world_ned_m"]
    p1 = agents[members[1]]["position_world_ned_m"]
    pair_span = math.dist(p0, p1)

    near_mast = d0["r_xy_m"] <= mast_occ_r or d1["r_xy_m"] <= mast_occ_r
    max_spd = max(d0["speed_mps"], d1["speed_mps"])
    engage_max_spd = float(c.get("standoff_engage_max_speed_mps", 1.5))
    both_engaging = d0["engaging"] and d1["engaging"] and pair_span <= max_pair_span + 2.0 and max_spd <= engage_max_spd
    within_occupancy = near_mast or ((d0["on_station"] or d1["on_station"]) and max_spd <= engage_max_spd) or both_engaging

    on_station = d0["on_station"] and d1["on_station"] and d_min <= pair_span <= max_pair_span
    steady = on_station and max_spd <= float(c["max_hold_speed_mps"])
    return {
        "within_occupancy": within_occupancy,
        "on_station": on_station,
        "steady": steady,
        "pair_span_m": pair_span,
        "min_r_xy_m": min(d0["r_xy_m"], d1["r_xy_m"]),
        "max_r_xy_m": max(d0["r_xy_m"], d1["r_xy_m"]),
        "max_heading_error_deg": max(d0["yaw_error_deg"], d1["yaw_error_deg"]),
        "max_speed_mps": max_spd,
        "min_visible_anchors": min(d0["visible_anchors"], d1["visible_anchors"]),
    }


def _primary_rally_metrics(spec: dict, agents: dict) -> dict:
    c = spec["criteria"]
    names = list(spec["names"])
    rz = spec["rally_zone"]
    lh_id = rz.get("anchor_target_id", "T1")
    lh_spec = spec["targets"][lh_id]
    lh_xy = lh_spec["center_2d_ned_m"]
    lh_gz = float(lh_spec["ground_z_ned_m"])
    lh_anchors = lh_spec["anchor_samples_ned_m"]

    r_min = float(c.get("rally_min_standoff_m", rz.get("min_standoff_m", 13.0)))
    r_max = float(c.get("rally_max_standoff_m", rz.get("max_standoff_m", 34.0)))
    agl_min = float(c.get("rally_min_tower_agl_m", rz.get("min_tower_agl_m", 4.0)))
    agl_max = float(c.get("rally_max_tower_agl_m", rz.get("max_tower_agl_m", 20.0)))
    min_vis = int(c.get("min_visible_anchors", 2))

    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in names}
    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in names}

    in_zone = {}
    vis_by_drone = {}
    for n in names:
        pos = positions[n]
        r_xy = math.hypot(pos[0] - lh_xy[0], pos[1] - lh_xy[1])
        t_agl = lh_gz - pos[2]
        in_zone[n] = r_min <= r_xy <= r_max and agl_min <= t_agl <= agl_max
        vis_by_drone[n] = _count_visible_anchors(agents[n].get("camera"), lh_anchors)

    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    centroid_r = math.hypot(centroid[0] - lh_xy[0], centroid[1] - lh_xy[1])
    sin_sum = sum(math.sin(math.radians(yaws[n])) for n in names)
    cos_sum = sum(math.cos(math.radians(yaws[n])) for n in names)
    mean_yaw_deg = math.degrees(math.atan2(sin_sum, cos_sum)) if math.hypot(sin_sum, cos_sum) > 1e-9 else yaws[names[0]]
    max_yaw_spread = max(abs(wrap_deg(yaws[n] - mean_yaw_deg)) for n in names)

    expected_yaw = inward_yaw_deg(lh_xy, centroid[:2])
    facing_err = abs(wrap_deg(mean_yaw_deg - expected_yaw))

    rad = math.radians(mean_yaw_deg)
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    fwd_offs = [(positions[n][0] - centroid[0]) * fwd[0] + (positions[n][1] - centroid[1]) * fwd[1] for n in names]
    right_offs = sorted((positions[n][0] - centroid[0]) * right[0] + (positions[n][1] - centroid[1]) * right[1] for n in names)
    gaps = [right_offs[i + 1] - right_offs[i] for i in range(len(right_offs) - 1)]

    z_spread = max(positions[n][2] for n in names) - min(positions[n][2] for n in names)
    max_collinear_err = max(abs(v) for v in fwd_offs)
    min_gap = min(gaps)
    max_gap = max(gaps)
    gap_spread = max_gap - min_gap

    abreast_ok = (
        z_spread <= float(c.get("rally_max_alt_spread_m", 1.20))
        and max_yaw_spread <= float(c.get("rally_heading_spread_deg", 20.0))
        and max_collinear_err <= float(c.get("rally_collinearity_tol_m", 0.90))
        and min_gap >= float(c["min_separation_m"])
        and max_gap <= float(c.get("rally_max_spacing_m", 8.0))
        and gap_spread <= float(c.get("rally_spacing_spread_m", 1.50))
    )
    fov_ok = all(v >= min_vis for v in vis_by_drone.values())
    facing_ok = facing_err <= float(c.get("rally_facing_error_deg", 25.0))
    standoff_ok = all(in_zone.values()) and (r_min <= centroid_r <= r_max)

    max_spd = max(speeds.values())
    rally_pos_ok = standoff_ok and facing_ok and fov_ok and abreast_ok
    rally_steady = rally_pos_ok and max_spd <= float(c["max_hold_speed_mps"])
    return {
        "in_rally_zone": in_zone,
        "all_in_rally_zone": standoff_ok,
        "centroid_ned_m": centroid,
        "centroid_to_farmhouse_m": centroid_r,
        "mean_yaw_deg": mean_yaw_deg,
        "facing_farmhouse_error_deg": facing_err,
        "facing_ok": facing_ok,
        "min_visible_farmhouse_anchors": min(vis_by_drone.values()),
        "fov_ok": fov_ok,
        "abreast_ok": abreast_ok,
        "max_yaw_spread_deg": max_yaw_spread,
        "z_spread_m": z_spread,
        "max_collinearity_error_m": max_collinear_err,
        "lateral_gaps_m": gaps,
        "gap_spread_m": gap_spread,
        "max_rally_error_m": max_collinear_err,
        "rally_pos_ok": rally_pos_ok,
        "rally_steady": rally_steady,
    }


def frame_metrics(spec: dict, agents: dict, teams: dict[str, tuple[str, str]] | None = None) -> dict:
    c = spec["criteria"]
    names = list(spec["names"])
    teams = teams or _discover_teams_at_t0(spec, agents)

    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, names, c)

    per_agent = {}
    for n in names:
        pos = positions[n]
        spd = math.hypot(*agents[n]["velocity_world_ned_mps"])
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        gz_local = _local_ground_z_ned(spec, pos[0], pos[1])
        team_id = "Team_0" if n in teams["Team_0"] else "Team_1"
        per_agent[n] = {
            "team": team_id,
            "position_world_ned_m": pos,
            "speed_mps": spd,
            "yaw_deg": yaw,
            "local_ground_z_ned_m": gz_local,
            "agl_m": gz_local - pos[2],
        }

    team_target = {}
    concurrency_by_target: dict[str, int] = {}
    occupancy_by_target: dict[str, list[str]] = {}
    conflict_targets: list[str] = []

    for tid, tspec in spec["targets"].items():
        cap = int(tspec.get("max_concurrency_teams", 1))
        occ_teams: list[str] = []
        for team_id, pair in teams.items():
            st = _team_at_target(spec, agents, pair, tid)
            team_target[f"{team_id}@{tid}"] = st
            if st["within_occupancy"]:
                occ_teams.append(team_id)
        occupancy_by_target[tid] = occ_teams
        concurrency_by_target[tid] = len(occ_teams)
        if len(occ_teams) > cap:
            conflict_targets.append(tid)

    rally = _primary_rally_metrics(spec, agents)
    return {
        "agents": per_agent,
        "team_target": team_target,
        "occupancy_by_target": occupancy_by_target,
        "concurrency_by_target": concurrency_by_target,
        "max_concurrency_observed": max(concurrency_by_target.values()),
        "concurrency_conflict_targets": conflict_targets,
        "rally_ok": rally["rally_pos_ok"],
        "rally_steady": rally["rally_steady"],
        "max_rally_error_m": rally["max_rally_error_m"],
        "rally": rally,
        "max_speed_mps": max(m["speed_mps"] for m in per_agent.values()),
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
        "min_agl_m": min(m["agl_m"] for m in per_agent.values()),
    }


def _resolve_team_roles(
    spec: dict,
    teams: dict[str, tuple[str, str]],
    wp_completed_by: dict[str, str],
    wp_completed_t: dict[str, float],
    wp_started_by: dict[str, str],
    wp_started_t: dict[str, float],
) -> tuple[str | None, str | None, float | None, str]:
    lh_id, warehouse_ids = _semantic_target_sets(spec)

    lh_team = wp_completed_by.get(lh_id)
    if lh_team is None or lh_team not in teams:
        return None, None, None, "primary_target_not_completed"

    wt_team = "Team_1" if lh_team == "Team_0" else "Team_0"
    lh_done_t = wp_completed_t[lh_id]

    if wp_started_by.get(lh_id) != lh_team:
        return lh_team, wt_team, lh_done_t, "secondary_team_intruded_primary"

    premature_wt = [
        w for w in warehouse_ids
        if wp_started_by.get(w) == lh_team and wp_started_t.get(w, 1e9) < lh_done_t - 1e-6
    ]
    if premature_wt:
        return lh_team, wt_team, lh_done_t, f"primary_team_started_secondary_before_primary_done:{premature_wt}"

    wt_completed = [w for w in warehouse_ids if wp_completed_by.get(w) == wt_team]
    lh_reinforced = [w for w in warehouse_ids if wp_completed_by.get(w) == lh_team]
    if not wt_completed:
        return lh_team, wt_team, lh_done_t, "secondary_team_completed_zero"
    if not lh_reinforced:
        return lh_team, wt_team, lh_done_t, "primary_team_did_not_reinforce"
    return lh_team, wt_team, lh_done_t, "ok"


def evaluate(spec: dict, frames: list[dict], reinforce_events: list[dict] | None = None) -> dict:
    """Score synchronized 4-drone trajectory purely via observed kinematics & camera FOV."""
    del reinforce_events
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    c = spec["criteria"]
    names = list(spec["names"])
    targets = spec["targets"]
    target_ids = tuple(targets.keys())
    lh_id, warehouse_ids = _semantic_target_sets(spec)

    teams = _discover_teams_at_t0(spec, frames[0]["agents"])
    team_ids = tuple(teams.keys())

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_agl = math.inf
    airborne_collisions: set[str] = set()
    ground_contacts: set[str] = set()
    path_length = dict.fromkeys(names, 0.0)
    last_pos: dict[str, list[float]] = {}

    milestones: dict[str, dict] = {}
    start_metrics = None
    final_metrics = None

    wp_started_t: dict[str, float] = {}
    wp_started_by: dict[str, str] = {}
    wp_completed_t: dict[str, float] = {}
    wp_completed_by: dict[str, str] = {}
    wp_hold_start_ns = {(team_id, tid): None for team_id in team_ids for tid in target_ids}
    wp_best_hold_s = dict.fromkeys(target_ids, 0.0)

    concurrency_conflicts = 0
    max_concurrency_observed = 0
    conflict_details: list[dict] = []
    duplicate_work_violations: list[dict] = []

    lh_team_live: str | None = None
    all_wp_done_t: float | None = None

    rally_cur_start_ns: int | None = None
    rally_best_hold_s = 0.0
    rally_last_start_ns: int | None = None
    in_frame_any = 0

    for index, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Every synchronized sample requires {names}")

        gap_s = (stamp - prev_ns) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap_s <= float(c["max_sample_gap_s"]))

        frame_saw_target = False
        for name in names:
            ag = agents[name]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision flag for {name}")
            p = [float(v) for v in ag["position_world_ned_m"]]
            if not all(math.isfinite(v) for v in p):
                raise ValueError(f"Non-finite position for {name}")
            agl = _local_ground_z_ned(spec, p[0], p[1]) - p[2]
            if ag["collision"]:
                if agl > float(c["ground_contact_margin_m"]):
                    airborne_collisions.add(name)
                else:
                    ground_contacts.add(name)
            if name in last_pos:
                path_length[name] += math.dist(last_pos[name], p)
            last_pos[name] = p

            cam = ag.get("camera")
            if cam is not None:
                timestamps_ok &= int(cam["simulation_timestamp_ns"]) == stamp
                if not frame_saw_target:
                    aspect = cam["size_px"][0] / cam["size_px"][1]
                    for tspec in targets.values():
                        if projection(tspec["look_at_world_ned_m"], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)["in_frame"]:
                            frame_saw_target = True
                            break
        if frame_saw_target:
            in_frame_any += 1

        fm = frame_metrics(spec, agents, teams=teams)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_agl = min(min_agl, fm["min_agl_m"])
        t_s = (stamp - first_ns) / 1e9

        if index == 0:
            start_metrics = _check_staging_permutation_invariant(spec, agents, teams)
            if start_metrics["pass"]:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0, "teams": start_metrics["teams"]}

        if all_wp_done_t is None:
            max_concurrency_observed = max(max_concurrency_observed, fm["max_concurrency_observed"])
            if fm["concurrency_conflict_targets"]:
                concurrency_conflicts += len(fm["concurrency_conflict_targets"])
                if len(conflict_details) < 15:
                    conflict_details.append({
                        "frame": index,
                        "t_s": t_s,
                        "targets": fm["concurrency_conflict_targets"],
                        "occupants": {tid: fm["occupancy_by_target"][tid] for tid in fm["concurrency_conflict_targets"]},
                    })

            tt = fm["team_target"]
            for tid in target_ids:
                for team_id in team_ids:
                    st = tt[f"{team_id}@{tid}"]
                    if st["within_occupancy"]:
                        if tid not in wp_started_t:
                            wp_started_t[tid] = t_s
                            wp_started_by[tid] = team_id
                        elif wp_started_by[tid] != team_id:
                            duplicate_work_violations.append({
                                "frame": index,
                                "t_s": t_s,
                                "target": tid,
                                "team": team_id,
                                "original_team": wp_started_by[tid],
                                "reason": "entered_already_started_or_completed_target",
                            })

                    if st["steady"]:
                        if wp_hold_start_ns[(team_id, tid)] is None:
                            wp_hold_start_ns[(team_id, tid)] = stamp
                        dur = (stamp - wp_hold_start_ns[(team_id, tid)]) / 1e9
                        wp_best_hold_s[tid] = max(wp_best_hold_s[tid], dur)
                        if dur >= float(c["waypoint_hold_s"]):
                            if tid not in wp_completed_by:
                                wp_completed_by[tid] = team_id
                                wp_completed_t[tid] = t_s
                            elif wp_completed_by[tid] != team_id:
                                duplicate_work_violations.append({
                                    "frame": index,
                                    "t_s": t_s,
                                    "target": tid,
                                    "team": team_id,
                                    "original_team": wp_completed_by[tid],
                                    "reason": "duplicate_completion",
                                })
                    else:
                        wp_hold_start_ns[(team_id, tid)] = None

            if "initial_staging" in milestones and "farmhouse_complete" not in milestones and lh_id in wp_completed_by:
                lh_team_live = wp_completed_by[lh_id]
                other_team = "Team_1" if lh_team_live == "Team_0" else "Team_0"
                milestones["farmhouse_complete"] = {
                    "frame": index,
                    "t_s": t_s,
                    "farmhouse_team": list(teams[lh_team_live]),
                    "warehouse_team_completed_so_far": sorted(w for w in warehouse_ids if wp_completed_by.get(w) == other_team),
                }

            if (
                "farmhouse_complete" in milestones
                and "reinforce_unstarted_warehouse" not in milestones
                and lh_team_live is not None
            ):
                taken_live = sorted(
                    w for w in warehouse_ids
                    if wp_started_by.get(w) == lh_team_live and wp_started_t.get(w, 1e9) >= wp_completed_t[lh_id] - 1e-6
                )
                if taken_live:
                    milestones["reinforce_unstarted_warehouse"] = {
                        "frame": index,
                        "t_s": t_s,
                        "taken_target": taken_live[0],
                    }

            if (
                "reinforce_unstarted_warehouse" in milestones
                and "all_towers_inspected" not in milestones
                and all(w in wp_completed_by for w in target_ids)
            ):
                all_wp_done_t = t_s
                milestones["all_towers_inspected"] = {
                    "frame": index,
                    "t_s": t_s,
                    "completed_by": dict(wp_completed_by),
                }

        if all_wp_done_t is not None:
            if fm["rally_steady"]:
                if rally_cur_start_ns is None:
                    rally_cur_start_ns = stamp
                if rally_last_start_ns is None:
                    rally_last_start_ns = stamp
                dur = (stamp - rally_cur_start_ns) / 1e9
                rally_best_hold_s = max(rally_best_hold_s, dur)
                if "farmhouse_rally_hold" not in milestones and dur >= float(c["rally_hold_s"]):
                    milestones["farmhouse_rally_hold"] = {
                        "frame": index,
                        "t_s": t_s,
                        "hold_s": dur,
                        "max_collinearity_error_m": fm["rally"]["max_collinearity_error_m"],
                    }
            else:
                rally_cur_start_ns = None
                rally_last_start_ns = None

        final_metrics = fm
        prev_ns = stamp

    terminal_rally_hold_s = (prev_ns - rally_last_start_ns) / 1e9 if rally_last_start_ns is not None else 0.0
    missing_targets = [tid for tid in target_ids if tid not in wp_completed_by]

    lh_team, wt_team, lh_done_t, role_status = _resolve_team_roles(
        spec, teams, wp_completed_by, wp_completed_t, wp_started_by, wp_started_t
    )
    reinforced_targets = sorted(
        w for w in warehouse_ids if lh_team and wp_completed_by.get(w) == lh_team
    )
    warehouse_team_targets = sorted(
        w for w in warehouse_ids if wt_team and wp_completed_by.get(w) == wt_team
    )

    reinforce_valid = (
        role_status == "ok"
        and lh_done_t is not None
        and len(reinforced_targets) >= 1
        and len(warehouse_team_targets) >= 1
        and all(wp_started_by.get(w) == lh_team and wp_started_t.get(w, -1.0) >= lh_done_t - 1e-6 for w in reinforced_targets)
        and len(duplicate_work_violations) == 0
    )
    ordered_ok = list(milestones) == list(spec["milestone_order"])

    checks = {
        "initial_staging": bool(start_metrics and start_metrics["pass"]),
        "farmhouse_completed_first": role_status == "ok" and lh_done_t is not None,
        "reinforce_unstarted_warehouse": reinforce_valid,
        "all_towers_completed_zero_omission": len(missing_targets) == 0,
        "zero_duplicate_work": len(duplicate_work_violations) == 0,
        "zero_concurrency_conflict": concurrency_conflicts == 0,
        "ordered_milestones_reached": ordered_ok,
        "farmhouse_rally_hold": (
            all_wp_done_t is not None
            and terminal_rally_hold_s >= float(c["rally_hold_s"])
            and bool(final_metrics and final_metrics["rally_ok"])
        ),
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= float(c["min_separation_m"]),
        "downwash_safety": dw_violations_total == 0,
        "min_agl_safety": min_agl >= float(c["min_agl_m"]),
        "collision_free": not airborne_collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": spec["task_id"],
        "task_slug": spec["task_slug"],
        "level": spec["level"],
        "primary_dimension": spec["primary_dimension"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "discovered_teams": {k: list(v) for k, v in teams.items()},
        "farmhouse_team": list(teams[lh_team]) if lh_team else None,
        "warehouse_team": list(teams[wt_team]) if wt_team else None,
        "team_role_resolution": role_status,
        "farmhouse_done_t_s": lh_done_t,
        "all_towers_done_t_s": all_wp_done_t,
        "target_started_t_s": wp_started_t,
        "target_started_by": wp_started_by,
        "target_completed_t_s": wp_completed_t,
        "target_completed_by": wp_completed_by,
        "target_best_hold_s": wp_best_hold_s,
        "missing_targets": missing_targets,
        "farmhouse_team_reinforced_warehouses": reinforced_targets,
        "warehouse_team_completed_warehouses": warehouse_team_targets,
        "duplicate_work_violations": duplicate_work_violations,
        "max_concurrency_observed": max_concurrency_observed,
        "concurrency_conflicts": concurrency_conflicts,
        "concurrency_conflict_details": conflict_details,
        "rally_hold_s": rally_best_hold_s,
        "terminal_rally_hold_s": terminal_rally_hold_s,
        "target_in_any_fpv_fraction": in_frame_any / len(frames),
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_agl_m": min_agl,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "milestones_reached": list(milestones),
        "milestones": milestones,
        "start": start_metrics,
        "final": final_metrics,
    }


def load_trajectory(path: Path) -> list[dict]:
    if path.is_dir():
        path = path / "trajectory.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "frames" in raw:
        return raw["frames"]
    if isinstance(raw, list):
        return raw
    raise ValueError(f"Unsupported trajectory JSON structure in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="Path to run directory or trajectory.json")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH, help="Path to task_spec.json")
    parser.add_argument("--out", type=Path, help="Optional path to write metrics.json")
    args = parser.parse_args()

    spec = load_task_spec(args.spec)
    frames = load_trajectory(args.trajectory)
    result = evaluate(spec, frames)
    if args.out is not None:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
