"""Strict observed-state & structured-event evaluator for CoFly-S L3-5 (Dynamic Join & Workload Rebalance)."""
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
    """Load the L3-5 JSON task specification."""
    return json.loads((path or DEFAULT_SPEC_PATH).read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Write deterministic formatted UTF-8 JSON."""
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def wrap_deg(degrees: float) -> float:
    """Wrap angle to [-180, 180)."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def wrap_360(degrees: float) -> float:
    """Wrap angle to [0, 360)."""
    return float(degrees) % 360.0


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
    """Extract NED yaw angle (deg, +N=0, +E=90) from xyzw quaternion."""
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def yaw_quat(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    """Build NED quaternion xyzw from yaw (deg, +N->+E) and pitch (deg, +up/-down)."""
    hy = math.radians(yaw_deg) / 2.0
    hp = math.radians(pitch_deg) / 2.0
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
    """Project 3D world NED point into normalized image coordinates [0, 1]^2."""
    delta = [a - b for a, b in zip(target, camera_position)]
    forward, right, down = rotate_vec(camera_q, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tan_half = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tan_half)
    v = 0.5 + down * aspect / (2.0 * forward * tan_half)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def polar_from_target(target_2d: list[float], point_xy: list[float]) -> tuple[float, float]:
    """Return horizontal radius (m) and NED azimuth (deg, +N=0, +E=90) from target center."""
    dx = point_xy[0] - target_2d[0]
    dy = point_xy[1] - target_2d[1]
    return math.hypot(dx, dy), wrap_360(math.degrees(math.atan2(dy, dx)))


def inward_yaw_deg(target_2d: list[float], point_xy: list[float]) -> float:
    """Return NED yaw (deg) pointing horizontally from `point_xy` toward `target_2d`."""
    return math.degrees(math.atan2(target_2d[1] - point_xy[1], target_2d[0] - point_xy[0]))


def orbit_point_ned(target_2d: list[float], radius_m: float, az_ned_deg: float, z_ned_m: float) -> list[float]:
    """Convert polar offset around target_2d into world NED [x, y, z]."""
    rad = math.radians(az_ned_deg)
    return [
        float(target_2d[0] + radius_m * math.cos(rad)),
        float(target_2d[1] + radius_m * math.sin(rad)),
        float(z_ned_m),
    ]


def _downwash_metrics(positions: dict[str, list[float]], names: list[str], criteria: dict) -> tuple[float, float, int]:
    """Evaluate piecewise Z-axis downwash and 3D separation across all drone pairs."""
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


def _in_rally_zone(spec: dict, pos: list[float]) -> bool:
    rz = spec["rally_zone"]
    xr = rz["x_ned_m_range"]
    yr = rz["y_ned_m_range"]
    zr = rz["z_ned_m_range"]
    return xr[0] <= pos[0] <= xr[1] and yr[0] <= pos[1] <= yr[1] and zr[0] <= pos[2] <= zr[1]


def _match_rally_slots(spec: dict, positions: dict[str, list[float]]) -> dict[str, dict]:
    """Find optimal 1-to-1 assignment of drones to unordered rally zone slots."""
    names = sorted(positions.keys())
    slots = list(spec["rally_zone"]["slots"].values())
    best_perm = None
    best_cost = math.inf
    for perm in itertools.permutations(range(len(slots))):
        cost = sum(math.dist(positions[names[i]], slots[perm[i]]["world_ned_m"]) for i in range(len(names)))
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    return {names[i]: slots[best_perm[i]] for i in range(len(names))}


def _rally_formation_ok(spec: dict, positions: dict[str, list[float]], yaws: dict[str, float] | None = None) -> bool:
    """Rotation/translation/permutation-invariant check for neat 3-drone abreast line in rally zone."""
    c = spec["criteria"]
    names = sorted(positions.keys())
    pts = [positions[n] for n in names]
    n_pts = len(pts)
    if n_pts < 2:
        return False
    zs = [p[2] for p in pts]
    if max(zs) - min(zs) > float(c.get("rally_line_z_tol_m", 1.2)):
        return False

    mx = sum(p[0] for p in pts) / n_pts
    my = sum(p[1] for p in pts) / n_pts
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ux, uy = math.cos(theta), math.sin(theta)
    nx, ny = -uy, ux

    perp_errs = [abs((p[0] - mx) * nx + (p[1] - my) * ny) for p in pts]
    if max(perp_errs) > float(c.get("rally_line_perp_tol_m", 0.85)):
        return False

    projs = sorted((p[0] - mx) * ux + (p[1] - my) * uy for p in pts)
    gaps = [projs[i + 1] - projs[i] for i in range(n_pts - 1)]
    if min(gaps) < float(c.get("rally_line_gap_min_m", 2.0)):
        return False
    if max(gaps) > float(c.get("rally_line_gap_max_m", 8.0)):
        return False
    if max(gaps) - min(gaps) > float(c.get("rally_line_gap_spread_m", 1.5)):
        return False

    if yaws is not None:
        yaw_list = [float(yaws[n]) for n in names]
        ref_yaw = yaw_list[0]
        if max(abs(wrap_deg(y - ref_yaw)) for y in yaw_list) > float(c.get("rally_heading_align_deg", 25.0)):
            return False
        mean_vx = sum(math.cos(math.radians(y)) for y in yaw_list) / n_pts
        mean_vy = sum(math.sin(math.radians(y)) for y in yaw_list) / n_pts
        norm_v = math.hypot(mean_vx, mean_vy)
        if norm_v < 1e-6:
            return False
        cos_ang = abs((mean_vx / norm_v) * ux + (mean_vy / norm_v) * uy)
        ang_to_line = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
        if abs(90.0 - ang_to_line) > float(c.get("rally_heading_perp_tol_deg", 30.0)):
            return False
    return True


def frame_metrics(spec: dict, agents: dict) -> dict:
    """Compute per-frame speeds, headings, per-target occupancy/concurrency, rally state, and separation."""
    names = sorted(agents.keys())
    targets = spec["targets"]
    c = spec["criteria"]

    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    rally_slots = _match_rally_slots(spec, positions)
    speeds = {}
    yaws = {}
    rally_err = {}
    rally_yaw_err = {}
    in_rally = {}

    for n in names:
        vel = agents[n]["velocity_world_ned_mps"]
        speeds[n] = math.hypot(*vel)
        yaws[n] = yaw_degrees(agents[n]["quaternion_xyzw"])
        pos = positions[n]
        slot = rally_slots[n]
        rally_err[n] = math.dist(pos, slot["world_ned_m"])
        rally_yaw_err[n] = abs(wrap_deg(yaws[n] - float(slot["yaw_deg"])))
        in_rally[n] = _in_rally_zone(spec, pos)

    occupancy: dict[str, list[str]] = {}
    concurrency_ok: dict[str, bool] = {}
    for tid, tspec in targets.items():
        t2d = tspec["center_2d_ned_m"]
        occ_r = float(tspec["occupancy_zone_radius_m"])
        cap = int(tspec.get("max_concurrency", 1))
        occ = [n for n in names if math.hypot(positions[n][0] - t2d[0], positions[n][1] - t2d[1]) <= occ_r]
        occupancy[tid] = occ
        concurrency_ok[tid] = len(occ) <= cap

    rally_pos_ok = all(in_rally[n] for n in names) and _rally_formation_ok(spec, positions, yaws=yaws)
    rally_steady = rally_pos_ok and max(speeds.values()) <= c["max_hold_speed_mps"]

    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, names, c)
    return {
        "positions": positions,
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "yaws_deg": yaws,
        "occupancy_by_target": occupancy,
        "concurrency_by_target": {tid: len(v) for tid, v in occupancy.items()},
        "concurrency_ok_by_target": concurrency_ok,
        "max_concurrency_observed": max(len(v) for v in occupancy.values()),
        "in_rally_zone": in_rally,
        "rally_error_by_drone_m": rally_err,
        "max_rally_error_m": max(rally_err.values()),
        "rally_pos_ok": rally_pos_ok,
        "rally_steady": rally_steady,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
    }


def _extract_events(
    frames: list[dict],
    join_event: dict | None,
    handoff_events: list[dict] | None,
) -> tuple[dict | None, dict | None, dict | None]:
    """Collect join_event, handoff_1, and handoff_2 from explicit args or frame annotations."""
    found_join = join_event
    found_h1 = None
    found_h2 = None

    candidates = list(handoff_events) if handoff_events else []
    for fr in frames:
        if found_join is None and isinstance(fr.get("join_event"), dict):
            found_join = fr["join_event"]
        for key in ("handoff_1", "handoff_2", "handoff_event"):
            if isinstance(fr.get(key), dict):
                candidates.append(fr[key])
        if isinstance(fr.get("events"), list):
            for ev in fr["events"]:
                if not isinstance(ev, dict):
                    continue
                if ev.get("event") == "join_event" and found_join is None:
                    found_join = ev
                elif ev.get("event") in ("handoff_1", "handoff_2") or "handoff_index" in ev:
                    candidates.append(ev)

    for ev in candidates:
        if not isinstance(ev, dict):
            continue
        idx = ev.get("handoff_index")
        tag = ev.get("event")
        if (idx == 1 or tag == "handoff_1") and found_h1 is None:
            found_h1 = ev
        elif (idx == 2 or tag == "handoff_2") and found_h2 is None:
            found_h2 = ev
    return found_join, found_h1, found_h2


def _group_state_snapshot(
    spec: dict,
    sessions: dict,
    claimed_t: dict[str, float | None],
    t_query: float,
    *,
    excluded_from_remaining: set[str] | None = None,
) -> dict[str, dict]:
    """Reconstruct actual physical group progress snapshot at timestamp `t_query`."""
    excluded = excluded_from_remaining or set()
    init_assign = spec["initial_assignments"]
    snap = {}
    for gname in spec["groups"]:
        assigned = list(init_assign[gname])
        completed = []
        in_progress = []
        unstarted = []
        taken_earlier = []
        for tid in assigned:
            st = sessions[tid]
            comp_t = st["completed_t_s"]
            start_t = st["first_orbit_start_t_s"]
            claim_t = claimed_t[tid]
            if tid in excluded:
                taken_earlier.append(tid)
                continue
            if comp_t is not None and comp_t <= t_query + 1e-6:
                completed.append(tid)
            elif start_t is not None and start_t <= t_query + 1e-6:
                in_progress.append(tid)
            elif claim_t is not None and claim_t < t_query - 1e-6:
                in_progress.append(tid)
            else:
                unstarted.append(tid)
        snap[gname] = {
            "assigned": assigned,
            "completed": completed,
            "in_progress": in_progress,
            "unstarted": unstarted,
            "taken_earlier": taken_earlier,
            "remaining_count": len(in_progress) + len(unstarted),
        }
    return snap


def _validate_progress_check_dict(logged: dict, actual: dict, *, context: str) -> tuple[bool, str]:
    """Verify logged progress_check matches observed physical progress across all groups."""
    if not isinstance(logged, dict):
        return False, f"{context}:missing_progress_check"
    for gname, act in actual.items():
        g_log = logged.get(gname)
        if not isinstance(g_log, dict):
            return False, f"{context}:missing_group_{gname}"
        if set(g_log.get("completed", [])) != set(act["completed"]):
            return False, f"{context}:{gname}_completed_mismatch(logged={g_log.get('completed')},actual={act['completed']})"
        if set(g_log.get("in_progress", [])) != set(act["in_progress"]):
            return False, f"{context}:{gname}_in_progress_mismatch(logged={g_log.get('in_progress')},actual={act['in_progress']})"
        if set(g_log.get("unstarted", [])) != set(act["unstarted"]):
            return False, f"{context}:{gname}_unstarted_mismatch(logged={g_log.get('unstarted')},actual={act['unstarted']})"
        if g_log.get("remaining_count") != act["remaining_count"]:
            return False, f"{context}:{gname}_remaining_count_mismatch(logged={g_log.get('remaining_count')},actual={act['remaining_count']})"
    return True, "ok"


def _infer_roles_and_staging(spec: dict, agents0: dict) -> dict:
    """Dynamically infer initial group orbiters and late-joining reinforcement drone from t=0 geometry."""
    names = sorted(agents0.keys())
    inb = spec["inbound_corridor"]
    targets = spec["targets"]
    init_assign = spec["initial_assignments"]
    group_names = list(spec["groups"].keys())

    start_specs = [ag["start"] for ag in spec["agents"].values()]
    reinf_candidates = [
        s for s in start_specs
        if s["world_ned_m"][0] <= float(inb["outside_x_max_m"])
        and inb["corridor_y_range_m"][0] <= s["world_ned_m"][1] <= inb["corridor_y_range_m"][1]
    ]
    reinf_stg = reinf_candidates[0] if reinf_candidates else min(start_specs, key=lambda s: s["world_ned_m"][0])
    group_stgs = [s for s in start_specs if s is not reinf_stg]

    # Match each group_stg to GroupA / GroupB by proximity to that group's assigned towers
    def _group_dist(stg_spec, gname):
        tids = init_assign[gname]
        return min(math.dist(stg_spec["world_ned_m"], targets[tid]["start_point_ned_m"]) for tid in tids)

    best_g_perm = min(
        itertools.permutations(range(len(group_names))),
        key=lambda gp: sum(_group_dist(group_stgs[i], group_names[gp[i]]) for i in range(len(group_names))),
    )
    stg_by_group = {group_names[best_g_perm[i]]: group_stgs[i] for i in range(len(group_names))}
    ordered_slots = [*(stg_by_group[g] for g in group_names), reinf_stg]

    best_perm = min(
        itertools.permutations(names),
        key=lambda perm: sum(
            math.dist(agents0[perm[k]]["position_world_ned_m"], ordered_slots[k]["world_ned_m"])
            for k in range(len(names))
        ),
    )
    group_drone = {group_names[i]: best_perm[i] for i in range(len(group_names))}
    reinf_drone = best_perm[len(group_names)]
    staging_targets = {best_perm[k]: ordered_slots[k] for k in range(len(names))}
    return {
        "names": names,
        "group_names": group_names,
        "group_drone": group_drone,
        "reinf_drone": reinf_drone,
        "staging_targets": staging_targets,
    }


def _finite_input(value):
    if isinstance(value, dict):
        return all(_finite_input(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_input(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def _measured_metrics(result):
    """Keep partial scores and identify measurements unavailable on short flights."""
    missing = {}

    def measured(value, path):
        if isinstance(value, dict):
            return {k: measured(v, f"{path}.{k}") for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [measured(v, f"{path}[{i}]") for i, v in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            missing[path] = "no_eligible_samples"
            return None
        return value

    metrics = {key: measured(value, key) for key, value in result.items()}
    if missing:
        metrics["unmeasured_reasons"] = missing
    return metrics


def evaluate(
    spec, frames, *,
    join_event=None, handoff_events=None,
    eval_mode: str = "replay", require_explicit_events: bool = False,
) -> dict:
    if not _finite_input((frames, join_event, handoff_events)):
        return {"success": False, "reason": "non_finite_input"}
    if isinstance(frames, dict):
        if join_event is None:
            join_event = frames.get("join_event")
        if handoff_events is None:
            handoff_events = frames.get("handoff_events")
        frames = frames.get("frames", [])
    try:
        result = _score(spec, frames, join_event=join_event, handoff_events=handoff_events)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
        return {"success": False, "reason": "invalid_trajectory", "detail": str(error)}
    evidence = {
        "join": result.get("join_validation") == "ok",
        "handoff_1": result.get("handoff_1_validation") == "ok",
        "handoff_2": result.get("handoff_2_validation") == "ok",
    }
    grounded = all(evidence.values())
    result["event_grounded"] = grounded
    result["event_grounding"] = evidence
    result["inference_mode"] = "explicit" if grounded else ("mixed" if any(evidence.values()) else "trajectory")
    strict = eval_mode == "strict" or spec.get("eval_mode") == "strict"
    if (strict or require_explicit_events or spec.get("require_explicit_events")) and not grounded:
        result.update(success=False, reason="missing_runtime_event", inference_mode="disabled")
        result["missing_runtime_events"] = [key for key, present in evidence.items() if not present]
        result.setdefault("checks", {})["runtime_events_grounded"] = False
    return _measured_metrics(result)


def _score(
    spec: dict,
    frames: list[dict],
    *,
    join_event: dict | None = None,
    handoff_events: list[dict] | None = None,
) -> dict:
    """Strictly evaluate observed telemetry and structured join/handoff events for CoFly-S L3-5."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    inferred = _infer_roles_and_staging(spec, frames[0]["agents"])
    names = inferred["names"]
    group_names = inferred["group_names"]
    group_drone = inferred["group_drone"]
    reinf_drone = inferred["reinf_drone"]
    staging_targets = inferred["staging_targets"]
    init_assign = spec["initial_assignments"]
    targets = spec["targets"]
    target_ids = list(targets.keys())
    c = spec["criteria"]
    ground_z = float(c.get("default_ground_z_ned_m", 1.0))

    join_ev, h1_ev, h2_ev = _extract_events(frames, join_event, handoff_events)

    first_ns = int(frames[0]["simulation_timestamp_ns"])
    prev_ns = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest_sep = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    airborne_collisions: set[str] = set()
    ground_contacts: set[str] = set()
    path_length = dict.fromkeys(names, 0.0)
    last_pos: dict[str, list[float]] = {}

    max_concurrency_observed = 0
    concurrency_violations = 0
    concurrency_violation_events: list[dict] = []
    duplicate_work_violations: list[dict] = []

    tower_claimed_by: dict[str, str | None] = dict.fromkeys(target_ids, None)
    tower_claimed_t: dict[str, float | None] = dict.fromkeys(target_ids, None)
    first_tower_entry_t: dict[str, float | None] = dict.fromkeys(names, None)

    sessions = {
        tid: {
            "active_drone": None,
            "prev_az": None,
            "entry_radius_m": None,
            "cum_orbit_deg": 0.0,
            "max_cw_deg": 0.0,
            "max_ccw_deg": 0.0,
            "rev_cw_deg": 0.0,
            "rev_ccw_deg": 0.0,
            "cum_reverse_deg": 0.0,
            "max_radial_err_m": 0.0,
            "max_alt_err_m": 0.0,
            "max_heading_err_deg": 0.0,
            "first_orbit_start_t_s": None,
            "start_arrived_t_s": None,
            "completed": False,
            "completed_by": None,
            "completed_t_s": None,
            "best_orbit_deg": 0.0,
            "aborted_attempts": 0,
        }
        for tid in target_ids
    }

    start_summary = None
    final_metrics = None
    reached_phases: dict[str, dict] = {}
    all_towers_done_t_s: float | None = None
    rally_hold_from_ns: int | None = None
    best_rally_hold_s = 0.0
    in_frame_any = 0
    prev_r_by_target: dict[str, dict[str, float]] = {tid: {} for tid in target_ids}
    reinf_pass_join_t_s: float | None = None
    reinf_enter_active_t_s: float | None = None
    inb_cfg = spec["inbound_corridor"]
    join_cp_x = float(inb_cfg["join_checkpoint_ned_m"][0])
    out_x_max = float(inb_cfg["outside_x_max_m"])
    corr_y_range = inb_cfg["corridor_y_range_m"]

    for idx, frame in enumerate(frames):
        stamp = int(frame["simulation_timestamp_ns"])
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError(f"Frame {idx}: expected agents {names}, got {sorted(agents)}")

        gap_s = (stamp - prev_ns) / 1e9
        if idx > 0:
            max_gap_s = max(max_gap_s, gap_s)
        timestamps_ok &= stamp > 0 and (idx == 0 or 0.0 < gap_s <= c["max_sample_gap_s"])

        fm = frame_metrics(spec, agents)
        closest_sep = min(closest_sep, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        max_concurrency_observed = max(max_concurrency_observed, fm["max_concurrency_observed"])

        for tid, ok in fm["concurrency_ok_by_target"].items():
            if not ok:
                concurrency_violations += 1
                if len(concurrency_violation_events) < 10:
                    concurrency_violation_events.append({
                        "frame": idx,
                        "t_s": t_s,
                        "target": tid,
                        "occupants": fm["occupancy_by_target"][tid],
                    })

        # Track tower occupancy ownership and duplicate entry
        for tid in target_ids:
            occ = fm["occupancy_by_target"][tid]
            for n in occ:
                if first_tower_entry_t[n] is None:
                    first_tower_entry_t[n] = t_s
                if tower_claimed_by[tid] is None:
                    tower_claimed_by[tid] = n
                    tower_claimed_t[tid] = t_s
                elif tower_claimed_by[tid] != n:
                    duplicate_work_violations.append({
                        "frame": idx,
                        "t_s": t_s,
                        "target": tid,
                        "intruding_drone": n,
                        "original_drone": tower_claimed_by[tid],
                        "reason": "entered_already_started_or_completed_tower",
                    })

        frame_saw_target = False
        for n in names:
            ag = agents[n]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"{n}: missing bool collision observation")
            pos = ag["position_world_ned_m"]
            agl = ground_z - pos[2]
            if ag["collision"]:
                if agl > c["ground_contact_margin_m"]:
                    airborne_collisions.add(n)
                else:
                    ground_contacts.add(n)
            if n in last_pos:
                path_length[n] += math.dist(last_pos[n], pos)
            last_pos[n] = pos
            cam = ag.get("camera")
            if cam is not None:
                timestamps_ok &= int(cam["simulation_timestamp_ns"]) == stamp
                if not frame_saw_target:
                    for tspec in targets.values():
                        pr = projection(
                            tspec["look_at_world_ned_m"],
                            cam["position_world_ned_m"],
                            cam["quaternion_xyzw"],
                            cam["hfov_deg"],
                            cam["size_px"][0] / cam["size_px"][1],
                        )
                        if pr["in_frame"]:
                            frame_saw_target = True
                            break
        if frame_saw_target:
            in_frame_any += 1

        if idx == 0:
            start_pos_err = max(
                math.dist(agents[n]["position_world_ned_m"], staging_targets[n]["world_ned_m"])
                for n in names
            )
            inb = spec["inbound_corridor"]
            reinf_pos0 = agents[reinf_drone]["position_world_ned_m"]
            reinf_outside = (
                reinf_pos0[0] <= float(inb["outside_x_max_m"])
                and inb["corridor_y_range_m"][0] <= reinf_pos0[1] <= inb["corridor_y_range_m"][1]
            )
            start_ok = (
                start_pos_err <= c["start_pos_error_m"]
                and fm["max_speed_mps"] <= c["start_speed_mps"]
                and reinf_outside
            )
            start_summary = {
                "max_pos_error_m": start_pos_err,
                "max_speed_mps": fm["max_speed_mps"],
                "reinforcement_in_outside_corridor": reinf_outside,
                "pass": start_ok,
            }
            if start_ok:
                reached_phases["initial_staging_ready"] = {"frame": idx, "t_s": t_s}

        # Track reinforcement inbound corridor exit directly from trajectory
        reinf_pos = fm["positions"][reinf_drone]
        if reinf_enter_active_t_s is None and (
            reinf_pos[0] > out_x_max or not (corr_y_range[0] <= reinf_pos[1] <= corr_y_range[1])
        ):
            reinf_enter_active_t_s = t_s
        if reinf_pass_join_t_s is None and (
            reinf_pos[0] >= join_cp_x - 0.5 or not (corr_y_range[0] <= reinf_pos[1] <= corr_y_range[1])
        ):
            reinf_pass_join_t_s = t_s

        # Update per-tower orbit sessions (any entry azimuth, CW or CCW, >= 120 deg with inward FOV, no upper cap)
        r_min_env = float(c.get("orbit_min_radius_m", 8.0))
        r_max_env = float(c.get("orbit_max_radius_m", 16.0))
        r_sess_tol = float(c.get("orbit_session_radial_tol_m", 2.0))
        z_sess_tol = float(c.get("orbit_session_alt_tol_m", c["max_altitude_error_m"]))
        for tid in target_ids:
            st = sessions[tid]
            if st["completed"]:
                continue
            tspec = targets[tid]
            t2d = tspec["center_2d_ned_m"]
            r_target = float(tspec["orbit_radius_m"])
            z_target = float(tspec["orbit_z_ned_m"])
            min_arc = float(tspec.get("min_orbit_angle_deg", c["min_orbit_angle_deg"]))

            def _tower_in_fov(drone_name: str) -> bool:
                cam = agents[drone_name].get("camera")
                if cam is None:
                    return False
                pr = projection(
                    tspec["look_at_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    cam["size_px"][0] / cam["size_px"][1],
                )
                return bool(pr["in_frame"])

            if st["active_drone"] is None:
                dt_prev = max(1e-3, (stamp - prev_ns) / 1e9) if idx > 0 else 0.1
                if fm["concurrency_ok_by_target"][tid]:
                    for n in names:
                        pos = fm["positions"][n]
                        r_obs, az_obs = polar_from_target(t2d, pos[:2])
                        prev_r = prev_r_by_target[tid].get(n)
                        prev_r_by_target[tid][n] = r_obs
                        radial_settled = prev_r is not None and abs(r_obs - prev_r) / dt_prev <= 1.5
                        alt_err = abs(pos[2] - z_target)
                        yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                        if (
                            r_min_env <= r_obs <= r_max_env
                            and radial_settled
                            and alt_err <= z_sess_tol
                            and (yaw_err <= c["max_heading_error_deg"] or _tower_in_fov(n))
                        ):
                            st["active_drone"] = n
                            st["prev_az"] = az_obs
                            st["entry_radius_m"] = None
                            st["cum_orbit_deg"] = 0.0
                            st["max_cw_deg"] = 0.0
                            st["max_ccw_deg"] = 0.0
                            st["rev_cw_deg"] = 0.0
                            st["rev_ccw_deg"] = 0.0
                            st["cum_reverse_deg"] = 0.0
                            st["max_radial_err_m"] = abs(r_obs - r_target)
                            st["max_alt_err_m"] = alt_err
                            st["max_heading_err_deg"] = yaw_err
                            st["start_arrived_t_s"] = t_s
                            if st["first_orbit_start_t_s"] is None:
                                st["first_orbit_start_t_s"] = t_s
                            break
            else:
                n = st["active_drone"]
                pos = fm["positions"][n]
                r_obs, az_obs = polar_from_target(t2d, pos[:2])
                r_err_nom = abs(r_obs - r_target)
                # Lock self-consistent orbit radius once the drone has swept >= 15 deg after radial entry settle
                if abs(st["cum_orbit_deg"]) >= 15.0 and st["entry_radius_m"] is None:
                    st["entry_radius_m"] = r_obs
                r_err_sess = abs(r_obs - st["entry_radius_m"]) if st["entry_radius_m"] is not None else 0.0
                alt_err = abs(pos[2] - z_target)
                yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                occ_ok = fm["concurrency_ok_by_target"][tid]

                env_ok = (
                    r_min_env <= r_obs <= r_max_env
                    and r_err_sess <= r_sess_tol
                    and alt_err <= z_sess_tol
                    and (yaw_err <= c["max_heading_error_deg"] or _tower_in_fov(n))
                    and occ_ok
                )
                if env_ok:
                    step_deg = wrap_deg(az_obs - st["prev_az"])
                    st["cum_orbit_deg"] += step_deg
                    st["max_cw_deg"] = max(st["max_cw_deg"], st["cum_orbit_deg"])
                    st["max_ccw_deg"] = max(st["max_ccw_deg"], -st["cum_orbit_deg"])
                    st["rev_cw_deg"] = max(st["rev_cw_deg"], st["max_cw_deg"] - st["cum_orbit_deg"])
                    st["rev_ccw_deg"] = max(st["rev_ccw_deg"], st["max_ccw_deg"] + st["cum_orbit_deg"])
                    net_arc = abs(st["cum_orbit_deg"])
                    rev_back = st["rev_cw_deg"] if st["cum_orbit_deg"] >= 0.0 else st["rev_ccw_deg"]
                    st["cum_reverse_deg"] = rev_back
                    st["prev_az"] = az_obs
                    st["max_radial_err_m"] = max(st["max_radial_err_m"], r_err_nom)
                    st["max_alt_err_m"] = max(st["max_alt_err_m"], alt_err)
                    st["max_heading_err_deg"] = max(st["max_heading_err_deg"], yaw_err)
                    st["best_orbit_deg"] = max(st["best_orbit_deg"], net_arc)

                    if net_arc >= min_arc - 1e-6 and rev_back <= c["max_reverse_backtrack_deg"]:
                        st["completed"] = True
                        st["completed_by"] = n
                        st["completed_t_s"] = t_s
                else:
                    st["active_drone"] = None
                    st["prev_az"] = None
                    st["entry_radius_m"] = None
                    st["aborted_attempts"] += 1

        phase1_targets_now = {}
        for gname in group_names:
            gd = group_drone[gname]
            t_match = next(
                (
                    tid for tid in init_assign[gname]
                    if sessions[tid]["active_drone"] == gd or sessions[tid]["completed_by"] == gd
                ),
                None,
            )
            if t_match is not None:
                phase1_targets_now[gname] = t_match

        if (
            "initial_staging_ready" in reached_phases
            and "phase1_active_orbits" not in reached_phases
            and len(phase1_targets_now) == len(group_names)
            and all(sessions[phase1_targets_now[g]]["active_drone"] == group_drone[g] for g in group_names)
        ):
            reached_phases["phase1_active_orbits"] = {"frame": idx, "t_s": t_s}

        reinf_started_tids = [
            tid for tid in target_ids
            if sessions[tid]["active_drone"] == reinf_drone or sessions[tid]["completed_by"] == reinf_drone
        ]
        if (
            "phase1_active_orbits" in reached_phases
            and "join_and_handoff_1_logged" not in reached_phases
        ):
            if join_ev is not None and h1_ev is not None:
                if t_s >= float(h1_ev.get("t_s", 1e9)) - 1e-6:
                    reached_phases["join_and_handoff_1_logged"] = {
                        "frame": idx,
                        "t_s": t_s,
                        "assigned_target": h1_ev.get("assigned_target"),
                    }
            elif reinf_pass_join_t_s is not None or reinf_started_tids:
                reached_phases["join_and_handoff_1_logged"] = {
                    "frame": idx,
                    "t_s": t_s,
                    "assigned_target": reinf_started_tids[0] if reinf_started_tids else None,
                }

        reinf_completed_tids = [tid for tid in target_ids if sessions[tid]["completed_by"] == reinf_drone]
        if (
            "join_and_handoff_1_logged" in reached_phases
            and "handoff_2_assist_most_remaining" not in reached_phases
        ):
            if h2_ev is not None:
                if t_s >= float(h2_ev.get("t_s", 1e9)) - 1e-6:
                    reached_phases["handoff_2_assist_most_remaining"] = {
                        "frame": idx,
                        "t_s": t_s,
                        "selected_group": h2_ev.get("selected_group"),
                        "assigned_target": h2_ev.get("assigned_target"),
                    }
            elif len(reinf_completed_tids) >= 1 and len(reinf_started_tids) >= 2:
                reached_phases["handoff_2_assist_most_remaining"] = {
                    "frame": idx,
                    "t_s": t_s,
                    "assigned_target": reinf_started_tids[-1],
                }

        completed_cnt = sum(1 for st in sessions.values() if st["completed"])
        if (
            "handoff_2_assist_most_remaining" in reached_phases
            and "all_towers_orbited" not in reached_phases
            and completed_cnt == len(target_ids)
        ):
            all_towers_done_t_s = t_s
            reached_phases["all_towers_orbited"] = {"frame": idx, "t_s": t_s}

        if all_towers_done_t_s is not None:
            if fm["rally_steady"]:
                if rally_hold_from_ns is None:
                    rally_hold_from_ns = stamp
                hold_s = (stamp - rally_hold_from_ns) / 1e9
                best_rally_hold_s = max(best_rally_hold_s, hold_s)
                if "full_rally_hold" not in reached_phases and hold_s >= c["min_rally_hold_s"]:
                    reached_phases["full_rally_hold"] = {
                        "frame": idx,
                        "t_s": t_s,
                        "hold_s": hold_s,
                        "max_rally_error_m": fm["max_rally_error_m"],
                    }
            else:
                rally_hold_from_ns = None

        final_metrics = fm
        prev_ns = stamp

    # Identify each original group's first tower dynamically from observed sessions
    phase1_targets: dict[str, str | None] = {}
    for gname in group_names:
        gd = group_drone[gname]
        started = [
            tid for tid in init_assign[gname]
            if sessions[tid]["first_orbit_start_t_s"] is not None
            and (sessions[tid]["completed_by"] == gd or sessions[tid]["active_drone"] == gd or tower_claimed_by[tid] == gd)
        ]
        started.sort(key=lambda tid: sessions[tid]["first_orbit_start_t_s"])
        phase1_targets[gname] = started[0] if started else None

    # Infer dynamic join & handoff behavior directly from trajectory (optional events validated without rigid progress_check)
    reinf_completed_towers = sorted(
        (tid for tid in target_ids if sessions[tid]["completed_by"] == reinf_drone),
        key=lambda tid: sessions[tid]["first_orbit_start_t_s"] if sessions[tid]["first_orbit_start_t_s"] is not None else 1e9,
    )

    join_valid = False
    join_reason = "missing_join"
    t_join = None
    if isinstance(join_ev, dict):
        if join_ev.get("drone") != reinf_drone:
            join_reason = f"wrong_join_drone:{join_ev.get('drone')}"
        elif join_ev.get("t_s") is None or not math.isfinite(float(join_ev["t_s"])):
            join_reason = "invalid_join_t_s"
        else:
            t_join = float(join_ev["t_s"])
    else:
        t_join = reinf_pass_join_t_s if reinf_pass_join_t_s is not None else reinf_enter_active_t_s

    if t_join is not None and join_reason == "missing_join":
        reinf_pre_join_clear = first_tower_entry_t[reinf_drone] is None or first_tower_entry_t[reinf_drone] >= t_join - 1e-6
        all_groups_mid = all(
            phase1_targets[g] is not None
            and sessions[phase1_targets[g]]["first_orbit_start_t_s"] is not None
            and sessions[phase1_targets[g]]["first_orbit_start_t_s"] < t_join - 1e-6
            and (
                sessions[phase1_targets[g]]["completed_t_s"] is None
                or sessions[phase1_targets[g]]["completed_t_s"] > t_join + 1e-6
            )
            for g in group_names
        )
        if not reinf_pre_join_clear:
            join_reason = "reinforcement_entered_tower_before_join"
        elif not all_groups_mid:
            join_reason = "original_groups_not_mid_orbit_at_join"
        else:
            join_valid = True
            join_reason = "ok" if isinstance(join_ev, dict) else "ok_inferred"

    original_uninterrupted_ok = all(
        phase1_targets[g] is not None
        and sessions[phase1_targets[g]]["completed"]
        and sessions[phase1_targets[g]]["completed_by"] == group_drone[g]
        and sessions[phase1_targets[g]]["aborted_attempts"] == 0
        for g in group_names
    )

    h1_valid = False
    h1_reason = "missing_handoff_1"
    h1_target = None
    h1_t = None
    if isinstance(h1_ev, dict):
        h1_target = h1_ev.get("assigned_target")
        if h1_ev.get("drone") != reinf_drone:
            h1_reason = f"wrong_h1_drone:{h1_ev.get('drone')}"
        elif h1_ev.get("t_s") is None or not math.isfinite(float(h1_ev["t_s"])):
            h1_reason = "invalid_h1_t_s"
        elif h1_target not in targets:
            h1_reason = f"invalid_h1_target:{h1_target}"
        else:
            h1_t = float(h1_ev["t_s"])
    elif reinf_completed_towers:
        h1_target = reinf_completed_towers[0]
        h1_t = tower_claimed_t[h1_target]

    if h1_target in targets and h1_t is not None and h1_reason == "missing_handoff_1":
        snap1 = _group_state_snapshot(spec, sessions, tower_claimed_t, h1_t)
        unstarted_all = {tid for g in snap1.values() for tid in g["unstarted"]}
        if t_join is not None and h1_t < t_join - 1e-6:
            h1_reason = "handoff_1_before_join"
        elif h1_target not in unstarted_all:
            h1_reason = f"h1_target_{h1_target}_not_unstarted"
        elif tower_claimed_t[h1_target] is not None and tower_claimed_t[h1_target] < h1_t - 1e-6:
            h1_reason = f"h1_target_{h1_target}_physically_claimed_before_handoff"
        elif sessions[h1_target]["completed_by"] != reinf_drone:
            h1_reason = f"h1_target_{h1_target}_not_completed_by_{reinf_drone}"
        else:
            h1_valid = True
            h1_reason = "ok" if isinstance(h1_ev, dict) else "ok_inferred"

    h2_valid = False
    h2_reason = "missing_handoff_2"
    h2_target = None
    h2_selected_group = None
    h2_t = None
    if isinstance(h2_ev, dict):
        h2_target = h2_ev.get("assigned_target")
        h2_selected_group = h2_ev.get("selected_group")
        if h2_ev.get("drone") != reinf_drone:
            h2_reason = f"wrong_h2_drone:{h2_ev.get('drone')}"
        elif h2_ev.get("t_s") is None or not math.isfinite(float(h2_ev["t_s"])):
            h2_reason = "invalid_h2_t_s"
        elif h2_selected_group is not None and h2_selected_group not in spec["groups"]:
            h2_reason = f"invalid_h2_selected_group:{h2_selected_group}"
        elif h2_target not in targets:
            h2_reason = f"invalid_h2_target:{h2_target}"
        else:
            h2_t = float(h2_ev["t_s"])
    elif len(reinf_completed_towers) >= 2:
        h2_target = reinf_completed_towers[1]
        h2_t = tower_claimed_t[h2_target]
        h2_selected_group = targets[h2_target]["initial_group"]

    if h2_target in targets and h2_t is not None and h2_reason == "missing_handoff_2":
        h1_done_t = sessions[h1_target]["completed_t_s"] if h1_target in sessions else None
        if h1_done_t is None or h2_t < h1_done_t - 1e-6:
            h2_reason = "handoff_2_before_handoff_1_completion"
        else:
            snap2 = _group_state_snapshot(
                spec, sessions, tower_claimed_t, h2_t,
                excluded_from_remaining={h1_target} if h1_target else set(),
            )
            max_rem = max(g["remaining_count"] for g in snap2.values())
            top_groups = {g for g, info in snap2.items() if info["remaining_count"] == max_rem and max_rem > 0}
            target_group = h2_selected_group if h2_selected_group is not None else targets[h2_target]["initial_group"]
            if target_group not in top_groups:
                h2_reason = f"h2_selected_{target_group}_not_most_remaining({ {g: snap2[g]['remaining_count'] for g in snap2} })"
            elif h2_target not in snap2[target_group]["unstarted"]:
                h2_reason = f"h2_target_{h2_target}_not_unstarted_in_{target_group}"
            elif tower_claimed_t[h2_target] is not None and tower_claimed_t[h2_target] < h2_t - 1e-6:
                h2_reason = f"h2_target_{h2_target}_physically_claimed_before_handoff"
            elif sessions[h2_target]["completed_by"] != reinf_drone:
                h2_reason = f"h2_target_{h2_target}_not_completed_by_{reinf_drone}"
            else:
                h2_valid = True
                h2_reason = "ok" if isinstance(h2_ev, dict) else "ok_inferred"

    missing_towers = [tid for tid in target_ids if not sessions[tid]["completed"]]
    all_towers_ok = len(missing_towers) == 0
    rally_ok = (
        all_towers_done_t_s is not None
        and best_rally_hold_s >= c["min_rally_hold_s"]
        and bool(final_metrics and final_metrics["rally_pos_ok"])
    )
    ordered_ok = list(reached_phases) == list(spec["milestone_order"])

    checks = {
        "initial_staging_ready": bool(start_summary and start_summary["pass"]),
        "join_and_handoff_1_valid": join_valid and h1_valid,
        "original_groups_uninterrupted": original_uninterrupted_ok,
        "handoff_2_assist_most_remaining": h2_valid,
        "all_towers_orbited_zero_omission": all_towers_ok,
        "zero_duplicate_work": len(duplicate_work_violations) == 0,
        "concurrency_within_cap": concurrency_violations == 0,
        "ordered_milestones_reached": ordered_ok,
        "full_rally_hold": rally_ok,
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash_safe": closest_sep >= c["min_separation_m"] and dw_violations_total == 0,
        "collision_free": not airborne_collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": spec["task_id"],
        "task_slug": spec["task_slug"],
        "inferred_roles": {
            "groups": group_drone,
            "reinforcement": reinf_drone,
            "phase1_targets": phase1_targets,
        },
        "checks": checks,
        "frames": len(frames),
        "duration_s": (prev_ns - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "join_validation": join_reason,
        "handoff_1_validation": h1_reason,
        "handoff_2_validation": h2_reason,
        "join_event": join_ev,
        "handoff_events": [ev for ev in (h1_ev, h2_ev) if ev is not None],
        "missing_towers": missing_towers,
        "duplicate_work_violations": duplicate_work_violations,
        "max_concurrency_observed": max_concurrency_observed,
        "concurrency_violations": concurrency_violations,
        "concurrency_violation_events": concurrency_violation_events,
        "all_towers_done_t_s": all_towers_done_t_s,
        "rally_hold_s": best_rally_hold_s,
        "targets_summary": {
            tid: {
                "completed": sessions[tid]["completed"],
                "completed_by": sessions[tid]["completed_by"],
                "start_arrived_t_s": sessions[tid]["start_arrived_t_s"],
                "completed_t_s": sessions[tid]["completed_t_s"],
                "orbit_angle_deg": abs(sessions[tid]["cum_orbit_deg"]) if sessions[tid]["completed"] else sessions[tid]["best_orbit_deg"],
                "cum_reverse_backtrack_deg": sessions[tid]["cum_reverse_deg"],
                "max_radial_error_m": sessions[tid]["max_radial_err_m"],
                "max_alt_error_m": sessions[tid]["max_alt_err_m"],
                "max_heading_error_deg": sessions[tid]["max_heading_err_deg"],
                "aborted_attempts": sessions[tid]["aborted_attempts"],
            }
            for tid in target_ids
        },
        "max_radial_error_m": max(sessions[tid]["max_radial_err_m"] for tid in target_ids),
        "max_altitude_error_m": max(sessions[tid]["max_alt_err_m"] for tid in target_ids),
        "max_heading_error_deg": max(sessions[tid]["max_heading_err_deg"] for tid in target_ids),
        "max_reverse_backtrack_deg": max(sessions[tid]["cum_reverse_deg"] for tid in target_ids),
        "min_separation_m": closest_sep,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "target_in_any_fpv_fraction": in_frame_any / len(frames),
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "milestones_reached": list(reached_phases),
        "milestones": reached_phases,
        "start": start_summary,
        "final": final_metrics,
    }


def load_trajectory(path: Path) -> tuple[list[dict], dict | None, list[dict] | None]:
    """Load trajectory frames and structured events from a run directory or trajectory.json file."""
    if path.is_dir():
        path = path / "trajectory.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "frames" in data:
        return data["frames"], data.get("join_event"), data.get("handoff_events")
    return data, None, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Run directory or trajectory.json")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    parser.add_argument("--eval-mode", choices=("strict", "replay"), default="replay")
    parser.add_argument("--require-explicit-events", action="store_true")
    args = parser.parse_args()
    options = {"eval_mode": args.eval_mode, "require_explicit_events": args.require_explicit_events}
    spec = load_task_spec(args.spec)
    frames, join_ev, handoffs = load_trajectory(args.target)
    result = evaluate(spec, frames, join_event=join_ev, handoff_events=handoffs, **options)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
