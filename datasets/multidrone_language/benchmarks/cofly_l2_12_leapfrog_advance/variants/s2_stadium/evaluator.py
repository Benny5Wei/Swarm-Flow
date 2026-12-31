"""Role-agnostic, observation-driven evaluator for CoFly-S L2-12 S2 (Stadium)."""
import json
import math
from pathlib import Path

import numpy as np
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, check_motion, telemetry_error

DEFAULT_NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")


def load_task_spec(path=None):
    target = Path(path) if path is not None else Path(__file__).with_name("task_spec.json")
    return json.loads(target.read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def wrap_deg(deg):
    return (float(deg) + 180.0) % 360.0 - 180.0


def ned_m_to_ue_cm(pos_ned):
    x, y, z = map(float, pos_ned)
    return [x * 100.0, y * 100.0, -z * 100.0]


def ue_cm_to_ned_m(pos_ue):
    x, y, z = map(float, pos_ue)
    return [x / 100.0, y / 100.0, -z / 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    r, p, y = map(lambda a: math.radians(a) * 0.5, (roll_deg, pitch_deg, yaw_deg))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def quat_to_yaw_deg(q_xyzw):
    x, y, z, w = map(float, q_xyzw)
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_to_rot_ned(q_xyzw):
    x, y, z, w = map(float, q_xyzw)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def corridor_axes(task):
    start_xy = np.array(task["landmarks"]["start_landmark"]["center_world_ned_m"][:2], dtype=float)
    dest_xy = np.array(task["landmarks"]["dest_landmark"]["center_world_ned_m"][:2], dtype=float)
    delta = dest_xy - start_xy
    dist = float(np.linalg.norm(delta))
    if dist < 1e-6:
        raise ValueError("Start and dest landmarks coincide")
    u_fwd = delta / dist
    u_perp = np.array([u_fwd[1], -u_fwd[0]], dtype=float)
    return start_xy, dest_xy, u_fwd, u_perp


def _visible_anchors(pos_ned, yaw_deg, task):
    cam = task["camera"]
    hfov_rad = math.radians(float(cam["hfov_deg"]))
    w, h = map(float, cam["size_px"])
    vfov_rad = 2.0 * math.atan(math.tan(hfov_rad * 0.5) * (h / w))
    half_h = math.degrees(hfov_rad * 0.5) - 3.0
    half_v = math.degrees(vfov_rad * 0.5) - 2.0
    pitch_deg = float(cam["pitch_deg"])
    p0 = np.array(pos_ned, dtype=float)
    vis = 0
    for anchor in task["landmarks"]["dest_landmark"]["anchor_samples_ned_m"]:
        dv = np.array(anchor, dtype=float) - p0
        horiz = math.hypot(float(dv[0]), float(dv[1]))
        if horiz < 0.5:
            continue
        az_err = abs(wrap_deg(math.degrees(math.atan2(float(dv[1]), float(dv[0]))) - float(yaw_deg)))
        el_deg = math.degrees(math.atan2(-float(dv[2]), horiz))
        el_err = abs(el_deg - pitch_deg)
        if az_err <= half_h and el_err <= half_v:
            vis += 1
    return vis


def _unordered_2v2_partitions(names):
    a = names[0]
    out = []
    for idx in range(1, len(names)):
        g1 = (a, names[idx])
        g2 = tuple(n for n in names if n not in g1)
        out.append((g1, g2))
    return out


def infer_pairs_at_start(task, agents):
    """Role-agnostically infer the two lateral 2-drone advance pairs from initial geometry."""
    names = sorted(agents.keys())
    if len(names) != 4:
        raise ValueError(f"Expected 4 drones, got {len(names)}")
    start_xy, _, u_fwd, u_perp = corridor_axes(task)
    perp_map = {n: float(np.dot(np.array(agents[n]["position_world_ned_m"][:2]) - start_xy, u_perp)) for n in names}
    s_map = {n: float(np.dot(np.array(agents[n]["position_world_ned_m"][:2]) - start_xy, u_fwd)) for n in names}

    best = None
    best_score = -1e9
    for g1, g2 in _unordered_2v2_partitions(names):
        m1 = 0.5 * (perp_map[g1[0]] + perp_map[g1[1]])
        m2 = 0.5 * (perp_map[g2[0]] + perp_map[g2[1]])
        lane_gap = abs(m1 - m2)
        intra_spread = max(abs(perp_map[g1[0]] - perp_map[g1[1]]), abs(perp_map[g2[0]] - perp_map[g2[1]]))
        s_diff = abs(0.5 * (s_map[g1[0]] + s_map[g1[1]]) - 0.5 * (s_map[g2[0]] + s_map[g2[1]]))
        score = lane_gap - 0.5 * intra_spread - 0.2 * s_diff
        if score > best_score:
            best_score = score
            if m1 <= m2:
                best = (g1, g2)
            else:
                best = (g2, g1)
    return {"PairA": best[0], "PairB": best[1]}


def _abreast_metrics(positions_xy, u_fwd, u_perp):
    pts = np.asarray(positions_xy, dtype=float)
    s_vals = pts @ u_fwd
    p_vals = np.sort(pts @ u_perp)
    col_err = float(np.max(np.abs(s_vals - np.mean(s_vals))))
    adj = np.diff(p_vals)
    return {
        "max_collinearity_error_m": col_err,
        "min_adj_spacing_m": float(np.min(adj)),
        "max_adj_spacing_m": float(np.max(adj)),
    }


def _pair_separation(agents, crit):
    names = sorted(agents.keys())
    min_3d = 999.0
    dw_violations = 0
    min_dw_clr = 999.0
    for i in range(len(names)):
        pi = np.array(agents[names[i]]["position_world_ned_m"], dtype=float)
        for j in range(i + 1, len(names)):
            pj = np.array(agents[names[j]]["position_world_ned_m"], dtype=float)
            d3 = float(np.linalg.norm(pi - pj))
            min_3d = min(min_3d, d3)
            dxy = float(np.linalg.norm(pi[:2] - pj[:2]))
            dz = abs(float(pi[2] - pj[2]))
            if dxy < crit["downwash_xy_m"] and crit["downwash_dz_m"] < dz < crit["downwash_vertical_window_m"]:
                dw_violations += 1
            if crit["downwash_dz_m"] < dz < crit["downwash_vertical_window_m"]:
                min_dw_clr = min(min_dw_clr, dxy - crit["downwash_xy_m"])
    return min_3d, dw_violations, min_dw_clr


def frame_metrics(task, agents, pairs=None):
    if pairs is None:
        pairs = infer_pairs_at_start(task, agents)
    crit = task["criteria"]
    start_xy, dest_xy, u_fwd, u_perp = corridor_axes(task)
    gz = float(task["corridor"]["ground_z_ned_m"])

    per_agent = {}
    pos_xy = []
    min_agl = math.inf
    for n, a in agents.items():
        pos = np.array(a["position_world_ned_m"], dtype=float)
        vel = np.array(a["velocity_world_ned_mps"], dtype=float)
        yaw = quat_to_yaw_deg(a["quaternion_xyzw"])
        agl = float(gz - pos[2])
        min_agl = min(min_agl, agl)
        d_start = float(np.linalg.norm(pos[:2] - start_xy))
        d_dest_vec = dest_xy - pos[:2]
        d_dest = float(np.linalg.norm(d_dest_vec))
        aim_yaw = math.degrees(math.atan2(float(d_dest_vec[1]), float(d_dest_vec[0]))) if d_dest > 0.2 else yaw
        yaw_err = abs(wrap_deg(yaw - aim_yaw))
        vis = _visible_anchors(pos, yaw, task)
        per_agent[n] = {
            "s_m": float(np.dot(pos[:2] - start_xy, u_fwd)),
            "perp_m": float(np.dot(pos[:2] - start_xy, u_perp)),
            "alt_up_m": float(-pos[2]),
            "agl_m": agl,
            "speed_mps": float(np.linalg.norm(vel)),
            "yaw_deg": yaw,
            "start_dist_xy_m": d_start,
            "dest_dist_xy_m": d_dest,
            "dest_yaw_err_deg": yaw_err,
            "dest_visible_anchors": vis,
        }
        pos_xy.append(pos[:2])

    s_a = 0.5 * sum(per_agent[n]["s_m"] for n in pairs["PairA"])
    s_b = 0.5 * sum(per_agent[n]["s_m"] for n in pairs["PairB"])
    p_a = 0.5 * sum(per_agent[n]["perp_m"] for n in pairs["PairA"])
    p_b = 0.5 * sum(per_agent[n]["perp_m"] for n in pairs["PairB"])
    spd_a = max(per_agent[n]["speed_mps"] for n in pairs["PairA"])
    spd_b = max(per_agent[n]["speed_mps"] for n in pairs["PairB"])

    lead_gap = abs(s_a - s_b)
    leader = None
    if lead_gap >= crit["min_lead_gap_m"]:
        leader = "PairA" if s_a > s_b else "PairB"

    lane_gap = abs(p_a - p_b)
    abreast = _abreast_metrics(pos_xy, u_fwd, u_perp)
    min_3d, dw_viol, min_dw_clr = _pair_separation(agents, crit)

    staging_ok = (
        all(per_agent[n]["start_dist_xy_m"] <= crit["start_max_dist_xy_m"] for n in per_agent)
        and all(per_agent[n]["speed_mps"] <= crit["hover_speed_mps"] for n in per_agent)
        and lead_gap <= crit["initial_staging_max_lead_diff_m"]
        and lane_gap >= crit["min_lane_gap_m"]
    )
    rally_ok = (
        abreast["max_collinearity_error_m"] <= crit["rally_max_collinearity_error_m"]
        and abreast["min_adj_spacing_m"] >= crit["rally_min_adj_spacing_m"]
        and abreast["max_adj_spacing_m"] <= crit["rally_max_adj_spacing_m"]
        and all(
            per_agent[n]["speed_mps"] <= crit["hover_speed_mps"]
            and crit["standoff_min_dist_xy_m"] <= per_agent[n]["dest_dist_xy_m"] <= crit["standoff_max_dist_xy_m"]
            and crit["standoff_min_alt_up_m"] <= per_agent[n]["alt_up_m"] <= crit["standoff_max_alt_up_m"]
            and per_agent[n]["dest_yaw_err_deg"] <= crit["max_yaw_err_deg"]
            and per_agent[n]["dest_visible_anchors"] >= crit["min_visible_anchors"]
            for n in per_agent
        )
    )
    return {
        "pairs": pairs,
        "agents": per_agent,
        "pair_mean_s_m": {"PairA": s_a, "PairB": s_b},
        "pair_mean_perp_m": {"PairA": p_a, "PairB": p_b},
        "pair_max_speed_mps": {"PairA": spd_a, "PairB": spd_b},
        "lead_gap_m": lead_gap,
        "lane_gap_m": lane_gap,
        "leader": leader,
        "staging_ok": staging_ok,
        "rally_ok": rally_ok,
        "abreast": abreast,
        "min_agl_m": min_agl,
        "min_pair_m": min_3d,
        "downwash_violations": dw_viol,
        "min_downwash_clearance_m": min_dw_clr,
    }


def _hold_duration(starts, key, time, valid):
    if not valid:
        starts.pop(key, None)
        return 0.0
    return time - starts.setdefault(key, time)


def evaluate(trajectory, task=None):
    if task is None:
        task = load_task_spec()
    crit = task["criteria"]
    frames = trajectory.get("frames") or []
    reason = telemetry_error(frames) or check_motion(frames, crit)
    if reason:
        return invalid_telemetry(frames, reason)
    if len(frames) < 2:
        return {"success": False, "invalid_reason": "insufficient_frames"}

    pairs = infer_pairs_at_start(task, frames[0]["agents"])
    milestones = {}
    starts = {}
    terminal_hold_s = 0.0
    lead1 = None
    lead2 = None
    role_swaps = 0
    anchor_pair = None
    anchor_positions = {}
    peak_drift = 0.0

    min_agl = math.inf
    min_pair = math.inf
    dw_total = 0
    max_col_err_rally = 0.0
    min_vis_rally = 3

    for idx, fr in enumerate(frames):
        t_s = float(fr["t_s"])
        agents = fr["agents"]
        fm = frame_metrics(task, agents, pairs=pairs)
        min_agl = min(min_agl, fm["min_agl_m"])
        min_pair = min(min_pair, fm["min_pair_m"])
        dw_total += fm["downwash_violations"]

        leader = fm["leader"]
        rear = "PairB" if leader == "PairA" else ("PairA" if leader == "PairB" else None)
        overwatch_ok = (
            leader is not None
            and fm["lane_gap_m"] >= crit["min_lane_gap_m"]
            and fm["pair_max_speed_mps"][rear] <= crit["hover_speed_mps"]
        )

        # Keep the same guard through the no-leader interval and the pass.
        if "initial_staging" in milestones and role_swaps < 2:
            speeds = fm["pair_max_speed_mps"]
            if anchor_pair is None and max(speeds.values()) > crit["hover_speed_mps"]:
                anchor_pair = min(speeds, key=speeds.get)
                anchor_positions = frames[0]["agents"]
            established = lead2 or lead1
            if anchor_pair and anchor_pair != established and speeds[anchor_pair] > crit["hover_speed_mps"]:
                if not established or leader != established or speeds[established] > crit["max_overwatch_speed_mps"]:
                    return {"success": False, "invalid_reason": f"premature_handoff_frame_{idx}"}
                anchor_pair = established
                anchor_positions = frames[idx - 1]["agents"]
            if anchor_pair:
                for name in pairs[anchor_pair]:
                    drift = math.dist(anchor_positions[name]["position_world_ned_m"], agents[name]["position_world_ned_m"])
                    peak_drift = max(peak_drift, drift)
                if peak_drift > crit["anchor_drift_tol_m"] or speeds[anchor_pair] > crit["max_overwatch_speed_mps"]:
                    return {"success": False, "invalid_reason": f"overwatch_lost_frame_{idx}"}

        if "initial_staging" not in milestones:
            duration = _hold_duration(starts, "stage", t_s, fm["staging_ok"])
            if duration >= crit["initial_staging_hold_s"]:
                milestones["initial_staging"] = {"t_s": round(t_s, 3), "frame": idx}
        elif "step1_overwatch_established" not in milestones:
            duration = _hold_duration(starts, "step1", t_s, overwatch_ok)
            if duration >= crit["overwatch_hold_s"]:
                lead1 = leader
                milestones["step1_overwatch_established"] = {"t_s": round(t_s, 3), "frame": idx, "leader": lead1}
        elif "swap1_lead_changed" not in milestones:
            ok1 = overwatch_ok and leader != lead1 and anchor_pair == lead1
            duration = _hold_duration(starts, "swap1", t_s, ok1)
            if duration >= crit["swap_hold_s"]:
                lead2 = leader
                role_swaps = 1
                milestones["swap1_lead_changed"] = {"t_s": round(t_s, 3), "frame": idx, "leader": lead2}
        elif "swap2_lead_changed" not in milestones:
            ok2 = overwatch_ok and leader != lead2 and anchor_pair == lead2
            duration = _hold_duration(starts, "swap2", t_s, ok2)
            if duration >= crit["swap_hold_s"]:
                role_swaps = 2
                milestones["swap2_lead_changed"] = {"t_s": round(t_s, 3), "frame": idx, "leader": leader}
        else:
            terminal_hold_s = _hold_duration(starts, "rally", t_s, fm["rally_ok"])
            if fm["rally_ok"]:
                max_col_err_rally = max(max_col_err_rally, fm["abreast"]["max_collinearity_error_m"])
                min_vis_rally = min(min_vis_rally, min(a["dest_visible_anchors"] for a in fm["agents"].values()))
            if terminal_hold_s >= crit["rally_hold_s"] and "dest_abreast_rally_hold" not in milestones:
                milestones["dest_abreast_rally_hold"] = {
                    "t_s": round(t_s, 3),
                    "frame": idx,
                    "hold_s": round(terminal_hold_s, 3),
                }

    order_ok = list(milestones.keys()) == task["milestone_order"]
    safety = {
        "collisions": 0,
        "min_agl_m": round(min_agl, 3),
        "min_pair_m": round(min_pair, 3),
        "downwash_violations": dw_total,
        "safety_passed": bool(
            min_agl >= crit["min_agl_m"]
            and min_pair >= crit["min_separation_m"]
            and dw_total == 0
        ),
    }
    success = (
        order_ok and role_swaps >= crit["min_role_swaps"] and safety["safety_passed"]
        and terminal_hold_s >= crit["rally_hold_s"]
    )
    return {
        "parent_task_id": task["parent_task_id"],
        "variant_id": task["variant_id"],
        "scene_slot": task["scene_slot"],
        "task_id": task["task_id"],
        "scene_id": task["scene_id"],
        "success": success,
        "milestone_order_ok": order_ok,
        "milestone_order": task["milestone_order"],
        "milestones": milestones,
        "role_swaps": role_swaps,
        "max_overwatch_drift_m": peak_drift,
        "terminal_rally_s": terminal_hold_s,
        "inferred_pairs": {k: list(v) for k, v in pairs.items()},
        "safety": safety,
        "rally_summary": {
            "max_collinearity_error_m": round(max_col_err_rally, 3),
            "min_visible_anchors": int(min_vis_rally) if "dest_abreast_rally_hold" in milestones else 0,
        },
        "frame_count": len(frames),
        "duration_s": round(float(frames[-1]["t_s"]) - float(frames[0]["t_s"]), 3),
    }


def _main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", default="trajectory.json")
    ap.add_argument("--task-spec", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    task = load_task_spec(args.task_spec)
    traj = json.loads(Path(args.trajectory).read_text(encoding="utf-8"))
    res = evaluate(traj, task)
    if args.out:
        write_json(args.out, res)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    raise SystemExit(0 if res["success"] else 1)


if __name__ == "__main__":
    _main()
