"""Role-agnostic, observation-driven evaluator for CoFly-S L2-10 S2 (Industrial Plant)."""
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


def _corridor_coords(pos_xy, task):
    cor = task["corridor"]
    ox, oy = cor["origin_ned_m"][:2]
    uf = np.array(cor["forward_unit_xy"], dtype=float)
    us = np.array(cor["channel_side_unit_xy"], dtype=float)
    d = np.asarray(pos_xy, dtype=float) - np.array([ox, oy], dtype=float)
    return float(np.dot(d, uf)), float(np.dot(d, us))


def _pair_separation(agents, crit):
    names = sorted(agents.keys())
    min_3d = 999.0
    dw_violations = 0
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
    return min_3d, dw_violations


def _abreast_metrics(positions_xy, task):
    cor = task["corridor"]
    uf = np.array(cor["forward_unit_xy"], dtype=float)
    us = np.array(cor["channel_side_unit_xy"], dtype=float)
    pts = np.asarray(positions_xy, dtype=float)
    s_vals = pts @ uf
    side_vals = np.sort(pts @ us)
    col_err = float(np.max(np.abs(s_vals - np.mean(s_vals))))
    adj = np.diff(side_vals)
    return {
        "max_collinearity_error_m": col_err,
        "min_adj_spacing_m": float(np.min(adj)),
        "max_adj_spacing_m": float(np.max(adj)),
    }


def _infer_batches(frames, task):
    """Observation-driven, role-agnostic batch inference from obstacle channel entry order."""
    cor = task["corridor"]
    s_entry = float(cor["along_entry_m"])
    names = sorted(frames[0]["agents"].keys())
    if len(names) != 4:
        raise ValueError(f"Expected 4 drones, got {len(names)}")
    first_enter = {}
    for idx, fr in enumerate(frames):
        t_s = float(fr["t_s"])
        for n, a in fr["agents"].items():
            if n not in first_enter:
                s_val, _ = _corridor_coords(a["position_world_ned_m"][:2], task)
                if s_val >= s_entry:
                    first_enter[n] = (t_s, idx)
    if len(first_enter) == 4:
        ordered = sorted(names, key=lambda n: (first_enter[n][1], n))
        return {"Batch1": tuple(ordered[:2]), "Batch2": tuple(ordered[2:])}
    # Fallback before all enter: sort by initial s descending (closest to entry first)
    s0 = {n: _corridor_coords(frames[0]["agents"][n]["position_world_ned_m"][:2], task)[0] for n in names}
    ordered = sorted(names, key=lambda n: (-s0[n], n))
    return {"Batch1": tuple(ordered[:2]), "Batch2": tuple(ordered[2:])}


def frame_metrics(task, agents, batches=None):
    cor = task["corridor"]
    crit = task["criteria"]
    gz = float(cor["ground_z_ned_m"])
    s_entry = float(cor["along_entry_m"])
    s_exit = float(cor["along_exit_m"])
    edge_side = float(cor["channel_edge_side_coord_m"])

    per_agent = {}
    pos_xy = []
    min_agl = math.inf
    for n, a in agents.items():
        pos = np.array(a["position_world_ned_m"], dtype=float)
        vel = np.array(a["velocity_world_ned_mps"], dtype=float)
        s_val, side_val = _corridor_coords(pos[:2], task)
        agl = float(gz - pos[2])
        min_agl = min(min_agl, agl)
        clearance = side_val - edge_side
        per_agent[n] = {
            "s_m": s_val,
            "side_m": side_val,
            "channel_clearance_m": clearance,
            "agl_m": agl,
            "speed_mps": float(np.linalg.norm(vel)),
            "in_channel_zone": (s_entry <= s_val <= s_exit),
            "exited": (s_val > s_exit),
            "upstream": (s_val < s_entry - crit["entry_buffer_m"]),
        }
        pos_xy.append(pos[:2])

    min_3d, dw_viol = _pair_separation(agents, crit)
    abreast = _abreast_metrics(pos_xy, task)

    staging_ok = (
        all(abs(per_agent[n]["s_m"] - cor["upstream_s_m"]) <= crit["initial_staging_max_s_err_m"] for n in per_agent)
        and all(per_agent[n]["speed_mps"] <= crit["hover_speed_mps"] for n in per_agent)
        and abreast["max_collinearity_error_m"] <= crit["rejoin_max_collinearity_error_m"]
    )
    rejoin_ok = (
        all(
            per_agent[n]["s_m"] >= crit["downstream_min_s_m"]
            and per_agent[n]["speed_mps"] <= crit["hover_speed_mps"]
            for n in per_agent
        )
        and abreast["max_collinearity_error_m"] <= crit["rejoin_max_collinearity_error_m"]
        and crit["rejoin_min_adj_spacing_m"] <= abreast["min_adj_spacing_m"]
        and abreast["max_adj_spacing_m"] <= crit["rejoin_max_adj_spacing_m"]
    )

    out = {
        "agents": per_agent,
        "abreast": abreast,
        "min_agl_m": min_agl,
        "min_pair_m": min_3d,
        "downwash_violations": dw_viol,
        "staging_ok": staging_ok,
        "rejoin_ok": rejoin_ok,
    }
    if batches is not None:
        b1, b2 = batches["Batch1"], batches["Batch2"]
        b1_pos = [np.array(agents[n]["position_world_ned_m"][:2]) for n in b1]
        b2_pos = [np.array(agents[n]["position_world_ned_m"][:2]) for n in b2]
        out["batch1_spread_m"] = float(np.linalg.norm(b1_pos[0] - b1_pos[1]))
        out["batch2_spread_m"] = float(np.linalg.norm(b2_pos[0] - b2_pos[1]))
    return out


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

    batches = _infer_batches(frames, task)
    b1, b2 = batches["Batch1"], batches["Batch2"]
    milestones = {}
    starts = {}
    terminal_hold_s = 0.0

    min_agl = math.inf
    min_pair = math.inf
    dw_total = 0
    temporal_overlap_frames = 0
    min_channel_clr = None
    channel_samples = dict.fromkeys(b1 + b2, 0)
    exited = set()
    max_b1_spread = 0.0
    max_b2_spread = 0.0

    b1_all_exited_t = None
    b2_first_enter_t = None

    for idx, fr in enumerate(frames):
        t_s = float(fr["t_s"])
        agents = fr["agents"]
        fm = frame_metrics(task, agents, batches=batches)
        min_agl = min(min_agl, fm["min_agl_m"])
        min_pair = min(min_pair, fm["min_pair_m"])
        dw_total += fm["downwash_violations"]

        am = fm["agents"]
        b1_in = [n for n in b1 if am[n]["in_channel_zone"]]
        b2_in = [n for n in b2 if am[n]["in_channel_zone"]]
        if b1_in and b2_in:
            temporal_overlap_frames += 1

        for n, state in am.items():
            if state["in_channel_zone"] and n not in exited and idx > 0:
                channel_samples[n] += 1
                clearance = state["channel_clearance_m"]
                min_channel_clr = clearance if min_channel_clr is None else min(min_channel_clr, clearance)
            elif state["exited"] and channel_samples[n] >= 2:
                exited.add(n)
            elif state["in_channel_zone"] or state["exited"] or channel_samples[n]:
                return {"success": False, "invalid_reason": f"invalid_channel_pass_{n}_frame_{idx}"}
        if b1_in:
            max_b1_spread = max(max_b1_spread, fm["batch1_spread_m"])
        if b2_in:
            max_b2_spread = max(max_b2_spread, fm["batch2_spread_m"])

        if "initial_staging_hover" not in milestones:
            duration = _hold_duration(starts, "stage", t_s, fm["staging_ok"])
            if duration >= crit["initial_staging_hold_s"]:
                milestones["initial_staging_hover"] = {"t_s": round(t_s, 3), "frame": idx}

        if b1_all_exited_t is None and exited.issuperset(b1):
            b1_all_exited_t = t_s
            if (
                "initial_staging_hover" in milestones
                and min_channel_clr >= crit["min_channel_clearance_m"]
                and max_b1_spread <= crit["max_intra_batch_spread_m"]
                and all(am[n]["upstream"] for n in b2)
            ):
                milestones["batch1_channel_bypass_complete"] = {"t_s": round(t_s, 3), "frame": idx}

        if b2_first_enter_t is None and b2_in:
            b2_first_enter_t = t_s
            if (
                "batch1_channel_bypass_complete" in milestones
                and b1_all_exited_t is not None
                and b2_first_enter_t > b1_all_exited_t
            ):
                milestones["batch2_gated_entry_verified"] = {
                    "t_s": round(t_s, 3),
                    "frame": idx,
                    "gate_margin_s": round(b2_first_enter_t - b1_all_exited_t, 3),
                }

        if (
            "batch2_gated_entry_verified" in milestones
            and "batch2_channel_bypass_complete" not in milestones
            and exited.issuperset(b2)
            and min_channel_clr >= crit["min_channel_clearance_m"]
            and max_b2_spread <= crit["max_intra_batch_spread_m"]
        ):
            milestones["batch2_channel_bypass_complete"] = {"t_s": round(t_s, 3), "frame": idx}

        if "batch2_channel_bypass_complete" in milestones:
            terminal_hold_s = _hold_duration(starts, "rejoin", t_s, fm["rejoin_ok"])
            if terminal_hold_s >= crit["rejoin_hold_s"] and "downstream_abreast_rejoin_hold" not in milestones:
                milestones["downstream_abreast_rejoin_hold"] = {
                    "t_s": round(t_s, 3),
                    "frame": idx,
                    "hold_s": round(terminal_hold_s, 3),
                }

    order_ok = list(milestones.keys()) == task["milestone_order"]
    gating_ok = (
        temporal_overlap_frames == 0
        and b1_all_exited_t is not None
        and b2_first_enter_t is not None
        and b2_first_enter_t > b1_all_exited_t
    )
    safety = {
        "collisions": 0,
        "min_agl_m": round(min_agl, 3),
        "min_pair_m": round(min_pair, 3),
        "downwash_violations": dw_total,
        "min_channel_clearance_m": round(min_channel_clr, 3) if min_channel_clr is not None else None,
        "channel_samples": channel_samples,
        "safety_passed": bool(
            min_agl >= crit["min_agl_m"]
            and min_pair >= crit["min_separation_m"]
            and dw_total == 0
            and min_channel_clr is not None
            and min_channel_clr >= crit["min_channel_clearance_m"]
        ),
    }
    success = order_ok and gating_ok and safety["safety_passed"] and terminal_hold_s >= crit["rejoin_hold_s"]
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
        "terminal_rejoin_s": terminal_hold_s,
        "gating": {
            "temporal_overlap_frames": temporal_overlap_frames,
            "b1_all_exited_t_s": b1_all_exited_t,
            "b2_first_enter_t_s": b2_first_enter_t,
            "gating_passed": gating_ok,
        },
        "inferred_batches": {k: list(v) for k, v in batches.items()},
        "safety": safety,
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
