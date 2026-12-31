"""Role-agnostic cross-team reinforcement planner, UnrealZoo controller, and 1080p HUD for L2-14 S2 (Farmstead)."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    _discover_teams_at_t0,
    _semantic_target_sets,
    euler_zyx_to_quat,
    frame_metrics,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    wrap_deg,
    yaw_quat,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

CUBE_BP_PATH = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"

T_INIT_HOLD = 0.60
T_TOWER_HOLD = 2.60
T_RALLY_HOLD = 2.80

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
    "Drone4": (244, 114, 182),
}


class DemoVideoWriter:
    """Encode 1920x1080 H.264 MP4 with +faststart and monotonic simulation PTS."""

    def __init__(self, path: Path, *, width: int = DEMO_W, height: int = DEMO_H, nominal_hz: int = HZ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "18", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts: int | None = None
        self.closed = False

    def add_bgr(self, bgr_img: np.ndarray, stamp_ns: int, zero_ns: int) -> None:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = pts
        frame.time_base = Fraction(1, 1_000_000)
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)
        self.last_pts = pts

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()


def step_wait(client, ticks: int = STEP_TICKS, timeout_s: float = 15.0) -> None:
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if str(client.request("vget /action/game/is_paused")).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text: str, expected: int = 3) -> list[float]:
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text: str) -> bool:
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def spawn_colored_cube(client, name: str, ue_cm: list[float], size_m: list[float], rgb: tuple[int, int, int], yaw_deg: float = 0.0) -> None:
    x_cm, y_cm, z_cm = [float(v) for v in ue_cm]
    sx_m, sy_m, sz_m = [float(v) for v in size_m]
    res = client.request(f"vset /objects/spawn_from_path {CUBE_BP_PATH} {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed to spawn CubeBP {name}: {res}")
    client.request(f"vset /object/{name}/scale {sx_m:.3f} {sy_m:.3f} {sz_m:.3f}")
    client.request(f"vset /object/{name}/rotation 0.00 {yaw_deg:.2f} 0.00")
    r, g, b = [int(v) for v in rgb]
    client.request(f"vbp {name} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.5 0.4 1 None")
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_wooden_barns(client, spec: dict) -> None:
    """Spawn 5 real 3D wooden barns with timber walls, pitched roofs, and stone plinths on the meadow."""
    for tid, tspec in spec["targets"].items():
        if not tspec.get("spawned"):
            continue
        bx, by = tspec["center_2d_ned_m"]
        gz = float(tspec["ground_z_ned_m"])
        byaw = float(tspec.get("barn_yaw_deg", 0.0))
        prefix = tspec["actor_label"]
        parts = [
            (f"{prefix}_Plinth", [bx, by, gz + 0.5], [5.8, 4.6, 3.0], (92, 86, 78)),
            (f"{prefix}_Walls", [bx, by, gz - 2.4], [5.2, 4.0, 3.2], (148, 96, 52)),
            (f"{prefix}_RoofLow", [bx, by, gz - 4.3], [5.6, 4.4, 0.8], (116, 56, 34)),
            (f"{prefix}_RoofPeak", [bx, by, gz - 5.1], [5.5, 2.4, 0.9], (102, 46, 28)),
            (f"{prefix}_Door", [bx, by + 2.02 * math.sin(math.radians(byaw)), gz - 1.9], [1.6, 0.25, 2.2], (58, 38, 24)),
        ]
        # Adjust door offset properly along barn forward (+X in barn frame)
        rad = math.radians(byaw)
        parts[-1] = (
            f"{prefix}_Door",
            [bx + 2.62 * math.cos(rad), by + 2.62 * math.sin(rad), gz - 1.9],
            [0.25, 1.8, 2.2],
            (58, 38, 24),
        )
        for aname, ned_pos, size_m, rgb in parts:
            spawn_colored_cube(client, aname, ned_m_to_ue_cm(ned_pos), size_m, rgb, yaw_deg=byaw)


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _polyline_length(pts: list[list[float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def _sample_polyline(pts: list[list[float]], s_frac: float) -> np.ndarray:
    s_frac = min(1.0, max(0.0, float(s_frac)))
    if len(pts) == 1:
        return np.array(pts[0], dtype=float)
    lens = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(lens)
    if total <= 1e-9:
        return np.array(pts[-1], dtype=float)
    target_d = s_frac * total
    acc = 0.0
    for idx, seg_len in enumerate(lens):
        if acc + seg_len >= target_d or idx == len(lens) - 1:
            local_u = (target_d - acc) / max(1e-9, seg_len)
            p0 = np.array(pts[idx], dtype=float)
            p1 = np.array(pts[idx + 1], dtype=float)
            return p0 + min(1.0, max(0.0, local_u)) * (p1 - p0)
        acc += seg_len
    return np.array(pts[-1], dtype=float)


def _transit_duration(dist_m: float, speed_mps: float) -> float:
    return max(2.8, round(dist_m / max(0.5, speed_mps) + 1.6, 2))


def _pair_path_min_dist(a0: list[float], a1: list[float], b0: list[float], b1: list[float]) -> float:
    return min(
        math.dist(
            [a0[i] + (k / 12.0) * (a1[i] - a0[i]) for i in range(3)],
            [b0[i] + (k / 12.0) * (b1[i] - b0[i]) for i in range(3)],
        )
        for k in range(13)
    )


def _pair_slot_map(members: tuple[str, str], cur_pos: dict[str, list[float]], slots: list[list[float]]) -> dict[str, list[float]]:
    a0, b0 = cur_pos[members[0]], cur_pos[members[1]]
    min_direct = _pair_path_min_dist(a0, slots[0], b0, slots[1])
    min_flipped = _pair_path_min_dist(a0, slots[1], b0, slots[0])
    if min_direct >= 2.6 and min_flipped < 2.6:
        return {members[0]: list(slots[0]), members[1]: list(slots[1])}
    if min_flipped >= 2.6 and min_direct < 2.6:
        return {members[0]: list(slots[1]), members[1]: list(slots[0])}
    if max(min_direct, min_flipped) < 2.6:
        if min_direct >= min_flipped:
            return {members[0]: list(slots[0]), members[1]: list(slots[1])}
        return {members[0]: list(slots[1]), members[1]: list(slots[0])}
    d_direct = max(math.dist(a0, slots[0]), math.dist(b0, slots[1]))
    d_flipped = max(math.dist(a0, slots[1]), math.dist(b0, slots[0]))
    if d_direct <= d_flipped:
        return {members[0]: list(slots[0]), members[1]: list(slots[1])}
    return {members[0]: list(slots[1]), members[1]: list(slots[0])}


def _append_team_visit(
    segs_by_drone: dict[str, list[dict]],
    members: tuple[str, str],
    t_cur: float,
    cur_pos: dict[str, list[float]],
    cur_yaw: dict[str, float],
    tspec: dict,
    *,
    speed_mps: float,
    hold_s: float,
    z_cruise_offset: float = 0.0,
) -> tuple[float, dict[str, list[float]], dict[str, float], float, float]:
    tid = tspec["target_id"]
    t2d = tspec["center_2d_ned_m"]
    slots = _pair_slot_map(members, cur_pos, tspec["standoff_slots_ned_m"])

    max_len = 0.0
    paths: dict[str, list[list[float]]] = {}
    goal_yaws: dict[str, float] = {}
    for m in members:
        p_start = list(cur_pos[m])
        p_goal = list(slots[m])
        if abs(z_cruise_offset) > 0.1 and math.dist(p_start, p_goal) > 12.0:
            p_mid = [0.5 * (p_start[0] + p_goal[0]), 0.5 * (p_start[1] + p_goal[1]), 0.5 * (p_start[2] + p_goal[2]) + z_cruise_offset]
            pts = [p_start, p_mid, p_goal]
        else:
            pts = [p_start, p_goal]
        paths[m] = pts
        max_len = max(max_len, _polyline_length(pts))
        goal_yaws[m] = inward_yaw_deg(t2d, slots[m][:2])

    t_trans = _transit_duration(max_len, speed_mps)
    t_arrive = t_cur + t_trans
    t_done = t_arrive + hold_s

    for m in members:
        segs_by_drone[m].append({
            "kind": "transit",
            "t0": t_cur,
            "t1": t_arrive,
            "waypoints": paths[m],
            "yaw0": cur_yaw[m],
            "yaw1": goal_yaws[m],
            "target_id": tid,
            "label": f"TRANSIT -> {tid}",
        })
        segs_by_drone[m].append({
            "kind": "hold",
            "t0": t_arrive,
            "t1": t_done,
            "p0": list(slots[m]),
            "p1": list(slots[m]),
            "yaw0": goal_yaws[m],
            "yaw1": goal_yaws[m],
            "target_id": tid,
            "label": f"INSPECT {tid}",
        })

    return t_done, slots, goal_yaws, t_arrive, t_done


def build_reinforcement_schedule(
    spec: dict,
    *,
    fast_speed_mps: float = 3.4,
    slow_speed_mps: float = 3.2,
    rally_speed_mps: float = 3.8,
    reinforce_count: int = 2,
    taken_targets: list[str] | None = None,
) -> dict:
    """Build role-agnostic Farmhouse-vs-Barns reinforcement schedule and Farmhouse-front rally."""
    names = list(spec["names"])
    targets = spec["targets"]
    lh_id, warehouse_set = _semantic_target_sets(spec)

    agents_t0 = {
        n: {
            "position_world_ned_m": list(spec["agents"][n]["start"]["world_ned_m"]),
            "yaw_deg": float(spec["agents"][n]["start"]["yaw_deg"]),
        }
        for n in names
    }
    teams = _discover_teams_at_t0(spec, agents_t0)

    lh_vantage = targets[lh_id]["vantage_center_ned_m"]
    dist_by_team = {
        tid_team: sum(math.dist(agents_t0[m]["position_world_ned_m"], lh_vantage) for m in pair) / 2.0
        for tid_team, pair in teams.items()
    }
    lh_team = min(dist_by_team, key=lambda k: dist_by_team[k])
    wt_team = "Team_1" if lh_team == "Team_0" else "Team_0"

    wt_center = [
        sum(agents_t0[m]["position_world_ned_m"][k] for m in teams[wt_team]) / 2.0
        for k in range(3)
    ]
    preferred_wt_order = ["T4", "T3", "T2", "T5", "T6"]
    wt_seq = [t for t in preferred_wt_order if t in warehouse_set]
    for t in sorted(warehouse_set):
        if t not in wt_seq:
            wt_seq.append(t)
    first_wt = min(wt_seq, key=lambda t: math.dist(wt_center, targets[t]["vantage_center_ned_m"]))
    if wt_seq[0] != first_wt:
        wt_seq.remove(first_wt)
        wt_seq.insert(0, first_wt)

    segs_by_drone: dict[str, list[dict]] = {}
    cur_pos: dict[str, list[float]] = {}
    cur_yaw: dict[str, float] = {}
    for n in names:
        p0 = list(agents_t0[n]["position_world_ned_m"])
        y0 = float(agents_t0[n]["yaw_deg"])
        cur_pos[n] = p0
        cur_yaw[n] = y0
        segs_by_drone[n] = [{
            "kind": "hold",
            "t0": 0.0,
            "t1": T_INIT_HOLD,
            "p0": p0,
            "p1": p0,
            "yaw0": y0,
            "yaw1": y0,
            "target_id": None,
            "label": "STAGING HOLD",
        }]

    lh_members = teams[lh_team]
    t_lh, new_pos, new_yaw, _, _ = _append_team_visit(
        segs_by_drone, lh_members, T_INIT_HOLD,
        {m: cur_pos[m] for m in lh_members},
        {m: cur_yaw[m] for m in lh_members},
        targets[lh_id],
        speed_mps=fast_speed_mps,
        hold_s=T_TOWER_HOLD,
        z_cruise_offset=-3.8,
    )
    cur_pos.update(new_pos)
    cur_yaw.update(new_yaw)
    lh_done_t = t_lh

    wt_members = teams[wt_team]
    t_wt = T_INIT_HOLD
    dispatched_wt: list[str] = []
    for tid in wt_seq:
        t_next, new_pos, new_yaw, t_arr, _ = _append_team_visit(
            segs_by_drone, wt_members, t_wt,
            {m: cur_pos[m] for m in wt_members},
            {m: cur_yaw[m] for m in wt_members},
            targets[tid],
            speed_mps=slow_speed_mps,
            hold_s=T_TOWER_HOLD,
            z_cruise_offset=0.0,
        )
        dispatched_wt.append(tid)
        cur_pos.update(new_pos)
        cur_yaw.update(new_yaw)
        t_wt = t_next
        if t_arr >= lh_done_t + 0.5:
            break

    unstarted_wt = [w for w in wt_seq if w not in dispatched_wt]
    if taken_targets is not None:
        chosen_takeovers = [w for w in taken_targets if w in unstarted_wt]
    else:
        k = max(1, min(int(reinforce_count), len(unstarted_wt)))
        south_priority = [w for w in ("T6", "T5", "T2", "T3", "T4") if w in unstarted_wt]
        chosen_takeovers = south_priority[:k]
    if not chosen_takeovers:
        raise ValueError(f"No unstarted barns available to reinforce: unstarted={unstarted_wt}")

    remaining_wt = [w for w in unstarted_wt if w not in chosen_takeovers]

    for tid in chosen_takeovers:
        t_next, new_pos, new_yaw, _, _ = _append_team_visit(
            segs_by_drone, lh_members, t_lh,
            {m: cur_pos[m] for m in lh_members},
            {m: cur_yaw[m] for m in lh_members},
            targets[tid],
            speed_mps=fast_speed_mps,
            hold_s=T_TOWER_HOLD,
            z_cruise_offset=-3.8,
        )
        cur_pos.update(new_pos)
        cur_yaw.update(new_yaw)
        t_lh = t_next

    for tid in remaining_wt:
        t_next, new_pos, new_yaw, _, _ = _append_team_visit(
            segs_by_drone, wt_members, t_wt,
            {m: cur_pos[m] for m in wt_members},
            {m: cur_yaw[m] for m in wt_members},
            targets[tid],
            speed_mps=slow_speed_mps,
            hold_s=T_TOWER_HOLD,
            z_cruise_offset=0.6,
        )
        cur_pos.update(new_pos)
        cur_yaw.update(new_yaw)
        t_wt = t_next

    all_done_t = max(t_lh, t_wt)
    for m in lh_members:
        if t_lh < all_done_t:
            segs_by_drone[m].append({
                "kind": "hold",
                "t0": t_lh,
                "t1": all_done_t,
                "p0": list(cur_pos[m]),
                "p1": list(cur_pos[m]),
                "yaw0": cur_yaw[m],
                "yaw1": cur_yaw[m],
                "target_id": None,
                "label": "WAIT PEER TEAM",
            })
    for m in wt_members:
        if t_wt < all_done_t:
            segs_by_drone[m].append({
                "kind": "hold",
                "t0": t_wt,
                "t1": all_done_t,
                "p0": list(cur_pos[m]),
                "p1": list(cur_pos[m]),
                "yaw0": cur_yaw[m],
                "yaw1": cur_yaw[m],
                "target_id": None,
                "label": "WAIT PEER TEAM",
            })

    rz = spec["rally_zone"]
    rally_slots = sorted(rz["default_slots_ned_m"], key=lambda p: p[0] - p[1])
    rally_yaw = float(rz["default_yaw_deg"])
    drones_by_x = sorted(names, key=lambda n: cur_pos[n][0] - cur_pos[n][1])
    rally_assign = {drones_by_x[i]: list(rally_slots[i]) for i in range(len(names))}

    rally_paths = {}
    for n in names:
        z_off = -3.6 if n in lh_members else 0.6
        p0 = list(cur_pos[n])
        p1 = list(rally_assign[n])
        mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2]) + z_off]
        rally_paths[n] = [p0, mid, p1]

    max_rally_dist = max(_polyline_length(rally_paths[n]) for n in names)
    t_rally_trans = _transit_duration(max_rally_dist, rally_speed_mps)
    t_rally_arrive = all_done_t + t_rally_trans
    t_end = t_rally_arrive + T_RALLY_HOLD

    for n in names:
        segs_by_drone[n].append({
            "kind": "transit",
            "t0": all_done_t,
            "t1": t_rally_arrive,
            "waypoints": rally_paths[n],
            "yaw0": cur_yaw[n],
            "yaw1": rally_yaw,
            "target_id": None,
            "label": "TRANSIT -> RALLY",
        })
        segs_by_drone[n].append({
            "kind": "hold",
            "t0": t_rally_arrive,
            "t1": t_end,
            "p0": list(rally_assign[n]),
            "p1": list(rally_assign[n]),
            "yaw0": rally_yaw,
            "yaw1": rally_yaw,
            "target_id": None,
            "label": "FARMHOUSE RALLY HOLD",
        })

    assignments = {
        lh_team: [lh_id] + chosen_takeovers,
        wt_team: dispatched_wt + remaining_wt,
    }
    return {
        "teams": teams,
        "fast_team": lh_team,
        "slow_team": wt_team,
        "farmhouse_team": lh_team,
        "warehouse_team": wt_team,
        "reinforced_targets": chosen_takeovers,
        "assignments": assignments,
        "segments": segs_by_drone,
        "farmhouse_done_t_s": lh_done_t,
        "all_towers_done_t_s": all_done_t,
        "rally_arrive_t_s": t_rally_arrive,
        "total_duration_s": t_end,
    }


def reference_pose(plan: dict, name: str, t_s: float) -> tuple[np.ndarray, float, dict]:
    segs = plan["segments"][name]
    seg = segs[-1]
    for s in segs:
        if t_s <= s["t1"] + 1e-9:
            seg = s
            break
    t0, t1 = float(seg["t0"]), float(seg["t1"])
    u = 1.0 if t1 <= t0 + 1e-9 else min(1.0, max(0.0, (t_s - t0) / (t1 - t0)))
    su = _min_jerk(u)
    if seg["kind"] == "hold":
        p0 = np.array(seg["p0"], dtype=float)
        p1 = np.array(seg["p1"], dtype=float)
        pos = p0 + su * (p1 - p0)
    else:
        pos = _sample_polyline(seg["waypoints"], su)
    dy = wrap_deg(float(seg["yaw1"]) - float(seg["yaw0"]))
    yaw = wrap_deg(float(seg["yaw0"]) + su * dy)
    return pos, yaw, seg


def overview_camera_spec(spec: dict) -> dict:
    ov = spec["overview_camera"]
    p, y, r = ov["rotation_pyr_deg"]
    return {
        "position_world_ned_m": list(ov["eye_ned_m"]),
        "quaternion_xyzw": euler_zyx_to_quat(r, p, y),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def simulate_reference_trajectory(spec: dict, plan: dict | None = None, *, dt_s: float = STEP) -> list[dict]:
    plan = plan or build_reinforcement_schedule(spec)
    names = list(spec["names"])
    cam_cfg = spec["camera_mount"]
    zero_ns = 1_000_000_000
    step_ns = round(dt_s * 1e9)
    n_steps = int(round(plan["total_duration_s"] / dt_s)) + 1
    frames: list[dict] = []
    for i in range(n_steps):
        t = i * dt_s
        stamp = zero_ns + i * step_ns
        agents = {}
        for n in names:
            pos, yaw, _ = reference_pose(plan, n, t)
            if i == 0 or t >= plan["rally_arrive_t_s"] + 0.05:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _, _ = reference_pose(plan, n, t + dt_s)
                vel = ((nxt - pos) / dt_s).tolist()
            p_list = pos.tolist()
            agents[n] = {
                "position_world_ned_m": p_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": False,
                "camera": {
                    "position_world_ned_m": p_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return frames


def command_drones(client, spec: dict, plan: dict, agents: dict, t_s: float) -> None:
    """Closed-loop feedforward + PD tracker driving UnrealZoo BP_Drone_customized."""
    for name in spec["names"]:
        tgt_now_ned, desired_yaw, seg = reference_pose(plan, name, t_s)
        tgt_next_ned, _, _ = reference_pose(plan, name, t_s + STEP)
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned.tolist()), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned.tolist()), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.4 * err_ue - 0.16 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 950.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 950.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 350.0, -1.0, 1.0))
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip(yaw_err / 32.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")
        agents[name]["active_target"] = seg.get("target_id")


def _draw_minimap(canvas, spec, agents, wp_status, trails_xy, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "FARMSTEAD XY MAP (+Y NORTH UP, +X EAST RIGHT)", (x0 + 10, y0 + 19),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 16, 16, 26, 12
    scale = min((w - pad_l - pad_r) / 110.0, (h - pad_t - pad_b) / 80.0)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        return int(round(cx + (wx - 475.0) * scale)), int(round(cy - (wy - 430.0) * scale))

    rz = spec["rally_zone"]
    rc = rz["default_center_ned_m"]
    r_px = to_px(rc[0], rc[1])
    cv2.circle(canvas, r_px, max(5, int(round(6.0 * scale))), (52, 211, 153), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RALLY", (r_px[0] - 18, r_px[1] - 8), font, 0.30, (52, 211, 153), 1, cv2.LINE_AA)

    for tid, tspec in spec["targets"].items():
        tx, ty = tspec["center_2d_ned_m"]
        st = wp_status.get(tid, "unstarted")
        v_col = (52, 211, 153) if st == "completed" else ((255, 209, 102) if st == "in_progress" else (82, 96, 118))
        t_px = to_px(tx, ty)
        cv2.circle(canvas, t_px, max(8, int(round(12.0 * scale))), v_col, 1, cv2.LINE_AA)
        t_col = (239, 68, 68) if tspec.get("initial_subset") == "small" else (148, 163, 184)
        cv2.circle(canvas, t_px, 4, t_col, -1, cv2.LINE_AA)
        cv2.putText(canvas, tid, (t_px[0] + 5, t_px[1] + 4), font, 0.33, (226, 232, 240), 1, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        col = DRONE_COLORS_RGB.get(n, (226, 232, 240))
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 4, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{n[-1]}", (pt[0] + 5, pt[1] + 9), font, 0.33, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images: dict,
    spec: dict,
    plan: dict,
    agents: dict,
    elapsed: float,
    milestones: dict,
    *,
    fm: dict,
    wp_status: dict,
    wp_owner: dict,
    rally_hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = spec["criteria"]
    done_cnt = sum(1 for s in wp_status.values() if s == "completed")
    all_done = done_cnt == len(spec["targets"])

    if all_done and rally_hold_s > 0.0:
        status_text = f"5. FARMHOUSE RALLY HOLD {rally_hold_s:04.2f}s / {c['rally_hold_s']:.1f}s"
        status_color = (52, 211, 153)
    elif all_done:
        status_text = "4. ALL 6 DONE | RALLYING AT FARMHOUSE"
        status_color = (52, 211, 153)
    elif "reinforce_unstarted_warehouse" in milestones:
        taken = milestones["reinforce_unstarted_warehouse"].get("taken_target", "-")
        status_text = f"3. REINFORCING UNSTARTED {taken} | {done_cnt}/6 DONE"
        status_color = (87, 222, 255)
    elif "farmhouse_complete" in milestones:
        status_text = f"2. FARMHOUSE DONE | PICKING BARN ({done_cnt}/6)"
        status_color = (255, 209, 102)
    else:
        status_text = f"1. FARMHOUSE VS 5 BARNS ({done_cnt}/6)"
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L2-14 (S2 FARMSTEAD) CROSS-GROUP REINFORCE & RALLY", (20, 30),
                font, 0.60, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1095, 30), font, 0.55, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.65, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (720, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  RED-ROOF FARMHOUSE + 5 WOODEN BARNS + ABREAST RALLY", (24, 79),
                font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    lh_members = set(plan["teams"][plan["farmhouse_team"]])
    for idx, name in enumerate(spec["names"]):
        y0 = 44 + idx * 220
        accent = DRONE_COLORS_RGB.get(name, (226, 232, 240))
        _, _, seg = reference_pose(plan, name, elapsed)
        role_tag = "HOUSE-TEAM" if name in lh_members else "BARN-TEAM"
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name} [{role_tag}]  |  {seg['label']}", (1294, y0 + 16), font, 0.40, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1286:1638] = fpv
        cv2.rectangle(canvas, (1644, y0 + 22), (1914, y0 + 220), (22, 27, 35), -1)

        spd = fm["agents"][name]["speed_mps"]
        agl = fm["agents"][name]["agl_m"]
        col_flag = agents[name]["collision"]
        team_id = fm["agents"][name]["team"]
        plan_str = ",".join(plan["assignments"][team_id])
        strip = [
            (f"Team:  {team_id}", accent),
            (f"Plan:  {plan_str}", (226, 232, 240)),
            (f"Spd:   {spd:4.2f} m/s", (203, 213, 225)),
            (f"AGL:   {agl:4.1f} m", (52, 211, 153) if agl >= c["min_agl_m"] else (248, 113, 113)),
            (f"Col:   {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1652, y0 + 52 + r_idx * 34), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_staging", "1. 2v2 STAGING"),
        ("farmhouse_complete", "2. HOUSE DONE"),
        ("reinforce_unstarted_warehouse", "3. REINFORCE BARN"),
        ("all_towers_inspected", "4. 6/6 DONE"),
        ("farmhouse_rally_hold", "5. RALLY HOLD"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_specs):
        px = 16 + idx * (pill_w + 12)
        py = 774
        done = key in milestones
        bg = (24, 62, 50) if done else (26, 32, 42)
        border = (52, 211, 153) if done else (56, 66, 82)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key].get('t_s', 0.0):.1f}s" if done else "PENDING"
        cv2.putText(canvas, title, (px + 8, py + 20), font, 0.39, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 39), font, 0.36, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, wp_status, trails_xy, 16, 832, 460, 236)

    cv2.rectangle(canvas, (492, 832), (1264, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (492, 832), (1264, 836), (87, 222, 255), -1)
    t_lines = [
        f"{tid}:{wp_owner.get(tid) or '-'}({wp_status.get(tid, 'unstarted')[:3].upper()})"
        for tid in spec["targets"]
    ]
    reinf_txt = (
        f"REINFORCE: HOUSE TEAM -> {plan['reinforced_targets']} (UNSTARTED)"
        if "reinforce_unstarted_warehouse" in milestones
        else "REINFORCE: MONITORING UNSTARTED BARNS..."
    )
    air_col = any(agents[n]["collision"] for n in spec["names"])
    info_lines = [
        ("OBSERVED TRAJECTORY + FOV REINFORCEMENT TELEMETRY", (87, 222, 255), 0.50, 2),
        ("  ".join(t_lines[:3]) + "  |  " + "  ".join(t_lines[3:]), (226, 232, 240), 0.37, 1),
        (reinf_txt, (52, 211, 153) if "reinforce_unstarted_warehouse" in milestones else (255, 209, 102), 0.39, 1),
        (f"Completed: {done_cnt}/6 | Max Team Conc: {fm['max_concurrency_observed']} (<=1) | Min Sep: {fm['min_pair_m']:4.2f}m",
         (203, 213, 225), 0.40, 1),
        (f"Rally Hold: {rally_hold_s:4.2f}s / {c['rally_hold_s']:.1f}s | DW Viol: {fm['downwash_violations']} | Min AGL: {fm['min_agl_m']:4.1f}m | Col: {'YES' if air_col else '0'}",
         (52, 211, 153) if not air_col else (248, 113, 113), 0.38, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (506, 868 + idx * 42), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 934), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 934), (1904, 938), (52, 211, 153), -1)
    summary = [
        (f"TASK: {spec['task_id']} ({len(milestones)}/5 MILESTONES)", (52, 211, 153), 0.48, 2),
        ("Scene: StonePineForest (UnrealZoo UE 5.7) | House + 5 Barns", (203, 213, 225), 0.39, 1),
        ("Trajectory+FOV Scoring | Zero Dup/Conc | Farmhouse Abreast Rally", status_color, 0.39, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 968 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas
