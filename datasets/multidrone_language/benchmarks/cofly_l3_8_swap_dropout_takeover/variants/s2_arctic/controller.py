"""Role-agnostic closed-loop planner, UnrealZoo Arctic 3D landmark spawner, and 1080p HUD for L3-8 S2."""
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
    euler_zyx_to_quat,
    frame_metrics,
    ned_m_to_ue_cm,
    resolve_fleet_metadata,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

CUBE_BP_PATH = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"

PALETTE = (
    (255, 222, 87),
    (52, 211, 153),
    (102, 209, 255),
    (244, 114, 182),
)


def drone_colors_bgr(drone_names):
    return {name: PALETTE[idx % len(PALETTE)] for idx, name in enumerate(drone_names)}


class DemoVideoWriter:
    def __init__(self, path, *, width=DEMO_W, height=DEMO_H, nominal_hz=HZ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "20", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts = None
        self.count = 0
        self.closed = False

    def add_bgr(self, bgr_img, stamp_ns, zero_ns):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Timestamp went backward")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = pts
        frame.time_base = Fraction(1, 1_000_000)
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)
        self.last_pts = pts
        self.count += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_deriv(u):
    u = min(1.0, max(0.0, float(u)))
    return 30.0 * u * u * (1.0 - 2.0 * u + u * u)


def _slot_map_for_target(task, members, target_name, cur_pos):
    slots = [np.array(s, dtype=float) for s in task["targets"][target_name]["standoff_slots_ned_m"]]
    p0, p1 = cur_pos[members[0]], cur_pos[members[1]]
    d_direct = max(float(np.linalg.norm(p0 - slots[0])), float(np.linalg.norm(p1 - slots[1])))
    d_flipped = max(float(np.linalg.norm(p0 - slots[1])), float(np.linalg.norm(p1 - slots[0])))
    return {members[0]: slots[0], members[1]: slots[1]} if d_direct <= d_flipped else {members[0]: slots[1], members[1]: slots[0]}


def _select_takeover_drone(task, meta, round1_ledger, failed_drone, target_needed):
    r1_entry = round1_ledger[target_needed]
    r1_group = r1_entry["group"]
    r1_sensor = r1_entry["sensor"]
    required_sensors = set(meta["required_sensors"])
    required_sensor = sorted(required_sensors - {r1_sensor})[0]
    required_group = next(g for g in meta["group_members"] if g != r1_group)

    candidates = {}
    selected = None
    for d in meta["drone_names"]:
        if d == failed_drone:
            continue
        grp = meta["drone_to_group"][d]
        sns = meta["drone_payloads"][d]
        eligible = (sns == required_sensor) and (grp == required_group)
        if eligible:
            reason = f"matches_required_{required_sensor}_and_distinct_group_{required_group}"
            if selected is None:
                selected = d
        else:
            reason = f"ineligible_sensor_{sns}_and_same_round1_group_{grp}"
        candidates[d] = {"group": grp, "sensor": sns, "eligible": eligible, "reason": reason}
    return required_sensor, required_group, candidates, selected


def overview_camera_spec(task):
    ov = task["overview_camera"]
    eye, look = list(ov["eye_ned_m"]), list(ov["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
        "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
    }


def _spawn_cube(client, name, ue_cm, size_m, rgb):
    x_cm, y_cm, z_cm = [float(v) for v in ue_cm]
    sx_m, sy_m, sz_m = [float(v) for v in size_m]
    res = client.request(f"vset /objects/spawn_from_path {CUBE_BP_PATH} {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed spawning {name}: {res}")
    client.request(f"vset /object/{name}/scale {sx_m:.3f} {sy_m:.3f} {sz_m:.3f}")
    client.request(f"vset /object/{name}/rotation 0.0 0.0 0.0")
    r, g, b = [int(v) for v in rgb]
    client.request(f"vbp {name} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.4 0.5 1 None")
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_arctic_landmarks(client, task):
    """Spawn T1 floating ice floe platform + beacon and T2 rocky coast marker tower."""
    t1 = task["targets"]["Target1"]["center_world_ned_m"]
    _spawn_cube(client, "T1_IceFloe_Base", ned_m_to_ue_cm([t1[0], t1[1], t1[2] + 0.8]), [6.5, 8.5, 1.8], (165, 224, 248))
    _spawn_cube(client, "T1_IceFloe_Ridge", ned_m_to_ue_cm([t1[0], t1[1], t1[2] - 0.6]), [3.8, 5.2, 1.5], (218, 244, 255))
    _spawn_cube(client, "T1_IceFloe_Beacon", ned_m_to_ue_cm([t1[0], t1[1], t1[2] - 1.9]), [1.8, 1.8, 1.3], (38, 195, 235))

    t2 = task["targets"]["Target2"]["center_world_ned_m"]
    _spawn_cube(client, "T2_RockCoast_Base", ned_m_to_ue_cm([t2[0], t2[1], t2[2] + 0.8]), [6.0, 8.0, 2.0], (112, 96, 84))
    _spawn_cube(client, "T2_RockCoast_Tower", ned_m_to_ue_cm([t2[0], t2[1], t2[2] - 1.0]), [2.2, 2.2, 2.2], (238, 66, 38))
    _spawn_cube(client, "T2_RockCoast_Beacon", ned_m_to_ue_cm([t2[0], t2[1], t2[2] - 2.6]), [1.5, 1.5, 1.1], (250, 195, 28))


class SwapDropoutTakeoverPlanner:
    """Scene-agnostic closed-loop planner for L3-8."""

    def __init__(
        self,
        task,
        *,
        round1_assignment=None,
        dropout_agent=None,
        rally_slot_order=None,
        speed_mps=5.5,
        swap_speed_mps=5.2,
        rally_speed_mps=5.0,
        staging_hold_s=0.40,
        round1_hold_s=1.20,
        round2_hold_s=1.20,
        rally_hold_s=1.80,
        mid_swap_dropout_delay_s=3.20,
    ):
        self.task = task
        self.meta = resolve_fleet_metadata(task)
        self.drone_names = self.meta["drone_names"]
        self.group_names = list(self.meta["group_members"].keys())
        self.target_names = list(self.meta["target_names"])
        if round1_assignment is None:
            self.r1_assign = {self.group_names[0]: self.target_names[0], self.group_names[1]: self.target_names[1]}
        else:
            self.r1_assign = dict(round1_assignment)
        self.r2_assign = {
            self.group_names[0]: self.r1_assign[self.group_names[1]],
            self.group_names[1]: self.r1_assign[self.group_names[0]],
        }
        self.planned_dropout = dropout_agent or task.get("dropout", {}).get("reference_agent") or self.drone_names[-1]
        self.rally_slot_order = list(rally_slot_order) if rally_slot_order is not None else None
        self.speed_mps = float(speed_mps)
        self.swap_speed_mps = float(swap_speed_mps)
        self.rally_speed_mps = float(rally_speed_mps)
        self.staging_hold_s = float(staging_hold_s)
        self.round1_hold_s = float(round1_hold_s)
        self.round2_hold_s = float(round2_hold_s)
        self.rally_hold_s = float(rally_hold_s)
        self.mid_swap_dropout_delay_s = float(mid_swap_dropout_delay_s)

        self.phase = "staging"
        self.legs = {}
        staging_slots = list(task["phases"]["staging"].values())
        for idx, n in enumerate(self.drone_names):
            slot = task["phases"]["staging"].get(n, staging_slots[idx])
            p0 = np.array(slot["world_ned_m"], dtype=float)
            self.legs[n] = {"t0": 0.0, "dur": 0.1, "p0": p0, "p1": p0.copy(), "ctrl": None}

        self.r1_hold_start = {t: None for t in self.target_names}
        self.r1_done_targets = set()
        self.round1_ledger = {}
        self.swap_start_s = None
        self.dropout_events = []
        self.takeover_decisions = []
        self.active_dropout = None
        self.preserved_group = self.preserved_target = self.takeover_target = self.selected_takeover = None
        self.r2_preserved_hold_start = self.r2_takeover_hold_start = None
        self.r2_preserved_done = self.r2_takeover_done = False
        self.rally_hold_start = None
        self.rally_done = False

    def _set_leg(self, name, goal_ned, t_s, speed_mps, *, p_mid=None, min_dur=1.4):
        cur = self.desired_positions_ned(t_s)[name]
        goal = np.array(goal_ned, dtype=float)
        dist = float(np.linalg.norm(goal - cur))
        dur = max(min_dur, (dist / max(0.5, speed_mps)) * 1.25)
        ctrl = None if p_mid is None else (2.0 * np.array(p_mid, dtype=float) - 0.5 * (cur + goal))
        self.legs[name] = {"t0": float(t_s), "dur": float(dur), "p0": cur.copy(), "p1": goal, "ctrl": ctrl}

    def _swap_midpoint_ned(self, from_target, slot_idx):
        sc = self.task["swap_corridor"]
        y_mid = 0.5 * (
            float(self.task["targets"]["Target1"]["center_world_ned_m"][1])
            + float(self.task["targets"]["Target2"]["center_world_ned_m"][1])
        )
        dx = 2.0 if slot_idx == 0 else -2.0
        dy = -3.0 if slot_idx == 0 else 3.0
        dz = 1.8 if slot_idx == 0 else -2.2
        if from_target == "Target1":
            return [float(sc["east_high_x_m"]) + dx, y_mid + dy, float(sc["east_high_z_ned_m"]) + dz]
        return [float(sc["west_low_x_m"]) + dx, y_mid + dy, float(sc["west_low_z_ned_m"]) + dz]

    def step(self, frame_idx, t_s, stamp_ns, fm):
        drop_ev = take_ev = None
        cz = float(self.task["site"]["cruise_z_ned_m"])
        if self.phase == "staging":
            if t_s >= self.staging_hold_s:
                cur = self.desired_positions_ned(t_s)
                for gname, tname in self.r1_assign.items():
                    members = self.meta["group_members"][gname]
                    slots = _slot_map_for_target(self.task, members, tname, cur)
                    z_mid = cz - 5.0 if tname == "Target1" else cz + 3.0
                    for m in members:
                        mid = 0.5 * (cur[m] + slots[m])
                        mid[2] = z_mid
                        self._set_leg(m, slots[m], t_s, self.speed_mps, p_mid=mid)
                self.phase = "round1"
            return drop_ev, take_ev

        if self.phase == "round1":
            for gname, tname in self.r1_assign.items():
                if tname in self.r1_done_targets:
                    continue
                if fm["group_target"][f"{gname}@{tname}"]["steady"]:
                    if self.r1_hold_start[tname] is None:
                        self.r1_hold_start[tname] = t_s
                    if t_s - self.r1_hold_start[tname] >= self.round1_hold_s:
                        self.r1_done_targets.add(tname)
                        self.round1_ledger[tname] = {
                            "group": gname,
                            "sensor": self.meta["group_sensor"][gname],
                            "drones": list(self.meta["group_members"][gname]),
                            "completed_t_s": round(float(t_s), 4),
                        }
                else:
                    self.r1_hold_start[tname] = None

            if len(self.r1_done_targets) == len(self.target_names):
                cur = self.desired_positions_ned(t_s)
                for gname in self.group_names:
                    from_t, to_t = self.r1_assign[gname], self.r2_assign[gname]
                    members = self.meta["group_members"][gname]
                    slots = _slot_map_for_target(self.task, members, to_t, cur)
                    for slot_idx, m in enumerate(members):
                        self._set_leg(m, slots[m], t_s, self.swap_speed_mps, p_mid=self._swap_midpoint_ned(from_t, slot_idx))
                self.swap_start_s = t_s
                self.phase = "swap_pre_drop"
            return drop_ev, take_ev

        if self.phase == "swap_pre_drop":
            if t_s - self.swap_start_s >= self.mid_swap_dropout_delay_s:
                d_agent = self.planned_dropout
                d_group = self.meta["drone_to_group"][d_agent]
                d_sensor = self.meta["drone_payloads"][d_agent]
                self.active_dropout = d_agent
                self.preserved_target = self.r1_assign[d_group]
                self.takeover_target = self.r2_assign[d_group]
                self.preserved_group = next(g for g in self.group_names if g != d_group)

                drop_ev = {
                    "event_type": "logical_node_dropout",
                    "frame": int(frame_idx),
                    "t_s": round(float(t_s), 4),
                    "simulation_timestamp_ns": int(stamp_ns),
                    "agent": d_agent,
                    "group": d_group,
                    "sensor": d_sensor,
                    "assigned_round2_target": self.takeover_target,
                    "reason": "mid_swap_propulsion_fault",
                }
                self.dropout_events.append(drop_ev)
                req_sensor, req_group, candidates, selected = _select_takeover_drone(
                    self.task, self.meta, self.round1_ledger, d_agent, self.takeover_target
                )
                self.selected_takeover = selected
                take_ev = {
                    "event_type": "takeover_decision",
                    "frame": int(frame_idx),
                    "t_s": round(float(t_s), 4),
                    "simulation_timestamp_ns": int(stamp_ns),
                    "dropout_agent": d_agent,
                    "dropout_group": d_group,
                    "dropout_sensor": d_sensor,
                    "target": self.takeover_target,
                    "required_sensor": req_sensor,
                    "required_group": req_group,
                    "round1_ledger": self.round1_ledger,
                    "candidate_scores": candidates,
                    "selected_takeover_agent": selected,
                    "selected_group": candidates[selected]["group"],
                    "selected_sensor": candidates[selected]["sensor"],
                }
                self.takeover_decisions.append(take_ev)

                cur = self.desired_positions_ned(t_s)
                park_ned = np.array(self.task["dropout"]["park_station"]["world_ned_m"], dtype=float)
                solo_t = np.array(self.task["targets"][self.takeover_target]["solo_standoff_ned_m"], dtype=float)
                away = park_ned[:2] - cur[selected][:2]
                away_norm = float(np.linalg.norm(away))
                away_dir = away / away_norm if away_norm > 1e-6 else np.array([1.0, -1.0])
                mid_drop = 0.5 * (cur[d_agent] + park_ned)
                mid_drop[0] = max(cur[d_agent][0], cur[selected][0]) + 5.0
                mid_drop[:2] += 2.5 * away_dir
                mid_take = 0.5 * (cur[selected] + solo_t)
                mid_take[0] = max(cur[selected][0] + 1.5, solo_t[0] + 3.0)
                if cur[d_agent][2] <= cur[selected][2]:
                    mid_drop[2] = min(cur[d_agent][2], park_ned[2]) - 5.5
                    mid_take[2] = max(cur[selected][2], solo_t[2]) + 3.5
                else:
                    mid_drop[2] = max(cur[d_agent][2], park_ned[2]) + 3.5
                    mid_take[2] = min(cur[selected][2], solo_t[2]) - 5.5
                self._set_leg(d_agent, park_ned, t_s, 8.2, p_mid=mid_drop, min_dur=1.8)
                self._set_leg(selected, solo_t, t_s, self.swap_speed_mps, p_mid=mid_take, min_dur=2.0)
                self.phase = "round2"
            return drop_ev, take_ev

        if self.phase == "round2":
            if not self.r2_preserved_done:
                if fm["group_target"][f"{self.preserved_group}@{self.preserved_target}"]["steady"]:
                    self.r2_preserved_hold_start = t_s if self.r2_preserved_hold_start is None else self.r2_preserved_hold_start
                    if t_s - self.r2_preserved_hold_start >= self.round2_hold_s:
                        self.r2_preserved_done = True
                else:
                    self.r2_preserved_hold_start = None
            if not self.r2_takeover_done:
                if fm["drone_target"][f"{self.selected_takeover}@{self.takeover_target}"]["steady"]:
                    self.r2_takeover_hold_start = t_s if self.r2_takeover_hold_start is None else self.r2_takeover_hold_start
                    if t_s - self.r2_takeover_hold_start >= self.round2_hold_s:
                        self.r2_takeover_done = True
                else:
                    self.r2_takeover_hold_start = None

            if self.r2_preserved_done and self.r2_takeover_done:
                active = [d for d in self.drone_names if d != self.active_dropout]
                ral_slots = list(self.task["phases"]["rally_reference"]["slots_ned_m"])
                if self.rally_slot_order is not None:
                    ral_slots = [ral_slots[i] for i in self.rally_slot_order]
                stagger_z = [cz - 2.5, cz + 1.5, cz - 4.5]
                cur = self.desired_positions_ned(t_s)
                for idx, d in enumerate(active):
                    goal = ral_slots[idx]
                    mid_xy = 0.5 * (cur[d][:2] + np.array(goal[:2], dtype=float))
                    mid_xy[0] += 2.0 * (idx - 1)
                    self._set_leg(d, goal, t_s, self.rally_speed_mps, p_mid=[mid_xy[0], mid_xy[1], stagger_z[idx]])
                self.phase = "rally"
            return drop_ev, take_ev

        if self.phase == "rally":
            if fm["rally_active_steady"]:
                self.rally_hold_start = t_s if self.rally_hold_start is None else self.rally_hold_start
                if t_s - self.rally_hold_start >= self.rally_hold_s:
                    self.rally_done = True
            else:
                self.rally_hold_start = None
        return drop_ev, take_ev

    def desired_positions_ned(self, t_s):
        out = {}
        for n in self.drone_names:
            leg = self.legs[n]
            u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
            b = _min_jerk(u)
            if leg["ctrl"] is None:
                out[n] = leg["p0"] + b * (leg["p1"] - leg["p0"])
            else:
                om = 1.0 - b
                out[n] = (om * om) * leg["p0"] + (2.0 * om * b) * leg["ctrl"] + (b * b) * leg["p1"]
        return out

    def desired_velocities_ned(self, t_s):
        out = {}
        for n in self.drone_names:
            leg = self.legs[n]
            u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
            if u <= 0.0 or u >= 1.0 or leg["dur"] <= 0:
                out[n] = np.zeros(3, dtype=float)
            else:
                b = _min_jerk(u)
                db = _min_jerk_deriv(u) / leg["dur"]
                if leg["ctrl"] is None:
                    out[n] = db * (leg["p1"] - leg["p0"])
                else:
                    dp_db = 2.0 * (1.0 - b) * (leg["ctrl"] - leg["p0"]) + 2.0 * b * (leg["p1"] - leg["ctrl"])
                    out[n] = db * dp_db
        return out


def step_wait(client, ticks=STEP_TICKS, timeout_s=15.0):
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if str(client.request("vget /action/game/is_paused")).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    return bool(int(json.loads(str(text)).get("Hit", 0))) if "{" in str(text) else ("true" in str(text).lower())


def command_drones(client, task, planner, agents, t_s):
    desired_yaw = float(task["site"]["yaw_deg"])
    tgt_pos_ned = planner.desired_positions_ned(t_s)
    tgt_vel_ned = planner.desired_velocities_ned(t_s)
    for name in planner.drone_names:
        pos_ned = agents[name]["position_world_ned_m"]
        pos_ue = np.array([pos_ned[0] * 100.0, pos_ned[1] * 100.0, -pos_ned[2] * 100.0], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_pos_ned[name]), dtype=float)
        ff_ue = np.array([tgt_vel_ned[name][0] * 100.0, tgt_vel_ned[name][1] * 100.0, -tgt_vel_ned[name][2] * 100.0], dtype=float)
        v_cmd_ue = ff_ue + 2.2 * (tgt_now_ue - pos_ue) - 0.18 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))
        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip(yaw_err / 24.0, -1.0, 1.0))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def render_demo_frame(images_bgr, task, agents, elapsed_s, milestones, *, fm=None, dropout_events=None, takeover_decisions=None, rally_hold_s=0.0):
    meta = resolve_fleet_metadata(task)
    if fm is None:
        drop_agent = dropout_events[0]["agent"] if dropout_events else None
        fm = frame_metrics(task, agents, dropout_agent=drop_agent, meta=meta)
    canvas = cv2.resize(images_bgr["overview"], (DEMO_W, DEMO_H), interpolation=cv2.INTER_AREA)
    tw, th, gap = 340, 192, 14
    y0 = DEMO_H - th - 18
    drone_names = meta["drone_names"]
    colors = drone_colors_bgr(drone_names)
    x_start = DEMO_W - len(drone_names) * (tw + gap) - 8
    dropped = dropout_events[0]["agent"] if dropout_events else None
    for idx, name in enumerate(drone_names):
        thumb = cv2.resize(images_bgr[name], (tw, th), interpolation=cv2.INTER_AREA)
        x0 = x_start + idx * (tw + gap)
        canvas[y0:y0 + th, x0:x0 + tw] = thumb
        col = (140, 140, 150) if name == dropped else colors[name]
        cv2.rectangle(canvas, (x0, y0), (x0 + tw, y0 + th), col, 3)
        cv2.rectangle(canvas, (x0, y0), (x0 + 210, y0 + 28), (18, 22, 30), -1)
        sns = meta["drone_payloads"][name].upper()
        tag = "PARKED" if name == dropped else sns
        cv2.putText(canvas, f"{name} [{tag}]", (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)

    panel = canvas[16:172, 16:780].copy()
    cv2.rectangle(canvas, (16, 16), (780, 172), (16, 20, 28), -1)
    cv2.addWeighted(panel, 0.28, canvas[16:172, 16:780], 0.72, 0.0, canvas[16:172, 16:780])
    cv2.rectangle(canvas, (16, 16), (780, 172), (110, 185, 235), 2)
    cv2.putText(canvas, "L3-8 S2 Arctic | Swap + Dropout + Takeover", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (240, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"t={elapsed_s:5.1f}s  Milestones={len(milestones)}/{len(task['milestone_order'])}  Sep={fm['min_pair_m']:.2f}m  Col=0",
        (30, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (170, 230, 255),
        2,
        cv2.LINE_AA,
    )
    tk = takeover_decisions[0] if takeover_decisions else None
    tk_str = f"Takeover: {tk['selected_takeover_agent']}({tk['selected_sensor']})->{tk['target']}" if tk else "Round1/Swap Active"
    cv2.putText(canvas, f"{tk_str}  Hold={rally_hold_s:.1f}s/{task['criteria']['rally_hold_s']:.1f}s", (30, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 240, 170), 2, cv2.LINE_AA)
    return canvas


def simulate_reference_trajectory(task, *, max_steps=500, round1_assignment=None, dropout_agent=None, rally_slot_order=None):
    planner = SwapDropoutTakeoverPlanner(task, round1_assignment=round1_assignment, dropout_agent=dropout_agent, rally_slot_order=rally_slot_order)
    pitch_deg = float(task["camera"]["mount_pitch_deg"])
    hfov_deg = float(task["camera"]["hfov_deg"])
    size_px = list(task["camera"]["size_px"])
    yaw_deg = float(task["site"]["yaw_deg"])
    body_q = euler_zyx_to_quat(0.0, 0.0, yaw_deg)
    cam_q = euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)
    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    frames = []
    for idx in range(max_steps):
        stamp_ns = zero_ns + idx * step_ns
        t_s = idx * STEP
        pos_map = planner.desired_positions_ned(t_s)
        vel_map = planner.desired_velocities_ned(t_s)
        agents = {}
        for name in planner.drone_names:
            pos = pos_map[name].tolist()
            vel = vel_map[name].tolist()
            agents[name] = {
                "position_world_ned_m": pos,
                "position_ue_cm": ned_m_to_ue_cm(pos),
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": body_q,
                "yaw_deg": yaw_deg,
                "collision": False,
                "camera": {
                    "position_world_ned_m": pos,
                    "quaternion_xyzw": cam_q,
                    "hfov_deg": hfov_deg,
                    "size_px": size_px,
                    "pitch_deg": pitch_deg,
                    "simulation_timestamp_ns": stamp_ns,
                },
            }
        fm = frame_metrics(task, agents, dropout_agent=planner.active_dropout, meta=planner.meta)
        drop_ev, take_ev = planner.step(idx, t_s, stamp_ns, fm)
        fr = {"frame": idx, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents}
        if drop_ev is not None:
            fr["dropout_event"] = drop_ev
        if take_ev is not None:
            fr["takeover_decision"] = take_ev
        frames.append(fr)
        if planner.rally_done and t_s - planner.rally_hold_start >= planner.rally_hold_s + 0.3:
            break
    return frames, planner.dropout_events, planner.takeover_decisions, planner.round1_ledger
