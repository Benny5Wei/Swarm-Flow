"""Role-agnostic payload-matched takeover planner, closed-loop tracker, and 1080p HUD renderer for CoFly-S L3-8."""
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
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

DRONE_COLORS_PALETTE = [
    (255, 222, 87),   # Cyan-Blue
    (153, 211, 52),   # Emerald
    (102, 209, 255),  # Amber
    (182, 114, 244),  # Pink
]


def drone_colors_bgr(drone_names):
    return {n: DRONE_COLORS_PALETTE[i % len(DRONE_COLORS_PALETTE)] for i, n in enumerate(drone_names)}


class DemoVideoWriter:
    """Encode 1920x1080 H.264 MP4 with +faststart and monotonic simulation PTS."""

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
        self.width = width
        self.height = height
        self.last_pts = None
        self.count = 0
        self.closed = False

    def add_bgr(self, bgr_img, stamp_ns, zero_ns):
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
    """Select replacement strictly by Round-1 visit ledger + matching sensor payload type."""
    r1_entry = round1_ledger[target_needed]
    r1_group = r1_entry["group"]
    r1_sensor = r1_entry["sensor"]
    required_sensors = set(meta["required_sensors"])
    missing_sensors = sorted(required_sensors - {r1_sensor})
    required_sensor = missing_sensors[0]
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
        candidates[d] = {
            "group": grp,
            "sensor": sns,
            "eligible": eligible,
            "reason": reason,
        }
    return required_sensor, required_group, candidates, selected


class SwapDropoutTakeoverPlanner:
    """Role-agnostic closed-loop planner for L3-8 in ContainerYard_Night."""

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

        # Round-1 assignment: either explicit override or first group -> Target1, second -> Target2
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
        self.preserved_group = None
        self.preserved_target = None
        self.takeover_target = None
        self.selected_takeover = None

        self.r2_preserved_hold_start = None
        self.r2_takeover_hold_start = None
        self.r2_preserved_done = False
        self.r2_takeover_done = False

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
        if from_target == "Target1":
            # Target1 -> Target2: east high corridor
            y_m = -4.0 if slot_idx == 0 else 2.0
            return [float(sc["east_high_x_m"]), y_m, float(sc["east_high_z_ned_m"])]
        # Target2 -> Target1: west low corridor
        y_m = -8.0 if slot_idx == 0 else -2.0
        return [float(sc["west_low_x_m"]), y_m, float(sc["west_low_z_ned_m"])]

    def step(self, frame_idx, t_s, stamp_ns, fm):
        """Advance state machine from live observed `fm`; return `(dropout_event, takeover_decision)`."""
        drop_ev = None
        take_ev = None

        if self.phase == "staging":
            if t_s >= self.staging_hold_s:
                cur = self.desired_positions_ned(t_s)
                for gname, tname in self.r1_assign.items():
                    members = self.meta["group_members"][gname]
                    slots = _slot_map_for_target(self.task, members, tname, cur)
                    # Strong vertical + longitudinal separation so any staging permutation crosses safely
                    z_mid = -28.0 if tname == "Target1" else -19.0
                    x_shift = -4.0 if tname == "Target1" else -11.0
                    for m in members:
                        mid = 0.5 * (cur[m] + slots[m])
                        mid[0] = min(cur[m][0], slots[m][0]) + (18.0 if tname == "Target1" else 14.0) + x_shift * 0.2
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
                    from_t = self.r1_assign[gname]
                    to_t = self.r2_assign[gname]
                    members = self.meta["group_members"][gname]
                    slots = _slot_map_for_target(self.task, members, to_t, cur)
                    for slot_idx, m in enumerate(members):
                        p_mid = self._swap_midpoint_ned(from_t, slot_idx)
                        self._set_leg(m, slots[m], t_s, self.swap_speed_mps, p_mid=p_mid)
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
                    "preserved_tasks": {
                        self.preserved_group: f"{self.preserved_target} ({self.meta['group_sensor'][self.preserved_group]})",
                        selected: f"{self.takeover_target} ({req_sensor})",
                    },
                }
                self.takeover_decisions.append(take_ev)

                park_ned = self.task["dropout"]["park_station"]["world_ned_m"]
                solo_t = self.task["targets"][self.takeover_target]["solo_standoff_ned_m"]
                # Safe deconflicted exit to park_station (<8s grace) & solo takeover trajectory
                if self.takeover_target == "Target1":
                    self._set_leg(d_agent, park_ned, t_s, 6.2, p_mid=[-18.0, -22.0, -23.5], min_dur=2.0)
                    self._set_leg(selected, solo_t, t_s, self.swap_speed_mps, p_mid=[-29.0, 2.0, -21.0], min_dur=2.0)
                else:
                    self._set_leg(d_agent, park_ned, t_s, 7.2, p_mid=[-9.0, -11.0, -27.5], min_dur=2.2)
                    self._set_leg(selected, solo_t, t_s, self.swap_speed_mps, p_mid=[-19.0, -10.0, -26.5], min_dur=2.0)
                self.phase = "round2"
            return drop_ev, take_ev

        if self.phase == "round2":
            if not self.r2_preserved_done:
                if fm["group_target"][f"{self.preserved_group}@{self.preserved_target}"]["steady"]:
                    if self.r2_preserved_hold_start is None:
                        self.r2_preserved_hold_start = t_s
                    if t_s - self.r2_preserved_hold_start >= self.round2_hold_s:
                        self.r2_preserved_done = True
                else:
                    self.r2_preserved_hold_start = None

            if not self.r2_takeover_done:
                if fm["drone_target"][f"{self.selected_takeover}@{self.takeover_target}"]["steady"]:
                    if self.r2_takeover_hold_start is None:
                        self.r2_takeover_hold_start = t_s
                    if t_s - self.r2_takeover_hold_start >= self.round2_hold_s:
                        self.r2_takeover_done = True
                else:
                    self.r2_takeover_hold_start = None

            if self.r2_preserved_done and self.r2_takeover_done:
                active = [d for d in self.drone_names if d != self.active_dropout]
                ral_slots = list(self.task["phases"]["rally_reference"]["slots_ned_m"])
                if self.rally_slot_order is not None:
                    ral_slots = [ral_slots[i] for i in self.rally_slot_order]
                # Stagger vertical layers cleanly while converging from Target1/Target2 to rally triangle
                stagger_z = [-24.5, -21.0, -26.5]
                cur = self.desired_positions_ned(t_s)
                for idx, d in enumerate(active):
                    goal = ral_slots[idx]
                    mid_xy = 0.5 * (cur[d][:2] + np.array(goal[:2], dtype=float))
                    # Add slight lateral offset to avoid crossing the same midpoint XY
                    mid_xy[0] += 2.0 * (idx - 1)
                    self._set_leg(d, goal, t_s, self.rally_speed_mps, p_mid=[mid_xy[0], mid_xy[1], stagger_z[idx]])
                self.phase = "rally"
            return drop_ev, take_ev

        if self.phase == "rally":
            if fm["rally_active_steady"]:
                if self.rally_hold_start is None:
                    self.rally_hold_start = t_s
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
        res = client.request("vget /action/game/is_paused")
        if str(res).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def command_drones(client, task, planner, agents, t_s):
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    desired_yaw = float(task["site"]["yaw_deg"])
    tgt_pos_ned = planner.desired_positions_ned(t_s)
    tgt_vel_ned = planner.desired_velocities_ned(t_s)
    for name in planner.drone_names:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_pos_ned[name]), dtype=float)
        ff_ue = np.array([tgt_vel_ned[name][0] * 100.0, tgt_vel_ned[name][1] * 100.0, -tgt_vel_ned[name][2] * 100.0], dtype=float)
        err_ue = tgt_now_ue - pos_ue
        v_cmd_ue = ff_ue + 2.2 * err_ue - 0.18 * vel_ue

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
        norm_yaw = float(np.clip(yaw_err / 32.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, task, meta, agents, milestones, dropped_agent, x0, y0, w, h):
    """Top-down Cargo Port XY mini-map showing Red Crane, Blue Ship, Park Bay, Rally Triangle, and drones."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "PORT XY MINI-MAP (+Y NORTH ^, -X QUAYSIDE <-)", (x0 + 10, y0 + 20),
                font, 0.39, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    # X_m in [-56, +6] (62 m), Y_m in [-36, +24] (60 m)
    def to_px(xm, ym):
        u = (xm - (-56.0)) / 62.0
        v = (24.0 - ym) / 60.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    # Blue cargo ship along west quay
    s1, s2 = to_px(-55.0, 22.0), to_px(-49.0, -34.0)
    cv2.rectangle(canvas, s1, s2, (145, 100, 40), -1)
    cv2.putText(canvas, "SHIP", (s1[0] + 2, s2[1] - 6), font, 0.33, (255, 210, 120), 1, cv2.LINE_AA)

    # Red gantry crane footprint
    c1, c2 = to_px(-45.0, 19.0), to_px(-33.0, 11.0)
    cv2.rectangle(canvas, c1, c2, (55, 65, 190), -1)
    cv2.putText(canvas, "T1 CRANE", (c2[0] + 4, c1[1] + 10), font, 0.33, (110, 130, 255), 1, cv2.LINE_AA)

    # Target 2 ship marker
    t2m = to_px(-49.0, -25.0)
    cv2.circle(canvas, t2m, 5, (255, 209, 102), -1)
    cv2.putText(canvas, "T2 SHIP", (t2m[0] + 8, t2m[1] + 4), font, 0.33, (255, 209, 102), 1, cv2.LINE_AA)

    # Rally zone box + triangle reference
    rz = task["rally_zone"]
    ra = to_px(rz["x_ned_m_range"][0], rz["y_ned_m_range"][1])
    rb = to_px(rz["x_ned_m_range"][1], rz["y_ned_m_range"][0])
    cv2.rectangle(canvas, ra, rb, (24, 58, 48), -1)
    cv2.rectangle(canvas, ra, rb, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY (3-TRI)", (ra[0] + 4, ra[1] + 13), font, 0.33, (52, 211, 153), 1, cv2.LINE_AA)

    tri_pts = [to_px(s[0], s[1]) for s in task["phases"]["rally_reference"]["slots_ned_m"]]
    cv2.polylines(canvas, [np.array(tri_pts, dtype=np.int32)], True, (42, 130, 96), 1, cv2.LINE_AA)

    # Park bay
    pk = task["dropout"]["park_station"]["world_ned_m"]
    pk_pt = to_px(pk[0], pk[1])
    cv2.rectangle(canvas, (pk_pt[0] - 11, pk_pt[1] - 9), (pk_pt[0] + 11, pk_pt[1] + 9), (65, 36, 75), -1)
    cv2.rectangle(canvas, (pk_pt[0] - 11, pk_pt[1] - 9), (pk_pt[0] + 11, pk_pt[1] + 9), (182, 114, 244), 1)
    cv2.putText(canvas, "PARK", (pk_pt[0] + 14, pk_pt[1] + 4), font, 0.33, (182, 114, 244), 1, cv2.LINE_AA)

    # Standoff rings
    cv2.rectangle(canvas, to_px(-26.0, 19.5), to_px(-22.0, 10.5), (100, 120, 220), 1)
    cv2.rectangle(canvas, to_px(-35.0, -20.5), to_px(-31.0, -29.5), (255, 209, 102), 1)

    colors = drone_colors_bgr(meta["drone_names"])
    for n in meta["drone_names"]:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = (140, 140, 150) if (n == dropped_agent) else colors[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        lbl = f"{n[-1]}x" if (n == dropped_agent) else n[-1]
        cv2.putText(canvas, lbl, (pt[0] + 7, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    dropout_events=None,
    takeover_decisions=None,
    rally_hold_s=0.0,
):
    """Compose crisp 1920x1080 BGR composite frame: overview + 4 FPVs + role-agnostic dual-sensor HUD."""
    meta = resolve_fleet_metadata(task)
    if fm is None:
        drop_agent = dropout_events[0]["agent"] if dropout_events else None
        fm = frame_metrics(task, agents, dropout_agent=drop_agent, meta=meta)
    dropout_events = dropout_events or []
    takeover_decisions = takeover_decisions or []
    dropped_agent = dropout_events[0]["agent"] if dropout_events else None
    drone_names = meta["drone_names"]
    colors = drone_colors_bgr(drone_names)

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if "rally_3drone_new_formation_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  3-DRONE TRIANGLE HOLD {rally_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "round2_dual_sensor_settled" in milestones:
        status_text = "DUAL-SENSOR COMPLETE -> 3-DRONE TRIANGLE RALLY"
        status_color = (87, 222, 255)
    elif takeover_decisions:
        td = takeover_decisions[0]
        status_text = f"DROPOUT {td['dropout_agent']} -> TAKEOVER {td['selected_takeover_agent']}({td['selected_sensor']})->{td['target']}"
        status_color = (255, 222, 87)
    elif "round1_inspection_settled" in milestones:
        status_text = "R1 LEDGER RECORDED -> DECONFLICTED R2 SWAP"
        status_color = (255, 209, 102)
    else:
        status_text = "ROUND 1: COMPLEMENTARY PAYLOAD INSPECTION"
        status_color = (255, 209, 102)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-8 SWAP + DROPOUT + PAYLOAD TAKEOVER (CARGO PORT NIGHT)",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.50, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Overview panel
    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CONTAINER YARD: RED CRANE (T1) & BLUE SHIP (T2)",
                (24, 78), font, 0.47, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 FPV rows
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    dt = fm["drone_target"]
    for idx, name in enumerate(drone_names):
        y0 = 44 + idx * 224
        accent = colors[name]
        grp = meta["drone_to_group"][name]
        sns = meta["drone_payloads"][name].upper()
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {grp} [{sns}]", (1296, y0 + 18), font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        if name == dropped_agent:
            if am["park_xy_err_m"] <= 0.9 and am["speed_mps"] <= 0.45:
                tgt_lbl = "PARKED (DROPOUT)"
                tgt_col = (182, 114, 244)
            else:
                tgt_lbl = "DROPOUT -> PARK"
                tgt_col = (102, 165, 255)
        elif dt[f"{name}@Target1"]["on_station"]:
            tgt_lbl = "AT T1 CRANE"
            tgt_col = (52, 211, 153)
        elif dt[f"{name}@Target2"]["on_station"]:
            tgt_lbl = "AT T2 SHIP"
            tgt_col = (52, 211, 153)
        elif am["in_rally_zone"] and fm["rally_active_ok"]:
            tgt_lbl = "TRIANGLE RALLY"
            tgt_col = (87, 222, 255)
        else:
            tgt_lbl = "TRANSIT"
            tgt_col = (255, 209, 102)
        col_flag = agents[name]["collision"]
        tri_err_str = f"{fm['triangle_slot_error_m']:.2f}m" if fm["triangle_slot_error_m"] is not None else "--"
        strip = [
            (f"X:{px:6.2f}m Y:{py:+6.2f}m", (226, 232, 240)),
            (f"Alt:{-pz:5.2f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"Yaw:{am['yaw_deg']:+6.1f}d  AGL:{am['agl_m']:4.1f}m", (203, 213, 225)),
            (f"State: {tgt_lbl}", tgt_col),
            (f"Col: {'YES' if col_flag else '0'}  TriErr:{tri_err_str}",
             (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for sidx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + sidx * 34), font, 0.40, col, 1, cv2.LINE_AA)

    # Bottom-left milestone pills
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("round1_inspection_settled", "1. R1 LEDGER"),
        ("dropout_and_payload_takeover", "2. DROP+TAKE"),
        ("round2_dual_sensor_settled", "3. DUAL SENSOR"),
        ("rally_3drone_new_formation_hold", "4. 3-TRI RALLY"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 9)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.44, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, meta, agents, milestones, dropped_agent, 16, 834, 544, 232)

    # Bottom-middle decision & dual-sensor coverage card
    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    if "round1_inspection_settled" in milestones:
        r1_txt = "R1 Ledger: Recorded complementary T1 & T2 views"
    else:
        r1_txt = "R1 Ledger: Inspecting T1 Red Crane & T2 Blue Ship..."
    if takeover_decisions:
        td = takeover_decisions[0]
        tk_txt = f"Takeover @ {td['t_s']:.2f}s: {td['selected_takeover_agent']}({td['selected_sensor']})->{td['target']}"
        tk_col = (52, 211, 153)
    else:
        tk_txt = "Takeover: Pending R1 ledger & swap check"
        tk_col = (255, 209, 102)
    cov_txt = (
        "Coverage: T1 & T2 both covered by Thermal + RGB"
        if "round2_dual_sensor_settled" in milestones
        else "Coverage: Collecting Round-2 cross-sensor views"
    )
    any_col = any(agents[n]["collision"] for n in drone_names)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    tri_disp = f"{fm['triangle_slot_error_m']:.2f}m" if fm["triangle_slot_error_m"] is not None else "--"
    lines = [
        ("PAYLOAD-MATCHED TAKEOVER & DUAL-SENSOR AUDIT", (87, 222, 255), 0.48, 2),
        (r1_txt, (226, 232, 240), 0.40, 1),
        (tk_txt, tk_col, 0.39, 1),
        (f"{cov_txt} | TriErr:{tri_disp}", (203, 213, 225), 0.38, 1),
        (f"MinSep:{fm['min_pair_m']:.2f}m (>=2.0)  DW:{fm['min_downwash_clearance_m']:+.2f}m  Rally:{rally_hold_s:.2f}s  Col:{'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card
    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.48, 2),
        ("Scene: ContainerYard_Night (UE 5.7)  |  Dual Sensor", (203, 213, 225), 0.39, 1),
        (f"Policy: Ledger+Sensor Match | 3-Triangle Rally | {HZ}Hz", status_color, 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas


def simulate_reference_trajectory(
    task,
    *,
    max_steps=500,
    round1_assignment=None,
    dropout_agent=None,
    rally_slot_order=None,
):
    """Simulate the role-agnostic closed-loop planner deterministically for verification & unit tests."""
    planner = SwapDropoutTakeoverPlanner(
        task,
        round1_assignment=round1_assignment,
        dropout_agent=dropout_agent,
        rally_slot_order=rally_slot_order,
    )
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
        frame_rec = {"frame": idx, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents}
        if drop_ev is not None:
            frame_rec["dropout_event"] = drop_ev
        if take_ev is not None:
            frame_rec["takeover_decision"] = take_ev
        frames.append(frame_rec)
        if planner.rally_done and t_s - planner.rally_hold_start >= planner.rally_hold_s + 0.3:
            break
    return frames, planner.dropout_events, planner.takeover_decisions, planner.round1_ledger
