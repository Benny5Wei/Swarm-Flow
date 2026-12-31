"""Closed-loop event-driven planner, controller, and 1920x1080 HUD renderer for CoFly-S L3-1."""
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    OVERWATCH_GROUP,
    SEARCHER_NAME,
    VERIFIER_NAME,
    frame_metrics,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    polar_from_center,
    ring_point_ned,
    wrap,
    wrap_360,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (Overwatch 1)
    "Drone2": (153, 211, 52),   # Emerald (Overwatch 2)
    "Drone3": (102, 209, 255),  # Amber (Mid Searcher)
    "Drone4": (182, 114, 244),  # Pink (Low Verifier)
}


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
        self.stream.options = {"crf": "22", "preset": "fast", "threads": "2", "bf": "0"}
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
    return 30.0 * u * u * (1.0 - u) * (1.0 - u)


class SearchVerifyPlanner:
    """Event-driven 4-drone planner implementing L3-1 causal search, breakpoint resume, verify, and rally."""

    def __init__(self, task):
        self.task = task
        sz = task["search_zone"]
        self.center_xy = list(sz["center_ned_m"][:2])
        self.orbit_r = float(sz["orbit_radius_m"])
        self.orbit_z = float(sz["orbit_z_ned_m"])
        self.start_az = float(sz["start_az_deg"])
        self.s1 = task["suspects"]["S1"]
        self.s2 = task["suspects"]["S2"]
        self.s1_az = float(self.s1["azimuth_from_center_deg"])  # ~151.39 deg
        self.s2_az_unwrapped = 360.0 + float(self.s2["azimuth_from_center_deg"])  # ~377.35 deg
        self.end_az_unwrapped = 360.0 + self.start_az  # 460.0 deg

        # Drone1 & Drone2: static high overwatch until S2 verified
        self.legs = {}
        self.yaw_legs = {}
        for n in NAMES:
            stg = task["phases"]["staging"][n]
            p0 = np.array(stg["world_ned_m"], dtype=float)
            y0 = float(stg["yaw_deg"])
            self.legs[n] = [{"t0": 0.0, "dur": 0.1, "p0": p0, "p1": p0.copy()}]
            self.yaw_legs[n] = [{"t0": 0.0, "dur": 0.1, "y0": y0, "y1": y0}]

        # Drone3 angular schedule: staging_hold -> sweep_s1 -> pause_bp -> sweep_s2 -> sweep_end -> hold
        self.d3_mode = "staging"
        self.d3_az_leg = {"t0": 0.0, "dur": 0.1, "a0": self.start_az, "a1": self.start_az}
        self.d3_orbit_done = False

        # Drone4 mode machine
        self.d4_mode = "standby_init"
        self.d4_hold_since_s = None

        self.s1_reported = False
        self.s1_verified = False
        self.s2_reported = False
        self.s2_vacated = False
        self.s2_verified = False
        self.rally_started = False
        self.rally_hold_start_s = None
        self.events = []

    def _queue_linear_legs(self, name, waypoints_pos_yaw, t_start):
        t_cur = t_start
        p_cur = self._eval_linear_pos(name, t_start)
        y_cur = self._eval_linear_yaw(name, t_start)
        legs = []
        y_legs = []
        for p_next, y_next, dur in waypoints_pos_yaw:
            p_next = np.array(p_next, dtype=float)
            legs.append({"t0": t_cur, "dur": float(dur), "p0": p_cur.copy(), "p1": p_next.copy()})
            y_legs.append({"t0": t_cur, "dur": float(dur), "y0": float(y_cur), "y1": float(y_next)})
            t_cur += float(dur)
            p_cur = p_next
            y_cur = float(y_next)
        self.legs[name] = legs
        self.yaw_legs[name] = y_legs

    def _eval_linear_pos(self, name, t_s):
        leg = self.legs[name][-1]
        for cand in self.legs[name]:
            if t_s <= cand["t0"] + cand["dur"]:
                leg = cand
                break
        u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
        return leg["p0"] + _min_jerk(u) * (leg["p1"] - leg["p0"])

    def _eval_linear_vel(self, name, t_s):
        leg = self.legs[name][-1]
        for cand in self.legs[name]:
            if t_s <= cand["t0"] + cand["dur"]:
                leg = cand
                break
        u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
        if u <= 0.0 or u >= 1.0 or leg["dur"] <= 0:
            return np.zeros(3, dtype=float)
        return (_min_jerk_deriv(u) / leg["dur"]) * (leg["p1"] - leg["p0"])

    def _eval_linear_yaw(self, name, t_s):
        leg = self.yaw_legs[name][-1]
        for cand in self.yaw_legs[name]:
            if t_s <= cand["t0"] + cand["dur"]:
                leg = cand
                break
        u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
        return wrap(leg["y0"] + _min_jerk(u) * wrap(leg["y1"] - leg["y0"]))

    def _eval_d3_orbit(self, t_s):
        leg = self.d3_az_leg
        u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
        b = _min_jerk(u)
        db = (_min_jerk_deriv(u) / leg["dur"]) if (0.0 < u < 1.0 and leg["dur"] > 0) else 0.0
        az = leg["a0"] + b * (leg["a1"] - leg["a0"])
        daz_dt = db * (leg["a1"] - leg["a0"])
        pos = np.array(ring_point_ned(self.center_xy, self.orbit_r, az, self.orbit_z), dtype=float)
        rad = math.radians(az)
        omega = math.radians(daz_dt)
        vel = np.array([-self.orbit_r * math.sin(rad) * omega, self.orbit_r * math.cos(rad) * omega, 0.0], dtype=float)
        yaw = inward_yaw_deg(self.center_xy, pos[:2])
        return pos, vel, yaw, az

    def desired_state_ned(self, t_s):
        pos, vel, yaw = {}, {}, {}
        for n in ("Drone1", "Drone2", "Drone4"):
            pos[n] = self._eval_linear_pos(n, t_s)
            vel[n] = self._eval_linear_vel(n, t_s)
            yaw[n] = self._eval_linear_yaw(n, t_s)
        if self.d3_mode == "rally":
            pos["Drone3"] = self._eval_linear_pos("Drone3", t_s)
            vel["Drone3"] = self._eval_linear_vel("Drone3", t_s)
            yaw["Drone3"] = self._eval_linear_yaw("Drone3", t_s)
        else:
            p3, v3, y3, _ = self._eval_d3_orbit(t_s)
            pos["Drone3"] = p3
            vel["Drone3"] = v3
            yaw["Drone3"] = y3
        return pos, vel, yaw

    def step(self, frame_idx, t_s, stamp_ns, agents, fm):
        """Advance state machine from live observed telemetry; return list of events emitted this step."""
        emitted = []
        d3_az_obs = fm["searcher"]["azimuth_deg"]
        d3_spd_obs = fm["searcher"]["speed_mps"]

        # 1. Start sweep toward S1 after brief initial staging
        if self.d3_mode == "staging" and t_s >= 0.50:
            self.d3_mode = "sweep_to_s1"
            self.d3_az_leg = {"t0": t_s, "dur": 7.5, "a0": self.start_az, "a1": self.s1_az}

        # 2. Detect S1 and pause at breakpoint
        elif self.d3_mode == "sweep_to_s1":
            if (
                t_s >= self.d3_az_leg["t0"] + self.d3_az_leg["dur"] - 1e-6
                and abs(wrap(d3_az_obs - self.s1_az)) <= 1.5
                and d3_spd_obs <= 0.40
            ):
                self.d3_mode = "paused_bp_s1"
                self.bp_s1_az = float(d3_az_obs)
                self.d3_az_leg = {"t0": t_s, "dur": 0.1, "a0": self.bp_s1_az, "a1": self.bp_s1_az}
                self.s1_reported = True
                ev = {
                    "event": "suspect_report",
                    "id": "S1",
                    "reporter": SEARCHER_NAME,
                    "frame": int(frame_idx),
                    "timestamp_ns": int(stamp_ns),
                    "t_s": round(float(t_s), 4),
                    "suspect_azimuth_deg": round(float(d3_az_obs), 4),
                    "breakpoint_az_deg": round(float(d3_az_obs), 4),
                    "suspect_pos_ned_m": list(self.s1["pos_ned_m"]),
                }
                self.events.append(ev)
                emitted.append(ev)

                # Dispatch Drone4 to S1 close inspection (transit at standby altitude, then vertical descent)
                s1_ver = self.s1["verify_station_ned_m"]
                transit_z = float(self.task["phases"]["standby_mid_drone4"]["world_ned_m"][2])
                s1_above = [s1_ver[0], s1_ver[1], transit_z]
                self._queue_linear_legs(
                    VERIFIER_NAME,
                    [
                        (s1_above, self.s1["verify_yaw_deg"], 5.2),
                        (s1_ver, self.s1["verify_yaw_deg"], 3.0),
                    ],
                    t_s,
                )
                self.d4_mode = "transit_to_s1"

        # 3. Drone4 verifies S1 false alarm
        if self.d4_mode == "transit_to_s1":
            if fm["verifier"]["s1_verify_steady"]:
                self.d4_mode = "inspect_s1"
                self.d4_hold_since_s = t_s
        elif self.d4_mode == "inspect_s1":
            if fm["verifier"]["s1_verify_steady"]:
                if self.d4_hold_since_s is None:
                    self.d4_hold_since_s = t_s
                if t_s - self.d4_hold_since_s >= float(self.task["criteria"]["verify_hold_s"]) + 0.30:
                    self.s1_verified = True
                    ev = {
                        "event": "verify_result",
                        "id": "S1",
                        "is_target": False,
                        "verifier": VERIFIER_NAME,
                        "frame": int(frame_idx),
                        "timestamp_ns": int(stamp_ns),
                        "t_s": round(float(t_s), 4),
                        "inspect_pos_ned_m": [round(float(v), 4) for v in agents[VERIFIER_NAME]["position_world_ned_m"]],
                    }
                    self.events.append(ev)
                    emitted.append(ev)

                    # Return Drone4 to mid standby while Drone3 resumes from S1 breakpoint
                    s1_ver = self.s1["verify_station_ned_m"]
                    transit_z = float(self.task["phases"]["standby_mid_drone4"]["world_ned_m"][2])
                    s1_above = [s1_ver[0], s1_ver[1], transit_z]
                    mid_sb = self.task["phases"]["standby_mid_drone4"]["world_ned_m"]
                    mid_yaw = self.task["phases"]["standby_mid_drone4"]["yaw_deg"]
                    self._queue_linear_legs(
                        VERIFIER_NAME,
                        [
                            (s1_above, self.s1["verify_yaw_deg"], 2.8),
                            (mid_sb, mid_yaw, 3.5),
                        ],
                        t_s,
                    )
                    self.d4_mode = "return_mid_standby"

                    # Resume Drone3 monotonically in one smooth sweep from S1 breakpoint through S2 to 360 deg end!
                    self.d3_mode = "sweep_to_s2"
                    bp_start = getattr(self, "bp_s1_az", self.s1_az)
                    self.d3_az_leg = {"t0": t_s, "dur": 34.0, "a0": bp_start, "a1": self.end_az_unwrapped}
            else:
                self.d4_hold_since_s = None

        # 4. Drone3 detects S2 in-flight and continues smoothly to vacate sector & finish 360 loop
        if self.d3_mode == "sweep_to_s2":
            if abs(wrap(d3_az_obs - self.s2["azimuth_from_center_deg"])) <= 1.8:
                self.s2_reported = True
                ev = {
                    "event": "suspect_report",
                    "id": "S2",
                    "reporter": SEARCHER_NAME,
                    "frame": int(frame_idx),
                    "timestamp_ns": int(stamp_ns),
                    "t_s": round(float(t_s), 4),
                    "suspect_azimuth_deg": round(float(d3_az_obs), 4),
                    "suspect_pos_ned_m": list(self.s2["pos_ned_m"]),
                }
                self.events.append(ev)
                emitted.append(ev)
                self.d3_mode = "sweep_to_end"

        elif self.d3_mode == "sweep_to_end":
            if not self.s2_vacated:
                arc_past = wrap_360(d3_az_obs - self.s2["azimuth_from_center_deg"])
                if arc_past > 180.0:
                    arc_past -= 360.0
                dist_d3_s2v = math.dist(
                    agents[SEARCHER_NAME]["position_world_ned_m"],
                    self.s2["verify_station_ned_m"],
                )
                if arc_past >= float(self.task["criteria"]["vacate_s2_arc_deg"]) + 2.0 and dist_d3_s2v >= float(
                    self.task["criteria"]["vacate_dist_3d_m"]
                ) + 0.5:
                    self.s2_vacated = True
                    # Dispatch Drone4 from mid standby to S2 close-up verification
                    s2_ver = self.s2["verify_station_ned_m"]
                    transit_z = float(self.task["phases"]["standby_mid_drone4"]["world_ned_m"][2])
                    s2_above = [s2_ver[0], s2_ver[1], transit_z]
                    self._queue_linear_legs(
                        VERIFIER_NAME,
                        [
                            (s2_above, self.s2["verify_yaw_deg"], 4.8),
                            (s2_ver, self.s2["verify_yaw_deg"], 2.8),
                        ],
                        t_s,
                    )
                    self.d4_mode = "transit_to_s2"
            if t_s >= self.d3_az_leg["t0"] + self.d3_az_leg["dur"] - 1e-6 and not self.d3_orbit_done:
                self.d3_orbit_done = True
                self.d3_mode = "orbit_complete_hold"
                self.d3_az_leg = {"t0": t_s, "dur": 0.1, "a0": self.end_az_unwrapped, "a1": self.end_az_unwrapped}

        # 5. Drone4 verifies S2 true target and triggers 4-drone Rally convergence
        if self.d4_mode == "transit_to_s2":
            if fm["verifier"]["s2_verify_steady"]:
                self.d4_mode = "inspect_s2"
                self.d4_hold_since_s = t_s
        elif self.d4_mode == "inspect_s2":
            if fm["verifier"]["s2_verify_steady"]:
                if self.d4_hold_since_s is None:
                    self.d4_hold_since_s = t_s
                if t_s - self.d4_hold_since_s >= float(self.task["criteria"]["verify_hold_s"]) + 0.30:
                    self.s2_verified = True
                    ev = {
                        "event": "verify_result",
                        "id": "S2",
                        "is_target": True,
                        "verifier": VERIFIER_NAME,
                        "frame": int(frame_idx),
                        "timestamp_ns": int(stamp_ns),
                        "t_s": round(float(t_s), 4),
                        "confirmed_pos_ned_m": list(self.s2["pos_ned_m"]),
                        "inspect_pos_ned_m": [round(float(v), 4) for v in agents[VERIFIER_NAME]["position_world_ned_m"]],
                    }
                    self.events.append(ev)
                    emitted.append(ev)
                    self.d4_mode = "rally"
                    self._start_rally(t_s, agents)
            else:
                self.d4_hold_since_s = None

        if self.rally_started:
            if fm["rally_steady"]:
                if self.rally_hold_start_s is None:
                    self.rally_hold_start_s = t_s
            else:
                self.rally_hold_start_s = None

        return emitted

    def _start_rally(self, t_s, agents):
        self.rally_started = True
        ral = self.task["phases"]["rally"]
        if "rendezvous" in self.task:
            search_pos, _, search_yaw, _ = self._eval_d3_orbit(t_s)
            self.legs[SEARCHER_NAME] = [{"t0": t_s, "dur": 0.1, "p0": search_pos, "p1": search_pos}]
            self.yaw_legs[SEARCHER_NAME] = [{"t0": t_s, "dur": 0.1, "y0": search_yaw, "y1": search_yaw}]
            self.d3_mode = "rally"
            for name in (SEARCHER_NAME, VERIFIER_NAME):
                slot = ral[name]
                goal = slot["world_ned_m"]
                now = agents[name]["position_world_ned_m"]
                # Climb in clear air above the search area, then approach the outside flank.
                climb = [now[0], now[1], goal[2]]
                self._queue_linear_legs(name, [
                    (climb, slot["yaw_deg"], max(4.0, abs(now[2] - goal[2]) / 2.0)),
                    (goal, slot["yaw_deg"], max(7.0, math.dist(climb, goal) / 4.0)),
                ], t_s)
            return
        # Overwatch Drone1 & Drone2 descend smoothly to Rally
        for n in OVERWATCH_GROUP:
            self._queue_linear_legs(n, [(ral[n]["world_ned_m"], ral[n]["yaw_deg"], 7.2)], t_s)
        # Searcher Drone3 leaves orbit end and joins Rally Y=9.5
        p3_cur = np.array(ring_point_ned(self.center_xy, self.orbit_r, self.end_az_unwrapped, self.orbit_z), dtype=float)
        y3_cur = inward_yaw_deg(self.center_xy, p3_cur[:2])
        self.legs["Drone3"] = [{"t0": t_s, "dur": 0.1, "p0": p3_cur, "p1": p3_cur.copy()}]
        self.yaw_legs["Drone3"] = [{"t0": t_s, "dur": 0.1, "y0": y3_cur, "y1": y3_cur}]
        self.d3_mode = "rally"
        self._queue_linear_legs("Drone3", [(ral["Drone3"]["world_ned_m"], ral["Drone3"]["yaw_deg"], 7.2)], t_s)
        # Verifier Drone4 climbs from S2 verify to transit altitude then flies to Rally
        s2_ver = self.s2["verify_station_ned_m"]
        transit_z = float(self.task["phases"]["standby_mid_drone4"]["world_ned_m"][2])
        s2_above = [s2_ver[0], s2_ver[1], transit_z]
        self._queue_linear_legs(
            VERIFIER_NAME,
            [
                (s2_above, self.s2["verify_yaw_deg"], 2.4),
                (ral[VERIFIER_NAME]["world_ned_m"], ral[VERIFIER_NAME]["yaw_deg"], 6.8),
            ],
            t_s,
        )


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


def command_drones(client, planner, agents, t_s):
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    tgt_pos_ned, tgt_vel_ned, tgt_yaw = planner.desired_state_ned(t_s)
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_pos_ned[name]), dtype=float)
        ff_ue = np.array(
            [tgt_vel_ned[name][0] * 100.0, tgt_vel_ned[name][1] * 100.0, -tgt_vel_ned[name][2] * 100.0],
            dtype=float,
        )
        err_ue = tgt_now_ue - pos_ue
        v_cmd_ue = ff_ue + 2.2 * err_ue - 0.16 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))

        desired_yaw = float(tgt_yaw[name])
        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {desired_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def _draw_minimap(canvas, task, agents, state_info, x0, y0, w, h):
    """Top-down scene XY mini-map showing Overwatch, Orbit Ring, S1/S2, Rally, and live tracks."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    mm = task.get("minimap", {})
    mm_label = mm.get("label", "SEARCH & VERIFY XY MAP (+X EAST ->, +Y NORTH ^)")
    x_lo, x_hi = mm.get("x_range_m", [-22.0, 62.0])
    y_lo, y_hi = mm.get("y_range_m", [-10.0, 40.0])
    x_span = max(1.0, x_hi - x_lo)
    y_span = max(1.0, y_hi - y_lo)
    cv2.putText(canvas, mm_label, (x0 + 10, y0 + 20),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12
    scale = min((w - pad_l - pad_r) / x_span, (h - pad_t - pad_b) / y_span)
    ox = x0 + pad_l + 0.5 * ((w - pad_l - pad_r) - x_span * scale)
    oy = y0 + pad_t + 0.5 * ((h - pad_t - pad_b) - y_span * scale)

    def to_px(xm, ym):
        return int(round(ox + (xm - x_lo) * scale)), int(round(oy + (y_hi - ym) * scale))

    rx0, rx1, ry0, ry1 = mm.get("ridge_box_m", [x_lo + 4.0, x_hi - 12.0, y_lo + 4.0, y_hi - 4.0])
    c_tl = to_px(rx0, ry1)
    c_br = to_px(rx1, ry0)
    cv2.rectangle(canvas, c_tl, c_br, (38, 44, 54), -1)
    cv2.rectangle(canvas, c_tl, c_br, (78, 88, 102), 1)

    # Search orbit ring
    sz = task["search_zone"]
    cpx = to_px(sz["center_ned_m"][0], sz["center_ned_m"][1])
    rpx = int(round(sz["orbit_radius_m"] * scale))
    cv2.circle(canvas, cpx, rpx, (72, 130, 165), 1, cv2.LINE_AA)

    # Rally zone
    rz = task["rally_zone"]
    ra = to_px(rz["x_ned_m_range"][0], rz["y_ned_m_range"][1])
    rb = to_px(rz["x_ned_m_range"][1], rz["y_ned_m_range"][0])
    cv2.rectangle(canvas, ra, rb, (24, 58, 48), -1)
    cv2.rectangle(canvas, ra, rb, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY", (ra[0] - 2, ra[1] - 4), font, 0.31, (52, 211, 153), 1, cv2.LINE_AA)

    # Suspect S1 (False Alarm) & S2 (True Target)
    s1 = task["suspects"]["S1"]
    s2 = task["suspects"]["S2"]
    p1 = to_px(s1["pos_ned_m"][0], s1["pos_ned_m"][1])
    p2 = to_px(s2["pos_ned_m"][0], s2["pos_ned_m"][1])
    c1 = (110, 125, 145) if state_info.get("s1_verified") else (87, 190, 255)
    c2 = (52, 211, 153) if state_info.get("s2_verified") else (87, 190, 255)
    cv2.drawMarker(canvas, p1, c1, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
    cv2.putText(canvas, "S1(FA)" if state_info.get("s1_verified") else "S1", (p1[0] + 6, p1[1] - 4), font, 0.33, c1, 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, p2, c2, cv2.MARKER_DIAMOND, 10, 2, cv2.LINE_AA)
    cv2.putText(canvas, "S2(OK)" if state_info.get("s2_verified") else "S2", (p2[0] + 6, p2[1] - 4), font, 0.33, c2, 1, cv2.LINE_AA)

    for n in NAMES:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.35, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    state_info=None,
    rally_hold_s=0.0,
):
    """Compose crisp 1920x1080 BGR composite frame: overview + 4 FPVs + L3-1 HUD."""
    if fm is None:
        fm = frame_metrics(task, agents)
    state_info = state_info or {}

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if "s2_verified_true_target_and_rally_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  RALLY HOLD {rally_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif state_info.get("s2_verified"):
        status_text = f"S2 CONFIRMED -> CONVERGING TO RALLY ({rally_hold_s:.2f}s)"
        status_color = (87, 222, 255)
    elif state_info.get("s2_reported"):
        status_text = "S2 REPORTED -> LOW VERIFY & ORBIT CLEARANCE"
        status_color = (255, 209, 102)
    elif state_info.get("s1_verified"):
        status_text = "S1 FALSE ALARM RULED OUT -> BREAKPOINT RESUME"
        status_color = (102, 209, 255)
    elif state_info.get("s1_reported"):
        status_text = "S1 REPORTED (BP PAUSED) -> LOW VERIFY S1"
        status_color = (255, 209, 102)
    else:
        status_text = "HIGH OVERWATCH STEADY  |  MID SEARCH SWEEP"
        status_color = (255, 209, 102)

    # Top bar
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-1 (S2) HIGH-LOW SEARCH & VERIFY (ARCTIC)",
                (20, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1085, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Overview panel
    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  ARCTIC ICE BAY (HIGH OVERWATCH + MID + LOW)",
                (24, 78), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 FPV rows
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "High Overwatch", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "High Overwatch", 268, DRONE_COLORS_BGR["Drone2"]),
        ("Drone3", "Mid Searcher", 492, DRONE_COLORS_BGR["Drone3"]),
        ("Drone4", "Low Verifier", 716, DRONE_COLORS_BGR["Drone4"]),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cam_pitch = int(round(float(task["camera"]["mount_pitch_deg"])))
        cv2.putText(canvas, f"{name}  /  {role}  (Cam {cam_pitch}d)", (1296, y0 + 18),
                    font, 0.45, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        agl = float(task["terrain"]["ridge_courtyard_ground_ned_m"]) - pz
        if name in OVERWATCH_GROUP:
            sub = "RALLY" if state_info.get("s2_verified") else ("STEADY" if fm["overwatch"]["steady"] else "DRIFT")
            sub_col = (52, 211, 153) if (fm["overwatch"]["steady"] or state_info.get("s2_verified")) else (248, 113, 113)
        elif name == SEARCHER_NAME:
            sub = state_info.get("d3_mode", "SWEEP").upper()[:12]
            sub_col = (102, 209, 255)
        else:
            sub = state_info.get("d4_mode", "STANDBY").upper()[:12]
            sub_col = (182, 114, 244)
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.1f}m Y:{py:+5.1f}m", (226, 232, 240)),
            (f"AGL:{agl:4.1f}m Spd:{am['speed_mps']:4.2f}", accent),
            (f"Yaw:{am['yaw_deg']:+5.1f}d", (203, 213, 225)),
            (f"State:{sub}", sub_col),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.40, col, 1, cv2.LINE_AA)

    # Bottom-left milestone pills (4 milestones)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "1. HIGH-LOW STAGING"),
        ("s1_reported_and_false_alarm_ruled_out", "2. S1 FALSE ALARM"),
        ("s2_reported_after_breakpoint_resume", "3. BP RESUME -> S2"),
        ("s2_verified_true_target_and_rally_hold", "4. S2 OK & RALLY"),
    )
    pill_w = 305
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 10)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, state_info, 16, 834, 544, 232)

    # Bottom-middle HUD card
    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    ov_txt = "STEADY" if fm["overwatch"]["steady"] else ("RALLY" if state_info.get("s2_verified") else "DRIFT")
    s1_txt = "RULED OUT (FA)" if state_info.get("s1_verified") else ("REPORTED" if state_info.get("s1_reported") else "SEARCH")
    s2_txt = "CONFIRMED (TRUE)" if state_info.get("s2_verified") else ("REPORTED" if state_info.get("s2_reported") else "PENDING")
    lines = [
        ("HIGH-LOW COOP SEARCH & CAUSAL VERIFY HUD", (87, 222, 255), 0.49, 2),
        (f"Overwatch (D1,D2): {ov_txt}  |  InFrame: {'YES' if fm['overwatch']['in_frame'] else 'NO'}",
         (52, 211, 153) if fm["overwatch"]["in_frame"] else (255, 209, 102), 0.42, 1),
        (f"D3 Search Az: {fm['searcher']['azimuth_deg']:5.1f}d  R:{fm['searcher']['radius_m']:4.1f}m  Arc:{state_info.get('cum_arc', 0.0):5.1f}d",
         (226, 232, 240), 0.41, 1),
        (f"S1: {s1_txt}   |   S2: {s2_txt}",
         (52, 211, 153) if state_info.get("s2_verified") else (255, 209, 102), 0.41, 1),
        (f"Min 3D Sep: {fm['min_pair_m']:.2f}m (>=2.0)  DW Clear: {fm['min_downwash_clearance_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card
    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        ("Scene: Arctic (UnrealZoo UE 5.7)  |  High(D1,D2) Mid(D3) Low(D4)", (203, 213, 225), 0.39, 1),
        (f"Breakpoint Resume + Close Verification + Post-Confirm Rally  |  {HZ}Hz", status_color, 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
