"""Role-agnostic 3D-beacon recovery planner, UnrealZoo tracker, and 1080p HUD for CoFly-S L3-11 S2."""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import heapq
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    compute_beacon_geometry,
    euler_zyx_to_quat,
    frame_metrics,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

DRONE_COLORS_BGR = {
    "Drone1": (113, 113, 248),
    "Drone2": (255, 222, 87),
    "Drone3": (153, 211, 52),
}


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _sample_polyline(pts: list[np.ndarray], s_frac: float) -> np.ndarray:
    s_frac = min(1.0, max(0.0, float(s_frac)))
    if len(pts) == 1:
        return pts[0].copy()
    lens = [float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(lens)
    if total <= 1e-9:
        return pts[-1].copy()
    target = s_frac * total
    acc = 0.0
    for idx, seg_len in enumerate(lens):
        if acc + seg_len >= target or idx == len(lens) - 1:
            u = min(1.0, max(0.0, (target - acc) / max(1e-9, seg_len)))
            return pts[idx] + u * (pts[idx + 1] - pts[idx])
        acc += seg_len
    return pts[-1].copy()


def _seg_dist_2d(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 <= 1e-9:
        return math.hypot(p[0] - a[0], p[1] - a[1]), 0.0
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    qx, qy = a[0] + t * dx, a[1] + t * dy
    return math.hypot(p[0] - qx, p[1] - qy), t


def _safe_via_points(
    task: dict,
    start_ned: np.ndarray,
    goal_ned: np.ndarray,
    *,
    z_offset: float = 0.0,
    clear_r: float = 14.5,
    avoid_passed_pts: list[str] | None = None,
) -> list[list[float]]:
    a = (float(start_ned[0]), float(start_ned[1]))
    b = (float(goal_ned[0]), float(goal_ned[1]))
    passed_xys = {
        (float(task["targets"][pw]["center_2d_ned_m"][0]), float(task["targets"][pw]["center_2d_ned_m"][1]))
        for pw in (avoid_passed_pts or [])
    }

    obstacles: list[tuple[float, float, float]] = []
    seen_xy: set[tuple[float, float]] = set()
    for tspec in task["targets"].values():
        mxy = (float(tspec["center_2d_ned_m"][0]), float(tspec["center_2d_ned_m"][1]))
        end_d = min(math.hypot(a[0] - mxy[0], a[1] - mxy[1]), math.hypot(b[0] - mxy[0], b[1] - mxy[1]))
        r_req = max(clear_r, min(20.0, end_d - 0.8)) if (mxy in passed_xys and end_d > clear_r + 0.8) else clear_r
        obstacles.append((mxy[0], mxy[1], r_req))
        seen_xy.add(mxy)
    for m in task.get("all_plant_structures_xy_m", []):
        mxy = (float(m[0]), float(m[1]))
        if mxy not in seen_xy:
            obstacles.append((mxy[0], mxy[1], clear_r))
            seen_xy.add(mxy)
    obstacles.append((46.5, 1.5, 12.5))
    obstacles.append((58.0, 26.0, 11.0))
    for pw in avoid_passed_pts or []:
        solo = task["targets"][pw].get("solo_standoff_ned_m")
        if solo is not None:
            obstacles.append((float(solo[0]), float(solo[1]), 5.5))

    z_mid = min(float(start_ned[2]), float(goal_ned[2])) + float(z_offset)

    def segment_clear(p0: tuple[float, float], p1: tuple[float, float]) -> bool:
        for ox, oy, r_req in obstacles:
            if math.hypot(p0[0] - ox, p0[1] - oy) < r_req - 0.5 or math.hypot(p1[0] - ox, p1[1] - oy) < r_req - 0.5:
                continue
            d, t = _seg_dist_2d((ox, oy), p0, p1)
            if d < r_req and 0.001 < t < 0.999:
                return False
        return True

    if segment_clear(a, b):
        if abs(z_offset) > 0.25 and math.dist(a, b) > 6.0:
            return [[a[0], a[1], z_mid], [b[0], b[1], z_mid]]
        return []

    nodes: list[tuple[float, float]] = [a, b]
    min_x, max_x = min(a[0], b[0]) - 60.0, max(a[0], b[0]) + 60.0
    min_y, max_y = min(a[1], b[1]) - 60.0, max(a[1], b[1]) + 60.0
    for ox, oy, r_req in obstacles:
        if not (min_x <= ox <= max_x and min_y <= oy <= max_y):
            continue
        ring_r = r_req + 3.0
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            pt = (ox + ring_r * math.cos(ang), oy + ring_r * math.sin(ang))
            if all(math.hypot(pt[0] - mx, pt[1] - my) >= mr + 0.5 for mx, my, mr in obstacles):
                nodes.append(pt)

    n_nodes = len(nodes)
    dist_arr = [math.inf] * n_nodes
    prev_arr = [-1] * n_nodes
    dist_arr[0] = 0.0
    pq: list[tuple[float, int]] = [(0.0, 0)]
    while pq:
        d_cur, u = heapq.heappop(pq)
        if d_cur > dist_arr[u]:
            continue
        if u == 1:
            break
        pu = nodes[u]
        for v in range(n_nodes):
            if v == u:
                continue
            pv = nodes[v]
            w = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
            if d_cur + w >= dist_arr[v]:
                continue
            if segment_clear(pu, pv):
                dist_arr[v] = d_cur + w
                prev_arr[v] = u
                heapq.heappush(pq, (dist_arr[v], v))

    if prev_arr[1] == -1:
        return []
    path_idx = []
    cur = 1
    while cur != -1:
        path_idx.append(cur)
        cur = prev_arr[cur]
    path_idx.reverse()
    via = [[nodes[i][0], nodes[i][1], z_mid] for i in path_idx[1:-1]]
    if abs(z_offset) > 0.25 and math.dist(a, b) > 6.0:
        return [[a[0], a[1], z_mid], *via, [b[0], b[1], z_mid]]
    return via


def _rally_slot_map(task: dict, survivors: tuple[str, str], cur_pos: dict[str, np.ndarray]) -> dict[str, dict]:
    slots = list(task["rally_zone"]["slots"])
    m0, m1 = survivors[0], survivors[1]
    p0, p1 = cur_pos[m0], cur_pos[m1]
    d_direct = max(
        float(np.linalg.norm(p0 - np.array(slots[0]["world_ned_m"], dtype=float))),
        float(np.linalg.norm(p1 - np.array(slots[1]["world_ned_m"], dtype=float))),
    )
    d_flip = max(
        float(np.linalg.norm(p0 - np.array(slots[1]["world_ned_m"], dtype=float))),
        float(np.linalg.norm(p1 - np.array(slots[0]["world_ned_m"], dtype=float))),
    )
    return {m0: slots[0], m1: slots[1]} if d_direct <= d_flip else {m0: slots[1], m1: slots[0]}


class BeaconRecoveryPlanner:
    """Role-agnostic closed-loop planner for L3-11 S2 (Industrial Plant 4-structure 3D beacon recovery)."""

    def __init__(
        self,
        task: dict,
        *,
        original_inspector: str | None = None,
        survivors: tuple[str, str] | None = None,
        initial_positions_ned: dict[str, list[float]] | None = None,
        speed_init_mps: float = 8.5,
        speed_rec_mps: float = 8.5,
        rally_speed_mps: float = 8.5,
        staging_hold_s: float = 0.40,
        waypoint_hold_s: float = 1.15,
        rally_hold_s: float = 1.80,
    ):
        self.task = task
        self.names = list(task["names"])
        self.target_order = list(task["target_order"])
        self.init_status = dict(task["initial_status"])
        self.passed_pts = [w for w in self.target_order if self.init_status[w] == "passed"]
        self.failed_pts = [w for w in self.target_order if self.init_status[w] == "failed"]
        self.unvisited_pts = [w for w in self.target_order if self.init_status[w] == "unvisited"]

        if original_inspector is None:
            original_inspector = self.names[0]
        if survivors is None:
            rem = [n for n in self.names if n != original_inspector]
            survivors = (rem[0], rem[1])
        self.original_inspector = original_inspector
        self.survivors = (survivors[0], survivors[1])

        self.speed_init_mps = float(speed_init_mps)
        self.speed_rec_mps = float(speed_rec_mps)
        self.rally_speed_mps = float(rally_speed_mps)
        self.staging_hold_s = float(staging_hold_s)
        self.waypoint_hold_s = float(waypoint_hold_s)
        self.rally_hold_s = float(rally_hold_s)

        stg_slots = list(task["staging_slots"])
        default_init = {
            self.original_inspector: stg_slots[0]["world_ned_m"],
            self.survivors[0]: stg_slots[1]["world_ned_m"],
            self.survivors[1]: stg_slots[2]["world_ned_m"],
        }
        init_pos = initial_positions_ned or default_init
        init_yaw = float(task["site"].get("yaw_deg", 20.0))

        self.legs: dict[str, dict] = {}
        self.yaws: dict[str, dict] = {}
        for n in self.names:
            p0 = np.array(init_pos[n], dtype=float)
            self.legs[n] = {"t0": 0.0, "dur": 0.1, "pts": [p0, p0.copy()]}
            self.yaws[n] = {"t0": 0.0, "dur": 0.1, "y0": init_yaw, "y1": init_yaw}

        self.beacon_states: dict[str, str] = {tid: "off" for tid in self.target_order}
        self.phase = "staging"
        self.init_queue: deque[str] = deque([*self.passed_pts, *self.failed_pts])
        self.current_init_wp: str | None = None
        self.init_hold_start: float | None = None
        self.dropout_t_s: float | None = None

        self.surv_queues: dict[str, deque[str]] = {m: deque() for m in self.survivors}
        self.surv_current_wp: dict[str, str | None] = {m: None for m in self.survivors}
        self.surv_hold_start: dict[str, float | None] = {m: None for m in self.survivors}
        self.recovered_targets: set[str] = set()
        self.recovery_dispatched = False
        self.recovery_done = False

        self.rally_hold_start: float | None = None
        self.rally_done = False

    def _set_leg(
        self,
        name: str,
        goal_ned: list[float] | np.ndarray,
        t_s: float,
        speed_mps: float,
        *,
        via: list[list[float]] | None = None,
        yaw_deg: float = 0.0,
        min_dur: float = 1.6,
    ) -> None:
        cur = self.desired_positions_ned(t_s)[name]
        cur_yaw = self.desired_yaws_deg(t_s)[name]
        pts = [cur.copy()]
        if via:
            pts.extend(np.array(v, dtype=float) for v in via)
        pts.append(np.array(goal_ned, dtype=float))
        dist = sum(float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:]))
        dur = max(min_dur, (dist / max(0.5, speed_mps)) * 1.25)
        self.legs[name] = {"t0": float(t_s), "dur": float(dur), "pts": pts}
        self.yaws[name] = {"t0": float(t_s), "dur": float(dur), "y0": cur_yaw, "y1": float(yaw_deg)}

    def _dispatch_to_target(
        self,
        drone_name: str,
        tid: str,
        t_s: float,
        speed_mps: float,
        *,
        z_offset: float = 0.0,
        avoid_passed_pts: list[str] | None = None,
    ) -> None:
        tspec = self.task["targets"][tid]
        goal = np.array(tspec["solo_standoff_ned_m"], dtype=float)
        cur = self.desired_positions_ned(t_s)[drone_name]
        via = _safe_via_points(self.task, cur, goal, z_offset=z_offset, avoid_passed_pts=avoid_passed_pts)
        yaw = inward_yaw_deg(tspec["center_2d_ned_m"], goal[:2].tolist())
        self._set_leg(drone_name, goal, t_s, speed_mps, via=via, yaw_deg=yaw)

    def _dispatch_recovery(self, t_s: float) -> None:
        rec_list = [*self.failed_pts, *self.unvisited_pts]
        s0, s1 = self.survivors
        if len(rec_list) >= 2:
            split_idx = max(1, len(rec_list) - 1)
            self.surv_queues[s0] = deque(rec_list[:split_idx])
            self.surv_queues[s1] = deque(rec_list[split_idx:])
        else:
            self.surv_queues[s0] = deque(rec_list)
            self.surv_queues[s1] = deque()

        for idx, m in enumerate(self.survivors):
            z_off = 0.0 if idx == 0 else -5.5
            if self.surv_queues[m]:
                wp = self.surv_queues[m].popleft()
                self.surv_current_wp[m] = wp
                self._dispatch_to_target(
                    m, wp, t_s, self.speed_rec_mps, z_offset=z_off, avoid_passed_pts=self.passed_pts
                )
            else:
                self.surv_current_wp[m] = None

    def step(self, t_s: float, fm: dict) -> list[tuple[str, str]]:
        beacon_updates: list[tuple[str, str]] = []

        if self.phase == "staging":
            if t_s >= self.staging_hold_s:
                self.current_init_wp = self.init_queue.popleft()
                self._dispatch_to_target(
                    self.original_inspector, self.current_init_wp, t_s, self.speed_init_mps, z_offset=-3.5
                )
                self.phase = "initial"
            return beacon_updates

        if self.phase == "initial":
            wp = self.current_init_wp
            if wp is not None and fm["by_agent_target"][self.original_inspector][wp]["steady"]:
                if self.init_hold_start is None:
                    self.init_hold_start = t_s
                if t_s - self.init_hold_start >= self.waypoint_hold_s:
                    new_color = "green" if self.init_status[wp] == "passed" else "red"
                    if self.beacon_states[wp] != new_color:
                        self.beacon_states[wp] = new_color
                        beacon_updates.append((wp, new_color))
                    self.init_hold_start = None
                    if self.init_queue:
                        prev_passed = [w for w, st in self.beacon_states.items() if st == "green"]
                        self.current_init_wp = self.init_queue.popleft()
                        self._dispatch_to_target(
                            self.original_inspector,
                            self.current_init_wp,
                            t_s,
                            self.speed_init_mps,
                            z_offset=-3.5,
                            avoid_passed_pts=prev_passed,
                        )
                    else:
                        self.current_init_wp = None
                        self.dropout_t_s = float(t_s)
                        park_cfg = self.task["dropout"]["park_station"]
                        cur_drop = self.desired_positions_ned(t_s)[self.original_inspector]
                        park_goal = np.array(park_cfg["world_ned_m"], dtype=float)
                        exit_via = [
                            [15.0, 26.0, float(park_goal[2])],
                            [-12.0, -25.0, float(park_goal[2])],
                        ]
                        self._set_leg(
                            self.original_inspector,
                            park_goal,
                            t_s,
                            10.0,
                            via=exit_via,
                            yaw_deg=float(park_cfg["yaw_deg"]),
                            min_dur=3.5,
                        )
                        self.phase = "recovery"
            else:
                self.init_hold_start = None
            return beacon_updates

        if self.phase == "recovery":
            if not self.recovery_dispatched and self.dropout_t_s is not None and t_s >= self.dropout_t_s + 1.00:
                self._dispatch_recovery(t_s)
                self.recovery_dispatched = True
                return beacon_updates

            if not self.recovery_dispatched:
                return beacon_updates

            rec_needed = set(self.failed_pts) | set(self.unvisited_pts)
            for idx, m in enumerate(self.survivors):
                wp = self.surv_current_wp[m]
                if wp is None:
                    continue
                if fm["by_agent_target"][m][wp]["steady"]:
                    if self.surv_hold_start[m] is None:
                        self.surv_hold_start[m] = t_s
                    if t_s - self.surv_hold_start[m] >= self.waypoint_hold_s:
                        if self.beacon_states[wp] != "green":
                            self.beacon_states[wp] = "green"
                            beacon_updates.append((wp, "green"))
                        self.recovered_targets.add(wp)
                        self.surv_hold_start[m] = None
                        if self.surv_queues[m]:
                            nxt = self.surv_queues[m].popleft()
                            self.surv_current_wp[m] = nxt
                            self._dispatch_to_target(
                                m,
                                nxt,
                                t_s,
                                self.speed_rec_mps,
                                z_offset=(0.0 if idx == 0 else -3.5),
                                avoid_passed_pts=self.passed_pts,
                            )
                        else:
                            self.surv_current_wp[m] = None
                else:
                    self.surv_hold_start[m] = None

            if rec_needed.issubset(self.recovered_targets) and not self.recovery_done:
                self.recovery_done = True
                cur_pos = self.desired_positions_ned(t_s)
                r_slots = _rally_slot_map(self.task, self.survivors, cur_pos)
                for idx, m in enumerate(self.survivors):
                    goal = np.array(r_slots[m]["world_ned_m"], dtype=float)
                    via = _safe_via_points(
                        self.task, cur_pos[m], goal, z_offset=(-2.5 if idx == 1 else 0.0), avoid_passed_pts=self.passed_pts
                    )
                    self._set_leg(
                        m,
                        goal,
                        t_s,
                        self.rally_speed_mps,
                        via=via,
                        yaw_deg=float(r_slots[m]["yaw_deg"]),
                    )
                self.phase = "rally"
            return beacon_updates

        if self.phase == "rally":
            if fm["rally_active_steady"]:
                if self.rally_hold_start is None:
                    self.rally_hold_start = t_s
                if t_s - self.rally_hold_start >= self.rally_hold_s:
                    self.rally_done = True
            else:
                self.rally_hold_start = None
        return beacon_updates

    def desired_positions_ned(self, t_s: float) -> dict[str, np.ndarray]:
        out = {}
        for n in self.names:
            leg = self.legs[n]
            u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
            out[n] = _sample_polyline(leg["pts"], _min_jerk(u))
        return out

    def desired_velocities_ned(self, t_s: float) -> dict[str, np.ndarray]:
        eps = 0.01
        p_a = self.desired_positions_ned(max(0.0, t_s - eps))
        p_b = self.desired_positions_ned(t_s + eps)
        dt = (t_s + eps) - max(0.0, t_s - eps)
        out = {}
        for n in self.names:
            leg = self.legs[n]
            u = (t_s - leg["t0"]) / leg["dur"] if leg["dur"] > 0 else 1.0
            out[n] = np.zeros(3, dtype=float) if (u <= 0.0 or u >= 1.0 or leg["dur"] <= 0 or dt <= 0.0) else (p_b[n] - p_a[n]) / dt
        return out

    def desired_yaws_deg(self, t_s: float) -> dict[str, float]:
        out = {}
        for n in self.names:
            y = self.yaws[n]
            u = (t_s - y["t0"]) / y["dur"] if y["dur"] > 0 else 1.0
            dy = wrap(y["y1"] - y["y0"])
            out[n] = wrap(y["y0"] + _min_jerk(u) * dy)
        return out


class DemoVideoWriter:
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
        self.stream.options = {"crf": "27", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts: int | None = None
        self.closed = False

    def add_bgr(self, bgr_img: np.ndarray, stamp_ns: int, zero_ns: int) -> None:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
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


def command_fleet(client, task: dict, planner: BeaconRecoveryPlanner, agents: dict, t_s: float) -> None:
    t_query = t_s + 0.5 * STEP
    tgt_pos = planner.desired_positions_ned(t_query)
    tgt_vel = planner.desired_velocities_ned(t_query)
    tgt_yaw = planner.desired_yaws_deg(t_query)
    for name in task["names"]:
        pos_ue = np.array(ned_m_to_ue_cm(agents[name]["position_world_ned_m"]), dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_pos[name].tolist()), dtype=float)
        ff_ue = np.array([tgt_vel[name][0] * 100.0, tgt_vel[name][1] * 100.0, -tgt_vel[name][2] * 100.0], dtype=float)
        err_ue = tgt_now_ue - pos_ue
        v_cmd_ue = ff_ue + 2.10 * err_ue - 0.40 * (vel_ue - ff_ue)

        yaw_deg = float(agents[name]["yaw_deg"])
        yaw_rad = math.radians(yaw_deg)
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 1200.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 1200.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 450.0, -1.0, 1.0))
        yaw_err = wrap(tgt_yaw[name] - yaw_deg)
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {tgt_yaw[name] - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def overview_camera_spec(task: dict) -> dict:
    ov = task["overview_camera"]
    eye, look = list(ov["eye_ned_m"]), list(ov["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": euler_zyx_to_quat(0.0, math.degrees(pitch), math.degrees(yaw)),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def _draw_minimap(
    canvas: np.ndarray,
    task: dict,
    agents: dict,
    beacon_states: dict[str, str],
    dropout_agent: str,
    dropped: bool,
    x0: int,
    y0: int,
    w: int,
    h: int,
) -> None:
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "PLANT XY MAP (+Y N^, +X E->)", (x0 + 10, y0 + 20), font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm: float, ym: float) -> tuple[int, int]:
        u = (xm - (-15.0)) / 130.0
        v = (55.0 - ym) / 118.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    rz = task["rally_zone"]
    r1 = to_px(rz["x_ned_m_range"][0], rz["y_ned_m_range"][1])
    r2 = to_px(rz["x_ned_m_range"][1], rz["y_ned_m_range"][0])
    cv2.rectangle(canvas, r1, r2, (32, 54, 48), -1)
    cv2.rectangle(canvas, r1, r2, (52, 211, 153), 1)

    for tid in task["target_order"]:
        tx, ty = task["targets"][tid]["center_2d_ned_m"]
        pt = to_px(tx, ty)
        st = beacon_states.get(tid, "off")
        bcol = (60, 220, 80) if st == "green" else ((60, 60, 245) if st == "red" else (120, 130, 145))
        cv2.circle(canvas, pt, 7, bcol, -1, cv2.LINE_AA)
        cv2.putText(canvas, tid, (pt[0] + 8, pt[1] + 4), font, 0.34, bcol, 1, cv2.LINE_AA)

    for n in task["names"]:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        lbl = f"{n[-1]}(X)" if (dropped and n == dropout_agent) else n[-1]
        cv2.putText(canvas, lbl, (pt[0] + 7, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr: dict,
    task: dict,
    agents: dict,
    elapsed_s: float,
    milestones: dict,
    *,
    fm: dict | None = None,
    dropout_agent: str = "Drone1",
    beacon_states: dict[str, str] | None = None,
    rally_hold_s: float = 0.0,
) -> np.ndarray:
    if fm is None:
        fm = frame_metrics(task, agents, dropout_agent=dropout_agent)
    if beacon_states is None:
        beacon_states = {t: "off" for t in task["target_order"]}

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = task["criteria"]
    dropped = "dropout_safe_park" in milestones or "initial_inspection_and_beacons" in milestones

    if "rally_2drone_formation_hold" in milestones:
        status_text = f"ALL GREEN  |  2-DRONE RALLY PASS ({rally_hold_s:.2f}s)"
        status_color = (52, 211, 153)
    elif "recovery_all_green_no_revisit" in milestones:
        status_text = f"ALL 4 GREEN -> 2-DRONE RALLY ({rally_hold_s:.2f}s / {c['rally_hold_s']:.1f}s)"
        status_color = (52, 211, 153)
    elif "dropout_safe_park" in milestones:
        status_text = "SURVIVORS SPLITTING: RE-INSPECT RED + UNVISITED (NO REVISIT)"
        status_color = (87, 222, 255)
    elif "initial_inspection_and_beacons" in milestones:
        status_text = f"{dropout_agent} FAULT EXIT -> SAFE OUTER PARK"
        status_color = (248, 113, 113)
    else:
        status_text = "INITIAL INSPECTION: T1 PASS (GREEN) -> T2 FAULT (RED)"
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-11 (S2) CHEMICAL PLANT 3D BEACON RECOVERY",
                (18, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (970, 30), font, 0.50, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (690, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  MAP_CHEMICALPLANT_1: BLDG 03 & 3 TOWERS (3D BEACONS)",
                (24, 78), font, 0.42, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(task["names"]):
        y0 = 44 + idx * 258
        accent = DRONE_COLORS_BGR[name]
        role_txt = "FAULT / PARKED" if (dropped and name == dropout_agent) else "ACTIVE INSPECTOR"
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  [{role_txt}]", (1296, y0 + 18), font, 0.44, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (396, 222), interpolation=cv2.INTER_AREA)
        canvas[y0 + 30:y0 + 252, 1288:1684] = fpv
        cv2.rectangle(canvas, (1692, y0 + 30), (1912, y0 + 252), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        strip = [
            (f"X/Y:{px:5.1f},{py:5.1f}", (226, 232, 240)),
            (f"AGL:{am['agl_m']:5.1f}m", accent),
            (f"Spd:{am['speed_mps']:4.2f}m/s", (203, 213, 225)),
            (f"Yaw:{am['yaw_deg']:+6.1f}d", (203, 213, 225)),
            (f"Clr:{am['min_mast_clearance_m']:4.1f}m", (52, 211, 153)),
            (f"Col:{'YES' if agents[name]['collision'] else '0'}", (248, 113, 113) if agents[name]["collision"] else (52, 211, 153)),
        ]
        for s_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1702, y0 + 58 + s_idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (1290, 824), (1910, 1064), (24, 30, 40), -1)
    cv2.rectangle(canvas, (1290, 824), (1910, 828), (87, 222, 255), -1)
    cv2.putText(canvas, "3D BEACON STATUS LEDGER (T1..T4)", (1306, 856), font, 0.46, (87, 222, 255), 1, cv2.LINE_AA)
    for t_idx, tid in enumerate(task["target_order"]):
        st = beacon_states.get(tid, "off").upper()
        bcol = (60, 220, 80) if st == "GREEN" else ((60, 60, 245) if st == "RED" else (160, 170, 185))
        lbl = task["targets"][tid]["label"]
        cv2.putText(canvas, f"{tid} ({lbl}): {st}", (1310, 896 + t_idx * 38), font, 0.42, bcol, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("initial_inspection_and_beacons", "1. INIT T1/T2"),
        ("dropout_safe_park", "2. DROPOUT PARK"),
        ("recovery_all_green_no_revisit", "3. ALL GREEN"),
        ("rally_2drone_formation_hold", "4. RALLY HOLD"),
    )
    pill_w = 240
    for idx, (m_key, label) in enumerate(pills):
        px = 18 + idx * (pill_w + 10)
        py = 776
        done = m_key in milestones
        bg = (22, 78, 56) if done else (32, 40, 52)
        bd = (52, 211, 153) if done else (74, 88, 108)
        fg = (236, 253, 245) if done else (148, 163, 184)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 34), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 34), bd, 1)
        cv2.putText(canvas, label, (px + 12, py + 23), font, 0.42, fg, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (18, 824), (860, 1064), (24, 30, 40), -1)
    cv2.rectangle(canvas, (18, 824), (860, 1064), (50, 62, 78), 1)
    hud_lines = [
        (f"Max Concurrency: {fm['max_concurrency_observed']} (<=1)  |  Min Sep: {fm['min_pair_m']:.2f}m (>=2.0m)", (235, 242, 248), 0.48, 1),
        (f"Downwash Clear: {fm['min_downwash_clearance_m']:+.2f}m  |  Min AGL: {fm['min_agl_m']:.2f}m  |  Min Mast Clr: {fm['min_mast_clearance_m']:.1f}m", (52, 211, 153), 0.45, 1),
        (f"Rally Spacing: {fm['rally_pair_spacing_m']:.2f}m  |  Rally Hold: {rally_hold_s:.2f}s / {c['rally_hold_s']:.1f}s", (203, 213, 225), 0.45, 1),
        (f"UnrealZoo UE 5.7 Map_ChemicalPlant_1  |  3 Drones  |  10 Hz Lockstep", (148, 163, 184), 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(hud_lines):
        cv2.putText(canvas, text, (34, 868 + idx * 48), font, sc, col, th, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, beacon_states, dropout_agent, dropped, 876, 824, 390, 240)
    return canvas


def simulate_reference_trajectory(
    task: dict,
    *,
    original_inspector: str | None = None,
    survivors: tuple[str, str] | None = None,
    initial_positions_ned: dict[str, list[float]] | None = None,
) -> tuple[list[dict], dict]:
    planner = BeaconRecoveryPlanner(
        task,
        original_inspector=original_inspector,
        survivors=survivors,
        initial_positions_ned=initial_positions_ned,
    )
    beacons = {tid: {**compute_beacon_geometry(task, tid), "final_state": "off"} for tid in task["target_order"]}
    cam_cfg = task["camera_mount"]
    frames = []
    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    for idx in range(1200):
        t_s = idx * STEP
        stamp = zero_ns + idx * step_ns
        pos_map = planner.desired_positions_ned(t_s)
        vel_map = planner.desired_velocities_ned(t_s)
        yaw_map = planner.desired_yaws_deg(t_s)
        agents = {}
        for n in task["names"]:
            p = pos_map[n].tolist()
            v = vel_map[n].tolist()
            y = yaw_map[n]
            agents[n] = {
                "position_world_ned_m": p,
                "position_ue_cm": ned_m_to_ue_cm(p),
                "velocity_world_ned_mps": v,
                "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, y),
                "yaw_deg": y,
                "collision": False,
                "camera": {
                    "position_world_ned_m": p,
                    "quaternion_xyzw": euler_zyx_to_quat(0.0, float(cam_cfg["pitch_deg"]), y),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        fm = frame_metrics(task, agents, dropout_agent=planner.original_inspector, survivors=planner.survivors)
        updates = planner.step(t_s, fm)
        for tid, col in updates:
            beacons[tid]["final_state"] = col
        frames.append({
            "frame": idx,
            "simulation_timestamp_ns": stamp,
            "t_s": t_s,
            "beacon_states": dict(planner.beacon_states),
            "agents": agents,
        })
        if planner.rally_done:
            break
    return frames, {"status_beacons": beacons}
