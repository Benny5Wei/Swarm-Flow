"""Role-agnostic 3D-beacon recovery planner, AirSim tracker, and 1080p HUD for CoFly-S L3-11 (Coast)."""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
if (DATA / "service").is_dir():
    sys.path.insert(0, str(DATA / "service"))
    try:
        import cosysairsim as air  # noqa: E402
        from image_capture import ImageCapture  # noqa: E402
        from landmark_framing import quaternion, xyz  # noqa: E402
        from runtime import CameraRig, apply_collection_lighting  # noqa: E402
    except Exception:  # pragma: no cover - offline unit test environments without airsim
        air = None
        ImageCapture = None
        CameraRig = None
        apply_collection_lighting = None
        quaternion = xyz = None
else:  # pragma: no cover
    air = None
    ImageCapture = None
    CameraRig = None
    apply_collection_lighting = None
    quaternion = xyz = None

from evaluator import (  # noqa: E402
    compute_beacon_geometry,
    euler_zyx_to_quat,
    frame_metrics,
    inward_yaw_deg,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
MAX_SPEED_MPS = 13.5

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_BGR = {
    "Drone1": (113, 113, 248),  # Coral-Red
    "Drone2": (255, 222, 87),   # Cyan-Blue
    "Drone3": (153, 211, 52),   # Emerald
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
    """Return `(min_dist_2d, t_proj)` from point `p` to segment `a->b`."""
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
    clear_r: float = 20.5,
    avoid_passed_pts: list[str] | None = None,
) -> list[list[float]]:
    """Compute shortest 2D obstacle-free detour waypoints via visibility-ring Dijkstra."""
    import heapq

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
        r_req = max(clear_r, min(22.0, end_d - 0.8)) if (mxy in passed_xys and end_d > clear_r + 0.8) else clear_r
        obstacles.append((mxy[0], mxy[1], r_req))
        seen_xy.add(mxy)
    for m in task.get("all_coast_turbine_masts_xy_m", []):
        mxy = (float(m[0]), float(m[1]))
        if mxy not in seen_xy:
            obstacles.append((mxy[0], mxy[1], clear_r))
            seen_xy.add(mxy)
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
        if abs(z_offset) > 0.25 and math.dist(a, b) > 12.0:
            return [[0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), z_mid]]
        return []

    nodes: list[tuple[float, float]] = [a, b]
    min_x = min(a[0], b[0]) - 60.0
    max_x = max(a[0], b[0]) + 60.0
    min_y = min(a[1], b[1]) - 60.0
    max_y = max(a[1], b[1]) + 60.0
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
    via_xy = [nodes[i] for i in path_idx[1:-1]]
    return [[px, py, z_mid] for px, py in via_xy]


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
    if d_direct <= d_flip:
        return {m0: slots[0], m1: slots[1]}
    return {m0: slots[1], m1: slots[0]}


class BeaconRecoveryPlanner:
    """Role-agnostic closed-loop planner for L3-11 Coast 4-landmark 3D status beacon recovery."""

    def __init__(
        self,
        task: dict,
        *,
        original_inspector: str | None = None,
        survivors: tuple[str, str] | None = None,
        initial_positions_ned: dict[str, list[float]] | None = None,
        speed_init_mps: float = 9.0,
        speed_rec_mps: float = 8.5,
        rally_speed_mps: float = 9.0,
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

        self.legs: dict[str, dict] = {}
        self.yaws: dict[str, dict] = {}
        for n in self.names:
            p0 = np.array(init_pos[n], dtype=float)
            self.legs[n] = {"t0": 0.0, "dur": 0.1, "pts": [p0, p0.copy()]}
            self.yaws[n] = {"t0": 0.0, "dur": 0.1, "y0": 0.0, "y1": 0.0}

        self.beacon_states: dict[str, str] = {tid: "off" for tid in self.target_order}
        self.phase = "staging"
        self.init_queue: deque[str] = deque([*self.passed_pts, *self.failed_pts])
        self.current_init_wp: str | None = None
        self.init_hold_start: float | None = None
        self.dropout_t_s: float | None = None

        self.surv_queues: dict[str, deque[str]] = {m: deque() for m in self.survivors}
        self.surv_current_wp: dict[str, str | None] = {m: None for m in self.survivors}
        self.surv_hold_start: dict[str, float | None] = {m: None for m in self.survivors}
        self.surv_dispatched_rally: dict[str, bool] = {m: False for m in self.survivors}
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
        """Split failed + unvisited targets cleanly across the 2 survivors (max_concurrency <= 1)."""
        rec_list = [*self.failed_pts, *self.unvisited_pts]
        s0, s1 = self.survivors
        if len(rec_list) >= 2:
            # Give s0 the failed tower(s) + earlier unvisited, s1 the furthest/last unvisited tower(s)
            split_idx = max(1, len(rec_list) - 1)
            self.surv_queues[s0] = deque(rec_list[:split_idx])
            self.surv_queues[s1] = deque(rec_list[split_idx:])
        else:
            self.surv_queues[s0] = deque(rec_list)
            self.surv_queues[s1] = deque()

        for idx, m in enumerate(self.survivors):
            z_off = 0.0 if idx == 0 else -3.5
            if self.surv_queues[m]:
                wp = self.surv_queues[m].popleft()
                self.surv_current_wp[m] = wp
                self._dispatch_to_target(
                    m, wp, t_s, self.speed_rec_mps, z_offset=z_off, avoid_passed_pts=self.passed_pts
                )
            else:
                self.surv_current_wp[m] = None

    def step(self, t_s: float, fm: dict) -> list[tuple[str, str]]:
        """Advance planner state machine from live `fm`; return list of `(tid, new_color)` beacon updates."""
        beacon_updates: list[tuple[str, str]] = []

        if self.phase == "staging":
            if t_s >= self.staging_hold_s:
                self.current_init_wp = self.init_queue.popleft()
                self._dispatch_to_target(self.original_inspector, self.current_init_wp, t_s, self.speed_init_mps)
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
                        self.current_init_wp = self.init_queue.popleft()
                        self._dispatch_to_target(
                            self.original_inspector,
                            self.current_init_wp,
                            t_s,
                            self.speed_init_mps,
                            z_offset=-2.5,
                        )
                    else:
                        # Primary inspector triggers fault exit radially outward to outer park
                        self.current_init_wp = None
                        self.dropout_t_s = float(t_s)
                        park_cfg = self.task["dropout"]["park_station"]
                        cur_drop = self.desired_positions_ned(t_s)[self.original_inspector]
                        park_goal = np.array(park_cfg["world_ned_m"], dtype=float)
                        exit_via = [
                            [0.5 * (float(cur_drop[0]) + float(park_goal[0])) - 4.0, min(float(cur_drop[1]), 4.0), -18.0],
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
            # Give exiting inspector 1.0s head-start to climb above transit layer before survivors depart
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
            b = _min_jerk(u)
            out[n] = _sample_polyline(leg["pts"], b)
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
            if u <= 0.0 or u >= 1.0 or leg["dur"] <= 0 or dt <= 0.0:
                out[n] = np.zeros(3, dtype=float)
            else:
                out[n] = (p_b[n] - p_a[n]) / dt
        return out

    def desired_yaws_deg(self, t_s: float) -> dict[str, float]:
        out = {}
        for n in self.names:
            y = self.yaws[n]
            u = (t_s - y["t0"]) / y["dur"] if y["dur"] > 0 else 1.0
            b = _min_jerk(u)
            dy = wrap(y["y1"] - y["y0"])
            out[n] = wrap(y["y0"] + b * dy)
        return out


def overview_camera_spec(task: dict) -> dict:
    """Compute world NED pose and intrinsics for the static Coast overview camera."""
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


def setup_cameras(client, task: dict, spawn_origins: dict) -> tuple:
    """Configure fixed forward+6deg onboard RGB cameras and static Coast overview camera."""
    cam_cfg = task["camera_mount"]
    ov_cfg = task["overview_camera"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in task["names"]:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye, look = ov_cfg["eye_ned_m"], ov_cfg["look_ned_m"]
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    anchor_drone = task["names"][0]
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name=anchor_drone,
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name=anchor_drone)
    readback = client.simGetCameraInfo("overview", vehicle_name=anchor_drone)
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins[anchor_drone], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov_cfg["size_px"]),
    }
    return ImageCapture(client, tuple(task["names"]), mode="batch"), overview


def read_observations(client, task: dict, spawn_origins: dict) -> tuple[int, dict]:
    """Read synchronized kinematics and collision state across all paused Coast drones."""
    agents = {}
    stamps = []
    for name in task["names"]:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        st = client.getMultirotorState(vehicle_name=name)
        home = spawn_origins[name]
        col = client.simGetCollisionInfo(vehicle_name=name)
        agents[name] = {
            "position_world_ned_m": [h + p for h, p in zip(home, xyz(k.position))],
            "velocity_world_ned_mps": xyz(k.linear_velocity),
            "quaternion_xyzw": quaternion(k.orientation),
            "landed_state": int(st.landed_state),
            "collision": bool(col.has_collided),
            "collision_object": col.object_name,
        }
        stamps.append(int(st.timestamp))
    if len(set(stamps)) != 1 or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized drone state: {stamps}")
    return stamps[0], agents


def read_images(capture, task: dict, spawn_origins: dict, agents: dict, stamp: int) -> dict:
    """Read synchronized RGB camera frames (RGB->BGR) for Drone1..3 and overview."""
    _, channels, responses, _, _ = next(capture.groups())
    hfov = float(task["camera_mount"]["hfov_deg"])
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        rgb = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        images[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def command_fleet(client, task: dict, planner: BeaconRecoveryPlanner, agents: dict, t_s: float) -> None:
    """Send closed-loop feedforward + PD velocity commands with smooth target-facing yaw."""
    t_query = t_s + 0.5 * STEP
    tgt_pos = planner.desired_positions_ned(t_query)
    tgt_vel = planner.desired_velocities_ned(t_query)
    tgt_yaw = planner.desired_yaws_deg(t_query)
    for name in task["names"]:
        pos = np.array(agents[name]["position_world_ned_m"], dtype=float)
        vel = np.array(agents[name]["velocity_world_ned_mps"], dtype=float)
        velocity = tgt_vel[name] + 3.00 * (tgt_pos[name] - pos) - 0.40 * (vel - tgt_vel[name])
        spd = float(np.linalg.norm(velocity))
        if spd > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / spd
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(tgt_yaw[name])),
            vehicle_name=name,
        )


def prepare_lighting(client) -> None:
    """Configure deterministic Coast daylight and disable motion blur/DOF."""
    apply_collection_lighting(client, {"scene_id": "coast", "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)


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
    """Top-down Coast 4-landmark XY map (+N up, +E right)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "COAST 4-LANDMARK XY MAP (+N UP, +E RIGHT)", (x0 + 10, y0 + 19),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 26, 12
    # X (North) in [-28, 102] (130 m), Y (East) in [-34, 86] (120 m)
    scale = min((w - pad_l - pad_r) / 120.0, (h - pad_t - pad_b) / 130.0)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(cx + (wy - 26.0) * scale)), int(round(cy - (wx - 37.0) * scale))

    rz = task["rally_zone"]
    p_tl = to_px(rz["x_ned_m_range"][1], rz["y_ned_m_range"][0])
    p_br = to_px(rz["x_ned_m_range"][0], rz["y_ned_m_range"][1])
    cv2.rectangle(canvas, p_tl, p_br, (24, 58, 48), -1)
    cv2.rectangle(canvas, p_tl, p_br, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY", (p_tl[0] + 3, p_tl[1] + 12), font, 0.30, (52, 211, 153), 1, cv2.LINE_AA)

    pk = task["dropout"]["park_station"]["world_ned_m"]
    pk_pt = to_px(pk[0], pk[1])
    cv2.rectangle(canvas, (pk_pt[0] - 9, pk_pt[1] - 8), (pk_pt[0] + 9, pk_pt[1] + 8), (65, 36, 55), -1)
    cv2.rectangle(canvas, (pk_pt[0] - 9, pk_pt[1] - 8), (pk_pt[0] + 9, pk_pt[1] + 8), (113, 113, 248), 1)
    cv2.putText(canvas, "PARK", (pk_pt[0] + 11, pk_pt[1] + 4), font, 0.31, (113, 113, 248), 1, cv2.LINE_AA)

    for tid in task["target_order"]:
        mx, my = task["targets"][tid]["center_2d_ned_m"]
        pt = to_px(mx, my)
        st = beacon_states.get(tid, "off")
        if st == "green":
            col, tag = (52, 211, 153), f"{tid}[GRN]"
        elif st == "red":
            col, tag = (80, 80, 252), f"{tid}[RED]"
        else:
            col, tag = (150, 165, 180), f"{tid}[--]"
        cv2.circle(canvas, pt, 7, col, -1 if st != "off" else 2, cv2.LINE_AA)
        cv2.putText(canvas, tag, (pt[0] + 9, pt[1] + 4), font, 0.32, col, 1, cv2.LINE_AA)

    for n in task["names"]:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = (140, 140, 150) if (n == dropout_agent and dropped) else DRONE_COLORS_BGR.get(n, (226, 232, 240))
        cv2.circle(canvas, pt, 4, col, -1, cv2.LINE_AA)
        lbl = f"D{n[-1]}x" if (n == dropout_agent and dropped) else f"D{n[-1]}"
        cv2.putText(canvas, lbl, (pt[0] - 10, pt[1] - 6), font, 0.33, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr: dict,
    task: dict,
    agents: dict,
    elapsed_s: float,
    milestones: dict,
    *,
    fm: dict | None = None,
    dropout_agent: str | None = None,
    beacon_states: dict[str, str] | None = None,
    rally_hold_s: float = 0.0,
) -> np.ndarray:
    """Compose crisp 1920x1080 BGR composite frame: Coast overview + 3 FPVs + 3D beacon status HUD."""
    names = list(task["names"])
    target_order = list(task["target_order"])
    if dropout_agent is None:
        dropout_agent = names[0]
    rem = [n for n in names if n != dropout_agent]
    survivors = (rem[0], rem[1])

    if fm is None:
        fm = frame_metrics(task, agents, dropout_agent=dropout_agent, survivors=survivors)
    beacon_states = beacon_states or {tid: "off" for tid in target_order}
    dropped = "initial_inspection_and_beacons" in milestones

    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if "rally_2drone_formation_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  2-DRONE RALLY HOLD {rally_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "recovery_all_green_no_revisit" in milestones:
        status_text = "ALL 4 BEACONS GREEN -> 2-DRONE RALLY"
        status_color = (87, 222, 255)
    elif "dropout_safe_park" in milestones:
        status_text = "RECOVER RED T2 + UNVISITED T3/T4 (NEVER REVISIT T1)"
        status_color = (255, 222, 87)
    elif "initial_inspection_and_beacons" in milestones:
        status_text = "T1:GREEN  T2:RED FAULT -> RADIAL FAULT EXIT"
        status_color = (102, 165, 255)
    else:
        status_text = "INITIAL INSPECTION: T1 LIGHTHOUSE + T2 TURBINE"
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-11 BEACON RECOVERY (COAST 4 LANDMARKS)",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (960, 30), font, 0.52, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (735, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  COAST.UMAP LIGHTHOUSE (T1) + 3 FRONT-ROW TURBINES (T2..T4)",
                (24, 78), font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(names):
        y0 = 44 + idx * 284
        accent = DRONE_COLORS_BGR.get(name, (226, 232, 240))
        role = "Primary / Dropout" if name == dropout_agent else "Survivor / Recovery"
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}", (1296, y0 + 19), font, 0.47, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (440, 248), interpolation=cv2.INTER_AREA)
        canvas[y0 + 26:y0 + 274, 1280:1720] = fpv
        cv2.rectangle(canvas, (1720, y0 + 26), (1920, y0 + 274), (22, 27, 35), -1)

        px, py, pz = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        if name == dropout_agent and dropped:
            if fm["dropout_min_target_dist_m"] >= 15.0 and fm["dropout_speed_mps"] <= 0.45:
                tgt_lbl, tgt_col = "PARKED", (113, 113, 248)
            else:
                tgt_lbl, tgt_col = "EXITING", (102, 165, 255)
        else:
            at = [w for w in target_order if fm["by_agent_target"][name][w]["on_station"]]
            if at:
                tgt_lbl, tgt_col = f"AT {at[0]}", (52, 211, 153)
            elif name in survivors and am["in_rally_zone"] and fm["rally_active_ok"]:
                tgt_lbl, tgt_col = "RALLY", (87, 222, 255)
            else:
                tgt_lbl, tgt_col = "TRANSIT", (255, 209, 102)

        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:5.1f} Y:{py:5.1f}", (226, 232, 240)),
            (f"Alt:{-pz:4.1f}m", accent),
            (f"Spd:{am['speed_mps']:4.2f}m/s", (203, 213, 225)),
            (f"Yaw:{am['yaw_deg']:+5.1f}d", (203, 213, 225)),
            (f"AGL:{am['agl_m']:4.1f}m", (203, 213, 225)),
            (f"St: {tgt_lbl}", tgt_col),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1730, y0 + 54 + r_idx * 33), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("initial_inspection_and_beacons", "1. T1:GRN T2:RED"),
        ("dropout_safe_park", "2. OUTER PARK"),
        ("recovery_all_green_no_revisit", "3. ALL GREEN"),
        ("rally_2drone_formation_hold", "4. 2-DRONE RALLY"),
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
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(
        canvas, task, agents, beacon_states,
        dropout_agent, dropped, 16, 834, 544, 232,
    )

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)

    b_tags = "  ".join(
        f"{tid}:{'GRN' if beacon_states.get(tid) == 'green' else ('RED' if beacon_states.get(tid) == 'red' else 'OFF')}"
        for tid in target_order
    )
    any_col = any(agents[n]["collision"] for n in names)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    lines = [
        ("3D STATUS BEACON LEDGER & SAFETY AUDIT", (87, 222, 255), 0.47, 2),
        (f"Beacons: {b_tags}", (226, 232, 240), 0.41, 1),
        (f"Max Concurrency: {fm['max_concurrency_observed']}/1  |  Drop Dist: {fm['dropout_min_target_dist_m']:.1f}m (>=15m)",
         (52, 211, 153) if fm["max_concurrency_observed"] <= 1 else (248, 113, 113), 0.38, 1),
        (f"Rally Hold: {rally_hold_s:.2f}s/{task['criteria']['rally_hold_s']:.1f}s  |  PairSep:{fm['rally_pair_spacing_m']:.2f}m  dZ:{fm['rally_z_spread_m']:.2f}m",
         (203, 213, 225), 0.38, 1),
        (f"MinSep:{fm['min_pair_m']:.2f}m (>=2.0)  DW:{fm['min_downwash_clearance_m']:+.2f}m  Mast:{fm['min_mast_clearance_m']:.1f}m  Col:{'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.38, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 902), (1920, 902), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 914), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 914), (1904, 918), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        ("Scene: AirSim Coast.umap (UE 5.8.3)  |  T1 Lighthouse + T2..T4 Turbines", (203, 213, 225), 0.38, 1),
        ("Recover Red T2 + Unvisited T3..T4 | Never Revisit Green T1 | 2-Rally", status_color, 0.37, 1),
        (f"Role-Agnostic  |  Synced {HZ}Hz  |  Observation-Driven", (203, 213, 225), 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 950 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas


def simulate_reference_trajectory(
    task: dict,
    *,
    original_inspector: str | None = None,
    survivors: tuple[str, str] | None = None,
    initial_positions_ned: dict[str, list[float]] | None = None,
    max_steps: int = 1200,
) -> tuple[list[dict], dict]:
    """Simulate closed-loop planner deterministically for verification & role/status-permutation tests."""
    names = list(task["names"])
    if original_inspector is None:
        original_inspector = names[0]
    if survivors is None:
        rem = [n for n in names if n != original_inspector]
        survivors = (rem[0], rem[1])

    planner = BeaconRecoveryPlanner(
        task,
        original_inspector=original_inspector,
        survivors=survivors,
        initial_positions_ned=initial_positions_ned,
    )
    pitch_deg = float(task["camera_mount"]["pitch_deg"])
    hfov_deg = float(task["camera_mount"]["hfov_deg"])
    size_px = list(task["camera_mount"]["size_px"])

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    frames = []
    for idx in range(max_steps):
        stamp_ns = zero_ns + idx * step_ns
        t_s = idx * STEP
        pos_map = planner.desired_positions_ned(t_s)
        vel_map = planner.desired_velocities_ned(t_s)
        yaw_map = planner.desired_yaws_deg(t_s)
        agents = {}
        for name in names:
            pos = pos_map[name].tolist()
            vel = vel_map[name].tolist()
            yaw = float(yaw_map[name])
            agents[name] = {
                "position_world_ned_m": pos,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw),
                "landed_state": 1,
                "collision": False,
                "camera": {
                    "position_world_ned_m": pos,
                    "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw),
                    "hfov_deg": hfov_deg,
                    "size_px": size_px,
                    "simulation_timestamp_ns": stamp_ns,
                },
            }
        fm = frame_metrics(
            task,
            agents,
            dropout_agent=original_inspector,
            survivors=survivors,
        )
        planner.step(t_s, fm)
        frames.append({
            "frame": idx,
            "simulation_timestamp_ns": stamp_ns,
            "t_s": t_s,
            "beacon_states": dict(planner.beacon_states),
            "agents": agents,
        })
        if planner.rally_done and planner.rally_hold_start is not None and t_s - planner.rally_hold_start >= planner.rally_hold_s + 0.3:
            break

    scene_objects = {
        "status_beacons": {
            tid: {
                **compute_beacon_geometry(task, tid),
                "initial_state": "off",
                "final_state": planner.beacon_states[tid],
            }
            for tid in task["target_order"]
        }
    }
    return frames, scene_objects
