"""Closed-loop controller, progress-triggered alarm beacons, and 1080p HUD for L3-14 (S3 Cabin_Lake)."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    frame_metrics,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

T_STAGING_S = 0.40
T_S1_TRANSIT_S = 2.60
T_S2_TRANSIT_S = 5.40
T_S3_TRANSIT_S = 6.80
T_S4_TRANSIT_S = 6.20
T_RET_HOLD_S = 2.20

TOTAL_MOTION_S = 44.0

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
    "Drone4": (182, 114, 244),
}

CUBE_BP_PATH = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"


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
        self.stream.options = {"crf": "23", "preset": "fast", "threads": "2", "bf": "0"}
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


class ProgressAlarmTracker:
    """Progress-triggered sequential red-beacon flash controller across C1..C3."""

    def __init__(self, task, *, flash_duration_s=1.40, inter_gap_s=0.30):
        self.task = task
        self.alarm_order = list(task["alarm_order"])
        self.flash_duration_s = float(flash_duration_s)
        self.inter_gap_s = float(inter_gap_s)
        self.next_idx = 0
        self.active_station = None
        self.active_on_s = None
        self.last_off_s = None
        self.completed = []

    @property
    def all_extinguished(self):
        return self.next_idx >= len(self.alarm_order) and self.active_station is None

    @property
    def all_flashes(self):
        flashes = list(self.completed)
        if self.active_station is not None:
            flashes.append({
                "station": self.active_station,
                "t_on_s": self.active_on_s,
                "t_off_s": None,
                "triggered_by_fov": True,
            })
        return flashes

    def step(self, t_s, fm, patrol_active):
        if self.active_station is not None:
            if t_s - self.active_on_s >= self.flash_duration_s - 1e-9:
                self.completed.append({
                    "station": self.active_station,
                    "t_on_s": float(self.active_on_s),
                    "t_off_s": float(t_s),
                    "triggered_by_fov": True,
                })
                self.active_station = None
                self.active_on_s = None
                self.last_off_s = float(t_s)

        if self.active_station is None and self.next_idx < len(self.alarm_order) and patrol_active:
            gap_ok = (self.last_off_s is None) or (t_s - self.last_off_s >= self.inter_gap_s - 1e-9)
            cand = self.alarm_order[self.next_idx]
            any_steady_obs = any(
                fm["pair_stations"][tag][sname]["steady"]
                for tag in ("Pair1", "Pair2")
                for sname in self.task["alarm_candidates"]
            )
            if gap_ok and fm["station_in_frame"][cand]["any_drone"] and any_steady_obs and fm["lanes_ok"]:
                self.active_station = cand
                self.active_on_s = float(t_s)
                self.next_idx += 1

        return self.active_station


def build_scene_props_metadata(task):
    vis = task["beacon_visuals"]
    towers = {}
    for sname in task["station_order"]:
        st = task["stations"][sname]
        towers[sname] = {
            "spawned": True,
            "center_world_ned_m": list(st["pos_ned_m"]),
            "tower_rgb": list(vis["tower_shaft_rgb"]),
            "beacon_rgb": list(vis["alarm_beacon_rgb"]),
        }
    return {"towers": towers}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _lerp_pos(p0, p1, blend):
    return [float(p0[i] + blend * (p1[i] - p0[i])) for i in range(3)]


def _lerp_yaw(y0, y1, blend):
    return wrap(y0 + blend * wrap(y1 - y0))


def _station_pose_map(task):
    """Pair1 (inner Y lane) and Pair2 (outer Y lane) alternating westward C1->C2->C3->C4."""
    corr = task["corridor"]
    iy0, iy1 = corr["inner_y_slots_m"]
    oy0, oy1 = corr["outer_y_slots_m"]
    pz = float(corr["patrol_z_ned_m"])
    pyaw = float(corr["patrol_yaw_deg"])
    stg_x = float(corr["staging_x_ned_m"])

    c1_x = float(task["stations"]["C1"]["standoff_x_ned_m"])
    c2_x = float(task["stations"]["C2"]["standoff_x_ned_m"])
    c3_x = float(task["stations"]["C3"]["standoff_x_ned_m"])
    c4_x = float(task["stations"]["C4"]["standoff_x_ned_m"])

    poses = {
        "staging": {
            "Drone1": ([stg_x, iy0, pz], pyaw),
            "Drone2": ([stg_x, iy1, pz], pyaw),
            "Drone3": ([stg_x, oy0, pz], pyaw),
            "Drone4": ([stg_x, oy1, pz], pyaw),
        },
        "c1": {
            "Drone1": ([c1_x, iy0, pz], pyaw),
            "Drone2": ([c1_x, iy1, pz], pyaw),
            "Drone3": ([stg_x, oy0, pz], pyaw),
            "Drone4": ([stg_x, oy1, pz], pyaw),
        },
        "c2": {
            "Drone1": ([c1_x, iy0, pz], pyaw),
            "Drone2": ([c1_x, iy1, pz], pyaw),
            "Drone3": ([c2_x, oy0, pz], pyaw),
            "Drone4": ([c2_x, oy1, pz], pyaw),
        },
        "c3": {
            "Drone1": ([c3_x, iy0, pz], pyaw),
            "Drone2": ([c3_x, iy1, pz], pyaw),
            "Drone3": ([c2_x, oy0, pz], pyaw),
            "Drone4": ([c2_x, oy1, pz], pyaw),
        },
        "c4": {
            "Drone1": ([c3_x, iy0, pz], pyaw),
            "Drone2": ([c3_x, iy1, pz], pyaw),
            "Drone3": ([c4_x, oy0, pz], pyaw),
            "Drone4": ([c4_x, oy1, pz], pyaw),
        },
    }
    return poses


def desired_state_ned(task, t_s, phase_state=None):
    """Reference NED state: Pair1/Pair2 relay C1..C4; Pair2 (末班组 at C4) returns directly to earliest alarm."""
    ps = phase_state or {}
    poses = _station_pose_map(task)
    corr = task["corridor"]
    earliest = task["expected_earliest_station"]
    target_x = float(task["stations"][earliest]["standoff_x_ned_m"])
    ret_z = float(corr["return_z_ned_m"])
    ret_yaw = float(corr["return_yaw_deg"])
    express_y = float(corr["express_return_y_ned_m"])

    def static_phase(pname, label):
        return (
            {n: list(poses[pname][n][0]) for n in NAMES},
            {n: float(poses[pname][n][1]) for n in NAMES},
            label,
        )

    def interp_phase(p_from, p_to, blend, label):
        return (
            {n: _lerp_pos(poses[p_from][n][0], poses[p_to][n][0], blend) for n in NAMES},
            {n: _lerp_yaw(poses[p_from][n][1], poses[p_to][n][1], blend) for n in NAMES},
            label,
        )

    if t_s <= T_STAGING_S:
        return static_phase("staging", "0. STAGING AT EAST LAGOON")

    t1_end = T_STAGING_S + T_S1_TRANSIT_S
    if t_s <= t1_end:
        return interp_phase("staging", "c1", _min_jerk((t_s - T_STAGING_S) / T_S1_TRANSIT_S), "1. PAIR1 -> C1 CABIN")

    c1_t = ps.get("c1_t")
    if c1_t is None or t_s <= c1_t + 0.15:
        return static_phase("c1", "1. PAIR1 WATCH @ C1")

    t2_start = c1_t + 0.15
    t2_end = t2_start + T_S2_TRANSIT_S
    if t_s <= t2_end:
        return interp_phase("c1", "c2", _min_jerk((t_s - t2_start) / T_S2_TRANSIT_S), "2. PAIR2 OVERTAKE -> C2 (HANDOVER #1)")

    c2_t = ps.get("c2_t")
    if c2_t is None or t_s <= c2_t + 0.15:
        return static_phase("c2", "2. OVERLAP WATCH @ C1/C2 (RED BEACONS)")

    t3_start = c2_t + 0.15
    t3_end = t3_start + T_S3_TRANSIT_S
    if t_s <= t3_end:
        return interp_phase("c2", "c3", _min_jerk((t_s - t3_start) / T_S3_TRANSIT_S), "3. PAIR1 OVERTAKE -> C3 (HANDOVER #2)")

    c3_t = ps.get("c3_t")
    all_off_t = ps.get("all_alarms_off_t")
    if c3_t is None or all_off_t is None:
        return static_phase("c3", "3. HANDOVER #2 @ C2/C3 (RED ALARMS)")
    t4_start = max(c3_t + 0.15, all_off_t + 0.10)
    if t_s <= t4_start:
        return static_phase("c3", "3. ALARMS COMPLETE -> CLEARED FOR C4")

    t4_end = t4_start + T_S4_TRANSIT_S
    if t_s <= t4_end:
        return interp_phase("c3", "c4", _min_jerk((t_s - t4_start) / T_S4_TRANSIT_S), "4. PAIR2 OVERTAKE -> C4 (FINAL SHIFT)")

    c4_t = ps.get("c4_t")
    if c4_t is None or t_s <= c4_t + 0.25:
        return static_phase("c4", "4. WEST CABIN C4 SETTLED (ALARMS OFF)")

    # Pair1 holds steady west overwatch at C3; Pair2 (末班组 from C4) flies express lane back to earliest cabin
    t_ret_start = c4_t + 0.25
    ow_pos = {n: list(poses["c4"][n][0]) for n in ("Drone1", "Drone2")}
    ow_yaw = {n: float(poses["c4"][n][1]) for n in ("Drone1", "Drone2")}
    c4_d3, c4_y3 = poses["c4"]["Drone3"]
    c4_d4, c4_y4 = poses["c4"]["Drone4"]
    ret_goal = {
        "Drone3": [target_x - 1.5, -10.0, ret_z],
        "Drone4": [target_x + 1.5, -10.0, ret_z],
    }

    if earliest == "C3":
        # C3 is held by Pair1 at [-22.9, -9/-7], so Pair2 holds safely south of them at Y=-14
        ret_goal = {
            "Drone3": [target_x - 1.5, -14.0, ret_z],
            "Drone4": [target_x + 1.5, -14.0, ret_z],
        }
        t_fly = 3.20
        dt = t_s - t_ret_start
        if dt <= t_fly:
            b = _min_jerk(dt / t_fly)
            return (
                {**ow_pos, "Drone3": _lerp_pos(c4_d3, ret_goal["Drone3"], b), "Drone4": _lerp_pos(c4_d4, ret_goal["Drone4"], b)},
                {**ow_yaw, "Drone3": _lerp_yaw(c4_y3, ret_yaw, b), "Drone4": _lerp_yaw(c4_y4, ret_yaw, b)},
                f"5. FIRST-SHOT RETURN -> {earliest}",
            )
        return (
            {**ow_pos, **ret_goal},
            {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
            f"5. STEADY VERIFY HOLD @ {earliest}",
        )

    exp_entry = {
        "Drone3": [c4_d3[0] - 1.5, express_y, ret_z],
        "Drone4": [c4_d4[0] + 1.5, express_y, ret_z],
    }
    exp_east = {
        "Drone3": [target_x - 1.5, express_y, ret_z],
        "Drone4": [target_x + 1.5, express_y, ret_z],
    }
    t_south = 2.40
    t_east = max(3.60, abs(exp_entry["Drone3"][0] - exp_east["Drone3"][0]) / 7.5)
    t_north = 2.60

    dt = t_s - t_ret_start
    if dt <= t_south:
        b = _min_jerk(dt / t_south)
        return (
            {**ow_pos, "Drone3": _lerp_pos(c4_d3, exp_entry["Drone3"], b), "Drone4": _lerp_pos(c4_d4, exp_entry["Drone4"], b)},
            {**ow_yaw, "Drone3": c4_y3, "Drone4": c4_y4},
            f"5. BYPASSING OUTER LAKE LANE -> {earliest}",
        )
    dt -= t_south
    if dt <= t_east:
        b = _min_jerk(dt / t_east)
        return (
            {**ow_pos, "Drone3": _lerp_pos(exp_entry["Drone3"], exp_east["Drone3"], b), "Drone4": _lerp_pos(exp_entry["Drone4"], exp_east["Drone4"], b)},
            {**ow_yaw, "Drone3": _lerp_yaw(c4_y3, ret_yaw, b), "Drone4": _lerp_yaw(c4_y4, ret_yaw, b)},
            f"5. EXPRESS DIRECT RETURN -> {earliest}",
        )
    dt -= t_east
    if dt <= t_north:
        b = _min_jerk(dt / t_north)
        return (
            {**ow_pos, "Drone3": _lerp_pos(exp_east["Drone3"], ret_goal["Drone3"], b), "Drone4": _lerp_pos(exp_east["Drone4"], ret_goal["Drone4"], b)},
            {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
            f"5. ENTERING {earliest} VERIFY STANDOFF",
        )
    return (
        {**ow_pos, **ret_goal},
        {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
        f"5. STEADY VERIFY HOLD @ {earliest} (OW @ C3)",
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


def spawn_colored_cube(client, name, ue_cm, size_m, rgb):
    x_cm, y_cm, z_cm = [float(v) for v in ue_cm]
    sx_m, sy_m, sz_m = [float(v) for v in size_m]
    res = client.request(f"vset /objects/spawn_from_path {CUBE_BP_PATH} {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed to spawn CubeBP {name}: {res}")
    client.request(f"vset /object/{name}/scale {sx_m:.3f} {sy_m:.3f} {sz_m:.3f}")
    client.request(f"vset /object/{name}/rotation 0.00 0.00 0.00")
    r, g, b = [int(v) for v in rgb]
    client.request(f"vbp {name} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.4 0.3 1 None")
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_high_contrast_towers(client, task):
    vis = task["beacon_visuals"]
    hx, hy, hz = vis["hidden_beacon_ue_cm"]
    for sname in task["station_order"]:
        st = task["stations"][sname]
        sx, sy, gz = st["pos_ue_cm"]
        spawn_colored_cube(client, f"TowerBase_{sname}", [sx, sy, gz + 70.0], vis["tower_base_size_m"], vis["tower_base_rgb"])
        spawn_colored_cube(client, f"TowerShaft_{sname}", [sx, sy, gz + 340.0], vis["tower_shaft_size_m"], vis["tower_shaft_rgb"])
        spawn_colored_cube(client, f"TowerCollar_{sname}", [sx, sy, gz + 595.0], vis["tower_collar_size_m"], vis["tower_collar_rgb"])
        spawn_colored_cube(client, f"TowerCap_{sname}", [sx, sy, gz + 645.0], vis["tower_cap_size_m"], vis["tower_cap_off_rgb"])
        spawn_colored_cube(client, f"Beacon_{sname}", [hx, hy, hz], vis["alarm_beacon_size_m"], vis["alarm_beacon_rgb"])
        client.request(f"vset /object/Beacon_{sname}/hide")


def update_alarm_beacons_ue(client, task, active_station, prev_active_station):
    if active_station == prev_active_station:
        return active_station
    vis = task["beacon_visuals"]
    z_off = float(vis["alarm_beacon_z_offset_cm"])
    if prev_active_station is not None:
        hx, hy, hz = vis["hidden_beacon_ue_cm"]
        r, g, b = vis["tower_cap_off_rgb"]
        client.request(f"vset /object/Beacon_{prev_active_station}/hide")
        client.request(f"vset /object/Beacon_{prev_active_station}/location {hx:.2f} {hy:.2f} {hz:.2f}")
        client.request(f"vbp TowerCap_{prev_active_station} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.4 0.3 1 None")
        client.request(f"vset /object/TowerCap_{prev_active_station}/color {r} {g} {b}")
    if active_station is not None:
        st = task["stations"][active_station]
        bx, by, gz = st["pos_ue_cm"]
        bz = float(gz) + z_off
        rr, rg, rb = vis["alarm_beacon_rgb"]
        client.request(f"vset /object/Beacon_{active_station}/location {bx:.2f} {by:.2f} {bz:.2f}")
        client.request(f"vset /object/Beacon_{active_station}/show")
        client.request(f"vbp Beacon_{active_station} set_mat 0 {rr / 255.0:.3f} {rg / 255.0:.3f} {rb / 255.0:.3f} 0.0 0.3 0.2 1 None")
        client.request(f"vbp TowerCap_{active_station} set_mat 0 {rr / 255.0:.3f} {rg / 255.0:.3f} {rb / 255.0:.3f} 0.0 0.3 0.2 1 None")
        client.request(f"vset /object/{'TowerCap_' + active_station}/color {rr} {rg} {rb}")
    return active_station


def command_drones(client, task, agents, t_s, phase_state=None):
    pos_now_map, yaw_now_map, _ = desired_state_ned(task, t_s, phase_state)
    pos_next_map, _, _ = desired_state_ned(task, t_s + STEP, phase_state)
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = np.array(ned_m_to_ue_cm(pos_now_map[name]), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(pos_next_map[name]), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.2 * err_ue - 0.16 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 1050.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 1050.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 360.0, -1.0, 1.0))

        desired_yaw = float(yaw_now_map[name])
        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {desired_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def _draw_minimap(canvas, task, agents, active_alarm, flashes, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "CABIN_LAKE XY MAP (<- WEST -X, +Y NORTH CABINS)", (x0 + 10, y0 + 20),
                font, 0.35, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm, ym):
        u = (52.0 - xm) / 104.0
        v = (30.0 - ym) / 64.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    rec_rank = {ev["station"]: idx + 1 for idx, ev in enumerate(flashes)}
    earliest = task["expected_earliest_station"]
    for sname in task["station_order"]:
        st = task["stations"][sname]
        sx, sy, _ = st["pos_ned_m"]
        pt = to_px(sx, sy)
        if sname == active_alarm:
            col, r = (50, 50, 255), 8
        elif sname in rec_rank:
            col = (87, 222, 255) if sname == earliest else (255, 209, 102)
            r = 5
        else:
            col, r = (150, 165, 185), 4
        cv2.circle(canvas, pt, r, col, -1, cv2.LINE_AA)
        tag = f"{sname}#{rec_rank[sname]}" if sname in rec_rank else sname
        cv2.putText(canvas, tag, (pt[0] - 12, pt[1] + 15), font, 0.32, col, 1, cv2.LINE_AA)

    for n in NAMES:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    phase_state=None,
    active_alarm=None,
    beacon_flashes=None,
    handover_count=0,
    lead_swap_count=0,
    return_hold_s=0.0,
):
    if fm is None:
        fm = frame_metrics(task, agents)
    flashes = beacon_flashes or []
    earliest = task["expected_earliest_station"]

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label = desired_state_ned(task, elapsed_s, phase_state)

    if "return_verify_hold_complete" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  {earliest} VERIFY HOLD {return_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif active_alarm is not None:
        status_text = f"RED ALARM ACTIVE: {active_alarm} @ t={elapsed_s:.1f}s"
        status_color = (68, 92, 255)
    elif "west_relay_complete" in milestones:
        status_text = f"FINAL SHIFT RETURN -> {earliest} ({return_hold_s:.1f}s)"
        status_color = (87, 222, 255)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-14 MULTI-SHIFT RELAY & ALARM TRACEBACK (CABIN LAKE)",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.50, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (760, 88), (18, 22, 28), -1)
    ov_banner = (
        f"OVERVIEW / LIVE RED BEACON ACTIVE ON {active_alarm}"
        if active_alarm is not None
        else f"OVERVIEW / CABIN_LAKE WATERFRONT CABINS C1..C4 (EARLIEST ALARM: {earliest})"
    )
    cv2.putText(canvas, ov_banner, (24, 78), font, 0.44,
                (100, 120, 255) if active_alarm is not None else (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "Pair-In", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "Pair-In", 268, DRONE_COLORS_BGR["Drone2"]),
        ("Drone3", "Pair-Out", 492, DRONE_COLORS_BGR["Drone3"]),
        ("Drone4", "Pair-Out", 716, DRONE_COLORS_BGR["Drone4"]),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}  (Cam -16d)", (1296, y0 + 18),
                    font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, _ = agents[name]["position_world_ned_m"]
        am = fm["agents"][name] if "agents" in fm else {"agl_m": fm["agl_m"][name], "speed_mps": fm["speed_mps"][name], "yaw_deg": fm["yaw"][name]}
        role_lbl, role_col = (
            (f"RET->{earliest}", (87, 222, 255))
            if "west_relay_complete" in milestones and name in ("Drone3", "Drone4")
            else (("HOLD WEST", (52, 211, 153)) if "west_relay_complete" in milestones else ("RELAY", (255, 209, 102)))
        )
        col_flag = agents[name]["collision"]
        in_al = active_alarm if (active_alarm and fm["station_in_frame"][active_alarm]["by_drone"][name]) else None
        fov_lbl = f"RED:{in_al}" if in_al else (f"{earliest}-FOV" if fm["station_in_frame"][earliest]["by_drone"][name] else "-")
        strip = [
            (f"X:{px:7.1f} Y:{py:+7.1f}", (226, 232, 240)),
            (f"AGL:{fm['agl_m'][name]:4.1f}m  Spd:{fm['speed_mps'][name]:4.2f}m/s", accent),
            (f"Yaw:{fm['yaw'][name]:+6.1f}d  {role_lbl}", role_col),
            (f"FOV:{fov_lbl}", (87, 222, 255) if in_al else (203, 213, 225)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("alarms_observed_in_overlap", "1. 3 RED ALARMS"),
        ("west_relay_complete", "2. WEST RELAY C4"),
        ("first_shot_return_earliest", f"3. 1ST RET -> {earliest}"),
        ("return_verify_hold_complete", f"4. {earliest} HOLD OK"),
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
        tag = f"OK {milestones[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 8, py + 21), font, 0.41, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 40), font, 0.38, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, active_alarm, flashes, 16, 834, 544, 232)

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    rec_str = "->".join(f"{e['station']}({e['t_on_s']:.1f}s)" for e in flashes) or "WAIT"
    lines = [
        ("MULTI-SHIFT RELAY & ALARM TRACEBACK HUD", (87, 222, 255), 0.47, 2),
        (f"Alarms: {rec_str}   Earliest: {earliest}", (52, 211, 153) if len(flashes) == 3 else (255, 209, 102), 0.40, 1),
        (f"Handovers: {handover_count} (>=2, 0 gap)   Lead Swaps: {lead_swap_count} (>=2)", (226, 232, 240), 0.40, 1),
        (f"First-Shot Return: {earliest}   Verify Hold: {return_hold_s:.2f}s / 1.50s",
         (52, 211, 153) if return_hold_s >= 1.5 else (203, 213, 225), 0.40, 1),
        (f"MinSep: {fm['min_pair_m']:.2f}m  LaneGap: {fm['lane_gap_m']:.2f}m  AGL: {fm['min_agl_m']:.1f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        ("Scene: Cabin_Lake (UnrealZoo UE 5.7)  |  Lakeside Beacon Towers", (203, 213, 225), 0.39, 1),
        (f"Alarm Order: {' -> '.join(task['alarm_order'])}  |  {HZ}Hz Lockstep", status_color, 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
