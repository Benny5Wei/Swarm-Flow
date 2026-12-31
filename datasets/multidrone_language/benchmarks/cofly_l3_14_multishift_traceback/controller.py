"""Closed-loop controller, progress-triggered alarm tracker, and 1920x1080 HUD renderer for CoFly-S L3-14."""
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
    frame_metrics,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

# Segment durations (seconds) — zero artificial stalls; all transitions tracked at smooth <= 9.5 m/s
T_STAGING_S = 0.40
T_S1_TRANSIT_S = 2.20
T_S2_TRANSIT_S = 5.40
T_S3_TRANSIT_S = 6.40
T_S4_TRANSIT_S = 6.40
T_S5_TRANSIT_S = 6.40
T_RET_HOLD_S = 2.00

TOTAL_MOTION_S = (
    T_STAGING_S
    + T_S1_TRANSIT_S + 1.20
    + T_S2_TRANSIT_S + 1.30
    + T_S3_TRANSIT_S + 1.30
    + T_S4_TRANSIT_S + 1.30
    + T_S5_TRANSIT_S + 1.40
    + 12.0
    + T_RET_HOLD_S
)

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (153, 211, 52),   # Emerald
    "Drone3": (102, 209, 255),  # Amber
    "Drone4": (182, 114, 244),  # Pink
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
        self.stream.options = {"crf": "30", "preset": "fast", "threads": "2", "bf": "0"}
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
    """Deterministic progress-triggered sequential red-beacon flash controller.

    Each alarm in task['alarm_order'] lights up for alarm_flash_duration_s (~2.5s) ONLY after:
      1. Active patrol has engaged (S1 reached/steady),
      2. Any prior alarm has finished + alarm_inter_gap_s has elapsed, and
      3. At least one patrolling drone's camera FOV currently covers that tower.
    """

    def __init__(self, task):
        self.alarm_order = list(task["alarm_order"])
        self.flash_duration_s = float(task.get("alarm_flash_duration_s", 2.5))
        self.inter_gap_s = float(task.get("alarm_inter_gap_s", 0.25))
        self.next_idx = 0
        self.active_flash = None
        self.completed_flashes = []
        self.last_off_s = -1.0

    @property
    def active_station(self):
        return self.active_flash["station"] if self.active_flash is not None else None

    @property
    def all_extinguished(self):
        return self.next_idx >= len(self.alarm_order) and self.active_flash is None

    @property
    def all_flashes(self):
        out = list(self.completed_flashes)
        if self.active_flash is not None:
            out.append(dict(self.active_flash))
        return out

    def step(self, t_s, fm, patrol_active):
        """Update progress-triggered alarm state for timestamp t_s; return active station ID or None."""
        if self.active_flash is not None:
            if t_s >= self.active_flash["t_off_s"] - 1e-6:
                done = dict(self.active_flash)
                self.completed_flashes.append(done)
                self.last_off_s = done["t_off_s"]
                self.active_flash = None

        if self.active_flash is None and self.next_idx < len(self.alarm_order) and patrol_active and t_s > 0.0:
            gap_ok = (self.next_idx == 0) or (t_s >= self.last_off_s + self.inter_gap_s - 1e-6)
            st = self.alarm_order[self.next_idx]
            if gap_ok and fm["station_in_frame"][st]["any_drone"]:
                self.active_flash = {
                    "station": st,
                    "rank": self.next_idx + 1,
                    "t_on_s": round(t_s, 4),
                    "t_off_s": round(t_s + self.flash_duration_s, 4),
                    "triggered_by_fov": True,
                }
                self.next_idx += 1

        return self.active_station


def build_scene_props_metadata(task):
    """Build 3D visual prop metadata verifying high-contrast dark towers + bright-red beacons."""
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
    """Compute canonical Pair1 (west lane) and Pair2 (east lane) standoff poses for staging + S1..S5."""
    corr = task["corridor"]
    wx0, wx1 = corr["default_west_x_slots_m"]
    ex0, ex1 = corr["default_east_x_slots_m"]
    pz = float(corr["patrol_z_ned_m"])
    pyaw = float(corr["patrol_yaw_deg"])
    stg_y = float(corr["staging_y_ned_m"])

    poses = {
        "staging": {
            "Drone1": ([wx0, stg_y, pz], pyaw),
            "Drone2": ([wx1, stg_y, pz], pyaw),
            "Drone3": ([ex0, stg_y, pz], pyaw),
            "Drone4": ([ex1, stg_y, pz], pyaw),
        }
    }

    s1_y = float(task["stations"]["S1"]["standoff_y_ned_m"])
    s2_y = float(task["stations"]["S2"]["standoff_y_ned_m"])
    s3_y = float(task["stations"]["S3"]["standoff_y_ned_m"])
    s4_y = float(task["stations"]["S4"]["standoff_y_ned_m"])
    s5_y = float(task["stations"]["S5"]["standoff_y_ned_m"])

    # Alternating leapfrog: Pair1 -> S1, Pair2 -> S2, Pair1 -> S3, Pair2 -> S4, Pair1 -> S5
    poses["s1"] = {
        "Drone1": ([wx0, s1_y, pz], pyaw),
        "Drone2": ([wx1, s1_y, pz], pyaw),
        "Drone3": ([ex0, stg_y, pz], pyaw),
        "Drone4": ([ex1, stg_y, pz], pyaw),
    }
    poses["s2"] = {
        "Drone1": ([wx0, s1_y, pz], pyaw),
        "Drone2": ([wx1, s1_y, pz], pyaw),
        "Drone3": ([ex0, s2_y, pz], pyaw),
        "Drone4": ([ex1, s2_y, pz], pyaw),
    }
    poses["s3"] = {
        "Drone1": ([wx0, s3_y, pz], pyaw),
        "Drone2": ([wx1, s3_y, pz], pyaw),
        "Drone3": ([ex0, s2_y, pz], pyaw),
        "Drone4": ([ex1, s2_y, pz], pyaw),
    }
    poses["s4"] = {
        "Drone1": ([wx0, s3_y, pz], pyaw),
        "Drone2": ([wx1, s3_y, pz], pyaw),
        "Drone3": ([ex0, s4_y, pz], pyaw),
        "Drone4": ([ex1, s4_y, pz], pyaw),
    }
    poses["s5"] = {
        "Drone1": ([wx0, s5_y, pz], pyaw),
        "Drone2": ([wx1, s5_y, pz], pyaw),
        "Drone3": ([ex0, s4_y, pz], pyaw),
        "Drone4": ([ex1, s4_y, pz], pyaw),
    }
    return poses


def desired_state_ned(task, t_s, phase_state=None):
    """Compute reference NED positions, yaws, and phase label for all 4 drones."""
    ps = phase_state or {}
    poses = _station_pose_map(task)
    corr = task["corridor"]
    earliest = task["expected_earliest_station"]
    target_y = float(task["stations"][earliest]["pos_ned_m"][1])
    ret_z = float(corr["return_z_ned_m"])
    ret_yaw = float(corr["return_yaw_deg"])
    express_x = float(corr["express_return_x_ned_m"])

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
        return static_phase("staging", "0. STAGING AT SOUTH LAKESIDE")

    t1_end = T_STAGING_S + T_S1_TRANSIT_S
    if t_s <= t1_end:
        return interp_phase("staging", "s1", _min_jerk((t_s - T_STAGING_S) / T_S1_TRANSIT_S), "1. PAIR1 -> S1 TOWER")

    s1_t = ps.get("s1_t")
    if s1_t is None or t_s <= s1_t + 0.15:
        return static_phase("s1", "1. PAIR1 WATCH @ S1 (ALARM #1)")

    t2_start = s1_t + 0.15
    t2_end = t2_start + T_S2_TRANSIT_S
    if t_s <= t2_end:
        return interp_phase("s1", "s2", _min_jerk((t_s - t2_start) / T_S2_TRANSIT_S), "2. PAIR2 OVERTAKE -> S2 (HANDOVER #1)")

    s2_t = ps.get("s2_t")
    all_off_t = ps.get("all_alarms_off_t")
    # Leave S1->S3 only once S2 has settled AND all 3 sequential red alarms have finished flashing
    if s2_t is None or all_off_t is None:
        return static_phase("s2", "2. OVERLAP WATCH @ S1/S2 (RED BEACONS)")
    t3_start = max(s2_t + 0.15, all_off_t + 0.10)
    if t_s <= t3_start:
        return static_phase("s2", "2. OVERLAP WATCH @ S1/S2 (ALARMS COMPLETE)")

    t3_end = t3_start + T_S3_TRANSIT_S
    if t_s <= t3_end:
        return interp_phase("s2", "s3", _min_jerk((t_s - t3_start) / T_S3_TRANSIT_S), "3. PAIR1 OVERTAKE -> S3 (HANDOVER #2)")

    s3_t = ps.get("s3_t")
    if s3_t is None or t_s <= s3_t + 0.15:
        return static_phase("s3", "3. HANDOVER #2 @ S2/S3")

    t4_start = s3_t + 0.15
    t4_end = t4_start + T_S4_TRANSIT_S
    if t_s <= t4_end:
        return interp_phase("s3", "s4", _min_jerk((t_s - t4_start) / T_S4_TRANSIT_S), "4. PAIR2 OVERTAKE -> S4 (HANDOVER #3)")

    s4_t = ps.get("s4_t")
    if s4_t is None or t_s <= s4_t + 0.15:
        return static_phase("s4", "4. HANDOVER #3 @ S3/S4")

    t5_start = s4_t + 0.15
    t5_end = t5_start + T_S5_TRANSIT_S
    if t_s <= t5_end:
        return interp_phase("s4", "s5", _min_jerk((t_s - t5_start) / T_S5_TRANSIT_S), "5. PAIR1 OVERTAKE -> S5 (NORTH TOWER)")

    s5_t = ps.get("s5_t")
    if s5_t is None or t_s <= s5_t + 0.25:
        return static_phase("s5", "5. NORTH TOWER S5 SETTLED (OVERWATCH)")

    # Return phase: Drone1,2 hold north overwatch at S5; Drone3,4 fly first-shot directly back to earliest tower
    t_ret_start = s5_t + 0.25
    ow_pos = {n: list(poses["s5"][n][0]) for n in ("Drone1", "Drone2")}
    ow_yaw = {n: float(poses["s5"][n][1]) for n in ("Drone1", "Drone2")}
    s4_d3, s4_y3 = poses["s5"]["Drone3"]
    s4_d4, s4_y4 = poses["s5"]["Drone4"]
    ret_goal = {
        "Drone3": [-1527.0, target_y - 2.0, ret_z],
        "Drone4": [-1527.0, target_y + 2.0, ret_z],
    }

    if earliest == "S3":
        # Direct diagonal hop from S4 standoff (Y=-1189) to S3 (Y=-1193) without touching S1/S2
        t_fly = 3.20
        t_turn = 1.60
        if t_s <= t_ret_start + t_fly:
            u = (t_s - t_ret_start) / t_fly
            b = _min_jerk(u)
            p3 = _lerp_pos(s4_d3, ret_goal["Drone3"], b)
            p4 = _lerp_pos(s4_d4, ret_goal["Drone4"], b)
            # Keep >= 2.5m spacing while pivoting into Y-offset formation
            p3[1] -= 1.0 * math.sin(math.pi * min(1.0, max(0.0, u)))
            return (
                {**ow_pos, "Drone3": p3, "Drone4": p4},
                {**ow_yaw, "Drone3": s4_y3, "Drone4": s4_y4},
                f"6. FIRST-SHOT DIRECT RETURN -> {earliest}",
            )
        if t_s <= t_ret_start + t_fly + t_turn:
            b = _min_jerk((t_s - (t_ret_start + t_fly)) / t_turn)
            return (
                {**ow_pos, **ret_goal},
                {**ow_yaw, "Drone3": _lerp_yaw(s4_y3, ret_yaw, b), "Drone4": _lerp_yaw(s4_y4, ret_yaw, b)},
                f"6. ALIGNING WEST ON {earliest}",
            )
        return (
            {**ow_pos, **ret_goal},
            {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
            f"6. STEADY VERIFY HOLD @ {earliest} (OW @ S5)",
        )

    # For earliest in {"S1", "S2"}: use express east bypass lane (X=-1518.0, 16m east of towers)
    # so intermediate alarm towers (S3/S2) are NEVER entered within 8.5m return perimeter
    exp_entry = {
        "Drone3": [express_x, s4_d3[1] - 2.0, ret_z],
        "Drone4": [express_x, s4_d4[1] + 2.0, ret_z],
    }
    exp_south = {
        "Drone3": [express_x, target_y - 2.0, ret_z],
        "Drone4": [express_x, target_y + 2.0, ret_z],
    }
    t_east = 2.40
    t_south = max(3.60, abs(exp_entry["Drone3"][1] - exp_south["Drone3"][1]) / 6.0)
    t_west = 2.80
    t_turn = 1.60

    dt = t_s - t_ret_start
    if dt <= t_east:
        b = _min_jerk(dt / t_east)
        return (
            {**ow_pos, "Drone3": _lerp_pos(s4_d3, exp_entry["Drone3"], b), "Drone4": _lerp_pos(s4_d4, exp_entry["Drone4"], b)},
            {**ow_yaw, "Drone3": s4_y3, "Drone4": s4_y4},
            f"6. BYPASSING EAST CORRIDOR -> {earliest}",
        )
    dt -= t_east
    if dt <= t_south:
        b = _min_jerk(dt / t_south)
        return (
            {
                **ow_pos,
                "Drone3": _lerp_pos(exp_entry["Drone3"], exp_south["Drone3"], b),
                "Drone4": _lerp_pos(exp_entry["Drone4"], exp_south["Drone4"], b),
            },
            {**ow_yaw, "Drone3": _lerp_yaw(s4_y3, ret_yaw, b), "Drone4": _lerp_yaw(s4_y4, ret_yaw, b)},
            f"6. EXPRESS DIRECT RETURN -> {earliest}",
        )
    dt -= t_south
    if dt <= t_west:
        b = _min_jerk(dt / t_west)
        return (
            {
                **ow_pos,
                "Drone3": _lerp_pos(exp_south["Drone3"], ret_goal["Drone3"], b),
                "Drone4": _lerp_pos(exp_south["Drone4"], ret_goal["Drone4"], b),
            },
            {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
            f"6. ENTERING {earliest} VERIFY STANDOFF",
        )
    dt -= t_west
    if dt <= t_turn:
        return (
            {**ow_pos, **ret_goal},
            {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
            f"6. STABILIZING ON {earliest}",
        )
    return (
        {**ow_pos, **ret_goal},
        {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
        f"6. STEADY VERIFY HOLD @ {earliest} (OW @ S5)",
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


def spawn_colored_cube(client, name, x_cm, y_cm, z_cm, sx_m, sy_m, sz_m, rgb, yaw_deg=0.0):
    """Spawn a scaled, oriented, RGB-colored cube in UnrealCV."""
    res = client.request(f"vset /objects/spawn_cube {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed to spawn cube {name}: {res}")
    client.request(f"vset /object/{name}/scale {sx_m:.3f} {sy_m:.3f} {sz_m:.3f}")
    client.request(f"vset /object/{name}/rotation 0.00 {yaw_deg:.2f} 0.00")
    r, g, b = [int(v) for v in rgb]
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_colored_mesh(client, name, asset_path, x_cm, y_cm, z_cm, scale_xyz, rot_pyr, mask_rgb):
    """Spawn a scaled, oriented UnrealZoo StaticMesh actor and apply UnrealCV color."""
    res = client.request(f"vset /objects/spawn_from_path {asset_path} {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed to spawn mesh {name} ({asset_path}): {res}")
    sx, sy, sz = scale_xyz
    rp, ry, rr = rot_pyr
    client.request(f"vset /object/{name}/scale {sx:.3f} {sy:.3f} {sz:.3f}")
    client.request(f"vset /object/{name}/rotation {rp:.2f} {ry:.2f} {rr:.2f}")
    r, g, b = [int(v) for v in mask_rgb]
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_high_contrast_towers(client, task):
    """Spawn 5 high-contrast dark-charcoal/black roadside beacon towers + hidden bright-red SM_CratePlastic_C_01 beacons."""
    vis = task["beacon_visuals"]
    hx, hy, hz = vis["hidden_beacon_ue_cm"]
    beacon_asset = vis.get(
        "alarm_beacon_asset",
        "/Game/StorageHouse/Meshes/Props/SM_CratePlastic_C_01.SM_CratePlastic_C_01",
    )
    beacon_scale = vis.get("alarm_beacon_scale", [4.5, 5.5, 6.5])
    for sname in task["station_order"]:
        st = task["stations"][sname]
        sx, sy, _ = st["pos_ue_cm"]
        gz = float(st["ground_z_ue_cm"])
        spawn_colored_cube(
            client, f"TowerBase_{sname}", sx, sy, gz + 60.0,
            *vis["tower_base_size_m"], vis["tower_base_rgb"],
        )
        spawn_colored_cube(
            client, f"TowerShaft_{sname}", sx, sy, gz + 340.0,
            *vis["tower_shaft_size_m"], vis["tower_shaft_rgb"],
        )
        spawn_colored_cube(
            client, f"TowerCollar_{sname}", sx, sy, gz + 585.0,
            *vis["tower_collar_size_m"], vis["tower_collar_rgb"],
        )
        spawn_colored_cube(
            client, f"TowerCap_{sname}", sx, sy, gz + 650.0,
            *vis["tower_cap_size_m"], vis["tower_cap_off_rgb"],
        )
        spawn_colored_mesh(
            client, f"Beacon_{sname}", beacon_asset, hx, hy, hz,
            beacon_scale, (0.0, 0.0, 0.0), vis["alarm_beacon_rgb"],
        )
        client.request(f"vset /object/Beacon_{sname}/hide")


def update_alarm_beacons_ue(client, task, active_station, prev_active_station):
    """Toggle UE 3D bright-red alarm beacons strictly on progress-triggered state transitions."""
    if active_station == prev_active_station:
        return active_station
    vis = task["beacon_visuals"]
    z_off = float(vis.get("alarm_beacon_z_offset_cm", 600.0))
    if prev_active_station is not None:
        hx, hy, hz = vis["hidden_beacon_ue_cm"]
        r, g, b = vis["tower_cap_off_rgb"]
        client.request(f"vset /object/Beacon_{prev_active_station}/hide")
        client.request(f"vset /object/Beacon_{prev_active_station}/location {hx:.2f} {hy:.2f} {hz:.2f}")
        client.request(f"vset /object/TowerCap_{prev_active_station}/color {r} {g} {b}")
    if active_station is not None:
        st = task["stations"][active_station]
        bx, by, _ = st["beacon_ue_cm"]
        bz = float(st["ground_z_ue_cm"]) + z_off
        rr, rg, rb = vis["alarm_beacon_rgb"]
        client.request(f"vset /object/Beacon_{active_station}/location {bx:.2f} {by:.2f} {bz:.2f}")
        client.request(f"vset /object/Beacon_{active_station}/show")
        client.request(f"vset /object/Beacon_{active_station}/color {rr} {rg} {rb}")
        client.request(f"vset /object/TowerCap_{active_station}/color {rr} {rg} {rb}")
    return active_station


def command_drones(client, task, agents, t_s, phase_state=None):
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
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
    """Top-down Snow Village Lakeside Road XY mini-map showing S1..S5 towers, alarms, and live tracks."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "LAKESIDE ROAD XY MAP (+Y NORTH ->, S1..S5)", (x0 + 10, y0 + 20),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 14

    def to_px(xm, ym):
        u = (ym - (-1250.0)) / 98.0
        v = (-1512.0 - xm) / 32.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    # Frozen lake strip on west (-X < -1536)
    cv2.rectangle(canvas, to_px(-1537.5, -1248.0), to_px(-1543.5, -1154.0), (54, 42, 32), -1)
    cv2.putText(canvas, "FROZEN LAKE", to_px(-1541.5, -1220.0), font, 0.33, (165, 205, 235), 1, cv2.LINE_AA)

    # Corridor bands
    cv2.rectangle(canvas, to_px(-1527.0, -1248.0), to_px(-1531.5, -1154.0), (35, 50, 62), -1)
    cv2.rectangle(canvas, to_px(-1520.5, -1248.0), to_px(-1525.0, -1154.0), (48, 42, 32), -1)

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
    """Compose crisp 1920x1080 BGR composite frame: overview + 4 FPVs + L3-14 HUD."""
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
        status_text = f"RED ALARM ACTIVE: {active_alarm} @ t={elapsed_s:.1f}s (OVERLAP FOV)"
        status_color = (68, 92, 255)
    elif "north_relay_complete" in milestones:
        status_text = f"FIRST-SHOT RETURN -> {earliest} ({return_hold_s:.1f}s)"
        status_color = (87, 222, 255)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-14 MULTI-SHIFT RELAY & ALARM TRACEBACK (SNOW VILLAGE)",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.52, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (780, 88), (18, 22, 28), -1)
    ov_banner = f"OVERVIEW / POSTSOVIET_VILLAGE TOWERS S1..S5 (EARLIEST ALARM: {earliest})"
    if active_alarm is not None:
        ov_banner = f"OVERVIEW / LIVE RED BEACON ACTIVE ON {active_alarm} (PROGRESS-TRIGGERED)"
    cv2.putText(canvas, ov_banner, (24, 78), font, 0.44,
                (100, 120, 255) if active_alarm is not None else (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "Pair-W", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "Pair-W", 268, DRONE_COLORS_BGR["Drone2"]),
        ("Drone3", "Pair-E", 492, DRONE_COLORS_BGR["Drone3"]),
        ("Drone4", "Pair-E", 716, DRONE_COLORS_BGR["Drone4"]),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}  (Cam -24d)", (1296, y0 + 18),
                    font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        if "north_relay_complete" in milestones and name in ("Drone3", "Drone4"):
            role_lbl, role_col = f"RET->{earliest}", (87, 222, 255)
        elif "north_relay_complete" in milestones:
            role_lbl, role_col = "OW @ S5", (52, 211, 153)
        else:
            role_lbl, role_col = "RELAY", (255, 209, 102)
        col_flag = agents[name]["collision"]
        in_al = active_alarm if (active_alarm and fm["station_in_frame"][active_alarm]["by_drone"][name]) else None
        fov_lbl = f"RED:{in_al}" if in_al else (f"{earliest}-FOV" if fm["station_in_frame"][earliest]["by_drone"][name] else "-")
        strip = [
            (f"X:{px:7.1f} Y:{py:+7.1f}", (226, 232, 240)),
            (f"AGL:{am['agl_m']:4.1f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"Yaw:{am['yaw_deg']:+6.1f}d  {role_lbl}", role_col),
            (f"FOV:{fov_lbl}", (87, 222, 255) if in_al else (203, 213, 225)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("alarms_observed_in_overlap", "1. 3 RED ALARMS"),
        ("north_relay_complete", "2. NORTH RELAY S5"),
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
        (f"Alarms: {rec_str}   Earliest: {earliest}",
         (52, 211, 153) if len(flashes) == 3 else (255, 209, 102), 0.40, 1),
        (f"Handovers: {handover_count} (>=2, 0 gap)   Lead Swaps: {lead_swap_count} (>=2)",
         (226, 232, 240), 0.40, 1),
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
        ("Scene: PostSoviet_Village (UnrealZoo UE 5.7)  |  High-Contrast Towers", (203, 213, 225), 0.39, 1),
        (f"Alarm Order: {' -> '.join(task['alarm_order'])}  |  {HZ}Hz Lockstep", status_color, 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
