"""Closed-loop causal controller, 3D colored truck/tunnel builder, and 1080p HUD renderer for CoFly-S L3-9."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    TRUCK_IDS,
    frame_metrics,
    ned_m_to_ue_cm,
    projection,
    resolve_truth,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
DEMO_W = 1920
DEMO_H = 1080

# Phase segment durations (s)
T_TRANSIT_S = 10.00
T_NORTH_OBSERVE_S = 1.00
T_REID_ALIGN_S = 2.50
T_REAR_REPOS_S = 9.00
T_SYNC_HOLD_S = 2.20

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (77, 195, 255),    # Amber
}

TRUCK_PART_RGB_01 = {
    "red_cab": (0.94, 0.08, 0.08),
    "yellow_cab": (0.98, 0.82, 0.05),
    "windshield": (0.08, 0.10, 0.14),
    "body": (0.18, 0.20, 0.25),
    "roof": (0.20, 0.22, 0.27),
    "cargo": (0.20, 0.92, 0.95),
    "door": (0.76, 0.80, 0.86),
    "tunnel_roof": (0.22, 0.25, 0.31),
    "tunnel_wall": (0.28, 0.31, 0.38),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _pw_waypoints(waypoints, u):
    """Smooth piecewise min-jerk interpolation along 3D/yaw waypoints [(pos_ned, yaw_deg), ...]."""
    u = min(1.0, max(0.0, float(u)))
    if len(waypoints) == 1:
        return np.array(waypoints[0][0], dtype=float), float(waypoints[0][1])
    total_len = 0.0
    seg_lens = []
    for (p0, _), (p1, _) in zip(waypoints[:-1], waypoints[1:]):
        d = max(0.2, math.dist(p0, p1))
        seg_lens.append(d)
        total_len += d
    s_target = _min_jerk(u) * total_len
    acc = 0.0
    for idx, slen in enumerate(seg_lens):
        if s_target <= acc + slen or idx == len(seg_lens) - 1:
            local_u = min(1.0, max(0.0, (s_target - acc) / slen))
            p0, y0 = waypoints[idx]
            p1, y1 = waypoints[idx + 1]
            pos = np.array(p0, dtype=float) + local_u * (np.array(p1, dtype=float) - np.array(p0, dtype=float))
            yaw = wrap(float(y0) + local_u * wrap(float(y1) - float(y0)))
            return pos, yaw
        acc += slen
    return np.array(waypoints[-1][0], dtype=float), float(waypoints[-1][1])


def truck_states_at(task, t_s, transit_start_s=None):
    """Compute live states for red_cab and yellow_cab trucks in world NED meters."""
    yard = task["yard"]
    gz = float(yard["ground_z_up_m"])
    pre = yard["pre_occlusion"]
    post = yard["post_occlusion"]
    bay = yard["covered_bay"]

    pre_y = float(pre["center_y_m"])
    post_y = float(post["center_y_m"])
    bay_y0 = float(bay["y_min_m"]) + 1.5
    bay_y1 = float(bay["y_max_m"]) - 1.5
    bay_mid = 0.5 * (bay_y0 + bay_y1)

    if transit_start_s is None or t_s <= transit_start_s:
        out = {}
        for tid in TRUCK_IDS:
            info = pre["trucks"][tid]
            x_m = float(info["x_m"])
            out[tid] = {
                "center_ned_m": [x_m, pre_y, -gz],
                "x_m": x_m,
                "y_m": pre_y,
                "yaw_deg": 90.0,
                "door_open": info["door_state"] == "open",
                "lane": info["lane"],
                "cab_color": info["cab_color"],
            }
        return out

    u = (t_s - transit_start_s) / T_TRANSIT_S
    if u >= 1.0:
        out = {}
        for tid in TRUCK_IDS:
            info = post["trucks"][tid]
            x_m = float(info["x_m"])
            out[tid] = {
                "center_ned_m": [x_m, post_y, -gz],
                "x_m": x_m,
                "y_m": post_y,
                "yaw_deg": 90.0,
                "door_open": info["door_state"] == "open",
                "lane": info["lane"],
                "cab_color": info["cab_color"],
            }
        return out

    # Staggered forward motion so trucks maintain longitudinal spacing if swapping lanes inside the tunnel
    progress = {
        "red_cab": _min_jerk(min(1.0, u / 0.90)),
        "yellow_cab": _min_jerk(max(0.0, (u - 0.10) / 0.90)),
    }
    out = {}
    for tid in TRUCK_IDS:
        p0 = pre["trucks"][tid]
        p1 = post["trucks"][tid]
        x0, x1 = float(p0["x_m"]), float(p1["x_m"])
        d0, d1 = (p0["door_state"] == "open"), (p1["door_state"] == "open")

        ym = pre_y + progress[tid] * (post_y - pre_y)
        lat_u = _min_jerk((ym - bay_y0) / max(0.5, bay_y1 - bay_y0))
        xm = x0 + lat_u * (x1 - x0)
        door_open = d0 if ym < bay_mid else d1
        lane = p0["lane"] if lat_u < 0.5 else p1["lane"]
        out[tid] = {
            "center_ned_m": [xm, ym, -gz],
            "x_m": xm,
            "y_m": ym,
            "yaw_deg": 90.0,
            "door_open": door_open,
            "lane": lane,
            "cab_color": p0["cab_color"],
        }
    return out


def reference_pose_ned(task, name, t_s, phase_state=None):
    """Causal closed-loop reference pose (pos_ned_m, yaw_deg) for Drone1 and Drone2."""
    if phase_state is None:
        phase_state = {}
    st = task["stations"]
    yard = task["yard"]
    truth = resolve_truth(task)

    pre_1 = (st["staging"]["Drone1"]["world_ned_m"], float(st["staging"]["Drone1"]["yaw_deg"]))
    pre_2 = (st["staging"]["Drone2"]["world_ned_m"], float(st["staging"]["Drone2"]["yaw_deg"]))
    init_t = phase_state.get("init_confirm_t")
    if init_t is None or t_s < init_t + 0.20:
        return (np.array(pre_1[0], dtype=float), pre_1[1]) if name == "Drone1" else (np.array(pre_2[0], dtype=float), pre_2[1])

    transit_start = init_t + 0.20
    transit_end = transit_start + T_TRANSIT_S
    bypass_x = float(yard["bypass_x_m"])
    bypass_z = -float(yard["bypass_z_up_m"])
    vantage = (st["post_front_vantage_ned_m"], float(st["post_front_vantage_yaw_deg"]))

    red_x = truth["post_target_x_m"]
    front_goal = ([red_x, float(st["post_front_confirm_y_m"]), float(st["post_front_confirm_z_ned_m"])], -90.0)
    rear_goal = ([red_x, float(st["post_rear_verify_y_m"]), float(st["post_rear_verify_z_ned_m"])], 90.0)

    if name == "Drone2":
        front_reid_t = phase_state.get("front_reid_t")
        if front_reid_t is None or t_s < front_reid_t + 0.20:
            return np.array(pre_2[0], dtype=float), pre_2[1]
        repos_u = min(1.0, (t_s - (front_reid_t + 0.20)) / T_REAR_REPOS_S)
        wps_2 = [
            pre_2,
            ([bypass_x, -4.0, bypass_z], 45.0),
            ([bypass_x, 20.5, bypass_z], 90.0),
            rear_goal,
        ]
        return _pw_waypoints(wps_2, repos_u)

    # Drone1: bypass east of the roofed tunnel during truck transit to north-exit vantage,
    # then observe emerging trucks and align directly onto the Red-cab truck's new lane.
    if t_s < transit_end:
        u = (t_s - transit_start) / T_TRANSIT_S
        wps_1 = [
            pre_1,
            ([bypass_x, 6.0, bypass_z], 0.0),
            ([bypass_x, 25.5, bypass_z], 135.0),
            vantage,
        ]
        return _pw_waypoints(wps_1, u)

    transit_t = phase_state.get("transit_t") or transit_end
    align_start = max(transit_end, transit_t + T_NORTH_OBSERVE_S)
    if t_s < align_start:
        return np.array(vantage[0], dtype=float), vantage[1]
    align_u = min(1.0, (t_s - align_start) / T_REID_ALIGN_S)
    return _pw_waypoints([vantage, front_goal], align_u)


def reference_ue_cm(task, name, t_s, phase_state=None):
    pos, yaw = reference_pose_ned(task, name, t_s, phase_state)
    return np.array(ned_m_to_ue_cm(pos), dtype=float), yaw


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
    import json
    return bool(int(json.loads(str(text)).get("Hit", 0)))


TRUCK_PART_ASSETS = {
    "bay_container": "/Game/ContainerYard/Meshes/SM_Container12m_Open.SM_Container12m_Open",
    "red_cab": "/Game/Old_Factory_01/Geometry/Truck/SM_OF_Truck_mainBody_a.SM_OF_Truck_mainBody_a",
    "red_glass": "/Game/Old_Factory_01/Geometry/Truck/SM_OF_Truck_Glass.SM_OF_Truck_Glass",
    "red_trim": "/Game/Old_Factory_01/Geometry/Truck/SM_OF_Truck_Plastics.SM_OF_Truck_Plastics",
    "yellow_cab": "/Game/Old_Factory_01/Geometry/Heavy_Forklift/SM_OF_Heavy_Forklift_mainBody_.SM_OF_Heavy_Forklift_mainBody_",
    "yellow_glass": "/Game/Old_Factory_01/Geometry/Heavy_Forklift/SM_OF_Heavy_forklift_Glass.SM_OF_Heavy_forklift_Glass",
    "cargo_open": "/Game/ContainerYard/Meshes/SM_Container12m_Open.SM_Container12m_Open",
    "crate_cyan": "/Game/StorageHouse/Meshes/Props/SM_CratePlastic_E_01.SM_CratePlastic_E_01",
    "crate_white": "/Game/StorageHouse/Meshes/Props/SM_CratePlastic_D_01.SM_CratePlastic_D_01",
    "door_left": "/Game/Hospital/meshes/SM_Firedoor_Door_Left.SM_Firedoor_Door_Left",
    "door_right": "/Game/Hospital/meshes/SM_Firedoor_Door_Right.SM_Firedoor_Door_Right",
}


def _spawn_mesh(client, name, asset_path, x, y, z, sx, sy, sz, *, yaw=0.0, mask_rgb=None):
    client.request(f"vset /objects/spawn_from_path {asset_path} {name} {x:.2f} {y:.2f} {z:.2f}")
    client.request(f"vset /object/{name}/scale {sx:.3f} {sy:.3f} {sz:.3f}")
    client.request(f"vset /object/{name}/rotation 0.00 {yaw:.2f} 0.00")
    if mask_rgb is not None:
        r255, g255, b255 = [max(0, min(255, int(round(c * 255)))) for c in mask_rgb]
        client.request(f"vset /object/{name}/color {r255} {g255} {b255}")


def _move_mesh(client, name, x, y, z, yaw=0.0):
    client.request(f"vset /object/{name}/location {x:.2f} {y:.2f} {z:.2f}")
    client.request(f"vset /object/{name}/rotation 0.00 {yaw:.2f} 0.00")


def _truck_part_poses(cx_cm, cy_cm, z_ground_cm, door_open, cab_color):
    """Compute world UE cm poses, scales, yaws, and assets for a 3D colored cargo truck facing +Y."""
    if cab_color == "red":
        cab_asset = TRUCK_PART_ASSETS["red_cab"]
        glass_asset = TRUCK_PART_ASSETS["red_glass"]
        cab_pose = (cx_cm, cy_cm + 165.0, z_ground_cm + 128.0, 0.0, (0.82, 0.50, 0.70), cab_asset, TRUCK_PART_RGB_01["red_cab"])
        glass_pose = (cx_cm, cy_cm + 165.0, z_ground_cm + 128.0, 0.0, (0.82, 0.50, 0.70), glass_asset, TRUCK_PART_RGB_01["windshield"])
        extra = {
            "CabTrim": (cx_cm, cy_cm + 165.0, z_ground_cm + 128.0, 0.0, (0.82, 0.50, 0.70), TRUCK_PART_ASSETS["red_trim"], TRUCK_PART_RGB_01["body"]),
        }
    else:
        cab_asset = TRUCK_PART_ASSETS["yellow_cab"]
        glass_asset = TRUCK_PART_ASSETS["yellow_glass"]
        cab_pose = (cx_cm, cy_cm + 180.0, z_ground_cm - 18.0, 180.0, (0.80, 0.28, 0.80), cab_asset, TRUCK_PART_RGB_01["yellow_cab"])
        glass_pose = (cx_cm, cy_cm + 180.0, z_ground_cm - 18.0, 180.0, (0.80, 0.28, 0.80), glass_asset, TRUCK_PART_RGB_01["windshield"])
        extra = {}

    parts = {
        "Cab": cab_pose,
        "CabGlass": glass_pose,
        **extra,
        "Cargo": (cx_cm, cy_cm - 72.0, z_ground_cm + 18.0, 0.0, (0.88, 0.28, 0.96), TRUCK_PART_ASSETS["cargo_open"], TRUCK_PART_RGB_01["body"]),
        "Load1": (cx_cm - 38.0, cy_cm - 145.0, z_ground_cm + 36.0, 0.0, (2.20, 2.20, 2.20), TRUCK_PART_ASSETS["crate_cyan"], TRUCK_PART_RGB_01["cargo"]),
        "Load2": (cx_cm + 38.0, cy_cm - 145.0, z_ground_cm + 36.0, 0.0, (2.00, 2.00, 2.00), TRUCK_PART_ASSETS["crate_white"], TRUCK_PART_RGB_01["door"]),
        "DoorL": (cx_cm - 102.0, cy_cm - 240.0, z_ground_cm + 24.0, -125.0 if door_open else 0.0, (1.12, 1.00, 1.12), TRUCK_PART_ASSETS["door_left"], TRUCK_PART_RGB_01["door"]),
        "DoorR": (cx_cm + 102.0, cy_cm - 240.0, z_ground_cm + 24.0, 125.0 if door_open else 0.0, (1.12, 1.00, 1.12), TRUCK_PART_ASSETS["door_right"], TRUCK_PART_RGB_01["door"]),
    }
    return parts


def spawn_yard_props(client, task):
    """Spawn the opaque roofed tunnel and the two colored trucks (red_cab vs yellow_cab)."""
    yard = task["yard"]
    zg = float(yard["ground_z_up_m"]) * 100.0
    bay = yard["covered_bay"]
    cx = 0.5 * (float(bay["x_min_m"]) + float(bay["x_max_m"])) * 100.0
    cy = 0.5 * (float(bay["y_min_m"]) + float(bay["y_max_m"])) * 100.0
    l_m = float(bay["y_max_m"]) - float(bay["y_min_m"])
    sy_bay = l_m / 12.0
    rz = float(bay["roof_z_up_m"]) * 100.0
    asphalt_z = zg - 8.0

    _spawn_mesh(
        client,
        "Bay_Roof",
        TRUCK_PART_ASSETS["bay_container"],
        cx,
        cy,
        rz - 18.0,
        (float(bay["x_max_m"]) - float(bay["x_min_m"])) / 2.50,
        sy_bay,
        0.32,
        mask_rgb=TRUCK_PART_RGB_01["tunnel_roof"],
    )
    _spawn_mesh(
        client,
        "Bay_WallW",
        TRUCK_PART_ASSETS["bay_container"],
        float(bay["x_min_m"]) * 100.0 + 55.0,
        cy,
        asphalt_z,
        0.48,
        sy_bay,
        (rz - asphalt_z) / 250.0,
        mask_rgb=TRUCK_PART_RGB_01["tunnel_wall"],
    )
    _spawn_mesh(
        client,
        "Bay_WallE",
        TRUCK_PART_ASSETS["bay_container"],
        float(bay["x_max_m"]) * 100.0 - 55.0,
        cy,
        asphalt_z,
        0.48,
        sy_bay,
        (rz - asphalt_z) / 250.0,
        mask_rgb=TRUCK_PART_RGB_01["tunnel_wall"],
    )

    states = truck_states_at(task, 0.0, transit_start_s=None)
    for tid in TRUCK_IDS:
        st = states[tid]
        prefix = "RedTruck" if tid == "red_cab" else "YellowTruck"
        for pname, (px, py, pz, pyaw, (sx, sy, sz), asset, rgb) in _truck_part_poses(
            st["x_m"] * 100.0, st["y_m"] * 100.0, zg, st["door_open"], st["cab_color"]
        ).items():
            _spawn_mesh(client, f"{prefix}_{pname}", asset, px, py, pz, sx, sy, sz, yaw=pyaw, mask_rgb=rgb)


_TRUCKS_PARKED_POST = False


def update_trucks(client, task, t_s, transit_start_s=None):
    """Move both colored trucks smoothly through the tunnel and update hinged rear doors."""
    global _TRUCKS_PARKED_POST
    if transit_start_s is None or t_s <= transit_start_s:
        _TRUCKS_PARKED_POST = False
        return
    if t_s >= transit_start_s + T_TRANSIT_S + STEP:
        if _TRUCKS_PARKED_POST:
            return
        _TRUCKS_PARKED_POST = True
    zg = float(task["yard"]["ground_z_up_m"]) * 100.0
    states = truck_states_at(task, t_s, transit_start_s=transit_start_s)
    for tid in TRUCK_IDS:
        st = states[tid]
        prefix = "RedTruck" if tid == "red_cab" else "YellowTruck"
        for pname, (px, py, pz, pyaw, _, _, _) in _truck_part_poses(
            st["x_m"] * 100.0, st["y_m"] * 100.0, zg, st["door_open"], st["cab_color"]
        ).items():
            _move_mesh(client, f"{prefix}_{pname}", px, py, pz, yaw=pyaw)


def command_drones(client, task, agents, t_s, phase_state=None):
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now, desired_yaw = reference_ue_cm(task, name, t_s, phase_state)
        tgt_next, _ = reference_ue_cm(task, name, t_s + STEP, phase_state)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 1.65 * err_ue - 0.30 * vel_ue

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
        self.stream.options = {"crf": "18", "preset": "fast", "threads": "2", "bf": "0"}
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


def _project_px(point_ned, cam_info, out_w, out_h):
    proj = projection(
        point_ned,
        cam_info["position_world_ned_m"],
        cam_info["quaternion_xyzw"],
        cam_info["hfov_deg"],
        cam_info["size_px"][0] / cam_info["size_px"][1],
    )
    if not proj["in_frame"]:
        return None
    return int(round(proj["u"] * out_w)), int(round(proj["v"] * out_h))


def _draw_minimap(canvas, task, agents, trucks, trails_ned, x0, y0, w, h):
    """Top-down ContainerYard dock lane mini-map showing Roofed Tunnel, live Red/Yellow trucks, and Drones."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "DOCK YARD XY MAP (+Y NORTH ->, +X EAST v)", (x0 + 10, y0 + 20),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12
    y_min, y_max = -13.0, 41.0
    x_min, x_max = -46.0, -27.0

    def to_px(xm, ym):
        u = (ym - y_min) / (y_max - y_min)
        v = (xm - x_min) / (x_max - x_min)
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    bay = task["yard"]["covered_bay"]
    b1 = to_px(bay["x_min_m"], bay["y_min_m"])
    b2 = to_px(bay["x_max_m"], bay["y_max_m"])
    cv2.rectangle(canvas, b1, b2, (52, 60, 82), -1)
    cv2.rectangle(canvas, b1, b2, (120, 145, 210), 2)
    cv2.putText(canvas, "ROOFED TUNNEL", (b1[0] + 4, int(0.5 * (b1[1] + b2[1])) + 4),
                font, 0.30, (210, 222, 248), 1, cv2.LINE_AA)

    for tid in TRUCK_IDS:
        st = trucks[tid]
        tx, ty, _ = st["center_ned_m"]
        p1, p2 = to_px(tx - 1.1, ty - 2.3), to_px(tx + 1.1, ty + 2.3)
        col = (68, 68, 245) if tid == "red_cab" else (45, 215, 250)
        cv2.rectangle(canvas, p1, p2, col, 2)
        lbl = "RED" if tid == "red_cab" else "YEL"
        cv2.putText(canvas, lbl, (p1[0] + 2, p1[1] + 12), font, 0.28, col, 1, cv2.LINE_AA)

    for n in NAMES:
        pts = [to_px(px, py) for px, py in trails_ned.get(n, [])]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, "D1" if n == "Drone1" else "D2", (pt[0] + 6, pt[1] + 4),
                    font, 0.34, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    trucks=None,
    fm=None,
    overview_cam=None,
    sync_overlap_s=0.0,
    trails_ned=None,
):
    """Compose 1920x1080 BGR frame: overview + 2 complementary FPVs + HUD."""
    if trucks is None:
        trucks = truck_states_at(task, elapsed_s)
    if trails_ned is None:
        trails_ned = {n: [] for n in NAMES}
    truth = resolve_truth(task)
    if fm is None:
        fm = frame_metrics(task, agents, trucks=trucks)

    c = task["criteria"]
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if "sync_complementary_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  SYNC HOLD {sync_overlap_s:.2f}s"
        status_color = (52, 211, 153)
    elif "post_tunnel_rear_positioned" in milestones:
        status_text = f"PHASE 5: SYNC COMPLEMENTARY HOLD ({sync_overlap_s:.2f}s / {c['sync_overlap_s']:.1f}s)"
        status_color = (52, 211, 153)
    elif "post_tunnel_front_reid" in milestones:
        status_text = "PHASE 4: REAR VERIFIER REPOSITIONING TO RED-CAB REAR"
        status_color = (87, 222, 255)
    elif "tunnel_occlusion_transit" in milestones:
        status_text = "PHASE 3: FRONT RE-ID LOCKING ONTO RED-CAB LANE"
        status_color = (77, 195, 255)
    elif "initial_south_observation" in milestones:
        status_text = "PHASE 2: TRUCKS TRAVERSING ROOFED TUNNEL"
        status_color = (77, 195, 255)
    else:
        status_text = "PHASE 1: SOUTH ENTRANCE COMPLEMENTARY OBSERVATION"
        status_color = (77, 195, 255)

    # Top bar
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-9 POST-OCCLUSION RE-ID & COMPLEMENTARY VERIFICATION",
                (18, 29), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1040, 29), font, 0.50, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1750, 29), font, 0.60, (226, 232, 240), 2, cv2.LINE_AA)

    # Overview panel
    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    else:
        ov = ov.copy()
    if overview_cam is not None:
        for n in NAMES:
            pt = _project_px(agents[n]["position_world_ned_m"], overview_cam, 1280, 720)
            if pt:
                tag = "D1 [FRONT]" if n == "Drone1" else "D2 [REAR]"
                cv2.circle(ov, pt, 14, DRONE_COLORS_BGR[n], 2, cv2.LINE_AA)
                cv2.putText(ov, tag, (max(8, pt[0] - 42), max(22, pt[1] - 18)),
                            font, 0.44, DRONE_COLORS_BGR[n], 2, cv2.LINE_AA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CONTAINERYARD NIGHT: ROOFED TUNNEL & COLORED TRUCKS",
                (24, 78), font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 2 complementary FPV feeds
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 286
        accent = DRONE_COLORS_BGR[name]
        role_title = (
            "Drone1 [FRONT OBSERVER]  |  RE-ID RED CAB"
            if name == "Drone1"
            else "Drone2 [REAR VERIFIER]  |  CHECK REAR DOOR"
        )
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, role_title, (1296, y0 + 19), font, 0.46, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images_bgr[name], (448, 252), interpolation=cv2.INTER_AREA).copy()
        cam_info = agents[name]["camera"]
        am = fm["agents"][name]
        for tid in TRUCK_IDS:
            anc = fm["anchors"][tid]
            anchor_pt = anc["front_anchor_ned_m"] if name == "Drone1" else anc["rear_anchor_ned_m"]
            vis_ok = (am["red_front_vis"] if tid == "red_cab" else am["yel_front_vis"]) if name == "Drone1" else (am["red_rear_vis"] if tid == "red_cab" else am["yel_rear_vis"])
            pt = _project_px(anchor_pt, cam_info, 448, 252)
            if pt and vis_ok:
                if name == "Drone1":
                    tag = "RED CAB" if tid == "red_cab" else "YELLOW CAB"
                    bcol = (68, 68, 245) if tid == "red_cab" else (45, 215, 250)
                else:
                    dstate = "OPEN" if trucks[tid]["door_open"] else "CLOSED"
                    tag = f"DOOR: {dstate}"
                    bcol = (52, 211, 153) if dstate == "OPEN" else (100, 120, 245)
                cv2.rectangle(fpv, (max(4, pt[0] - 54), max(4, pt[1] - 28)), (min(444, pt[0] + 54), min(248, pt[1] + 20)), bcol, 2)
                cv2.rectangle(fpv, (max(4, pt[0] - 54), max(4, pt[1] - 46)), (min(444, pt[0] + 64), max(22, pt[1] - 28)), (18, 22, 28), -1)
                cv2.putText(fpv, tag, (max(6, pt[0] - 50), max(18, pt[1] - 32)), font, 0.37, bcol, 1, cv2.LINE_AA)

        canvas[y0 + 28 : y0 + 280, 1280:1728] = fpv
        cv2.rectangle(canvas, (1728, y0 + 28), (1920, y0 + 280), (22, 27, 35), -1)

        hemi_ok = am["in_red_front_hemi"] if name == "Drone1" else am["in_red_rear_hemi"]
        red_vis = am["red_front_vis"] if name == "Drone1" else am["red_rear_vis"]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X/Y: {am['x_m']:+5.1f},{am['y_m']:+5.1f}", (226, 232, 240)),
            (f"Hemi: {'FRONT' if name == 'Drone1' else 'REAR'}", (52, 211, 153) if hemi_ok else (100, 100, 245)),
            (f"Alt: {am['z_up_m']:4.2f} m", accent),
            (f"Spd: {am['speed_mps']:4.2f} m/s", (203, 213, 225)),
            (f"Yaw: {am['yaw_deg']:+6.1f} d", (203, 213, 225)),
            (f"RedFOV: {'YES' if red_vis else 'NO'}", (52, 211, 153) if red_vis else (77, 195, 255)),
            (f"LaneLk: {'YES' if am['locked_red_lane'] else 'NO'}", (52, 211, 153) if am['locked_red_lane'] else (148, 163, 184)),
            (f"Col: {'YES' if col_flag else '0'}", (100, 100, 245) if col_flag else (52, 211, 153)),
        ]
        for s_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1736, y0 + 50 + s_idx * 30), font, 0.37, col, 1, cv2.LINE_AA)

    # Evidence & progress card
    cv2.rectangle(canvas, (1296, 620), (1904, 928), (24, 30, 40), -1)
    cv2.rectangle(canvas, (1296, 620), (1904, 624), (77, 195, 255), -1)
    cv2.putText(canvas, "RED-CAB RE-ID & COMPLEMENTARY VERIFICATION", (1312, 650),
                font, 0.48, (77, 195, 255), 2, cv2.LINE_AA)

    m0 = "initial_south_observation" in milestones
    m1 = "tunnel_occlusion_transit" in milestones
    m2 = "post_tunnel_front_reid" in milestones
    m3 = "post_tunnel_rear_positioned" in milestones
    m4 = "sync_complementary_hold" in milestones

    ev_lines = [
        (f"1. SOUTH OBS: Red@{truth['pre_target_lane']} ({truth['pre_target_door'].upper()}) " + ("[OK]" if m0 else "SETTLING..."),
         (52, 211, 153) if m0 else (203, 213, 225)),
        (f"2. TUNNEL TRANSIT: Swapped={str(truth['swapped']).upper()} -> {truth['post_target_lane']} " + ("[OK]" if m1 else "DRIVING..."),
         (52, 211, 153) if m1 else (148, 163, 184)),
        (f"3. FRONT RE-ID: Red-cab lane locked ({truth['post_target_lane']}) " + ("[OK]" if m2 else "SCANNING..."),
         (52, 211, 153) if m2 else (148, 163, 184)),
        (f"4. REAR DOOR VERIFY: Same truck ({truth['post_target_door'].upper()}) " + ("[OK]" if m3 else "APPROACHING..."),
         (52, 211, 153) if m3 else (148, 163, 184)),
        (f"5. SYNC DUAL HOLD: {sync_overlap_s:.2f}s / {c['sync_overlap_s']:.1f}s " + ("[PASS]" if m4 else "HOLDING..."),
         (52, 211, 153) if m4 else (226, 232, 240)),
    ]
    for g_idx, (txt, col) in enumerate(ev_lines):
        cv2.putText(canvas, txt, (1312, 692 + g_idx * 46), font, 0.41, col, 1, cv2.LINE_AA)

    # Bottom-left milestone pills
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_south_observation", "0. SOUTH OBS"),
        ("tunnel_occlusion_transit", "1. TUNNEL"),
        ("post_tunnel_front_reid", "2. FRONT RE-ID"),
        ("post_tunnel_rear_positioned", "3. REAR POS"),
        ("sync_complementary_hold", "4. SYNC HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 9)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((77, 195, 255) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trucks, trails_ned, 16, 834, 544, 232)

    # Bottom-middle safety card
    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (255, 222, 87), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= c["min_separation_m"] and fm["downwash_violations"] == 0 and fm["clip_count"] == 0 and not any_col
    lines = [
        ("OBSERVATION-DRIVEN COMPLEMENTARY TELEMETRY", (255, 222, 87), 0.47, 2),
        (f"Target: Red-Cab Truck  |  {truth['pre_target_lane']}({truth['pre_target_door'].upper()}) -> {truth['post_target_lane']}({truth['post_target_door'].upper()})",
         (226, 232, 240), 0.41, 1),
        (f"Post Front Locked: {'YES' if fm['post_front_ready'] else 'NO'}  |  Post Rear Locked: {'YES' if fm['post_rear_ready'] else 'NO'}",
         (52, 211, 153) if (fm["post_front_ready"] and fm["post_rear_ready"]) else (77, 195, 255), 0.41, 1),
        (f"Sync Dual Hold: {sync_overlap_s:.2f}s / {c['sync_overlap_s']:.1f}s  |  Clip: {fm['clip_count']}",
         (52, 211, 153) if fm["sync_hold_now"] else (203, 213, 225), 0.41, 1),
        (f"Min 3D Sep: {fm['min_pair_m']:.2f}m (>=2.0)  DW Clear: {fm['min_downwash_clearance_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (100, 100, 245), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card
    cv2.line(canvas, (1280, 938), (1920, 938), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 948), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 948), (1904, 952), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES",
         (52, 211, 153), 0.47, 2),
        ("Scene: ContainerYard_Night (UnrealZoo UE 5.7)  |  2 Drones", (203, 213, 225), 0.40, 1),
        (f"Role-Agnostic Red-Cab Re-ID + Complementary Verify  |  {HZ}Hz", status_color, 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 33), font, sc, col, th, cv2.LINE_AA)
    return canvas
