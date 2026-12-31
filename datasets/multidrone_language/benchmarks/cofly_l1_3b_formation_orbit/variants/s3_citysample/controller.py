"""Closed-loop SimpleFlight rigid-formation orbit controller, HUD compositor, and UE probe for L1-3b S3 (CitySample)."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import av
import cosysairsim as air
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]
sys.path.insert(0, str(DATA / "service"))
from image_capture import ImageCapture  # noqa: E402
from landmark_framing import quaternion, wrap, xyz  # noqa: E402
from runtime import CameraRig, apply_collection_lighting  # noqa: E402

from evaluator import centroid_point_ned, frame_metrics, write_json

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 4.5

T_INIT_HOLD = 0.60
T_ORBIT = 20.00
T_RAMP = 4.50
T_FINAL_HOLD = 1.80

ORBIT_START_S = T_INIT_HOLD
ORBIT_END_S = ORBIT_START_S + T_ORBIT
TOTAL_MOTION_S = ORBIT_END_S + T_FINAL_HOLD

DEMO_W = 1920
DEMO_H = 1080

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
}

UE_SITE_PROBE_SOURCE = r'''
import json, math, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        if w is None:
            raise RuntimeError("Could not find Big_City_LVL")
        pawns = list(u.GameplayStatics.get_all_actors_of_class(w, u.Pawn))
        origin = req["ue_origin_cm"]

        def ned_to_ue(p):
            return u.Vector(origin[0] + p[0] * 100.0, origin[1] + p[1] * 100.0, origin[2] - p[2] * 100.0)

        def trace(start_ned, end_ned, radius_m=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, pawns, u.DrawDebugTrace.NONE, False)
            s_ue, e_ue = ned_to_ue(start_ned), ned_to_ue(end_ned)
            h = u.SystemLibrary.sphere_trace_single(w, s_ue, e_ue, radius_m * 100.0, *args) if radius_m > 0 else u.SystemLibrary.line_trace_single(w, s_ue, e_ue, *args)
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            imp = d["impact_point"]
            return {"actor": act.get_actor_label() if act else None, "ned": [(imp.x - origin[0]) / 100.0, (imp.y - origin[1]) / 100.0, (origin[2] - imp.z) / 100.0]}

        cx, cy = req["target_2d_ned_m"]
        clock_hit = trace([cx, cy, -12.0], [cx, cy, 8.0], radius_m=0.4)
        sight = {name: trace(points[0], req["clock_face"]) for name, points in req["orbit_paths"].items()}
        ground_samples = []
        for pts in req["orbit_paths"].values():
            for p in pts[::6]:
                gh = trace([p[0], p[1], -12.0], [p[0], p[1], 10.0], radius_m=0.0)
                if gh:
                    ground_samples.append(gh["ned"][2])
        path_hits = []
        for name, pts in req["orbit_paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, radius_m=0.8)
                if h:
                    path_hits.append({"drone": name, "hit": h})

        ans = {
            "stamp": req["stamp"],
            "clock_probe": clock_hit,
            "initial_sight": sight,
            "measured_ground_z_ned_m": sum(ground_samples) / len(ground_samples) if ground_samples else None,
            "path_hits": path_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2))
    tmp.replace(p)
'''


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
        self.stream.options = {"crf": "20", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts: int | None = None
        self.closed = False

    def add_rgb(self, rgb_img: np.ndarray, stamp_ns: int, zero_ns: int) -> None:
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        frame = av.VideoFrame.from_ndarray(rgb_img, format="rgb24")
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


def _min_jerk_integral(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def configure_fleet(spec: dict, count: int | None, formation: str | None) -> dict:
    configured = deepcopy(spec)
    if count is None and formation is None:
        return configured

    orbit_formation = configured["formation"]
    surveyed = orbit_formation.get("surveyed_slots")
    if surveyed is None:
        surveyed = {
            name: {"offset_ned_m": offset, "role": spec["agents"][name]["role"]}
            for name, offset in orbit_formation["slot_offsets_ned_m"].items()
        }
        orbit_formation["surveyed_slots"] = surveyed

    count = len(spec["names"]) if count is None else count
    formation = formation or orbit_formation.get("mode", "surveyed")
    if not 2 <= count <= len(surveyed):
        raise ValueError(f"Choose 2 to {len(surveyed)} aircraft for the surveyed orbit.")

    names = list(surveyed)
    slot_names = [names[round(i * (len(names) - 1) / (count - 1))] for i in range(count)]
    active = names[:count]
    slots = [surveyed[name] for name in slot_names]
    offsets = np.asarray([slot["offset_ned_m"] for slot in slots], dtype=float)
    if formation == "staggered":
        yaw = math.radians(orbit_formation["fixed_yaw_deg"])
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        offsets += np.asarray([0.6 - 1.2 * (i % 2) for i in range(count)])[:, None] * forward
    if count != len(surveyed) or formation == "staggered":
        offsets -= offsets.mean(axis=0)

    configured["drone_count"] = count
    configured["names"] = active
    configured["roles"] = {name: slot["role"] for name, slot in zip(active, slots, strict=True)}
    configured["agents"] = {name: {"role": role} for name, role in configured["roles"].items()}
    orbit_formation["mode"] = formation
    orbit_formation["pattern"] = "staggered" if formation == "staggered" else "line_abreast"
    orbit_formation["slot_offsets_ned_m"] = dict(zip(active, offsets.tolist(), strict=True))
    orbit_formation["spacing_m"] = min(math.dist(a, b) for a, b in zip(offsets, offsets[1:]))
    return configured

def orbit_progress_deg(spec: dict, t: float) -> float:
    total_deg = float(spec["orbit"]["target_angle_deg"])
    if t <= ORBIT_START_S:
        return 0.0
    if t >= ORBIT_END_S:
        return total_deg
    s = t - ORBIT_START_S
    t_const = T_ORBIT - 2.0 * T_RAMP
    omega_0 = total_deg / (t_const + T_RAMP)
    if s < T_RAMP:
        return omega_0 * T_RAMP * _min_jerk_integral(s / T_RAMP)
    if s <= T_RAMP + t_const:
        return omega_0 * (0.5 * T_RAMP + (s - T_RAMP))
    rem = T_ORBIT - s
    return total_deg - omega_0 * T_RAMP * _min_jerk_integral(rem / T_RAMP)


def reference_pose(spec: dict, name: str, t: float) -> tuple[np.ndarray, float]:
    orb = spec["orbit"]
    prog = orbit_progress_deg(spec, t)
    sign = 1.0 if orb["direction"] == "clockwise" else -1.0
    az = float(orb["start_az_ned_deg"]) + sign * prog
    center = centroid_point_ned(spec["target"]["target_2d_ned_m"], float(orb["radius_m"]), az, float(orb["orbit_z_ned_m"]))
    off = spec["formation"]["slot_offsets_ned_m"][name]
    pos = [center[i] + float(off[i]) for i in range(3)]
    return np.array(pos, dtype=float), float(spec["formation"]["fixed_yaw_deg"])


def trajectory_label_at(spec: dict, t: float, *, hold_s: float = 0.0, done: bool = False) -> tuple[str, tuple[int, int, int], str]:
    hold_target = float(spec["criteria"]["min_hold_duration_s"])
    if done and hold_s > 0.0:
        return f"TERMINAL HOLD {hold_s:04.2f}s / {hold_target:.1f}s", (52, 211, 153), "terminal_hover_hold"
    if t <= ORBIT_START_S:
        return "1. INITIAL RIGID FORMATION", (255, 209, 102), "initial_formation_ready"
    if t <= ORBIT_END_S:
        prog = orbit_progress_deg(spec, t)
        ms = "orbit_45deg" if prog < 45.0 else ("orbit_90deg" if prog < 90.0 else "terminal_hover_hold")
        return f"2. CW FORMATION ORBIT ({prog:05.1f} / {spec['orbit']['target_angle_deg']:.0f} deg)", (87, 222, 255), ms
    return "3. TERMINAL HOVER HOLD", (52, 211, 153), "terminal_hover_hold"


def overview_camera_spec(spec: dict) -> dict:
    ov = spec["overview_camera"]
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
    }


def setup_cameras(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[ImageCapture, dict]:
    cam_cfg = spec["camera_mount"]
    ov_cfg = spec["overview_camera"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in spec["names"]:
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
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov_cfg["size_px"]),
    }
    return ImageCapture(client, tuple(spec["names"]), mode="batch"), overview


def probe_citysample_site(client: air.MultirotorClient, spec: dict, ue_origin_cm: list[float], work: Path) -> dict:
    mod = work / "ue_cs_probe.py"
    runner = work / "ue_cs_probe_run.py"
    req_path = work / "ue_cs_probe_req.json"
    res_path = work / "ue_cs_probe_res.json"
    mod.write_text(UE_SITE_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_cs_probe import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    orbit_paths = {
        n: [reference_pose(spec, n, TOTAL_MOTION_S * k / 24.0)[0].tolist() for k in range(25)]
        for n in spec["names"]
    }
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "ue_origin_cm": ue_origin_cm,
        "target_2d_ned_m": spec["target"]["target_2d_ned_m"],
        "clock_face": spec["target"]["look_at_world_ned_m"],
        "orbit_paths": orbit_paths,
    })
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected CitySample site clearance probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE CitySample site probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE CitySample site probe failed: {res['error']}")
    face = spec["target"]["look_at_world_ned_m"]
    top = res["clock_probe"]
    if not top or not 0.5 < face[2] - top["ned"][2] < 1.5:
        raise RuntimeError(f"Street clock crown missing at the surveyed point: {top}")
    for name, hit in res["initial_sight"].items():
        if not hit or hit["actor"] != top["actor"] or math.dist(hit["ned"], face) > 0.9:
            raise RuntimeError(f"{name} cannot see the clock face: {hit}")
    if res["path_hits"]:
        raise RuntimeError(f"Orbit clearance obstructed in CitySample: {res['path_hits']}")
    return res


def read_observations(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[int, dict]:
    agents = {}
    stamps = []
    for name in spec["names"]:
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
        raise RuntimeError(f"Unsynchronized 3-drone state: {stamps}")
    return stamps[0], agents


def read_images(capture: ImageCapture, spec: dict, spawn_origins: dict, agents: dict, stamp: int) -> dict:
    _, channels, responses, _, _ = next(capture.groups())
    hfov = float(spec["camera_mount"]["hfov_deg"])
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        images[name] = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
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


def command_fleet(client: air.MultirotorClient, spec: dict, agents: dict, t: float) -> None:
    eps = 0.005
    for name, state in agents.items():
        target, yaw = reference_pose(spec, name, t + 0.5 * STEP)
        nxt, _ = reference_pose(spec, name, t + 0.5 * STEP + eps)
        prv, _ = reference_pose(spec, name, max(0.0, t + 0.5 * STEP - eps))
        denom = (t + 0.5 * STEP + eps) - max(0.0, t + 0.5 * STEP - eps)
        feedforward = (nxt - prv) / denom
        pos = np.array(state["position_world_ned_m"], dtype=float)
        velocity = 0.90 * feedforward + 2.50 * (target - pos)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw


def _draw_minimap(canvas: np.ndarray, spec: dict, agents: dict, trails_xy: dict, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY CW ORBIT (+N UP, +E RIGHT)", (x0 + 10, y0 + 19), font, 0.40, (176, 188, 204), 1, cv2.LINE_AA)

    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["orbit"]["radius_m"])
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 14
    scale = min((w - pad_l - pad_r) / 26.0, (h - pad_t - pad_b) / 36.0)
    cx = x0 + pad_l + 18.0 * scale
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(cx + (wy - t2d[1]) * scale)), int(round(cy - (wx - t2d[0]) * scale))

    arc_pts = []
    a0 = int(round(spec["orbit"]["start_az_ned_deg"]))
    a1 = int(round(spec["orbit"]["end_az_ned_deg"]))
    for deg in range(a0, a1 + 1, 4):
        rad = math.radians(deg)
        arc_pts.append(to_px(t2d[0] + r_orb * math.cos(rad), t2d[1] + r_orb * math.sin(rad)))
    cv2.polylines(canvas, [np.array(arc_pts, dtype=np.int32)], False, (74, 92, 118), 2, cv2.LINE_AA)

    pl_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, pl_px, max(4, int(round(3.0 * scale))), (52, 211, 153), 2, cv2.LINE_AA)
    cv2.circle(canvas, pl_px, 4, (52, 211, 153), -1, cv2.LINE_AA)
    cv2.putText(canvas, "CLOCK", (pl_px[0] - 28, pl_px[1] - 10), font, 0.35, (110, 231, 183), 1, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)

    live_pts = [to_px(*agents[n]["position_world_ned_m"][:2]) for n in spec["names"]]
    cv2.polylines(canvas, [np.array(live_pts, dtype=np.int32)], False, (226, 232, 240), 2, cv2.LINE_AA)
    for n, pt in zip(spec["names"], live_pts):
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 12), font, 0.36, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def render_demo_frame(
    images: dict,
    spec: dict,
    agents: dict,
    elapsed: float,
    reached_phases: dict,
    *,
    cum_orbit_deg: float,
    cum_reverse_deg: float,
    hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = spec["criteria"]
    phase_order = spec["phase_order"]
    all_done = len(reached_phases) == len(phase_order)
    status_text, status_color, active_ms = trajectory_label_at(spec, elapsed, hold_s=hold_s, done=all_done)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L1-3b RIGID FORMATION CW ORBIT (CITYSAMPLE STREET CLOCK)", (20, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.58, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (610, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  STREET CLOCK BY THE ARCH", (24, 79), font, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    fm = frame_metrics(spec, agents)
    for idx, name in enumerate(spec["names"]):
        y0 = 44 + idx * 280
        accent = DRONE_COLORS_RGB[name]
        role = spec["roles"][name].upper()
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role} (FPV -20d)", (1296, y0 + 20), font, 0.50, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (384, 216), interpolation=cv2.INTER_AREA)
        canvas[y0 + 34:y0 + 250, 1286:1670] = fpv
        cv2.rectangle(canvas, (1676, y0 + 34), (1914, y0 + 250), (22, 27, 35), -1)
        slot_err = fm["slot_errors_m"][name]
        yaw_err = fm["heading_errors_deg"][name]
        spd = fm["speeds_mps"][name]
        z_err = fm["z_errors_m"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"Slot Err: {slot_err:.3f}m", (52, 211, 153) if slot_err <= c["max_slot_error_m"] else (248, 113, 113)),
            (f"Yaw Err:  {yaw_err:.2f}d", (52, 211, 153) if yaw_err <= c["max_heading_error_deg"] else (255, 209, 102)),
            (f"Speed:    {spd:4.2f}m/s", (203, 213, 225)),
            (f"Z Err:    {z_err:.3f}m", accent),
            (f"Col:      {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1686, y0 + 68 + r_idx * 38), font, 0.46, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation_ready", "1. FORMATION READY"),
        ("orbit_45deg", "2. 45 DEG BASELINE"),
        ("orbit_90deg", "3. >=90 DEG ORBIT"),
        ("terminal_hover_hold", "4. HOVER HOLD >=1s"),
    )
    pill_w = 298
    for idx, (key, title) in enumerate(pill_specs):
        px, py = 18 + idx * (pill_w + 14), 776
        done = key in reached_phases
        active = (not done) and (active_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.45, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, trails_xy, 18, 836, 460, 230)

    cv2.rectangle(canvas, (494, 836), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 836), (1264, 840), (87, 222, 255), -1)
    spacings = ", ".join(f"{distance:.2f}" for distance in fm["adjacent_spacings_m"])
    air_col = any(agents[n]["collision"] for n in spec["names"])
    info_lines = [
        ("RIGID FORMATION & CW ORBIT TELEMETRY", (87, 222, 255), 0.54, 2),
        (f"CW Orbit: {cum_orbit_deg:5.1f}d (min >= 90d)   |   Cum Backtrack: {cum_reverse_deg:4.2f}d", (226, 232, 240), 0.45, 1),
        (f"Centroid R: {fm['centroid_radius_m']:5.2f}m (R Err {fm['radial_error_m']:.3f}m <= {c['max_radial_error_m']:.2f}m)", (226, 232, 240), 0.45, 1),
        (f"Spacing: [{spacings}]m   |   Max Slot Err: {fm['max_slot_error_m']:.3f}m", (203, 213, 225), 0.45, 1),
        (f"Min Sep: {fm['min_pair_m']:.2f}m (>= 2.0m)   |   Collisions: {'YES' if air_col else '0'}",
         (52, 211, 153) if (fm["min_pair_m"] >= c["min_separation_m"] and not air_col) else (248, 113, 113), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 892), (1920, 892), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 906), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 906), (1904, 910), (52, 211, 153), -1)
    summary = [
        (f"TASK: {spec['task_id']} ({len(reached_phases)}/{len(phase_order)} MILESTONES)", (52, 211, 153), 0.50, 2),
        ("Scene: CitySample Big_City_LVL (UE 5.8.3)  |  3 Drones", (203, 213, 225), 0.42, 1),
        (f"Target: Street Clock  |  R={spec['orbit']['radius_m']:.1f}m  Z={spec['orbit']['orbit_z_ned_m']:.1f}m", (203, 213, 225), 0.42, 1),
        (f"Terminal Hold: {hold_s:.2f}s / {c['min_hold_duration_s']:.1f}s  |  Clockwise >= 90 deg", status_color, 0.43, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 942 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def prepare_lighting(client: air.MultirotorClient) -> None:
    apply_collection_lighting(client, {"scene_id": "citysample", "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)
