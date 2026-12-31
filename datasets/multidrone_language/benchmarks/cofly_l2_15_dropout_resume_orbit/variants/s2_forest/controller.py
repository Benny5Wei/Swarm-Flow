"""C2-continuous breakpoint-resume orbit controller & HUD compositor for CoFly-S L2-15 S2 (Forest)."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

VARIANT_DIR = Path(__file__).resolve().parent
MULTIDRONE_ROOT = VARIANT_DIR.parents[3]
for p in (VARIANT_DIR, MULTIDRONE_ROOT / "service"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluator import (  # noqa: E402
    compass_az_deg,
    evaluate,
    inward_yaw_deg,
    ring_point_ned,
    wrap_360,
    wrap_deg,
    write_json,
    yaw_quat,
)

NAMES = ["Drone1", "Drone2", "Drone3"]
HZ = 10
STEP = 1.0 / HZ
MAX_SPEED_MPS = 8.0

T_INIT_HOLD = 1.2
T_DEPLOY = 8.2
DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY  # 9.4
T_ENTRY_HOLD = 0.8
SWEEP_START_S = DEPLOY_END_S + T_ENTRY_HOLD  # 10.2
T_PRE_DROP = 6.5
T_DROP_S = SWEEP_START_S + T_PRE_DROP  # 16.7
T_POST_SWEEP = 18.0
ORBIT_END_S = T_DROP_S + T_POST_SWEEP  # 34.7
T_FINAL_HOLD = 2.8
TOTAL_END_S = ORBIT_END_S + T_FINAL_HOLD  # 37.5

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
}


def _min_jerk(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def build_dropout_schedule(spec: dict, *, dropout_drone: str | None = None) -> dict:
    """Build role-agnostic 3->2 dropout-breakpoint-resume clockwise schedule."""
    names = list(spec["names"])
    drop_d = dropout_drone or spec["parameters"]["nominal_dropout_drone"]
    if drop_d not in names:
        raise ValueError(f"Unknown dropout drone {drop_d}")
    pre_deg = float(spec["parameters"]["dropout_pre_sweep_deg"])
    seam_deg = float(spec["parameters"]["seam_overlap_deg"])

    # Assign 120-deg staggered entry azimuths using spec["sectors"][n]["start_az_deg"]
    start_az = {n: float(spec["sectors"][n]["start_az_deg"]) for n in names}

    # Find predecessor (counter-clockwise neighbor) and successor (clockwise neighbor) of drop_d
    drop_s = start_az[drop_d]
    others = [n for n in names if n != drop_d]
    # Predecessor has largest (drop_s - start_az[n]) % 360 closest to 120 from behind
    pred_d = min(others, key=lambda n: (drop_s - start_az[n]) % 360.0)
    succ_d = [n for n in others if n != pred_d][0]

    # Breakpoint reached by drop_d at T_DROP_S
    breakpoint_az = wrap_360(drop_s + pre_deg)
    # Predecessor currently at (pred_s + pre_deg); it must sweep forward past drop_s + pre_deg to succ_d's start + seam!
    pred_span_to_succ = (start_az[succ_d] - start_az[pred_d]) % 360.0
    if pred_span_to_succ < 1e-3:
        pred_span_to_succ = 360.0
    succ_span_to_pred = 360.0 - pred_span_to_succ

    target_total_arc = {
        pred_d: pred_span_to_succ + seam_deg,  # bridges pred -> drop_s -> breakpoint -> succ_start + seam
        succ_d: succ_span_to_pred + seam_deg,  # bridges succ -> pred_start + seam
        drop_d: pre_deg,
    }
    return {
        "dropout_drone": drop_d,
        "pred_survivor": pred_d,
        "succ_survivor": succ_d,
        "start_az": start_az,
        "breakpoint_az": breakpoint_az,
        "target_total_arc": target_total_arc,
    }


def _c2_post_drop_arc(u: float, total_after_drop: float, initial_omega_norm: float) -> float:
    """C1/C2 smooth arc ramp starting with nonzero velocity initial_omega_norm and ending at 0."""
    # Blend initial velocity omega0 into quintic completion over u in [0, 1]
    u = max(0.0, min(1.0, float(u)))
    v0 = max(0.0, min(2.0 * total_after_drop, initial_omega_norm))
    # Linear-plus-quintic residual ensures s(0)=0, s'(0)=v0, s(1)=total_after_drop, s'(1)=0, monotonic for v0 <= 2*total
    h0 = u * (1.0 - u) * (1.0 - u)  # derivative at 0 is 1, at 1 is 0, h0(0)=0, h0(1)=0
    return total_after_drop * _min_jerk(u) + v0 * h0


def reference_pose(spec: dict, sched: dict, name: str, t: float) -> tuple[np.ndarray, float]:
    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["parameters"]["orbit_radius_m"])
    z_orb = float(spec["parameters"]["orbit_z_ned_m"])
    sec = spec["sectors"][name]
    r0, az0 = float(sec["staging_polar"][0]), float(sec["staging_polar"][1])
    z_off = float(sec.get("deploy_z_offset_m", 0.0))
    az_start = float(sched["start_az"][name])
    drop_d = sched["dropout_drone"]
    pre_deg = float(spec["parameters"]["dropout_pre_sweep_deg"])
    park_r = float(spec["parameters"]["safe_park_radius_m"])
    park_z = float(spec["parameters"]["safe_park_z_ned_m"])

    # Pre-drop angular velocity peak ~ linear-average speed over T_PRE_DROP with smooth ramp
    if t <= T_INIT_HOLD:
        r, az, z = r0, az0, z_orb
    elif t <= DEPLOY_END_S:
        s = (t - T_INIT_HOLD) / T_DEPLOY
        u = _min_jerk(s)
        # Keep r >= r_orb smoothly along polar chord so path stays in west clearing
        r = r0 + _min_jerk(min(1.0, s / 0.35)) * (r_orb - r0)
        # Signed delta using sector's deploy_dir (+1 clockwise, -1 short CCW)
        ddir = float(sec.get("deploy_dir", 1.0))
        if ddir >= 0.0:
            d_az = (az_start - az0) % 360.0
        else:
            d_az = -((az0 - az_start) % 360.0)
        az = wrap_360(az0 + u * d_az)
        z = z_orb + z_off * math.sin(math.pi * s)
    elif t <= SWEEP_START_S:
        r, az, z = r_orb, az_start, z_orb
    elif t <= T_DROP_S:
        u = (t - SWEEP_START_S) / T_PRE_DROP
        # Cosine ease-in so omega ramps smoothly from 0 to steady omega_pre at T_DROP_S
        # arc(u) = pre_deg * (u - sin(pi*u)/(2*pi))? Wait: arc'(0)=0, arc'(1)=pre_deg*(1+0.5)=1.5*pre_deg? Let's use smooth S:
        # integral of 0.5*(1 - cos(pi*s)) on [0..1] = 0.5 -> scaled by 2 gives u - sin(pi*u)/pi (max slope 2 at u=1)
        arc = pre_deg * (u - math.sin(math.pi * u) / math.pi)
        r, az, z = r_orb, wrap_360(az_start + arc), z_orb
    elif t <= ORBIT_END_S:
        if name == drop_d:
            # Exits radially outward cleanly over first 5.5s, holds parked safely afterward
            bp_az = wrap_360(az_start + pre_deg)
            u_exit = min(1.0, (t - T_DROP_S) / 5.5)
            m = _min_jerk(u_exit)
            r = r_orb + m * (park_r - r_orb)
            az = wrap_360(bp_az + 6.0 * m)
            z = z_orb + m * (park_z - z_orb)
        else:
            u = (t - T_DROP_S) / T_POST_SWEEP
            # Initial normalized angular rate at u=0 matches end of T_PRE_DROP:
            # d(arc)/du|_{T_DROP} = 2 * pre_deg / T_PRE_DROP * T_POST_SWEEP
            v0_norm = 2.0 * pre_deg * (T_POST_SWEEP / T_PRE_DROP)
            rem = sched["target_total_arc"][name] - pre_deg
            arc = pre_deg + _c2_post_drop_arc(u, rem, v0_norm)
            r, az, z = r_orb, wrap_360(az_start + arc), z_orb
    else:
        if name == drop_d:
            bp_az = wrap_360(az_start + pre_deg)
            r, az, z = park_r, wrap_360(bp_az + 6.0), park_z
        else:
            r, az, z = r_orb, wrap_360(az_start + sched["target_total_arc"][name]), z_orb

    pos = np.array(ring_point_ned(t2d, r, az, z), dtype=float)
    yaw = wrap_deg(inward_yaw_deg(t2d, pos[:2]))
    return pos, yaw


def simulate_reference_trajectory(spec: dict, *, dropout_drone: str | None = None) -> dict:
    sched = build_dropout_schedule(spec, dropout_drone=dropout_drone)
    cam_cfg = spec["camera_mount"]
    frames = []
    n_steps = int(round(TOTAL_END_S * HZ)) + 1
    eps = 0.005
    drop_frame = int(round(T_DROP_S * HZ))
    for k in range(n_steps):
        t = round(k * STEP, 4)
        stamp_ns = int(round(t * 1e9))
        agents = {}
        for name in spec["names"]:
            pos, yaw = reference_pose(spec, sched, name, t)
            nxt, _ = reference_pose(spec, sched, name, t + eps)
            prv, _ = reference_pose(spec, sched, name, max(0.0, t - eps))
            vel = (nxt - prv) / ((t + eps) - max(0.0, t - eps))
            if t <= 0.2 or t >= ORBIT_END_S + 0.3 or (name == sched["dropout_drone"] and t >= T_DROP_S + 6.0):
                if t <= T_INIT_HOLD or t >= ORBIT_END_S + 0.4 or (name == sched["dropout_drone"] and t >= T_DROP_S + 6.0):
                    vel = np.zeros(3, dtype=float)
            agents[name] = {
                "position_world_ned_m": [float(v) for v in pos],
                "velocity_world_ned_mps": [float(v) for v in vel],
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "collision": False,
                "camera": {
                    "position_world_ned_m": [float(v) for v in pos],
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp_ns,
                },
            }
        frames.append({"frame": k, "simulation_timestamp_ns": stamp_ns, "t_s": t, "agents": agents})
    events = [{
        "type": "logical_node_dropout",
        "frame": drop_frame,
        "t_s": round(drop_frame * STEP, 2),
        "drone": sched["dropout_drone"],
        "reason": "injected_comm_dropout",
        "breakpoint_az_deg": round(sched["breakpoint_az"], 2),
    }]
    return {
        "schema": "cofly-trajectory-v1",
        "task_id": spec["task_id"],
        "hz": HZ,
        "events": events,
        "frames": frames,
    }


def _draw_orbit_minimap(canvas, spec, agents, trails_xy, drop_d, t, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "CLOCKWISE ORBIT & BREAKPOINT (+N UP, +E RIGHT)", (x0 + 10, y0 + 19),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)
    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["parameters"]["orbit_radius_m"])
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    scale = min((w - pad_l - pad_r) / 34.0, (h - pad_t - pad_b) / 32.0)
    cx = x0 + pad_l + 0.56 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.50 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        dn = wx - t2d[0]
        de = wy - t2d[1]
        return int(round(cx + de * scale)), int(round(cy - dn * scale))

    tc_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, tc_px, max(1, int(round(r_orb * scale))), (64, 78, 98), 1, cv2.LINE_AA)
    cv2.circle(canvas, tc_px, max(1, int(round(float(spec["parameters"]["safe_park_radius_m"]) * scale))), (75, 58, 42), 1, cv2.LINE_AA)
    cv2.circle(canvas, tc_px, 4, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.putText(canvas, "TOWER", (tc_px[0] + 6, tc_px[1] + 4), font, 0.34, (252, 165, 165), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        col = (255, 92, 92) if (n == drop_d and t >= T_DROP_S) else DRONE_COLORS_RGB[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        tag = f"{n[-1]}*" if (n == drop_d and t >= T_DROP_S) else n[-1]
        cv2.putText(canvas, tag, (pt[0] + 7, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def render_demo_frame(images: dict, spec: dict, agents: dict, t: float, *,
                      covered_deg: float, gap_deg: float, drop_d: str,
                      active_milestone: str, trails_xy: dict) -> np.ndarray:
    """Compose 1920x1080 RGB frame: 720p overview + 3x 400x225 FPVs + telemetry HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    ov = images.get("overview")
    if ov is not None:
        if ov.shape[:2] != (720, 1280):
            ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
        canvas[0:720, 0:1280] = ov

    # Header bar over overview top-left
    cv2.rectangle(canvas, (0, 0), (1280, 42), (16, 20, 26), -1)
    cv2.putText(canvas, f"{spec['task_id']} | Forest Tower CW Dropout & Breakpoint Resume",
                (16, 28), font, 0.64, (235, 242, 250), 2, cv2.LINE_AA)

    # Right sidebar: 3 FPV panels
    for idx, n in enumerate(NAMES):
        y0 = 12 + idx * 242
        x0 = 1296
        fpv = images.get(n)
        if fpv is not None:
            thumb = cv2.resize(fpv, (400, 225), interpolation=cv2.INTER_AREA) if fpv.shape[:2] != (225, 400) else fpv
            canvas[y0:y0 + 225, x0:x0 + 400] = thumb
        border = (255, 92, 92) if (n == drop_d and t >= T_DROP_S) else DRONE_COLORS_RGB[n]
        cv2.rectangle(canvas, (x0, y0), (x0 + 400, y0 + 225), border, 2)
        status = "DROPOUT/PARK" if (n == drop_d and t >= T_DROP_S) else "ORBITING"
        cv2.rectangle(canvas, (x0, y0), (x0 + 185, y0 + 24), (16, 20, 26), -1)
        cv2.putText(canvas, f"{n} [{status}]", (x0 + 8, y0 + 17), font, 0.44, border, 1, cv2.LINE_AA)

    # Bottom HUD panel
    cv2.rectangle(canvas, (0, 720), (1920, 1080), (20, 24, 32), -1)
    cv2.putText(canvas, f"t = {t:5.2f}s   Phase: {active_milestone}   Union Cov: {covered_deg:5.1f}/360 deg (Gap: {gap_deg:4.1f} deg)",
                (24, 764), font, 0.65, (235, 242, 250), 2, cv2.LINE_AA)
    col_cnt = sum(1 for n in NAMES if agents[n].get("collision", False))
    drop_state = f"{drop_d} SAFE-PARKED" if t >= T_DROP_S + 5.0 else (f"{drop_d} EXITING" if t >= T_DROP_S else "ALL 3 NOMINAL")
    cv2.putText(canvas, f"Dropout: {drop_state}   Col: {col_cnt}",
                (24, 804), font, 0.56, (165, 230, 180) if col_cnt == 0 else (255, 90, 90), 1, cv2.LINE_AA)

    t2d = spec["target"]["target_2d_ned_m"]
    for idx, n in enumerate(NAMES):
        pos = agents[n]["position_world_ned_m"]
        r_now = math.hypot(pos[0] - t2d[0], pos[1] - t2d[1])
        az_now = compass_az_deg(t2d, pos[:2])
        spd = float(np.linalg.norm(agents[n]["velocity_world_ned_mps"]))
        cv2.putText(canvas, f"{n}: R={r_now:4.1f}m  Az={az_now:5.1f}d  Z={pos[2]:5.1f}m  V={spd:3.1f}m/s",
                    (24, 855 + idx * 42), font, 0.52, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)

    _draw_orbit_minimap(canvas, spec, agents, trails_xy, drop_d, t, 1296, 738, 600, 326)
    return canvas


class DemoVideoWriter:
    def __init__(self, out_mp4: Path, width: int = 1920, height: int = 1080, fps: int = HZ):
        self.out_mp4 = Path(out_mp4)
        self.tmp_mp4 = self.out_mp4.with_name(f".{self.out_mp4.stem}.tmp.mp4")
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-fps_mode", "passthrough",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(self.tmp_mp4),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def write(self, frame_rgb: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            err = self.proc.stderr.read().decode(errors="ignore") if self.proc.stderr else ""
            raise RuntimeError(f"ffmpeg exited {rc}: {err[-800:]}")
        self.tmp_mp4.replace(self.out_mp4)
