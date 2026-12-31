"""Post-hoc 1920x1080 H.264 +faststart composite video writer and mock FPV renderer."""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
from typing import Any

try:
    import av
except ImportError:
    av = None

try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np

DEMO_W = 1920
DEMO_H = 1080

DRONE_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 222, 87),   # Cyan-Blue
    (153, 211, 52),   # Emerald
    (102, 209, 255),  # Amber
    (182, 114, 244),  # Pink
    (116, 158, 255),  # Coral
)


def render_synthetic_fpv_bgr(
    drone_id: str,
    pos_ned: list[float],
    yaw_deg: float,
    pitch_deg: float,
    *,
    width: int = 1280,
    height: int = 720,
    is_overview: bool = False,
    scene_id: str = "mock",
    faulted: bool = False,
    all_positions: dict[str, list[float]] | None = None,
) -> np.ndarray:
    """Render a clean deterministic synthetic RGB/BGR frame for offline mock testing."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    horizon_y = int(height * (0.48 - 0.012 * pitch_deg))
    horizon_y = max(40, min(height - 40, horizon_y))

    # Sky and ground bands
    img[:horizon_y, :] = (165, 115, 70) if not is_overview else (90, 68, 46)
    img[horizon_y:, :] = (56, 74, 58) if scene_id in ("coast", "forest") else (62, 62, 74)

    if cv2 is not None:
        # Compass azimuth ticks along horizon
        yaw_shift = int(((yaw_deg % 360.0) / 360.0) * width)
        for k in range(-2, 6):
            tx = (k * (width // 4) - yaw_shift) % width
            cv2.line(img, (tx, horizon_y - 12), (tx, horizon_y + 12), (220, 230, 240), 2)
        cv2.line(img, (0, horizon_y), (width, horizon_y), (210, 220, 230), 2)

        if is_overview and all_positions:
            cx, cy = width // 2, height // 2
            for idx, (nid, p) in enumerate(sorted(all_positions.items())):
                px = int(cx + p[1] * 4.0) % width
                py = int(cy - p[0] * 2.5) % height
                col = DRONE_COLORS_BGR[idx % len(DRONE_COLORS_BGR)]
                cv2.circle(img, (px, py), 10, col, -1)
                cv2.putText(img, nid, (px + 12, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
        else:
            label = f"{drone_id} | YAW {yaw_deg:+.1f} deg | MOCK FPV"
            if faulted:
                label += " [FAULTED]"
            cv2.putText(img, label, (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 245, 250), 2, cv2.LINE_AA)
    return img


def save_png_bgr(path: Path, bgr_img: np.ndarray) -> None:
    """Write BGR numpy array to PNG cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if cv2 is not None:
        ok = cv2.imwrite(str(path), bgr_img)
        if not ok:
            raise RuntimeError(f"cv2.imwrite failed for {path}")
        return
    # Minimal pure-Python PNG fallback if cv2 is absent
    import struct
    import zlib

    rgb = bgr_img[:, :, ::-1]
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=1)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def compose_eval_frame(
    images_bgr: dict[str, np.ndarray],
    *,
    task_id: str,
    scene_id: str,
    drone_ids: tuple[str, ...],
    agents: dict[str, dict[str, Any]],
    t_s: float,
    step_idx: int,
    faulted_drones: set[str] | None = None,
    minimap_tracker: Any = None,
) -> np.ndarray:
    """Compose a 1920x1080 BGR review frame (overview left + onboard FPV tiles right + HUD)."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required to compose eval_video.mp4")

    faulted_drones = faulted_drones or set()
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (DEMO_W, 44), (26, 32, 42), -1)
    cv2.putText(
        canvas,
        f"ZERO-PRIVILEGE CLOSED-LOOP EVAL  |  {task_id} ({scene_id})  |  PILOT: HYDROGEN",
        (20, 30),
        font,
        0.58,
        (242, 245, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"step={step_idx:03d}  t={t_s:06.2f}s",
        (1640, 30),
        font,
        0.58,
        (87, 222, 255),
        2,
        cv2.LINE_AA,
    )

    # Overview panel (left: 1280x720 at y=44..764)
    ov = images_bgr.get("overview")
    if ov is not None:
        if ov.shape[:2] != (720, 1280):
            ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
        canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 54), (420, 84), (18, 22, 28), -1)
    cv2.putText(canvas, "POST-HOC OVERVIEW CAMERA (HUMAN REVIEW ONLY)", (22, 74), font, 0.40, (230, 236, 242), 1, cv2.LINE_AA)

    # Bottom-left telemetry panel (y=764..1080, x=0..1280)
    cv2.rectangle(canvas, (0, 764), (1280, DEMO_H), (22, 27, 35), -1)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    cv2.putText(canvas, "ONBOARD TELEMETRY & SEPARATION SUMMARY", (20, 796), font, 0.50, (210, 220, 232), 1, cv2.LINE_AA)

    positions = [agents[n]["position_world_ned_m"] for n in drone_ids if n in agents]
    min_sep = float("inf")
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            min_sep = min(min_sep, math.dist(positions[i], positions[j]))
    sep_txt = f"{min_sep:.2f}m" if math.isfinite(min_sep) else "-"
    cols_total = sum(1 for n in drone_ids if (agents.get(n) or {}).get("collision"))
    cv2.putText(
        canvas,
        f"Active Drones: {len(drone_ids) - len(faulted_drones)}/{len(drone_ids)}  |  Min 3D Sep: {sep_txt}  |  Collisions: {cols_total}",
        (20, 830),
        font,
        0.52,
        (52, 211, 153) if cols_total == 0 else (90, 90, 250),
        1,
        cv2.LINE_AA,
    )

    for idx, n in enumerate(drone_ids):
        ag = agents.get(n) or {}
        pos = ag.get("position_world_ned_m") or [0.0, 0.0, 0.0]
        vel = ag.get("velocity_world_ned_mps") or [0.0, 0.0, 0.0]
        spd = math.hypot(*vel)
        accent = DRONE_COLORS_BGR[idx % len(DRONE_COLORS_BGR)]
        row_y = 868 + idx * 38
        st_lbl = "FAULTED" if n in faulted_drones else ("COLLISION" if ag.get("collision") else "ACTIVE")
        cv2.putText(
            canvas,
            f"{n} [{st_lbl}]  NED=({pos[0]:+6.2f}, {pos[1]:+6.2f}, {pos[2]:+6.2f})  spd={spd:4.2f} m/s",
            (24, row_y),
            font,
            0.48,
            accent,
            1,
            cv2.LINE_AA,
        )

    # Right column: stacked onboard FPV panels (x=1280..1920, y=44..1080)
    cv2.line(canvas, (1280, 44), (1280, DEMO_H), (48, 58, 72), 2)
    n_drones = max(1, len(drone_ids))
    avail_h = DEMO_H - 44
    tile_h = avail_h // n_drones
    hdr_h = 24
    img_h = max(40, tile_h - hdr_h)
    tile_w = DEMO_W - 1280

    for idx, n in enumerate(drone_ids):
        y0 = 44 + idx * tile_h
        accent = DRONE_COLORS_BGR[idx % len(DRONE_COLORS_BGR)]
        cv2.rectangle(canvas, (1280, y0), (DEMO_W, y0 + hdr_h), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + hdr_h), accent, -1)
        tag = f"{n} FPV" + (" [FAULT]" if n in faulted_drones else "")
        cv2.putText(canvas, tag, (1296, y0 + 17), font, 0.46, accent, 1, cv2.LINE_AA)

        fpv = images_bgr.get(n)
        if fpv is not None:
            resized = cv2.resize(fpv, (tile_w, img_h), interpolation=cv2.INTER_AREA)
            canvas[y0 + hdr_h : y0 + hdr_h + img_h, 1280:DEMO_W] = resized

    if minimap_tracker is not None:
        minimap_tracker.push_and_overlay(canvas, agents, t_s)

    return canvas


class FaststartVideoWriter:
    """Encode 1920x1080 H.264 yuv420p MP4 with +faststart moov atom at front."""

    def __init__(
        self,
        path: Path,
        *,
        width: int = DEMO_W,
        height: int = DEMO_H,
        nominal_hz: int = 20,
        has_minimap: bool = False,
    ) -> None:
        if av is None or cv2 is None:
            raise RuntimeError("PyAV (av) and OpenCV (cv2) are required to encode eval_video.mp4")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(
            str(self.path),
            mode="w",
            options={"movflags": "faststart+use_metadata_tags"},
        )
        if has_minimap:
            self.container.metadata["cofly_traj_minimap"] = "v1"
            self.container.metadata["comment"] = "cofly_traj_minimap=v1"
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "20", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts: int | None = None
        self.count = 0
        self.closed = False

    def add_bgr(self, bgr_img: np.ndarray, stamp_ns: int, zero_ns: int) -> None:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None:
            if pts <= self.last_pts:
                pts = self.last_pts + 1
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = pts
        frame.time_base = Fraction(1, 1_000_000)
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)
        self.last_pts = pts
        self.count += 1

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()
