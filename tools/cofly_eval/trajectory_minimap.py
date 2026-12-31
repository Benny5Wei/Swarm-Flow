"""Bottom-left real-time 2D top-down drone trajectory minimap overlay for CoFly-S videos."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import cv2
import numpy as np

from .task_registry import BENCHMARKS_ROOT, REPO_ROOT
from .video_compose import DRONE_COLORS_BGR

MINIMAP_TAG_KEY = "cofly_traj_minimap"
MINIMAP_TAG_VAL = "v1"
MINIMAP_TAG_FULL = f"{MINIMAP_TAG_KEY}={MINIMAP_TAG_VAL}"

EXTRA_DRONE_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 196, 120),
    (120, 235, 200),
    (140, 175, 255),
)


@dataclass(frozen=True)
class VideoTarget:
    """One discoverable (video, trajectory, optional task_spec) target."""

    kind: str  # "S1", "S1-legacy", "S2", "S3", "EVAL"
    target_id: str
    video_path: Path
    traj_path: Path
    spec_path: Path | None


@dataclass(frozen=True)
class Landmark:
    """Named 2D NED landmark for minimap plotting."""

    label: str
    north_m: float
    east_m: float


@dataclass
class TrajectorySeries:
    """Normalized per-frame trajectory samples and landmarks in NED meters."""

    drone_ids: tuple[str, ...]
    times_s: list[float]
    # drone_id -> list of (north_m, east_m, yaw_deg) aligned to times_s (None if absent at frame)
    tracks: dict[str, list[tuple[float, float, float] | None]]
    landmarks: list[Landmark]
    bounds_ne: tuple[float, float, float, float]  # (min_n, max_n, min_e, max_e)


def _wrap_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _lerp_angle_deg(a0: float, a1: float, alpha: float) -> float:
    return _wrap_deg(a0 + _wrap_deg(a1 - a0) * alpha)


def _yaw_deg_from_quat_xyzw(q: list[Any]) -> float:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _drone_sort_key(name: str) -> tuple[int, str]:
    m = re.search(r"(\d+)$", name)
    return (int(m.group(1)), name) if m else (999, name)


def _short_drone_label(name: str, fallback_idx: int) -> str:
    m = re.search(r"(\d+)$", name)
    return f"D{m.group(1)}" if m else f"D{fallback_idx + 1}"


def _drone_color_bgr(idx: int) -> tuple[int, int, int]:
    palette = DRONE_COLORS_BGR + EXTRA_DRONE_COLORS_BGR
    return palette[idx % len(palette)]


def discover_all_video_targets(repo_root: Path = REPO_ROOT) -> list[VideoTarget]:
    """Discover all 135 CoFly-S demo videos (42 S1 + 84 S2/S3) and 9 zero-priv eval videos."""
    repo_root = Path(repo_root)
    bench_root = repo_root / "datasets/multidrone_language/benchmarks"
    runs_root = repo_root / "datasets/multidrone_language/runs"
    results_root = repo_root / "tools/cofly_eval/results"

    targets: list[VideoTarget] = []

    # Pre-index legacy runs newest-first (mirrors tools/dashboard/scanner.py)
    all_run_dirs: list[Path] = []
    if runs_root.is_dir():
        all_run_dirs = sorted(
            (p.parent for p in runs_root.rglob("task.json")),
            key=lambda p: (p.parent.name, p.name),
            reverse=True,
        )

    # 1. 42 S1 suites + 84 S2/S3 variants
    if bench_root.is_dir():
        for sdir in sorted(p for p in bench_root.glob("cofly_*") if p.is_dir() and p.name != "cofly_l1"):
            dv = sdir / "demo_video.mp4"
            tj = sdir / "trajectory.json"
            sp = sdir / "task_spec.json"
            if dv.is_file() and tj.is_file():
                targets.append(
                    VideoTarget(
                        kind="S1",
                        target_id=sdir.name,
                        video_path=dv,
                        traj_path=tj,
                        spec_path=sp if sp.is_file() else None,
                    )
                )
            else:
                matched = [rd for rd in all_run_dirs if rd.name.startswith(sdir.name)]
                if matched:
                    rd = matched[0]
                    rv = rd / "video/demo/video.mp4"
                    rt = rd / "trajectory.jsonl"
                    if not rt.is_file():
                        rt = rd / "trajectory.json"
                    rs = rd / "task.json"
                    if not rs.is_file():
                        rs = sp
                    targets.append(
                        VideoTarget(
                            kind="S1-legacy",
                            target_id=sdir.name,
                            video_path=rv,
                            traj_path=rt,
                            spec_path=rs if rs.is_file() else None,
                        )
                    )

            vroot = sdir / "variants"
            if vroot.is_dir():
                for vdir in sorted(p for p in vroot.glob("s[23]_*") if p.is_dir()):
                    slot = "S2" if vdir.name.lower().startswith("s2_") else "S3"
                    v_sp = vdir / "task_spec.json"
                    targets.append(
                        VideoTarget(
                            kind=slot,
                            target_id=f"{sdir.name}/{vdir.name}",
                            video_path=vdir / "demo_video.mp4",
                            traj_path=vdir / "trajectory.json",
                            spec_path=v_sp if v_sp.is_file() else None,
                        )
                    )

    # 2. 9 Zero-privilege closed-loop eval results
    if results_root.is_dir():
        for rdir in sorted(p for p in results_root.iterdir() if p.is_dir()):
            ev = rdir / "eval_video.mp4"
            et = rdir / "eval_trajectory.json"
            if not ev.is_file() or not et.is_file():
                continue
            sp = rdir / "task_spec.json"
            if not sp.is_file():
                sm = rdir / "summary.json"
                if sm.is_file():
                    try:
                        sdata = json.loads(sm.read_text(encoding="utf-8"))
                        sd = str(sdata.get("suite_dir") or "").strip()
                        if sd and (repo_root / sd / "task_spec.json").is_file():
                            sp = repo_root / sd / "task_spec.json"
                    except (OSError, ValueError):
                        pass
            targets.append(
                VideoTarget(
                    kind="EVAL",
                    target_id=rdir.name,
                    video_path=ev,
                    traj_path=et,
                    spec_path=sp if sp.is_file() else None,
                )
            )

    return targets


def _extract_agent_ne(ag: dict[str, Any]) -> tuple[float, float] | None:
    for key in ("position_world_ned_m", "pos_ned_m", "world_ned_m", "position_ned_m"):
        val = ag.get(key)
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            n, e = float(val[0]), float(val[1])
            if math.isfinite(n) and math.isfinite(e):
                return (n, e)
    for key in ("position_ue_cm", "ue_world_cm"):
        val = ag.get(key)
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            n, e = float(val[0]) / 100.0, float(val[1]) / 100.0
            if math.isfinite(n) and math.isfinite(e):
                return (n, e)
    return None


def _extract_agent_yaw_deg(ag: dict[str, Any]) -> float | None:
    if "yaw_deg" in ag and ag["yaw_deg"] is not None:
        val = float(ag["yaw_deg"])
        if math.isfinite(val):
            return _wrap_deg(val)
    q = ag.get("quaternion_xyzw")
    if isinstance(q, (list, tuple)) and len(q) == 4:
        val = _yaw_deg_from_quat_xyzw(list(q))
        if math.isfinite(val):
            return _wrap_deg(val)
    pyr = ag.get("ue_rotation_pyr_deg")
    if isinstance(pyr, (list, tuple)) and len(pyr) >= 2:
        val = float(pyr[1])
        if math.isfinite(val):
            return _wrap_deg(val)
    for vkey in ("velocity_world_ned_mps", "vel_ned_mps"):
        vel = ag.get(vkey)
        if isinstance(vel, (list, tuple)) and len(vel) >= 2:
            vn, ve = float(vel[0]), float(vel[1])
            if math.hypot(vn, ve) > 0.25:
                return _wrap_deg(math.degrees(math.atan2(ve, vn)))
    return None


def _short_landmark_label(raw_key: str, obj: dict[str, Any]) -> str:
    cand = str(obj.get("target_id") or obj.get("id") or obj.get("name") or raw_key or "LM").strip()
    cand = re.sub(r"^(Target|Stack|Dock|Gate|Landmark)[_-]?", lambda m: m.group(1)[0], cand, flags=re.I)
    if "_" in cand:
        head = cand.split("_", 1)[0]
        if len(head) >= 2:
            cand = head
    if len(cand) > 6:
        cand = cand[:6]
    return cand.upper() or "LM"


def _collect_landmarks_from_obj(
    node: Any,
    key_hint: str,
    out: list[Landmark],
    depth: int = 0,
) -> None:
    if depth > 4:
        return
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _collect_landmarks_from_obj(item, f"{key_hint}{idx+1}", out, depth + 1)
        return
    if not isinstance(node, dict):
        return

    # Direct coordinate fields inside a landmark dict
    ne: tuple[float, float] | None = None
    for k in (
        "center_2d_ned_m",
        "target_2d_ned_m",
        "center_world_ned_m",
        "center_ned_m",
        "world_ned_m",
        "pos_ned_m",
        "position_world_ned_m",
        "beacon_center_ned_m",
        "marker_center_ned_m",
        "door_center_ned_m",
        "arch_center_ned_m",
        "center_m",
    ):
        val = node.get(k)
        if isinstance(val, (list, tuple)) and len(val) >= 2 and isinstance(val[0], (int, float)):
            n, e = float(val[0]), float(val[1])
            if math.isfinite(n) and math.isfinite(e):
                ne = (n, e)
                break
    if ne is None:
        for k in ("center_ue_cm", "ue_cm"):
            val = node.get(k)
            if isinstance(val, (list, tuple)) and len(val) >= 2 and isinstance(val[0], (int, float)):
                n, e = float(val[0]) / 100.0, float(val[1]) / 100.0
                if math.isfinite(n) and math.isfinite(e):
                    ne = (n, e)
                    break
    if ne is not None:
        out.append(Landmark(label=_short_landmark_label(key_hint, node), north_m=ne[0], east_m=ne[1]))

    for k, v in node.items():
        if isinstance(v, (dict, list)) and k not in ("anchor_samples_ned_m", "anchor_samples_ue_cm", "frames"):
            _collect_landmarks_from_obj(v, str(k), out, depth + 1)


def _extract_landmarks(
    traj_meta: dict[str, Any] | None,
    spec_data: dict[str, Any] | None,
    traj_ne_points: list[tuple[float, float]],
) -> list[Landmark]:
    raw: list[Landmark] = []
    container_keys = (
        "targets",
        "target",
        "landmarks",
        "stacks",
        "docks",
        "suspects",
        "rally_zone",
        "east_gantry",
        "scene_objects",
        "scene_props",
        "berth_states",
        "target_berth",
        "obstacle_probe",
        "gates",
        "site",
    )
    for src in (spec_data, traj_meta):
        if not isinstance(src, dict):
            continue
        for ck in container_keys:
            if ck in src:
                _collect_landmarks_from_obj(src[ck], ck, raw)

    if not raw or not traj_ne_points:
        return []

    ns = [p[0] for p in traj_ne_points]
    es = [p[1] for p in traj_ne_points]
    min_n, max_n = min(ns), max(ns)
    min_e, max_e = min(es), max(es)
    span = max(15.0, max_n - min_n, max_e - min_e)
    pad = max(35.0, 1.5 * span)

    filtered: list[Landmark] = []
    for lm in raw:
        if (min_n - pad) <= lm.north_m <= (max_n + pad) and (min_e - pad) <= lm.east_m <= (max_e + pad):
            if all(math.hypot(lm.north_m - ex.north_m, lm.east_m - ex.east_m) > 2.0 for ex in filtered):
                filtered.append(lm)
        if len(filtered) >= 6:
            break
    return filtered


def compute_bounds_ne(
    ne_points: list[tuple[float, float]],
    landmarks: list[Landmark] | None = None,
    *,
    margin_ratio: float = 0.15,
    min_span_m: float = 12.0,
) -> tuple[float, float, float, float]:
    """Compute rock-steady square-aspect NED bounds with ~15% margin."""
    pts = list(ne_points)
    for lm in landmarks or ():
        pts.append((lm.north_m, lm.east_m))
    if not pts:
        return (-10.0, 10.0, -10.0, 10.0)

    ns = [p[0] for p in pts]
    es = [p[1] for p in pts]
    min_n, max_n = min(ns), max(ns)
    min_e, max_e = min(es), max(es)
    span = max(min_span_m, max_n - min_n, max_e - min_e)
    half = 0.5 * span * (1.0 + 2.0 * margin_ratio)
    cn = 0.5 * (min_n + max_n)
    ce = 0.5 * (min_e + max_e)
    return (cn - half, cn + half, ce - half, ce + half)


def load_trajectory_series(traj_path: Path, spec_path: Path | None = None) -> TrajectorySeries:
    """Parse any CoFly-S trajectory (.json dict, .json list, or .jsonl) into a TrajectorySeries."""
    traj_path = Path(traj_path)
    traj_meta: dict[str, Any] | None = None
    if traj_path.suffix.lower() == ".jsonl":
        rows = [json.loads(ln) for ln in traj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        hz_default = 20.0
    else:
        raw = json.loads(traj_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            rows = raw
            hz_default = 20.0
        elif isinstance(raw, dict):
            traj_meta = raw
            rows = raw.get("frames") or raw.get("trajectory") or raw.get("steps") or []
            hz_default = float(raw.get("hz") or 20.0)
        else:
            raise ValueError(f"Unsupported trajectory JSON root type {type(raw).__name__} in {traj_path}")

    if not rows:
        raise ValueError(f"Trajectory contains 0 frames: {traj_path}")

    spec_data: dict[str, Any] | None = None
    if spec_path is not None and Path(spec_path).is_file():
        try:
            loaded = json.loads(Path(spec_path).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                spec_data = loaded
        except (OSError, ValueError):
            spec_data = None

    # Discover all drone IDs in deterministic order
    drone_set: set[str] = set()
    for row in rows:
        ags = row.get("agents") or row.get("drones") or {}
        if isinstance(ags, dict):
            drone_set.update(str(k) for k in ags.keys())
    drone_ids = tuple(sorted(drone_set, key=_drone_sort_key))
    if not drone_ids:
        raise ValueError(f"No drone agents found in {traj_path}")

    # Extract timestamps
    t0_ns: int | None = None
    times_s: list[float] = []
    for idx, row in enumerate(rows):
        if "t_s" in row and row["t_s"] is not None:
            t_val = float(row["t_s"])
        elif "time_s" in row and row["time_s"] is not None:
            t_val = float(row["time_s"])
        elif "simulation_timestamp_ns" in row and row["simulation_timestamp_ns"] is not None:
            ns = int(row["simulation_timestamp_ns"])
            if t0_ns is None:
                t0_ns = ns
            t_val = (ns - t0_ns) / 1e9
        else:
            t_val = idx / max(1.0, hz_default)
        times_s.append(t_val)

    raw_tracks: dict[str, list[tuple[float, float, float | None] | None]] = {d: [] for d in drone_ids}
    all_ne: list[tuple[float, float]] = []
    for row in rows:
        ags = row.get("agents") or row.get("drones") or {}
        for d in drone_ids:
            ag = ags.get(d) if isinstance(ags, dict) else None
            if not isinstance(ag, dict):
                raw_tracks[d].append(None)
                continue
            ne = _extract_agent_ne(ag)
            if ne is None:
                raw_tracks[d].append(None)
                continue
            all_ne.append(ne)
            yaw = _extract_agent_yaw_deg(ag)
            raw_tracks[d].append((ne[0], ne[1], yaw))

    if not all_ne:
        raise ValueError(f"No valid 2D NED coordinates found in {traj_path}")

    # Fill missing yaw from path tangent or previous yaw
    tracks: dict[str, list[tuple[float, float, float] | None]] = {}
    for d in drone_ids:
        seq = raw_tracks[d]
        resolved: list[tuple[float, float, float] | None] = []
        last_yaw = 0.0
        for idx, pt in enumerate(seq):
            if pt is None:
                resolved.append(None)
                continue
            n, e, y = pt
            if y is None:
                # Look ahead / behind for movement vector
                nxt = next((seq[j] for j in range(idx + 1, len(seq)) if seq[j] is not None), None)
                prv = next((seq[j] for j in range(idx - 1, -1, -1) if seq[j] is not None), None)
                if nxt is not None and math.hypot(nxt[0] - n, nxt[1] - e) > 0.05:
                    y = _wrap_deg(math.degrees(math.atan2(nxt[1] - e, nxt[0] - n)))
                elif prv is not None and math.hypot(n - prv[0], e - prv[1]) > 0.05:
                    y = _wrap_deg(math.degrees(math.atan2(e - prv[1], n - prv[0])))
                else:
                    y = last_yaw
            last_yaw = y
            resolved.append((n, e, y))
        tracks[d] = resolved

    landmarks = _extract_landmarks(traj_meta, spec_data, all_ne)
    bounds_ne = compute_bounds_ne(all_ne, landmarks)

    return TrajectorySeries(
        drone_ids=drone_ids,
        times_s=times_s,
        tracks=tracks,
        landmarks=landmarks,
        bounds_ne=bounds_ne,
    )


def detect_bl_box_replace_rect(frame_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Detect exact (x0, y0, w, h) covering the split-HUD bottom-left panel with clean margin before middle HUD."""
    h, _ = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    # Middle HUD top accent line starts around x=514 (legacy L1-2) or x=570..574 (CoFly-S)
    mid_hdr = np.max(gray[834:846, 496:610], axis=0)
    hdr_xs = [496 + i for i, val in enumerate(mid_hdr) if val > 80]
    if hdr_xs:
        mid_x0 = hdr_xs[0]
    else:
        body = np.max(gray[855:1060, 496:610], axis=0)
        dark = [496 + i for i, val in enumerate(body) if val < 50]
        mid_x0 = dark[-1] + 2 if dark else 574
    x1 = max(500, min(566, mid_x0 - 8))
    y0 = 828
    y1 = min(h - 4, 1074)
    return (8, y0, x1 - 8, y1 - y0)


def detect_minimap_rect(
    frame_bgr: np.ndarray,
    *,
    card_size: int = 268,
    margin: int = 16,
) -> tuple[int, int, int, int]:
    """Choose a crisp bottom-left (x0, y0, size, size) avoiding top-left HUD & bottom text."""
    h, w = frame_bgr.shape[:2]
    size = min(card_size, h - 2 * margin, w - 2 * margin)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Detect dark split-HUD bottom panel (y=720 or y=764) in 1280x720-overview layout
    hdr_dark = float(np.mean(gray[4:40, 20:min(1260, w)] < 68))
    if w >= 1280 and h >= 900:
        band720 = gray[722:734, 20:1260]
        below720 = gray[722 : h - 10, 20:1260]
        if (
            band720.size > 0
            and float(np.mean(band720 < 50)) > 0.96
            and float(np.std(band720)) < 3.0
            and float(np.mean(below720 < 68)) > 0.78
        ):
            y0 = max(margin + 12, 720 - margin - size)
            return (margin, y0, size, size)

        if hdr_dark > 0.68:
            below764 = gray[768 : h - 10, 20:1260]
            if below764.size > 0 and float(np.mean(below764 < 68)) > 0.78:
                y0 = max(margin + 44, 764 - margin - size)
                return (margin, y0, size, size)

    # 2. Detect dark horizontal separator separating overview from bottom FPV strip (e.g. s2_pyramid)
    if h >= 900:
        dark_rows = [y for y in range(690, 770) if float(np.mean(gray[y, 24:min(460, w)] < 42)) > 0.90]
        if len(dark_rows) >= 8:
            y_split = dark_rows[0]
            left_pad = margin + 12 if float(np.mean(gray[100:500, 0:18] < 35)) > 0.90 else margin
            y0 = max(margin + 40, y_split - margin - size)
            return (left_pad, y0, size, size)

    # 3. Fullscreen overview (with optional bottom-right FPV strip): true bottom-left of 1920x1080
    return (margin, h - margin - size, size, size)


def _nice_scale_meters(px_per_m: float, target_px_min: float = 34.0, target_px_max: float = 76.0) -> float:
    for cand in (1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 500.0):
        px = cand * px_per_m
        if target_px_min <= px <= target_px_max:
            return cand
    # Fallback closest
    raw = 50.0 / max(1e-6, px_per_m)
    mag = 10.0 ** math.floor(math.log10(max(1.0, raw)))
    for m in (1.0, 2.0, 5.0, 10.0):
        if m * mag >= raw:
            return m * mag
    return 10.0


def _draw_dashed_polyline(
    img: np.ndarray,
    pts: list[tuple[int, int]],
    color: tuple[int, int, int],
    *,
    dash_px: int = 5,
    gap_px: int = 5,
    thickness: int = 1,
) -> None:
    if len(pts) < 2:
        return
    accum = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 0.5:
            continue
        dx, dy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
        pos = 0.0
        while pos < seg_len:
            period = dash_px + gap_px
            phase = accum % period
            if phase < dash_px:
                draw_len = min(dash_px - phase, seg_len - pos)
                sx, sy = int(round(x0 + dx * pos)), int(round(y0 + dy * pos))
                ex, ey = int(round(x0 + dx * (pos + draw_len))), int(round(y0 + dy * (pos + draw_len)))
                cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
                pos += draw_len
                accum += draw_len
            else:
                skip_len = min(period - phase, seg_len - pos)
                pos += skip_len
                accum += skip_len


class MinimapCardRenderer:
    """Reusable high-contrast top-down 2D trajectory minimap card renderer."""

    def __init__(
        self,
        series: TrajectorySeries,
        *,
        card_size: int = 268,
        card_width: int | None = None,
        card_height: int | None = None,
        alpha: float = 0.84,
        show_reference_track: bool = True,
    ) -> None:
        self.series = series
        self.card_width = int(card_width or card_size)
        self.card_height = int(card_height or card_size)
        self.card_size = self.card_width
        self.alpha = float(alpha)
        self.show_reference_track = bool(show_reference_track)

        self.hdr_h = 26
        self.ftr_h = 24
        self.pad_x = 10
        self.plot_x0 = self.pad_x
        self.plot_y0 = self.hdr_h + 4
        self.plot_w = self.card_width - 2 * self.pad_x
        self.plot_h = self.card_height - self.hdr_h - self.ftr_h - 8

        self._update_geometry(series.bounds_ne)

    def _update_geometry(self, bounds_ne: tuple[float, float, float, float]) -> None:
        self.min_n, self.max_n, self.min_e, self.max_e = bounds_ne
        span_n = max(1e-3, self.max_n - self.min_n)
        span_e = max(1e-3, self.max_e - self.min_e)
        self.px_per_m = min(self.plot_w / span_e, self.plot_h / span_n)
        self.cn = 0.5 * (self.min_n + self.max_n)
        self.ce = 0.5 * (self.min_e + self.max_e)
        self.cx = self.plot_x0 + 0.5 * self.plot_w
        self.cy = self.plot_y0 + 0.5 * self.plot_h
        self._bg_cache = self._build_static_card()

    def ne_to_px(self, north_m: float, east_m: float) -> tuple[int, int]:
        px = int(round(self.cx + (east_m - self.ce) * self.px_per_m))
        py = int(round(self.cy - (north_m - self.cn) * self.px_per_m))
        px = max(self.plot_x0 + 2, min(self.plot_x0 + self.plot_w - 3, px))
        py = max(self.plot_y0 + 2, min(self.plot_y0 + self.plot_h - 3, py))
        return (px, py)

    def _build_static_card(self) -> np.ndarray:
        w, h = self.card_width, self.card_height
        card = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Plot area subtle recessed fill & grid
        x0, y0, pw, ph = self.plot_x0, self.plot_y0, self.plot_w, self.plot_h
        cv2.rectangle(card, (x0, y0), (x0 + pw, y0 + ph), (13, 17, 24), -1)
        for k in range(1, 4):
            gx = x0 + int(round(pw * k / 4.0))
            gy = y0 + int(round(ph * k / 4.0))
            cv2.line(card, (gx, y0 + 1), (gx, y0 + ph - 1), (28, 35, 46), 1)
            cv2.line(card, (x0 + 1, gy), (x0 + pw - 1, gy), (28, 35, 46), 1)
        cv2.rectangle(card, (x0, y0), (x0 + pw, y0 + ph), (50, 62, 80), 1)

        # Header title & N↑ compass
        cv2.putText(card, "DRONE TRAJECTORY", (10, 17), font, 0.37, (236, 242, 248), 1, cv2.LINE_AA)
        cv2.putText(card, "(TOP-DOWN)", (132, 17), font, 0.33, (150, 170, 195), 1, cv2.LINE_AA)

        # North arrow at top-right
        nx, ny = w - 16, 15
        cv2.arrowedLine(card, (nx, ny + 6), (nx, ny - 6), (87, 222, 255), 1, cv2.LINE_AA, tipLength=0.42)
        cv2.putText(card, "N", (nx - 14, ny + 3), font, 0.34, (87, 222, 255), 1, cv2.LINE_AA)

        # Optional faint dashed full-episode reference tracks
        if self.show_reference_track:
            for d_idx, did in enumerate(self.series.drone_ids):
                col = _drone_color_bgr(d_idx)
                faint = (int(col[0] * 0.34), int(col[1] * 0.34), int(col[2] * 0.34))
                pts = [self.ne_to_px(p[0], p[1]) for p in self.series.tracks[did] if p is not None]
                # Subsample dense segments for crisp dashed spacing
                if len(pts) > 2:
                    simp = [pts[0]]
                    for pt in pts[1:]:
                        if math.hypot(pt[0] - simp[-1][0], pt[1] - simp[-1][1]) >= 4.0:
                            simp.append(pt)
                    if simp[-1] != pts[-1]:
                        simp.append(pts[-1])
                    _draw_dashed_polyline(card, simp, faint, dash_px=4, gap_px=4, thickness=1)

        # Landmarks (subtle labeled diamonds with non-overlapping label placement)
        placed_boxes: list[tuple[int, int, int, int]] = []
        lm_px = [(lm, *self.ne_to_px(lm.north_m, lm.east_m)) for lm in self.series.landmarks]
        for lm, lx, ly in lm_px:
            diamond = np.array([[lx, ly - 4], [lx + 4, ly], [lx, ly + 4], [lx - 4, ly]], dtype=np.int32)
            cv2.fillPoly(card, [diamond], (55, 130, 195))
            cv2.polylines(card, [diamond], True, (130, 210, 255), 1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(lm.label, font, 0.30, 1)
            # Prefer above/below first to keep labels off horizontal flight corridors
            candidates = [
                (lx - tw // 2, ly - 7),
                (lx - tw // 2, ly + th + 7),
                (lx + 6, ly + 3),
                (lx - tw - 6, ly + 3),
            ]
            chosen: tuple[int, int] | None = None
            for cx, cy in candidates:
                bx0, by0, bx1, by1 = cx, cy - th, cx + tw, cy + 2
                if bx0 < x0 + 3 or bx1 > x0 + pw - 3 or by0 < y0 + 3 or by1 > y0 + ph - 18:
                    continue
                overlaps_any_diamond = any(
                    not (bx1 < dlx - 5 or bx0 > dlx + 5 or by1 < dly - 5 or by0 > dly + 5)
                    for _, dlx, dly in lm_px
                )
                overlaps_label = any(
                    not (bx1 < ox0 - 3 or bx0 > ox1 + 3 or by1 < oy0 - 2 or by0 > oy1 + 2)
                    for ox0, oy0, ox1, oy1 in placed_boxes
                )
                if not overlaps_any_diamond and not overlaps_label:
                    chosen = (cx, cy)
                    placed_boxes.append((bx0, by0, bx1, by1))
                    break
            if chosen is not None:
                cv2.putText(card, lm.label, chosen, font, 0.30, (195, 218, 240), 1, cv2.LINE_AA)

        # Scale bar in bottom-left of plot area
        scale_m = _nice_scale_meters(self.px_per_m)
        scale_px = max(16, int(round(scale_m * self.px_per_m)))
        sx0, sy0 = x0 + 8, y0 + ph - 10
        sx1 = min(x0 + pw - 10, sx0 + scale_px)
        cv2.line(card, (sx0, sy0), (sx1, sy0), (220, 230, 242), 2, cv2.LINE_AA)
        cv2.line(card, (sx0, sy0 - 3), (sx0, sy0 + 3), (220, 230, 242), 1, cv2.LINE_AA)
        cv2.line(card, (sx1, sy0 - 3), (sx1, sy0 + 3), (220, 230, 242), 1, cv2.LINE_AA)
        lbl = f"{int(scale_m)}m" if scale_m >= 1.0 and abs(scale_m - int(scale_m)) < 1e-6 else f"{scale_m:.1f}m"
        cv2.putText(card, lbl, (sx0, sy0 - 5), font, 0.31, (220, 230, 242), 1, cv2.LINE_AA)

        # Footer legend (D1..Dn)
        n_d = max(1, len(self.series.drone_ids))
        fy = h - 8
        step_x = min(56.0, (w - 18) / n_d)
        for d_idx, did in enumerate(self.series.drone_ids):
            col = _drone_color_bgr(d_idx)
            lx = int(round(12 + d_idx * step_x))
            cv2.circle(card, (lx + 4, fy - 3), 4, col, -1, cv2.LINE_AA)
            cv2.putText(card, _short_drone_label(did, d_idx), (lx + 11, fy), font, 0.33, (228, 236, 244), 1, cv2.LINE_AA)

        # Crisp border & top accent
        cv2.rectangle(card, (0, 0), (w - 1, h - 1), (82, 102, 130), 1)
        cv2.line(card, (1, 1), (w - 2, 1), (87, 222, 255), 1)
        return card

    def render_card(self, progress_idx: float) -> np.ndarray:
        """Render the minimap card at fractional trajectory index progress_idx in [0, len-1]."""
        card = self._bg_cache.copy()
        n_frames = len(self.series.times_s)
        if n_frames == 0:
            return card

        clamped = max(0.0, min(float(n_frames - 1), float(progress_idx)))
        k0 = int(math.floor(clamped))
        k1 = min(n_frames - 1, k0 + 1)
        frac = clamped - k0

        for d_idx, did in enumerate(self.series.drone_ids):
            col = _drone_color_bgr(d_idx)
            track = self.series.tracks[did]

            # Build solid trail up to k0 + interpolated current position
            trail_pts: list[tuple[int, int]] = []
            start_px: tuple[int, int] | None = None
            for i in range(k0 + 1):
                pt = track[i]
                if pt is None:
                    continue
                px_pt = self.ne_to_px(pt[0], pt[1])
                if start_px is None:
                    start_px = px_pt
                if not trail_pts or trail_pts[-1] != px_pt:
                    trail_pts.append(px_pt)

            cur_state: tuple[float, float, float] | None = None
            p0, p1 = track[k0], track[k1]
            if p0 is not None and p1 is not None:
                cur_state = (
                    p0[0] + (p1[0] - p0[0]) * frac,
                    p0[1] + (p1[1] - p0[1]) * frac,
                    _lerp_angle_deg(p0[2], p1[2], frac),
                )
            elif p0 is not None:
                cur_state = p0
            elif p1 is not None:
                cur_state = p1
            else:
                # Fallback to last valid position before k0
                for j in range(k0 - 1, -1, -1):
                    if track[j] is not None:
                        cur_state = track[j]
                        break

            if cur_state is not None:
                cur_px = self.ne_to_px(cur_state[0], cur_state[1])
                if not trail_pts or trail_pts[-1] != cur_px:
                    trail_pts.append(cur_px)

            # Growing solid colored trail
            if len(trail_pts) >= 2:
                arr = np.array(trail_pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(card, [arr], False, col, 2, cv2.LINE_AA)

            # Start hollow circle
            if start_px is not None:
                cv2.circle(card, start_px, 3, col, 1, cv2.LINE_AA)

            # Live drone filled marker + heading arrow
            if cur_state is not None:
                cx, cy = self.ne_to_px(cur_state[0], cur_state[1])
                rad = math.radians(cur_state[2])
                # NED yaw: 0=+North (up=-y), +90=+East (right=+x)
                dx = math.sin(rad)
                dy = -math.cos(rad)
                ax = int(round(cx + dx * 12.0))
                ay = int(round(cy + dy * 12.0))
                ax = max(self.plot_x0 + 2, min(self.plot_x0 + self.plot_w - 3, ax))
                ay = max(self.plot_y0 + 2, min(self.plot_y0 + self.plot_h - 3, ay))

                cv2.circle(card, (cx, cy), 6, (10, 14, 20), -1, cv2.LINE_AA)
                cv2.arrowedLine(card, (cx, cy), (ax, ay), (245, 250, 255), 1, cv2.LINE_AA, tipLength=0.45)
                cv2.circle(card, (cx, cy), 4, col, -1, cv2.LINE_AA)
                cv2.circle(card, (cx, cy), 1, (255, 255, 255), -1, cv2.LINE_AA)

        return card

    def overlay_on_frame(
        self,
        frame_bgr: np.ndarray,
        progress_idx: float,
        rect: tuple[int, int, int, int],
    ) -> np.ndarray:
        """Blend minimap card onto frame_bgr at (x0, y0, w, h) in-place and return frame."""
        x0, y0, cw, ch = rect
        card = self.render_card(progress_idx)
        if (cw, ch) != (self.card_width, self.card_height):
            card = cv2.resize(card, (cw, ch), interpolation=cv2.INTER_AREA)
        roi = frame_bgr[y0 : y0 + ch, x0 : x0 + cw]
        if roi.shape[:2] != (ch, cw):
            return frame_bgr
        if self.alpha >= 0.999:
            frame_bgr[y0 : y0 + ch, x0 : x0 + cw] = card
        else:
            blended = cv2.addWeighted(card, self.alpha, roi, 1.0 - self.alpha, 0.0)
            frame_bgr[y0 : y0 + ch, x0 : x0 + cw] = blended
        return frame_bgr


class LiveMinimapTracker:
    """Streaming minimap renderer for ZeroPrivilegeSession real-time frame composition."""

    def __init__(
        self,
        drone_ids: tuple[str, ...],
        spawn_poses_ned_m: dict[str, dict[str, Any]] | None = None,
        spec_data: dict[str, Any] | None = None,
        *,
        card_size: int = 268,
    ) -> None:
        self.drone_ids = tuple(drone_ids)
        self.card_size = int(card_size)
        self.times_s: list[float] = []
        self.tracks: dict[str, list[tuple[float, float, float] | None]] = {d: [] for d in self.drone_ids}

        init_pts: list[tuple[float, float]] = []
        for d in self.drone_ids:
            pose = (spawn_poses_ned_m or {}).get(d) or {}
            pos = pose.get("pos_ned_m") or pose.get("world_ned_m")
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                init_pts.append((float(pos[0]), float(pos[1])))

        self.landmarks = _extract_landmarks(None, spec_data, init_pts) if init_pts else []
        self.all_ne: list[tuple[float, float]] = list(init_pts)
        self.bounds_ne = compute_bounds_ne(self.all_ne, self.landmarks, margin_ratio=0.20, min_span_m=18.0)
        self.series = TrajectorySeries(
            drone_ids=self.drone_ids,
            times_s=self.times_s,
            tracks=self.tracks,
            landmarks=self.landmarks,
            bounds_ne=self.bounds_ne,
        )
        self.renderer = MinimapCardRenderer(
            self.series, card_size=self.card_size, show_reference_track=False
        )

    def push_and_overlay(
        self,
        frame_bgr: np.ndarray,
        agents: dict[str, dict[str, Any]],
        t_s: float,
    ) -> np.ndarray:
        """Append current agent states, expand bounds if needed, and blend minimap onto frame."""
        self.times_s.append(float(t_s))
        expanded = False
        min_n, max_n, min_e, max_e = self.bounds_ne
        for d in self.drone_ids:
            ag = agents.get(d) or {}
            ne = _extract_agent_ne(ag)
            if ne is None:
                self.tracks[d].append(None)
                continue
            yaw = _extract_agent_yaw_deg(ag)
            if yaw is None:
                yaw = 0.0
            self.tracks[d].append((ne[0], ne[1], yaw))
            self.all_ne.append(ne)
            if not (min_n + 1.0 <= ne[0] <= max_n - 1.0 and min_e + 1.0 <= ne[1] <= max_e - 1.0):
                expanded = True

        if expanded:
            self.bounds_ne = compute_bounds_ne(self.all_ne, self.landmarks, margin_ratio=0.20, min_span_m=18.0)
            self.series.bounds_ne = self.bounds_ne
            self.renderer._update_geometry(self.bounds_ne)

        rect = detect_minimap_rect(frame_bgr, card_size=self.card_size)
        return self.renderer.overlay_on_frame(frame_bgr, float(len(self.times_s) - 1), rect)


def read_mp4_metadata(video_path: Path) -> dict[str, str]:
    """Read container format tags via ffprobe."""
    proc = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        data = json.loads(proc.stdout)
        tags = (data.get("format") or {}).get("tags") or {}
        return {str(k).lower(): str(v) for k, v in tags.items()}
    except ValueError:
        return {}


def has_minimap_tag(video_path: Path) -> bool:
    """Return True if video_path already carries the cofly_traj_minimap=v1 metadata tag."""
    tags = read_mp4_metadata(video_path)
    if tags.get(MINIMAP_TAG_KEY) == MINIMAP_TAG_VAL:
        return True
    return MINIMAP_TAG_FULL in tags.get("comment", "")


def _choose_sample_rect(
    video_path: Path,
    frame_count: int,
    card_size: int,
    *,
    replace_bl_box: bool = False,
) -> tuple[int, int, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        probe_idx = min(max(0, frame_count // 3), max(0, frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, probe_idx)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Failed to read frame from {video_path}")
        if replace_bl_box:
            return detect_bl_box_replace_rect(frame)
        return detect_minimap_rect(frame, card_size=card_size)
    finally:
        cap.release()


def _encode_with_minimap(
    video_path: Path,
    out_path: Path,
    renderer: MinimapCardRenderer,
    rect: tuple[int, int, int, int],
    *,
    width: int,
    height: int,
    fps: float,
    frame_count: int,
    n_traj: int,
    crf: int,
    max_bitrate_kbps: int | None,
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if max_bitrate_kbps is not None and max_bitrate_kbps > 0:
        cmd.extend(["-maxrate", f"{max_bitrate_kbps}k", "-bufsize", f"{max_bitrate_kbps * 2}k"])
    cmd.extend(
        [
            "-movflags",
            "+faststart+use_metadata_tags",
            "-metadata",
            f"{MINIMAP_TAG_KEY}={MINIMAP_TAG_VAL}",
            "-metadata",
            f"comment={MINIMAP_TAG_FULL}",
            str(out_path),
        ]
    )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    cap = cv2.VideoCapture(str(video_path))
    idx = 0
    try:
        denom = max(1, frame_count - 1)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            prog = (idx / denom) * max(0, n_traj - 1)
            renderer.overlay_on_frame(frame, prog, rect)
            proc.stdin.write(frame.tobytes())
            idx += 1
    finally:
        cap.release()
        if proc.stdin is not None:
            proc.stdin.close()

    stderr_bytes = b""
    if proc.stderr is not None:
        try:
            stderr_bytes = proc.stderr.read()
        finally:
            proc.stderr.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}) for {video_path}: {stderr_bytes.decode(errors='replace')}")
    if idx == 0:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")


def overlay_video_with_minimap(
    video_path: Path,
    traj_path: Path,
    *,
    spec_path: Path | None = None,
    out_path: Path | None = None,
    card_size: int = 268,
    rect_override: tuple[int, int, int, int] | None = None,
    replace_bl_box: bool = False,
    alpha: float = 0.84,
    max_size_mb: float = 25.0,
    force: bool = False,
) -> dict[str, Any]:
    """Render trajectory minimap onto video_path -> out_path atomically with idempotency check."""
    video_path = Path(video_path)
    traj_path = Path(traj_path)
    dst = Path(out_path) if out_path is not None else video_path

    if not force and dst == video_path and has_minimap_tag(video_path):
        return {
            "status": "skipped_already_tagged",
            "video": str(video_path),
            "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
        }

    series = load_trajectory_series(traj_path, spec_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if fps <= 0.0 or not math.isfinite(fps):
        fps = 20.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if frame_count <= 0:
        # Count frames defensively if container header lacks frame count
        cap2 = cv2.VideoCapture(str(video_path))
        frame_count = 0
        while cap2.read()[0]:
            frame_count += 1
        cap2.release()

    rect = (
        rect_override
        if rect_override is not None
        else _choose_sample_rect(video_path, frame_count, card_size, replace_bl_box=replace_bl_box)
    )
    eff_alpha = 1.0 if replace_bl_box else alpha
    if replace_bl_box or rect_override is not None:
        renderer = MinimapCardRenderer(
            series,
            card_width=rect[2],
            card_height=rect[3],
            alpha=eff_alpha,
        )
    else:
        renderer = MinimapCardRenderer(series, card_size=card_size, alpha=eff_alpha)
    duration_s = frame_count / fps
    cap_kbps: int | None = None
    if max_size_mb > 0 and duration_s > 0:
        # Leave ~8% headroom below max_size_mb for container/faststart overhead
        cap_kbps = max(400, int((max_size_mb * 0.92 * 8192.0) / duration_s))

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.stem}.minimap_tmp.{os.getpid()}.mp4")
    try:
        crf = 22
        _encode_with_minimap(
            video_path,
            tmp_path,
            renderer,
            rect,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            n_traj=len(series.times_s),
            crf=crf,
            max_bitrate_kbps=cap_kbps,
        )
        size_mb = tmp_path.stat().st_size / (1024 * 1024)
        if max_size_mb > 0 and size_mb > max_size_mb and duration_s > 0:
            tight_kbps = max(350, int((max_size_mb * 0.85 * 8192.0) / duration_s))
            _encode_with_minimap(
                video_path,
                tmp_path,
                renderer,
                rect,
                width=width,
                height=height,
                fps=fps,
                frame_count=frame_count,
                n_traj=len(series.times_s),
                crf=26,
                max_bitrate_kbps=tight_kbps,
            )
            size_mb = tmp_path.stat().st_size / (1024 * 1024)

        if not has_minimap_tag(tmp_path):
            raise RuntimeError(f"Output failed metadata verification: {tmp_path}")
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "status": "rendered",
        "video": str(dst),
        "frames": frame_count,
        "traj_frames": len(series.times_s),
        "drones": len(series.drone_ids),
        "landmarks": len(series.landmarks),
        "rect": rect,
        "size_mb": round(size_mb, 2),
    }


def _process_one_target(
    idx: int,
    target: VideoTarget,
    card_size: int,
    max_size_mb: float,
    force: bool,
    replace_bl_box: bool = False,
) -> tuple[int, str, dict[str, Any]]:
    # Keep <= 25 MB limit for all CoFly-S demo_video.mp4; allow higher cap only if needed for long evals
    limit = max_size_mb if target.kind != "EVAL" else max(max_size_mb, 45.0)
    res = overlay_video_with_minimap(
        target.video_path,
        target.traj_path,
        spec_path=target.spec_path,
        out_path=target.video_path,
        card_size=card_size,
        replace_bl_box=replace_bl_box,
        max_size_mb=limit,
        force=force,
    )
    return (idx, target.target_id, res)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Overlay bottom-left 2D drone trajectory minimap on CoFly-S videos.")
    parser.add_argument("--list", action="store_true", help="List all discovered targets and verify trajectory readability.")
    parser.add_argument("--all", action="store_true", help="Process all 135 discovered targets in-place.")
    parser.add_argument("--indices", type=str, default="", help="Comma-separated target indices (from --list) to process.")
    parser.add_argument("--replace-bl-box", action="store_true", help="Auto-detect and replace existing split-HUD bottom-left panel with opaque minimap.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes for --all/--indices.")
    parser.add_argument("--video", type=Path, help="Single input video path.")
    parser.add_argument("--traj", type=Path, help="Single trajectory JSON/JSONL path.")
    parser.add_argument("--spec", type=Path, default=None, help="Optional task_spec.json path.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output video path (defaults to in-place).")
    parser.add_argument("--card-size", type=int, default=268, help="Minimap square size in pixels (default: 268).")
    parser.add_argument("--max-size-mb", type=float, default=25.0, help="Target max output MP4 size in MB (default: 25.0).")
    parser.add_argument("--force", action="store_true", help="Re-render even if cofly_traj_minimap=v1 tag is present.")
    args = parser.parse_args(argv)

    if args.list:
        targets = discover_all_video_targets()
        for idx, t in enumerate(targets):
            print(f"{idx:03d} [{t.kind:9s}] {t.target_id} -> {t.video_path.relative_to(REPO_ROOT)} | {t.traj_path.relative_to(REPO_ROOT)}")
        print(f"TOTAL_TARGETS={len(targets)}")
        return 0

    if args.video is not None:
        if args.traj is None:
            parser.error("--traj is required when --video is provided")
        res = overlay_video_with_minimap(
            args.video,
            args.traj,
            spec_path=args.spec,
            out_path=args.out,
            card_size=args.card_size,
            replace_bl_box=args.replace_bl_box,
            max_size_mb=args.max_size_mb,
            force=args.force,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if not args.all and not args.indices:
        parser.print_help()
        return 1

    targets = discover_all_video_targets()
    if args.indices:
        chosen_idx = [int(tok.strip()) for tok in args.indices.split(",") if tok.strip()]
        work = [(i, targets[i]) for i in chosen_idx]
    else:
        work = list(enumerate(targets))

    failures: list[tuple[int, str, str]] = []
    done = 0
    if args.workers <= 1:
        for i, t in work:
            try:
                _, tid, res = _process_one_target(
                    i, t, args.card_size, args.max_size_mb, args.force, args.replace_bl_box
                )
                done += 1
                print(f"[{done}/{len(work)}] {i:03d} {tid}: {res['status']} ({res['size_mb']} MB)")
            except Exception as exc:
                failures.append((i, t.target_id, repr(exc)))
                print(f"[FAIL] {i:03d} {t.target_id}: {exc!r}", file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    _process_one_target, i, t, args.card_size, args.max_size_mb, args.force, args.replace_bl_box
                )
                for i, t in work
            ]
            for fut in as_completed(futs):
                try:
                    i, tid, res = fut.result()
                    done += 1
                    print(f"[{done}/{len(work)}] {i:03d} {tid}: {res['status']} ({res['size_mb']} MB)", flush=True)
                except Exception as exc:
                    failures.append((-1, "worker", repr(exc)))
                    print(f"[FAIL] {exc!r}", file=sys.stderr, flush=True)

    print(f"SUMMARY: ok={done} failed={len(failures)} total={len(work)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
