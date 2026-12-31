"""Survey a native container-row passage and record L2-5 S2 in UnrealZoo."""

from __future__ import annotations

import argparse
import io
from itertools import combinations, groupby, product
import tempfile
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from controller import MorphBypassPlanner, TOTAL_DURATION_S  # noqa: E402
from evaluator import NAMES, default_task_spec, evaluate  # noqa: E402


sys.path.insert(0, str(_HERE.parents[2] / "cofly_l1_4_bypass"))
sys.path.insert(0, str(_HERE.parents[5]))
from unrealzoo_bypass_survey import actor_colors, object_mask, projected_landmark, route_ground, visible_native_floe
from tools.cofly_eval.video_compose import FaststartVideoWriter


DEFAULT_UZ_ROOT = _HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_DEPS = "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
DRONE_BP_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"
DRONE_APP_IDS = {"Drone1": 0, "Drone2": 1, "Drone3": 2}


def _ensure_uz_paths(uz_root: Path) -> None:
    for rel in ("runtime-packages", "unrealzoo-gym"):
        p = str(uz_root / rel)
        if p not in sys.path:
            sys.path.insert(0, p)


def ned_to_ue(pos_ned: list[float] | np.ndarray) -> list[float]:
    return [float(pos_ned[0]) * 100.0, float(pos_ned[1]) * 100.0, -float(pos_ned[2]) * 100.0]


def ue_to_ned(pos_ue: list[float] | np.ndarray) -> list[float]:
    return [float(pos_ue[0]) / 100.0, float(pos_ue[1]) / 100.0, -float(pos_ue[2]) / 100.0]


def _wrap_deg(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def _look_at_rpy_ue(cam_ue: list[float], target_ue: list[float]) -> tuple[float, float, float]:
    dx = target_ue[0] - cam_ue[0]
    dy = target_ue[1] - cam_ue[1]
    dz = target_ue[2] - cam_ue[2]
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, max(1e-6, math.hypot(dx, dy))))
    return (pitch, yaw, 0.0)


def _setup_private_runtime(runtime_dir: Path, private_dir: Path, port: int, width: int = 960, height: int = 540) -> Path:
    private_dir.mkdir(parents=True, exist_ok=False)
    os.symlink(runtime_dir / "Engine", private_dir / "Engine")
    proj_src = runtime_dir / "UnrealZoo_UE5_7"
    proj_dst = private_dir / "UnrealZoo_UE5_7"
    proj_dst.mkdir()
    for sub in ("Content", "Config", "Plugins"):
        if (proj_src / sub).exists():
            os.symlink(proj_src / sub, proj_dst / sub)
    bin_src = proj_src / "Binaries/Linux"
    bin_dst = proj_dst / "Binaries/Linux"
    bin_dst.mkdir(parents=True)
    for item in bin_src.iterdir():
        if item.name == "unrealcv.ini":
            continue
        if item.name == "UnrealZoo_UE5_7":
            shutil.copy2(item, bin_dst / item.name)
        else:
            os.symlink(item, bin_dst / item.name)
    (bin_dst / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth={width}\nHeight={height}\nFOV=90\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )
    return bin_dst / "UnrealZoo_UE5_7"


def _wait_ue_ready(log_path: Path, proc: subprocess.Popen[bytes], timeout_s: float = 120.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"UnrealZoo exited early with code {proc.returncode}")
        if log_path.is_file():
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            if "CreateFreeCamera" in txt or "LogDirectNavPointExporter" in txt:
                time.sleep(2.0)
                return
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for UnrealZoo startup log {log_path}")


def _decode_bgr(api: Any, cam_id: int) -> np.ndarray:
    raw = api.client.request(f"vget /camera/{cam_id}/lit bmp")
    if isinstance(raw, str):
        raise RuntimeError(f"Camera {cam_id} lit capture failed: {raw}")
    img = api.decoder.decode_img(raw, "bmp", False)
    if img is None:
        raise RuntimeError(f"Failed decoding BMP frame for cam {cam_id}")
    return img[:, :, :3].copy()


class DemoVideoWriter:
    """Compose 1920x1080 H.264 +faststart overview + 3 FPV thumbnails."""

    def __init__(self, out_path: Path, fps: float = 20.0) -> None:
        self._writer = FaststartVideoWriter(out_path, nominal_hz=int(fps))

    def write(self, overview_bgr: np.ndarray, fpv_map: dict[str, np.ndarray], time_s: float, total_s: float) -> None:
        canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas[:720, :1280] = cv2.resize(overview_bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        for idx, name in enumerate(NAMES):
            top = idx * 270
            canvas[top:top + 270, 1280:1760] = cv2.resize(fpv_map[name], (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(canvas, name, (1770, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 1, cv2.LINE_AA)
        pct = min(1.0, max(0.0, time_s / max(1e-3, total_s)))
        cv2.rectangle(canvas, (20, 20), (360, 56), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"L2-5 S2  t={time_s:4.1f}s / {total_s:4.1f}s",
            (30, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (20, 62), (20 + int(340 * pct), 68), (80, 220, 120), -1)
        self._writer.add_bgr(canvas, round(time_s * 1e9), 0)

    def close(self) -> None:
        self._writer.close()


def group_container_rows(locations, survey):
    left, right = survey["row_x_bounds_ned_m"]
    result = []
    for y in survey["row_y_centers_ned_m"]:
        group = {name: p for name, p in locations.items() if left <= p[0] / 100.0 <= right
                 and abs(p[1] / 100.0 - y) <= survey["row_center_tolerance_m"]}
        if len(group) >= survey["minimum_row_actors"]:
            result.append(group)
    return result


def container_objects(client, survey):
    names = str(client.request("vget /objects", timeout=30)).split()
    pattern = re.compile(survey["actor_pattern"], re.IGNORECASE)
    candidates = [name for name in names if pattern.fullmatch(name)]
    locations = {}
    for index in range(0, len(candidates), 64):
        batch = candidates[index:index + 64]
        replies = client.request([f"vget /object/{name}/location" for name in batch], timeout=30)
        locations.update({name: [float(v) for v in str(row).split()] for name, row in zip(batch, replies, strict=True)})
    groups = group_container_rows(locations, survey)
    return {name: point for group in groups for name, point in group.items()}, groups


def measure_anchored_structure(client, group, step_ticks):
    names = list(group)
    points = np.asarray(list(group.values()))
    x, y, _ = points.mean(axis=0)
    eye_z = points[:, 2].max() + 4300.0
    client.request(f"vset /camera/0/location {x:.2f} {y:.2f} {eye_z:.2f}")
    client.request("vset /camera/0/rotation -90 0 0")
    client.request("vset /camera/0/fov 54")
    step_ticks(client, 4)
    colors = actor_colors(client, names)
    mask = object_mask(client, 0, colors)
    rows, cols = mask.nonzero()
    depth = np.load(io.BytesIO(client.request("vget /camera/0/depth npy", timeout=30))).squeeze()[rows, cols]
    h, w = mask.shape
    focal = w / (2.0 * math.tan(math.radians(27.0)))
    world_x = x - (rows + 0.5 - h / 2.0) * depth / focal
    world_y = y + (cols + 0.5 - w / 2.0) * depth / focal
    pad = 725.0
    on_anchor = (np.isfinite(depth) & (depth > 0) & (world_x >= points[:, 0].min() - pad)
                 & (world_x <= points[:, 0].max() + pad) & (world_y >= points[:, 1].min() - pad)
                 & (world_y <= points[:, 1].max() + pad)
                 & (eye_z - depth >= points[:, 2].min() - 100.0)
                 & (eye_z - depth <= points[:, 2].max() + 350.0))
    if np.count_nonzero(on_anchor) < 100:
        raise ValueError(f"native overhead mask has {len(rows)} pixels, {int(on_anchor.sum())} at the target location")
    x_pixels, y_pixels = world_x[on_anchor] / 100.0, world_y[on_anchor] / 100.0
    if min(np.ptp(x_pixels), np.ptp(y_pixels)) < 2.5:
        raise ValueError("surveyed mask is too small for a native container row")
    plan = np.column_stack((x_pixels, y_pixels)).astype(np.float32)
    footprint = cv2.convexHull(plan).reshape(-1, 2).astype(float).tolist()
    return {"actors": names, "colors_bgr": colors, "footprint_xy_ned_m": footprint,
            "bounds_x_ned_m": [float(x_pixels.min()) - 0.25, float(x_pixels.max()) + 0.25],
            "bounds_y_ned_m": [float(y_pixels.min()) - 0.25, float(y_pixels.max()) + 0.25],
            "top_z_ned_m": float(depth[on_anchor].min() - eye_z) / 100.0,
            "near_actor_pixels": int(np.count_nonzero(on_anchor)), "geometry_source": "overhead_depth_mask"}


def seed_row_extent(group, colors):
    """Predict camera stations from mesh origins and the port's native 12 m container footprint."""
    points = np.asarray([ue_to_ned(point) for point in group.values()])
    return {"actors": list(group), "colors_bgr": colors,
            "bounds_x_ned_m": [float(points[:, 0].min()) - 1.25, float(points[:, 0].max()) + 1.25],
            "bounds_y_ned_m": [float(points[:, 1].min()) - 6.1, float(points[:, 1].max()) + 6.1],
            "top_z_ned_m": float(points[:, 2].min()) - 2.5, "geometry_source": "native_mesh_pose_seed"}


def admissible_wall_ranges(ranges, clearance):
    return all(math.isfinite(r) and r >= clearance for r in ranges) and sum(ranges) < 6.0 + 2.0 * clearance


def candidate_gaps(walls, clearance, minimum_overlap, heading_step=15, *, headings=None):
    options = []
    for a, b in combinations(walls, 2):
        for heading in headings if headings is not None else range(0, 360, heading_step):
            theta = math.radians(heading)
            c, s = math.cos(theta), math.sin(theta)
            extents = []
            for wall in (a, b):
                footprint = wall.get("footprint_xy_ned_m")
                pad = 0.25 if footprint else 0.0
                if footprint is None:
                    footprint = [(x, y) for x in wall["bounds_x_ned_m"] for y in wall["bounds_y_ned_m"]]
                along, lateral = zip(*[(x * c + y * s, -x * s + y * c) for x, y in footprint])
                extents.append((min(along) - pad, max(along) + pad, min(lateral) - pad, max(lateral) + pad))
            (low, left), (high, right) = sorted(zip(extents, (a, b)), key=lambda item: item[0][2])
            entry, exit = max(low[0], high[0]), min(low[1], high[1])
            lo, hi = low[3], high[2]
            if exit - entry >= minimum_overlap and 2 * clearance + 0.8 <= hi - lo < 6.0 + 2 * clearance:
                options.append((hi - lo, heading, entry, exit, lo, hi, left, right))
    return sorted(options, key=lambda row: row[0])


def probe_wall_slices(client, step_ticks, positions, heading, walls):
    records = []
    for pose in positions:
        x, y, z = ned_to_ue(pose)
        client.request(f"vset /camera/0/location {x:.3f} {y:.3f} {z:.3f}")
        ranges, native_surface, surface_points = [], [], []
        for yaw, wall in zip((heading - 90.0, heading + 90.0), walls, strict=True):
            client.request(f"vset /camera/0/rotation 0.0 {yaw:.3f} 0.0")
            step_ticks(client, 2)
            depth = np.load(io.BytesIO(client.request("vget /camera/0/depth npy", timeout=30))).squeeze()
            h, w = depth.shape
            middle = (slice(h // 2 - 1, h // 2 + 2), slice(w // 2 - 1, w // 2 + 2))
            distance = float(np.median(depth[middle])) / 100.0
            ranges.append(distance)
            angle = math.radians(yaw)
            point = [pose[0] + distance * math.cos(angle), pose[1] + distance * math.sin(angle), pose[2]]
            surface_points.append(point)
            masked = bool(object_mask(client, 0, wall["colors_bgr"])[middle].any())
            native_surface.append(masked or matches_registered_face(point, pose, wall))
        records.append({"position_ned_m": pose, "wall_ranges_m": ranges, "native_surfaces": native_surface,
                        "surface_points_ned_m": surface_points})
    return records


def matches_registered_face(point, eye, wall):
    bounds = wall.get("native_face_registration_ned_m")
    if bounds is None:
        return False
    x, y, z = point
    y_range, blocks = bounds
    if y_range[0] <= eye[1] <= y_range[1]:
        return False
    face = y_range[0] if eye[1] < y_range[0] else y_range[1]
    return bool(abs(y - face) <= 0.55 and any(abs(x - px) <= 1.30 and pz - 2.55 <= z <= pz + 0.05
                                               for px, _, pz in blocks))


def verified_sections(stations, cross_sections, clearance, minimum_overlap):
    samples = zip(stations, cross_sections, strict=True)

    def is_open(row):
        sample = row[1]
        return (sample.get("agl_m", math.inf) >= 2.5 and all(sample["native_surfaces"])
                and admissible_wall_ranges(sample["wall_ranges_m"], clearance))

    for valid, group in groupby(samples, key=is_open):
        if not valid:
            continue
        interval = list(group)
        entry, exit = float(interval[0][0]), float(interval[-1][0])
        if exit - entry >= minimum_overlap:
            yield entry, exit, [sample for _, sample in interval]


def survey_native_gap(client, spec, step_ticks, work):
    """Freeze the measured footprint of two original container rows."""
    survey = spec["native_survey"]
    sites, groups = container_objects(client, survey)
    walls = []
    for group in groups:
        try:
            wall = measure_anchored_structure(client, group, step_ticks)
        except ValueError as error:
            print(f"Container overhead failed for {list(group)}: {error}; checking original side surfaces", flush=True)
            wall = seed_row_extent(group, actor_colors(client, group))
        wall["native_face_registration_ned_m"] = [wall["bounds_y_ned_m"], [ue_to_ned(point) for point in group.values()]]
        walls.append(wall)

    clearance = spec["criteria"]["min_bypass_clearance_m"]
    options = candidate_gaps(walls, clearance, survey["minimum_along_overlap_m"], survey.get("heading_step_deg", 15),
                             headings=survey.get("candidate_headings_deg"))

    diagnostics = {"native_actor_positions_ue_cm": sites, "native_candidates": walls,
                   "candidate_gap_widths_m": [row[0] for row in options]}
    path = work / "native_gap_survey.json"
    path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(f"Measured {len(walls)} native container rows and {len(options)} candidate passages", flush=True)
    preferred_heading = survey["preferred_heading_deg"]
    ranked = sorted(options, key=lambda row: (abs(_wrap_deg(row[1] - preferred_heading)), row[0]))
    for width, heading, entry, exit, lo, hi, a, b in ranked:
        lateral_mid = (lo + hi) / 2
        lm = spec["site"]["landmark"]
        theta = math.radians(heading)
        c, s = math.cos(theta), math.sin(theta)

        def to_world(u, v, altitude):
            return [u * c - v * s, u * s + v * c, altitude]

        attempt = {"actors": a["actors"] + b["actors"], "heading_deg": heading, "footprint_width_m": width}
        stations = np.linspace(entry - 0.5, exit + 0.5, math.ceil((exit - entry + 1.0) / 0.8) + 1)
        top = max(a["top_z_ned_m"], b["top_z_ned_m"])
        try:
            floors = route_ground(client, [to_world(station, lateral_mid, top - 15.0) for station in stations], step_ticks)
        except ValueError as error:
            diagnostics.setdefault("rejected_routes", []).append({**attempt, "floor_probe_error": str(error)})
            path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
            continue
        limits = (top + 0.7, float(np.median(floors)) - 2.5)
        attempt.update(measured_floor_z_ned_m=floors, flight_z_limits_ned_m=limits)
        if limits[0] > limits[1]:
            diagnostics.setdefault("rejected_routes", []).append({**attempt, "reason": "walls below the permitted flight height"})
            path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
            continue
        measurements = []
        levels = [z for z in survey["flight_levels_ned_m"] if limits[0] <= z <= limits[1]]
        for z in dict.fromkeys((*levels, sum(limits) / 2.0, limits[0], limits[1])):
            cross = probe_wall_slices(client, step_ticks, [to_world(station, lateral_mid, z) for station in stations], heading, (a, b))
            for sample, height in zip(cross, floors, strict=True):
                sample["agl_m"] = height - z
            measurements.append(cross)
            section = next(verified_sections(stations, cross, clearance, survey["minimum_along_overlap_m"]), None)
            if section is not None:
                entry, exit, cross = section
                break
        else:
            diagnostics.setdefault("rejected_routes", []).append({**attempt, "wall_slices": measurements})
            path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
            continue
        along_mid = (entry + exit) / 2
        floor = min(sample["agl_m"] + z for sample in cross)
        lateral_ranges = [sample["wall_ranges_m"] for sample in cross]
        approach, departure = survey["approach_and_exit_m"]
        spec["site"].update(heading_deg=heading, flight_z_ned_m=z, ground_z_ned_m=floor,
                            start_center_ned_m=to_world(entry - approach, lateral_mid, z),
                            goal_center_ned_m=to_world(exit + departure, lateral_mid, z))
        spec["site"].pop("exit_detour", None)
        detour = survey.get("exit_detour")
        if detour and heading == detour["heading_deg"]:
            route_lateral = (detour["centerline_y_ned_m"] - to_world(along_mid, lateral_mid, z)[1]) / c
            spec["site"]["exit_detour"] = {
                "along_m": [exit - along_mid + offset for offset in detour["after_passage_m"]],
                "lateral_m": route_lateral,
                "restore_distance_m": detour["restore_distance_m"],
            }
        lm.update(name="Native container-row passage", label_zh="两排集装箱之间的窄道",
                  center_ned_m=to_world(along_mid, lateral_mid, z),
                  half_along_m=(exit-entry)/2, half_lateral_m=0.0)
        spec["parameters"]["left_pass_lateral_m"] = 0.0
        spec["site"]["corridor_walls_m"] = [-min(r[0] for r in lateral_ranges), min(r[1] for r in lateral_ranges)]
        spec["site"]["native_corridor_evidence"] = {
            "width_m": max(sum(ranges) for ranges in lateral_ranges), "seed_width_m": width,
            "actors": a["actors"] + b["actors"], "entry_m": entry, "exit_m": exit, "structures": [a, b],
            "actual_wall_ranges_m": lateral_ranges, "cross_section_proof": cross,
        }
        eye = to_world(entry - 19.0, lateral_mid - 24.0, z-17.0)
        look = to_world(along_mid, lateral_mid, z)
        spec["scene_cues"].update(overview_cam_ue_cm=ned_to_ue(eye), overview_target_ue_cm=ned_to_ue(look),
                                  landmark_name="两排集装箱之间的窄道",
                                  landmark_actor=a["actors"] + b["actors"],
                                  landmark_center_ned_m=look, landmark_center_ue_cm=ned_to_ue(look),
                                  ground_z_ned_m=floor, flight_z_ned_m=z, heading_deg=heading)
        planner = MorphBypassPlanner(spec)
        planned = evaluate(planner.build_synthetic_trajectory(), spec)
        if not planned["success"]:
            diagnostics.setdefault("rejected_routes", []).append({"actors": a["actors"] + b["actors"],
                                                                 "plan": planned["checks"], "heading_deg": heading})
            path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
            continue
        sample_points = [slot["pos_ned_m"].tolist() for t in np.linspace(0.0, TOTAL_DURATION_S, 41)
                         for slot in planner.sample(float(t)).values()]
        try:
            heights = route_ground(client, sample_points, step_ticks)
        except ValueError as error:
            diagnostics.setdefault("rejected_routes", []).append({"actors": a["actors"] + b["actors"], "reason": str(error)})
            path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
            continue
        floor = min(heights)
        spec["site"]["ground_z_ned_m"] = floor
        spec["scene_cues"]["ground_z_ned_m"] = floor
        spec["site"]["native_corridor_evidence"]["ground_samples_z_ned_m"] = heights
        spec["initial_state"]["heading_deg"] = heading
        spec["initial_state"]["spawn_positions_ned_m"] = {name: row["pos_ned_m"].tolist() for name, row in planner.sample(0.0).items()}
        spec["native_survey_required"] = False
        return planner
    raise ValueError(f"No pair of original container rows proves a safe narrow passage: {path}")


def probe_exit_detour(api, planner, step_ticks):
    if not planner.exit_detour:
        return {}
    first, _, _, last = planner.exit_detour["along_m"]
    points = set()
    for t in np.arange(0.0, TOTAL_DURATION_S, 0.20):
        for state in planner.sample(float(t)).values():
            position = state["pos_ned_m"]
            along = (position[:2] - planner.center_xy) @ planner.fwd
            if along < first - 0.4:
                continue
            for offset in (-0.25, 0.0, 0.25):
                point = position.copy()
                point[:2] += offset * planner.right
                points.add(tuple(round(float(axis), 2) for axis in point))
            if along >= last and (planner.along_goal - along) < 3.0:
                for offset in (-1.0, 0.0, 1.0):
                    point = position.copy()
                    point[:2] += offset * planner.right + 1.5 * planner.fwd
                    points.add(tuple(round(float(axis), 2) for axis in point))
    client = api.client
    name = "NativeExitClearanceProbe"
    client.request(f"vset /objects/spawn_from_path {DRONE_BP_PATH} {name}")
    try:
        x, y, z = ned_to_ue(planner.sample(0.0)[NAMES[0]]["pos_ned_m"])
        client.request(f"vset /object/{name}/location {x:.2f} {y:.2f} {z + 2000.0:.2f}")
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        api.set_random(name, 0)
        api.set_interval(name, 1000)
        api.set_phy(name, 1)
        radius = json.loads(str(client.request(f"vbp {name} nav_update_collision"))).get("ReturnValue")
        if not radius or float(radius) <= 0.0:
            raise RuntimeError("The native flight-clearance probe has no collision body")
        for point in sorted(points):
            x, y, z = ned_to_ue(point)
            client.request(f"vbp {name} set_loc {x:.2f} {y:.2f} {z:.2f}")
            api.set_move_bp(name, [0.0, 0.0, 0.0, 0.0])
            step_ticks(1)
            reading = json.loads(str(client.request(f"vbp {name} get_hit")))
            if bool(int(reading["Hit"])):
                raise ValueError(f"Native passage exit lacks clearance at {point}")
    finally:
        client.request(f"vset /object/{name}/destroy")
        step_ticks(2)
    return {"samples": len(points), "lateral_tracking_margin_m": 0.25,
            "terminal_forward_tracking_margin_m": 1.5, "terminal_lateral_tracking_margin_m": 1.0}


def _spawn_drones(api: Any, planner: MorphBypassPlanner, step_ticks_fn: Any) -> tuple[dict[str, str], dict[str, int]]:
    ref0 = planner.sample(0.0)
    actors: dict[str, str] = {}
    cam_ids: dict[str, int] = {}
    for i, name in enumerate(NAMES):
        actor = f"l25_s2_{name.lower()}"
        actors[name] = actor
        tmp_ue = [
            float(ref0[name]["pos_ned_m"][0]) * 100.0 - 2000.0,
            float(ref0[name]["pos_ned_m"][1]) * 100.0 + i * 2200.0,
            -float(ref0[name]["pos_ned_m"][2]) * 100.0 + 400.0,
        ]
        res = api.client.request(f"vset /objects/spawn_from_path {DRONE_BP_PATH} {actor}")
        if isinstance(res, str) and "error" in res.lower():
            raise RuntimeError(f"Spawn {actor} failed: {res}")
        api.client.request(f"vset /object/{actor}/location {tmp_ue[0]:.2f} {tmp_ue[1]:.2f} {tmp_ue[2]:.2f}")
        api.client.request(f"vset /object/{actor}/scale 0.1 0.1 0.1")
    step_ticks_fn(2)

    desired_yaw = planner.heading_deg
    for name in NAMES:
        actor = actors[name]
        st_ue = ned_to_ue(ref0[name]["pos_ned_m"])
        api.client.request(f"vset /object/{actor}/location {st_ue[0]:.2f} {st_ue[1]:.2f} {st_ue[2]:.2f}")
        api.set_rotation(actor, desired_yaw - 180.0)
        api.set_phy(actor, 1)
        api.set_random(actor, 0)
        api.set_interval(actor, 1000)
        nav_res = api.client.request(f"vbp {actor} nav_update_collision")
        if "-1" in str(nav_res):
            raise RuntimeError(f"nav_update_collision failed for {actor}: {nav_res}")
        api.set_move_bp(actor, [0.0, 0.0, 0.0, 0.0])
        api.set_appearance(actor, DRONE_APP_IDS[name])
    step_ticks_fn(3)

    all_cams = api.get_camera_list()
    api.cam = api.get_camera_config()
    for name in NAMES:
        actor_l = actors[name].lower()
        matches = [idx for idx, cname in enumerate(all_cams) if actor_l in str(cname).lower()]
        if not matches:
            raise RuntimeError(f"Camera for {actors[name]} not found in {all_cams}")
        cam_ids[name] = matches[0]
        api.set_cam(actors[name], loc=[0.0, 40.0, 0.0], rot=[0.0, -8.0, 90.0])
    step_ticks_fn(2)
    for name in NAMES:
        rot = api.get_cam_rotation(cam_ids[name])
        yaw_err = _wrap_deg(desired_yaw - float(rot[1]))
        if abs(yaw_err) > 5.0:
            api.set_cam(actors[name], loc=[0.0, 40.0, 0.0], rot=[0.0, -8.0, 90.0 + yaw_err])
    step_ticks_fn(2)
    return actors, cam_ids


def row_view_angles(eye, bounds, heading):
    corners = [corner for wall in bounds for corner in product(
        wall["bounds_x_ned_m"], wall["bounds_y_ned_m"], wall["bounds_z_ned_m"])]
    rays = np.asarray(corners) - eye
    offsets = [_wrap_deg(math.degrees(math.atan2(dy, dx)) - heading) for dx, dy, _ in rays]
    yaw = heading + (min(offsets) + max(offsets)) / 2.0
    direction = math.radians(yaw)
    depth = rays[:, 0] * math.cos(direction) + rays[:, 1] * math.sin(direction)
    if np.min(depth) <= 0.0:
        raise ValueError("A native container row is behind the starting camera")
    elevation = np.degrees(np.arctan2(-rays[:, 2], depth))
    return float((elevation.min() + elevation.max()) / 2.0), _wrap_deg(yaw)


def align_native_row_camera(api, actor, camera, bounds, heading, step_ticks):
    mount = [0.0, 0.0, 90.0]
    best_error = math.inf
    best_mount = mount.copy()
    for _ in range(10):
        api.set_cam(actor, loc=[0.0, 40.0, 0.0], rot=mount)
        step_ticks(3)
        xyz = [float(value) for value in str(api.client.request(f"vget /camera/{camera}/location")).split()]
        pitch, yaw = row_view_angles(ue_to_ned(xyz), bounds, heading)
        actual = [float(value) for value in str(api.client.request(f"vget /camera/{camera}/rotation")).split()]
        errors = [pitch - actual[0], _wrap_deg(yaw - actual[1])]
        error = max(map(abs, errors))
        if error < best_error:
            best_error, best_mount = error, mount.copy()
        if error <= 0.75:
            return
        mount[1] += errors[0]
        mount[2] += errors[1]
    api.set_cam(actor, loc=[0.0, 40.0, 0.0], rot=best_mount)
    step_ticks(3)


def capture_native_row_views(api, actors, cameras, task, output, step_ticks):
    evidence = task["site"]["native_corridor_evidence"]
    surface_targets = []
    for i, wall in enumerate(evidence["structures"], 1):
        subdir = output / f"initial_native_structure_{i}"
        subdir.mkdir()
        target_bounds = {k: wall[k] for k in ("bounds_x_ned_m", "bounds_y_ned_m")}
        _, blocks = wall["native_face_registration_ned_m"]
        target_bounds["bounds_z_ned_m"] = [wall["top_z_ned_m"], max(point[2] for point in blocks)]
        surface_targets.append((target_bounds, wall["colors_bgr"], subdir))
    images, verified, trials = {}, {}, {}
    for name, camera in cameras.items():
        bounds = [bounds for bounds, _, _ in surface_targets]
        align_native_row_camera(api, actors[name], camera, bounds, task["site"]["heading_deg"], step_ticks)
        attempted = []
        for fov in (106.0, 112.0, 118.0, 122.0):
            api.client.request(f"vset /camera/{camera}/fov {fov}")
            step_ticks(2)
            api.client.request(f"vget /camera/{camera}/object_mask png", timeout=30)
            step_ticks(2)
            xyz = [float(value) for value in str(api.client.request(f"vget /camera/{camera}/location")).split()]
            pitch, yaw = row_view_angles(ue_to_ned(xyz), bounds, task["site"]["heading_deg"])
            actual = [float(value) for value in str(api.client.request(f"vget /camera/{camera}/rotation")).split()]
            if abs(_wrap_deg(yaw - actual[1])) > 0.75 or abs(pitch - actual[0]) > 0.75:
                api.client.request(f"vset /camera/{camera}/rotation {pitch:.2f} {yaw:.2f} 0.0")
                api.client.request(f"vget /camera/{camera}/object_mask png", timeout=30)
                actual = [float(value) for value in str(api.client.request(f"vget /camera/{camera}/rotation")).split()]
            images[name] = _decode_bgr(api, camera)
            height, width = images[name].shape[:2]
            trial = {"hfov_deg": fov, "target_pitch_yaw_deg": [pitch, yaw], "camera_position_ue_cm": xyz,
                     "camera_rotation_readback_deg": actual}
            try:
                boxes = [projected_landmark(api.client, camera, bounds, width, height)
                         for bounds, _, _ in surface_targets]
                trial["projected_row_bounds_px"] = boxes
                if any(x0 < 0.04 * width or x1 > 0.96 * width or y0 < 0.04 * height or y1 > 0.96 * height
                       for x0, y0, x1, y1 in boxes):
                    raise ValueError("The two surveyed container rows do not fit in this view")
                views = [visible_native_floe(api.client, {name: camera}, colors, bounds, subdir)[name]
                         for bounds, colors, subdir in surface_targets]
                verified[name] = views
            except ValueError as error:
                attempted.append({**trial, "rejection": str(error)})
                continue
            attempted.append({**trial, "accepted": True})
            break
        cv2.imwrite(str(output / f"initial_{name}.jpg"), images[name])
        trials[name] = attempted
    (output / "initial_view_trials.json").write_text(json.dumps(trials, ensure_ascii=False, indent=2) + "\n")
    if set(verified) != set(cameras):
        raise RuntimeError(f"Both native container rows must be visible: missing {set(cameras) - set(verified)}")
    images["overview"] = _decode_bgr(api, 0)
    cv2.imwrite(str(output / "initial_overview.jpg"), images["overview"])
    return images, verified


def capture_flight(api, planner, actors, cam_ids, first_images, writer, step_ticks):
    dt = 0.10
    n_steps = int(round(TOTAL_DURATION_S / dt)) + 1
    frames: list[dict[str, Any]] = []
    prev_pos: dict[str, np.ndarray] = {}
    prev_t: float | None = None
    cam_order = [0] + [cam_ids[n] for n in NAMES]

    for step_idx in range(n_steps):
        t_sim = step_idx * dt
        dt_actual = max(1e-3, t_sim - prev_t) if prev_t is not None else dt
        prev_t = t_sim
        ref = planner.sample(min(TOTAL_DURATION_S, t_sim))

        pose_cmds = []
        for n in NAMES:
            a = actors[n]
            pose_cmds.extend([f"vget /object/{a}/location", f"vget /object/{a}/rotation", f"vbp {a} get_hit"])
        pose_res = api.client.request(pose_cmds)

        move_cmds = []
        step_agents: dict[str, Any] = {}
        for idx, name in enumerate(NAMES):
            actor = actors[name]
            loc_str, rot_str, hit_str = pose_res[3 * idx], pose_res[3 * idx + 1], pose_res[3 * idx + 2]
            p_ue = [float(x) for x in str(loc_str).split()]
            r_obj = [float(x) for x in str(rot_str).split()]
            p_ned = np.asarray(ue_to_ned(p_ue), dtype=float)
            vel_ned = (p_ned - prev_pos[name]) / dt_actual if name in prev_pos else np.zeros(3, dtype=float)
            prev_pos[name] = p_ned

            actor_yaw_deg = float(r_obj[1]) if len(r_obj) >= 2 else planner.heading_deg
            err_ned = ref[name]["pos_ned_m"] - p_ned
            v_cmd_ned = ref[name]["vel_ned_mps"] + 1.4 * err_ned + 0.25 * (ref[name]["vel_ned_mps"] - vel_ned)
            move_yaw_rad = math.radians(actor_yaw_deg)
            cf, sf = math.cos(move_yaw_rad), math.sin(move_yaw_rad)
            v_fwd = float(v_cmd_ned[0] * cf + v_cmd_ned[1] * sf)
            v_right = float(-v_cmd_ned[0] * sf + v_cmd_ned[1] * cf)
            v_up = float(-v_cmd_ned[2])

            vmax_xy, vmax_z = 8.0, 5.0
            yaw_err = _wrap_deg(ref[name]["yaw_deg"] - actor_yaw_deg)
            move_cmds.append(
                api.set_move_bp(
                    actor,
                    [
                        float(np.clip(v_fwd / vmax_xy, -1.0, 1.0)),
                        float(np.clip(v_right / vmax_xy, -1.0, 1.0)),
                        float(np.clip(v_up / vmax_z, -1.0, 1.0)),
                        float(np.clip(yaw_err / 45.0, -0.5, 0.5)),
                    ],
                    return_cmd=True,
                )
            )
            step_agents[name] = {
                "pos_ned_m": [round(float(x), 4) for x in p_ned],
                "vel_ned_mps": [round(float(x), 4) for x in vel_ned],
                "yaw_deg": round(_wrap_deg(actor_yaw_deg), 2),
                "hit": bool(int(json.loads(str(hit_str)).get("Hit", 0))) if "{" in str(hit_str) else str(hit_str).strip().lower() == "true",
            }

        api.client.request(move_cmds)
        if step_idx == 0:
            ov_bgr = first_images["overview"]
            fpv_map = {name: first_images[name] for name in NAMES}
        else:
            img_raws = api.client.request([f"vget /camera/{cid}/lit bmp" for cid in cam_order])
            ov_bgr = api.decoder.decode_img(img_raws[0], "bmp", False)[:, :, :3].copy()
            fpv_map = {name: api.decoder.decode_img(img_raws[1 + i], "bmp", False)[:, :, :3].copy()
                       for i, name in enumerate(NAMES)}
        writer.write(ov_bgr, fpv_map, t_sim, TOTAL_DURATION_S)
        frames.append({"frame": step_idx, "time_s": round(t_sim, 4), "agents": step_agents})
        if step_idx % 40 == 0 or step_idx == n_steps - 1:
            xs = [step_agents[n]["pos_ned_m"][0] for n in NAMES]
            print(f"Frame {step_idx:3d} t={t_sim:5.2f}s X=[{min(xs):.2f},{max(xs):.2f}]", flush=True)

        step_ticks(6)

    for name in NAMES:
        api.set_move_bp(actors[name], [0.0, 0.0, 0.0, 0.0])

    return frames


def run_recording(
    output_dir: Path,
    uz_root: Path = DEFAULT_UZ_ROOT,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    port: int = 9253,
    gpu_id: int = 4,
    dry_run: bool = False,
    survey_only: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    spec = default_task_spec()
    planner = MorphBypassPlanner(spec)

    if dry_run:
        traj = planner.build_synthetic_trajectory(hz=float(spec["parameters"]["record_hz"]))
        metrics = evaluate(traj, spec)
        (output_dir / "trajectory.json").write_text(json.dumps(traj, indent=2) + "\n", encoding="utf-8")
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return metrics

    _ensure_uz_paths(uz_root)
    from gym_unrealcv.envs.agent.character import Character_API

    class _FastCharacterAPI(Character_API):
        def init_map(self) -> None:
            self.cam = self.get_camera_config()

    private_dir = Path(tempfile.mkdtemp(prefix=".cofly-l25-s2-", dir=output_dir.parent)) / "runtime"
    bin_path = _setup_private_runtime(runtime_dir, private_dir, port=port, width=960, height=540)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{VULKAN_DEPS}:{env.get('LD_LIBRARY_PATH', '')}"

    print(f"Launching UnrealZoo {spec['map']} on port={port}, gpu={gpu_id}", flush=True)
    proc = subprocess.Popen(
        [
            str(bin_path),
            "UnrealZoo_UE5_7",
            spec["map"],
            "-RenderOffScreen",
            f"-graphicsadapter={gpu_id}",
            "-ResX=1280",
            "-ResY=720",
            "-nosplash",
            "-nosound",
            "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=60.0",
            "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0,"
            "r.LensFlareQuality 0,r.BloomQuality 0,r.SceneColorFringeQuality 0",
            f"-abslog={private_dir / 'ue_engine.log'}",
        ],
        stdout=(private_dir / "ue.log").open("wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    api = None
    writer = None
    try:
        _wait_ue_ready(private_dir / "ue_engine.log", proc, timeout_s=120.0)
        print(f"UE log ready; connecting FastCharacterAPI on port {port}...", flush=True)
        api = _FastCharacterAPI(port=port, ip="127.0.0.1", resolution=(960, 540))
        api.config_ue(resolution=(960, 540), quality=2, disable_all_screen_messages=True, Lumen=False)
        api.client.request("vset /action/game/pause")

        def step_ticks(n: int = 1) -> None:
            response = api.client.request(f"vset /action/game/step_ticks {n}")
            if "error" in str(response).lower():
                raise RuntimeError(f"UnrealZoo rejected step_ticks: {response}")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if str(api.client.request("vget /action/game/is_paused")).strip().lower() == "true":
                    return
                time.sleep(0.005)
            raise TimeoutError("UnrealZoo did not finish the fixed step")

        planner = survey_native_gap(api.client, spec, lambda _client, ticks: step_ticks(ticks), private_dir)
        if planner.exit_detour:
            spec["site"]["native_corridor_evidence"]["exit_clearance"] = probe_exit_detour(api, planner, step_ticks)
        ov_ue = spec["scene_cues"]["overview_cam_ue_cm"]
        tgt_ue = spec["scene_cues"]["overview_target_ue_cm"]
        ov_pitch, ov_yaw, ov_roll = _look_at_rpy_ue(ov_ue, tgt_ue)
        api.set_cam_pose(0, [ov_ue[0], ov_ue[1], ov_ue[2], ov_pitch, ov_yaw, ov_roll])
        actors, cam_ids = _spawn_drones(api, planner, step_ticks)
        evidence = spec["site"]["native_corridor_evidence"]
        (output_dir / "task_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
        first_images, evidence["initial_visibility"] = capture_native_row_views(api, actors, cam_ids, spec, output_dir, step_ticks)
        (output_dir / "task_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
        (output_dir / "scene.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
        if survey_only:
            return {"success": True, "mode": "survey_only", "native_corridor_evidence": evidence}
        writer = DemoVideoWriter(output_dir / "demo_video.mp4", fps=10.0)

        frames = capture_flight(api, planner, actors, cam_ids, first_images, writer, step_ticks)

        traj = {"variant_id": spec["variant_id"], "frames": frames}
        (output_dir / "trajectory.json").write_text(json.dumps(traj, indent=2) + "\n", encoding="utf-8")
        metrics = evaluate(traj, spec)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        finished, writer = writer, None
        finished.close()
        return metrics
    finally:
        if writer is not None:
            writer.close()
        if api is not None:
            try:
                api.client.disconnect()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run L2-5 S2 farmstead benchmark.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--uz-root", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-port", type=int, default=9253)
    parser.add_argument("--gpu", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--survey-only", action="store_true")
    args = parser.parse_args(argv)
    metrics = run_recording(
        output_dir=args.output_dir,
        uz_root=args.uz_root,
        runtime_dir=args.runtime_dir,
        port=args.uz_port,
        gpu_id=args.gpu,
        dry_run=args.dry_run,
        survey_only=args.survey_only,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
