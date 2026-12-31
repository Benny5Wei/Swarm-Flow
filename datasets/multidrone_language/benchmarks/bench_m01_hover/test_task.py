"""Discriminating tests for L2 M01 scoring, milestone ordering, hold continuity, downwash, and media pipeline."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from flight import (
    CAMERA_PITCH_DEG,
    HFOV,
    HZ,
    MAX_SPEED_MPS,
    STEP,
    STREAM_SIZES,
    TOTAL_MOTION_S,
    demo_view,
    overview_camera_spec,
    reference,
)
from runtime import VideoSink
from task import (
    DATA,
    MILESTONE_ORDER,
    NAMES,
    car_to_ned,
    evaluate,
    local_to_ned,
    make_task,
    ned_to_car,
    ned_to_local,
    projection,
    write_json,
)
from verify import verify_recording


def _camera_quat(yaw_deg, pitch_deg=CAMERA_PITCH_DEG):
    cy, sy = math.cos(math.radians(yaw_deg) / 2.0), math.sin(math.radians(yaw_deg) / 2.0)
    cp, sp = math.cos(math.radians(pitch_deg) / 2.0), math.sin(math.radians(pitch_deg) / 2.0)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def make_frame(task, index, stamp, phase_or_positions, *, speed=0.0, yaw_deg=None, collision=False,
               visible=True, red_pixels=12000):
    if yaw_deg is None:
        yaw_deg = task["site"]["heading_deg"]
    body_q = [0.0, 0.0, math.sin(math.radians(yaw_deg) / 2.0), math.cos(math.radians(yaw_deg) / 2.0)]
    cam_q = _camera_quat(yaw_deg, CAMERA_PITCH_DEG)
    hits = [task["target"]["label"]] * 5 if visible else [None] * 5
    agents = {}
    for name in NAMES:
        if isinstance(phase_or_positions, str):
            pos = list(task["formations"][phase_or_positions][name]["world_ned_m"])
        else:
            pos = list(phase_or_positions[name])
        agents[name] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": body_q,
            "landed_state": 0 if phase_or_positions == "ground_start" else 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": cam_q,
                "mount_pitch_deg": CAMERA_PITCH_DEG,
                "hfov_deg": HFOV,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
                "first_hit_actor": list(hits),
                "red_pixels_in_car_roi": red_pixels if visible else 0,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def fixture():
    task = make_task()
    sequence = [
        "ground_start",
        "cruise_start",
        *["target_hover"] * 105,  # 105 frames at 20 Hz -> 5.20 s continuous hold
    ]
    zero = 1_000_000_000
    step_ns = 50_000_000  # 20 Hz
    frames = [make_frame(task, i, zero + i * step_ns, phase) for i, phase in enumerate(sequence)]
    return task, frames


class BenchM01HoverTests(unittest.TestCase):
    def test_coordinate_roundtrips_and_nominal_pass(self):
        task, frames = fixture()
        for pt in ([0.0, 0.0, 0.0], [2.5, -2.5, 3.6], [16.0, 2.5, 3.6]):
            rt = ned_to_local(task["site"], local_to_ned(task["site"], pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        for cp in ([0.0, 0.0, 0.85], [1.45, -0.6, 0.60]):
            rt = ned_to_car(task["target"], car_to_ned(task["target"], cp))
            for a, b in zip(cp, rt):
                self.assertAlmostEqual(a, b, places=6)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))
        self.assertAlmostEqual(res["t_arr_s"], 0.10, places=4)
        self.assertAlmostEqual(res["max_continuous_hold_s"], 5.20, places=4)
        self.assertGreaterEqual(res["min_separation_m"], 3.53)
        self.assertEqual(res["downwash_violations"], 0)

    def test_stationary_at_spawn_does_not_count_as_hover(self):
        task = make_task()
        zero = 1_000_000_000
        step_ns = 50_000_000
        # Hover 6s at cruise_start (never approaches target) -> MUST fail
        frames = [make_frame(task, 0, zero, "ground_start")]
        frames.extend(make_frame(task, i, zero + i * step_ns, "cruise_start") for i in range(1, 130))
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["target_arrival_reached"])
        self.assertFalse(res["checks"]["joint_target_hover_hold"])

    def test_interrupted_hold_windows_never_sum(self):
        task = make_task()
        zero = 1_000_000_000
        step_ns = 50_000_000
        # 3.0s hold (61 frames) + 1 speed-spike frame + 3.0s hold (61 frames) = 6.0s total, 3.0s max continuous -> MUST fail
        frames = [
            make_frame(task, 0, zero, "ground_start"),
            make_frame(task, 1, zero + step_ns, "cruise_start"),
        ]
        idx = 2
        for _ in range(61):
            frames.append(make_frame(task, idx, zero + idx * step_ns, "target_hover", speed=0.0))
            idx += 1
        frames.append(make_frame(task, idx, zero + idx * step_ns, "target_hover", speed=0.60))
        idx += 1
        for _ in range(61):
            frames.append(make_frame(task, idx, zero + idx * step_ns, "target_hover", speed=0.0))
            idx += 1
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertAlmostEqual(res["max_continuous_hold_s"], 3.0, places=3)
        self.assertFalse(res["checks"]["joint_target_hover_hold"])

    def test_skip_takeoff_or_wrong_arrival_distance_fails(self):
        task, frames = fixture()
        # Replace cruise_start with ground_start -> misses takeoff_cruise
        bad_takeoff = copy.deepcopy(frames)
        bad_takeoff[1] = make_frame(task, 1, bad_takeoff[1]["simulation_timestamp_ns"], "ground_start")
        res = evaluate(task, bad_takeoff)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["ordered_milestones_reached"])

        # Shift target hover 2 m too far (10 m standoff instead of 8 m) -> arrival distance fails
        bad_dist = copy.deepcopy(frames)
        for f in bad_dist[2:]:
            for n in NAMES:
                loc = ned_to_local(task["site"], f["agents"][n]["position_world_ned_m"])
                loc[0] -= 2.0
                f["agents"][n]["position_world_ned_m"] = local_to_ned(task["site"], loc)
        res2 = evaluate(task, bad_dist)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["target_arrival_reached"])

    def test_role_swap_separation_downwash_and_occlusion_fail(self):
        task, base = fixture()
        # Slot swap between Drone2 and Drone3
        f_swap = copy.deepcopy(base)
        for f in f_swap[2:]:
            f["agents"]["Drone2"], f["agents"]["Drone3"] = f["agents"]["Drone3"], f["agents"]["Drone2"]
        self.assertFalse(evaluate(task, f_swap)["success"])

        # Separation < 2.0 m
        f_sep = copy.deepcopy(base)
        f_sep[10]["agents"]["Drone2"]["position_world_ned_m"] = list(f_sep[10]["agents"]["Drone1"]["position_world_ned_m"])
        res_sep = evaluate(task, f_sep)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation"])

        # Downwash cylinder violation: Drone2 placed 1.5 m directly above Drone1 (dxy=0.3 < 1.5, dz=1.5 in [1.0, 2.5))
        f_dw = copy.deepcopy(base)
        p1 = f_dw[10]["agents"]["Drone1"]["position_world_ned_m"]
        f_dw[10]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 0.3, p1[1], p1[2] - 1.5]
        # Note: 3D distance here is ~1.53 m (< 2.0), so also test dxy=1.35, dz=1.6 (3D dist = 2.09 >= 2.0!)
        f_dw[10]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.35, p1[1], p1[2] - 1.6]
        res_dw = evaluate(task, f_dw)
        self.assertFalse(res_dw["success"])
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])
        self.assertGreater(res_dw["downwash_violations"], 0)

        # Target occluded during arrival/hold
        f_occ = copy.deepcopy(base)
        for f in f_occ[2:]:
            f["agents"]["Drone4"]["camera"]["first_hit_actor"] = [None] * 5
        self.assertFalse(evaluate(task, f_occ)["success"])

    def test_airborne_collision_vs_ground_contact_and_timestamps(self):
        task, base = fixture()
        f_gnd = copy.deepcopy(base)
        f_gnd[0]["agents"]["Drone1"]["collision"] = True
        ok = evaluate(task, f_gnd)
        self.assertTrue(ok["success"])
        self.assertEqual(ok["ground_contacts"], ["Drone1"])

        f_air = copy.deepcopy(base)
        f_air[5]["agents"]["Drone3"]["collision"] = True
        bad = evaluate(task, f_air)
        self.assertFalse(bad["success"])
        self.assertFalse(bad["checks"]["airborne_collision_free"])

        # Gap > 0.10 s fails
        f_gap = copy.deepcopy(base)
        del f_gap[10]
        del f_gap[10]
        self.assertFalse(evaluate(task, f_gap)["success"])

    def test_privileged_reference_trajectory_safety_and_overview_framing(self):
        task = make_task()
        cam = overview_camera_spec(task)
        min_sep = math.inf
        max_spd = 0.0
        min_u, max_u = 1.0, 0.0
        min_v, max_v = 1.0, 0.0

        steps = int((TOTAL_MOTION_S + 0.5) * HZ) + 1
        zero = 1_000_000_000
        step_ns = round(1e9 / HZ)
        frames = []
        for i in range(steps):
            t = i * STEP
            pos = {n: reference(task, n, t).tolist() for n in NAMES}
            nxt = {n: reference(task, n, t + STEP).tolist() for n in NAMES}
            for a_i, a in enumerate(NAMES):
                spd = math.dist(pos[a], nxt[a]) / STEP
                max_spd = max(max_spd, spd)
                p = projection(pos[a], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16 / 9)
                self.assertTrue(p["in_frame"], f"{a} out of overview at t={t:.2f}s: {p}")
                min_u, max_u = min(min_u, p["u"]), max(max_u, p["u"])
                min_v, max_v = min(min_v, p["v"]), max(max_v, p["v"])
                for b in NAMES[a_i + 1:]:
                    min_sep = min(min_sep, math.dist(pos[a], pos[b]))
            vel_spd = max(math.dist(pos[n], nxt[n]) / STEP for n in NAMES)
            frames.append(make_frame(task, i, zero + i * step_ns, pos, speed=vel_spd))

        self.assertGreaterEqual(min_sep, 3.53)
        self.assertLessEqual(max_spd, MAX_SPEED_MPS)
        self.assertGreaterEqual(min_u, 0.05)
        self.assertLessEqual(max_u, 0.95)
        self.assertGreaterEqual(min_v, 0.05)
        self.assertLessEqual(max_v, 0.95)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)

    def test_offline_demo_video_and_verify_pipeline(self):
        task, frames = fixture()
        cam = overview_camera_spec(task)
        zero = frames[0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory(prefix="bench-m01-test-") as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", cam)
            sinks = {name: VideoSink(ep / "video" / name, *size, nominal_hz=HZ) for name, size in STREAM_SIZES.items()}
            try:
                reached = {}
                for i, frame in enumerate(frames):
                    stamp = frame["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    if i == 0:
                        reached["initial_formation"] = {"t_s": t}
                    elif i == 1:
                        reached["takeoff_cruise"] = {"t_s": t}
                    elif i == 2:
                        reached["approach_target"] = {"t_s": t}
                    elif i >= 102 and "target_hover_hold" not in reached:
                        reached["target_hover_hold"] = {"t_s": t}
                    hold_s = max(0.0, t - reached["approach_target"]["t_s"]) if "approach_target" in reached else 0.0
                    imgs = {
                        "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                        "Drone2": np.full((720, 1280, 3), [35, 90, 65], np.uint8),
                        "Drone3": np.full((720, 1280, 3), [95, 70, 35], np.uint8),
                        "Drone4": np.full((720, 1280, 3), [75, 55, 95], np.uint8),
                        "overview": np.full((720, 1280, 3), [45, 55, 65], np.uint8),
                    }
                    imgs["demo"] = demo_view(
                        imgs,
                        task,
                        frame["agents"],
                        t,
                        reached,
                        hold_s=hold_s,
                        t_arr_s=reached.get("approach_target", {}).get("t_s"),
                    )
                    for name, img in imgs.items():
                        sinks[name].add(img.tobytes(), stamp, zero, raw_rgb=True)
            finally:
                for sink in sinks.values():
                    sink.close()
            (ep / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(f, allow_nan=False, separators=(",", ":")) for f in frames) + "\n",
                encoding="utf-8",
            )
            result = evaluate(task, frames)
            write_json(ep / "success.json", result)
            self.assertTrue(result["success"])
            report = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(report["success"])
            self.assertEqual(report["decoded_streams"], 6)
            self.assertTrue((ep / "start_finish.jpg").is_file())
            self.assertTrue((ep / "trajectory.jpg").is_file())
            scripts_dir = str(DATA / "skills/multidrone-benchmark/scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from verify_media import verify_media

            media = verify_media(ep, ["overview", "demo"])
            self.assertTrue(media["media_verified"])
            self.assertEqual(media["observations"], len(frames))


if __name__ == "__main__":
    unittest.main()
