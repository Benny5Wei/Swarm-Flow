"""Discriminating tests for M01 scoring, phase order, trajectory safety, overview framing, and offline media verification."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from flight import (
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
    NAMES,
    PHASE_ORDER,
    evaluate,
    local_to_ned,
    make_task,
    ned_to_local,
    projection,
    write_json,
)
from verify import verify_recording


def make_frame(task, index, stamp, phase_or_positions, *, speed=0.0, yaw_deg=0.0, collision=False):
    agents = {}
    q = [0.0, 0.0, math.sin(math.radians(yaw_deg) / 2.0), math.cos(math.radians(yaw_deg) / 2.0)]
    for name in NAMES:
        if isinstance(phase_or_positions, str):
            pos = list(task["formations"][phase_or_positions][name]["world_ned_m"])
        else:
            pos = list(phase_or_positions[name])
        agents[name] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": q,
            "landed_state": 0 if phase_or_positions in ("line_ground", "landed_line") else 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": q,
                "hfov_deg": 82.0,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def fixture():
    task = make_task()
    sequence = [
        "line_ground",
        "line_air",
        "triangle",
        "triangle_forward",
        "line_forward",
        *["landed_line"] * 15,
    ]
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz
    frames = [make_frame(task, i, zero + i * step_ns, phase) for i, phase in enumerate(sequence)]
    return task, frames


class M01Tests(unittest.TestCase):
    def test_coordinate_roundtrip_and_success_duration(self):
        task, frames = fixture()
        for pt in ([0.0, -3.0, 0.0], [3.0, 0.0, 8.0], [11.0, 0.0, 8.0], [8.0, 3.0, 0.0]):
            rt = ned_to_local(task["site"], local_to_ned(task["site"], pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        res = evaluate(task, frames)
        self.assertTrue(res["success"])
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertAlmostEqual(res["joint_terminal_hold_s"], 1.4)
        self.assertGreaterEqual(res["min_separation_m"], 2.99)
        self.assertAlmostEqual(res["phases"]["triangle"]["shape"]["apex_lead_x_m"], 3.0, places=4)
        self.assertAlmostEqual(res["phases"]["triangle_forward"]["shape"]["mean_forward_m"], 9.0, places=4)

    def test_skip_triangle_phase_fails(self):
        task, frames = fixture()
        # Replace triangle & triangle_forward with line_air -> misses triangle formation.
        frames[2] = make_frame(task, 2, frames[2]["simulation_timestamp_ns"], "line_air")
        frames[3] = make_frame(task, 3, frames[3]["simulation_timestamp_ns"], "line_forward")
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["ordered_phases_reached"])

    def test_wrong_phase_order_fails(self):
        task, frames = fixture()
        # Swap triangle (idx 2) and triangle_forward (idx 3) -> wrong order.
        t2, t3 = frames[2]["simulation_timestamp_ns"], frames[3]["simulation_timestamp_ns"]
        frames[2] = make_frame(task, 2, t2, "triangle_forward")
        frames[3] = make_frame(task, 3, t3, "triangle")
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["ordered_phases_reached"])

    def test_role_swap_fails(self):
        task, frames = fixture()
        for f in frames[1:]:
            a = f["agents"]
            a["Drone1"], a["Drone3"] = a["Drone3"], a["Drone1"]
        self.assertFalse(evaluate(task, frames)["success"])

    def test_airborne_collision_vs_ground_contact(self):
        task, base = fixture()
        # Ground contact at start and landing is expected and allowed.
        frames = copy.deepcopy(base)
        frames[0]["agents"]["Drone1"]["collision"] = True
        frames[-1]["agents"]["Drone2"]["collision"] = True
        ok = evaluate(task, frames)
        self.assertTrue(ok["success"])
        self.assertEqual(ok["collisions"], [])
        self.assertEqual(ok["ground_contacts"], ["Drone1", "Drone2"])

        # Airborne collision at 8 m AGL must fail.
        frames_air = copy.deepcopy(base)
        frames_air[2]["agents"]["Drone2"]["collision"] = True
        bad = evaluate(task, frames_air)
        self.assertFalse(bad["success"])
        self.assertFalse(bad["checks"]["airborne_collision_free"])
        self.assertEqual(bad["collisions"], ["Drone2"])

    def test_separation_speed_heading_and_timestamps(self):
        task, base = fixture()
        # Inter-drone separation violation
        f_sep = copy.deepcopy(base)
        f_sep[2]["agents"]["Drone1"]["position_world_ned_m"] = list(f_sep[2]["agents"]["Drone2"]["position_world_ned_m"])
        self.assertFalse(evaluate(task, f_sep)["success"])

        # Excessive speed at terminal hold
        f_spd = copy.deepcopy(base)
        f_spd[-1]["agents"]["Drone3"]["velocity_world_ned_mps"] = [0.5, 0.0, 0.0]
        self.assertFalse(evaluate(task, f_spd)["success"])

        # Heading error > 15 deg at terminal hold
        f_yaw = copy.deepcopy(base)
        ang = math.radians(30.0) / 2.0
        f_yaw[-1]["agents"]["Drone1"]["quaternion_xyzw"] = [0.0, 0.0, math.sin(ang), math.cos(ang)]
        self.assertFalse(evaluate(task, f_yaw)["success"])

        # Timestamp gap > 0.15 s
        f_gap = copy.deepcopy(base)
        del f_gap[6]
        self.assertFalse(evaluate(task, f_gap)["success"])

        # Camera timestamp mismatch
        f_cam = copy.deepcopy(base)
        f_cam[3]["agents"]["Drone2"]["camera"]["simulation_timestamp_ns"] = 1
        self.assertFalse(evaluate(task, f_cam)["success"])

    def test_privileged_reference_trajectory_safety_and_overview_framing(self):
        task = make_task()
        cam = overview_camera_spec(task)
        min_sep = math.inf
        max_spd = 0.0
        min_u, max_u = 1.0, 0.0
        min_v, max_v = 1.0, 0.0

        steps = int((TOTAL_MOTION_S + 1.5) * HZ) + 1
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
            # Synthetic observed sample following exact reference
            vel_spd = max(math.dist(pos[n], nxt[n]) / STEP for n in NAMES)
            frames.append(make_frame(task, i, zero + i * step_ns, pos, speed=vel_spd))

        self.assertGreaterEqual(min_sep, 2.65)
        self.assertLessEqual(max_spd, MAX_SPEED_MPS)
        self.assertGreaterEqual(min_u, 0.06)
        self.assertLessEqual(max_u, 0.94)
        self.assertGreaterEqual(min_v, 0.06)
        self.assertLessEqual(max_v, 0.94)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)

    def test_offline_demo_video_and_verify_pipeline(self):
        task, frames = fixture()
        cam = overview_camera_spec(task)
        zero = frames[0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory(prefix="m01-test-") as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", cam)
            sinks = {name: VideoSink(ep / "video" / name, *size, nominal_hz=10)
                     for name, size in STREAM_SIZES.items()}
            try:
                reached = {}
                for i, frame in enumerate(frames):
                    stamp = frame["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    if i == 1:
                        reached["line_air"] = {"t_s": t}
                    elif i == 2:
                        reached["triangle"] = {"t_s": t}
                    elif i == 3:
                        reached["triangle_forward"] = {"t_s": t}
                    elif i == 4:
                        reached["line_forward"] = {"t_s": t}
                    elif i >= 5 and "landed_line" not in reached:
                        reached["landed_line"] = {"t_s": t}
                    hold_s = max(0.0, t - reached["landed_line"]["t_s"]) if "landed_line" in reached else 0.0
                    imgs = {
                        "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                        "Drone2": np.full((720, 1280, 3), [35, 90, 65], np.uint8),
                        "Drone3": np.full((720, 1280, 3), [95, 70, 35], np.uint8),
                        "overview": np.full((720, 1280, 3), [45, 55, 65], np.uint8),
                    }
                    imgs["demo"] = demo_view(imgs, task, frame["agents"], t, reached, hold_s=hold_s)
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
            self.assertEqual(report["decoded_streams"], 5)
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
