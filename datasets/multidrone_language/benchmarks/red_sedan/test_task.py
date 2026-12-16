"""Discriminating cases for the two-agent end condition, trajectory safety, and offline video verification."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from flight import HZ, MOTION_DURATION, MOTION_START, STEP, STREAM_SIZES, demo_view, reference, split_view
from runtime import VideoSink
from task import DATA, NAMES, bearing, car_to_ned, evaluate, make_task, ned_to_car, write_json
from verify import verify_recording


def fixture():
    task = make_task()
    frames = []
    for i in range(14):
        stamp = 1_000_000_000 + i * 100_000_000
        agents = {}
        for name in NAMES:
            pose = task["agents"][name]["goal" if i else "start"]
            angle = math.radians(pose["yaw_deg"]) / 2
            q = [0, 0, math.sin(angle), math.cos(angle)]
            agents[name] = {
                "position_world_ned_m": pose["world_ned_m"], "quaternion_xyzw": q,
                "velocity_world_ned_mps": [0, 0, 0], "collision": False,
                "camera": {"position_world_ned_m": pose["world_ned_m"], "quaternion_xyzw": q,
                           "hfov_deg": 75, "size_px": [640, 360], "red_pixels_in_car_roi": 5000,
                           "first_hit_actor": [task["car"]["label"]] * 5, "simulation_timestamp_ns": stamp},
            }
        frames.append({"simulation_timestamp_ns": stamp, "agents": agents})
    return task, frames


class ScoreTests(unittest.TestCase):
    def test_success_and_duration(self):
        task, frames = fixture()
        result = evaluate(task, frames)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["joint_terminal_hold_s"], 1.2)

    def test_role_swap(self):
        task, frames = fixture()
        for f in frames[1:]:
            a = f["agents"]
            a["Drone1"], a["Drone2"] = a["Drone2"], a["Drone1"]
        self.assertFalse(evaluate(task, frames)["success"])

    def test_heading_visibility_speed_and_contact(self):
        task, base = fixture()
        for i, field, value, camera in (
            (-1, "quaternion_xyzw", [0, 0, 0, 1], False),
            (0, "first_hit_actor", ["other"] * 5, True),
            (0, "red_pixels_in_car_roi", 0, True),
            (-1, "velocity_world_ned_mps", [0, 0, 0.3], False),
            (4, "collision", True, False),
            (2, "simulation_timestamp_ns", 1, True),
        ):
            with self.subTest(field=field):
                frames = copy.deepcopy(base)
                row = frames[i]["agents"]["Drone1"]
                (row["camera"] if camera else row)[field] = value
                self.assertFalse(evaluate(task, frames)["success"])

    def test_joint_hold_and_gaps(self):
        task, frames = fixture()
        self.assertFalse(evaluate(task, frames[:-4])["success"])
        frames[6]["agents"]["Drone2"]["velocity_world_ned_mps"] = [1, 0, 0]
        self.assertFalse(evaluate(task, frames)["success"])
        task, frames = fixture()
        del frames[7]
        self.assertFalse(evaluate(task, frames)["success"])

    def test_midflight_separation(self):
        task, frames = fixture()
        frames[1]["agents"]["Drone2"]["position_world_ned_m"] = frames[1]["agents"]["Drone1"]["position_world_ned_m"]
        self.assertFalse(evaluate(task, frames)["success"])

    def test_car_frame_roundtrip_and_front_rear_facing(self):
        task, frames = fixture()
        car = task["car"]
        fwd = car["forward_unit_ned"]
        self.assertAlmostEqual(math.hypot(*fwd), 1.0, places=6)
        self.assertAlmostEqual(math.degrees(math.atan2(fwd[1], fwd[0])), car["yaw_deg"], places=6)
        for sample in ([0.0, 0.0, 0.0], [6.2, 0.0, 2.5], [-6.2, 0.0, 2.5], [3.0, -9.0, 3.2]):
            roundtrip = ned_to_car(car, car_to_ned(car, sample))
            for a, b in zip(sample, roundtrip):
                self.assertAlmostEqual(a, b, places=6)
        result = evaluate(task, frames)
        d1 = result["final"]["Drone1"]
        d2 = result["final"]["Drone2"]
        self.assertAlmostEqual(d1["car_local_pos_m"][0], 6.2, places=4)
        self.assertAlmostEqual(d2["car_local_pos_m"][0], -6.2, places=4)
        self.assertAlmostEqual(d1["facing_dot"], 1.0, places=4)
        self.assertAlmostEqual(d2["facing_dot"], 1.0, places=4)
        # Flip Drone1 180 degrees away from the car -> facing_dot == -1 and must fail.
        flipped_yaw = math.radians(task["agents"]["Drone1"]["goal"]["yaw_deg"] + 180.0) / 2
        frames[-1]["agents"]["Drone1"]["quaternion_xyzw"] = [0, 0, math.sin(flipped_yaw), math.cos(flipped_yaw)]
        bad = evaluate(task, frames)
        self.assertFalse(bad["success"])
        self.assertAlmostEqual(bad["final"]["Drone1"]["facing_dot"], -1.0, places=4)

    def test_privileged_reference_arcs_safety_and_endpoints(self):
        task = make_task()
        min_sep = math.inf
        min_car_radius = math.inf
        for step in range(int((MOTION_START + MOTION_DURATION + 2.0) * HZ) + 1):
            t = step * STEP
            p1 = reference(task, "Drone1", t).tolist()
            p2 = reference(task, "Drone2", t).tolist()
            min_sep = min(min_sep, math.dist(p1, p2))
            for p in (p1, p2):
                f, r, u = ned_to_car(task["car"], p)
                min_car_radius = min(min_car_radius, math.hypot(f, r))
                self.assertGreaterEqual(u, 2.49)
        self.assertGreaterEqual(min_sep, 5.9)
        self.assertGreaterEqual(min_car_radius, 6.1)
        for name in NAMES:
            start_ref = reference(task, name, 0.0).tolist()
            goal_ref = reference(task, name, MOTION_START + MOTION_DURATION + 1.0).tolist()
            self.assertLess(math.dist(start_ref, task["agents"][name]["start"]["world_ned_m"]), 1e-6)
            self.assertLess(math.dist(goal_ref, task["agents"][name]["goal"]["world_ned_m"]), 1e-6)

    def test_offline_demo_video_and_verify_pipeline(self):
        task = make_task()
        aim = task["look_at_world_ned_m"]
        # Overview camera matching flight.py
        eye = car_to_ned(task["car"], [0, -8, 20])
        look = car_to_ned(task["car"], [0, -4.5, 1.7])
        dx, dy, dz = (v - p for p, v in zip(eye, look))
        pitch = -math.atan2(dz, math.hypot(dx, dy))
        yaw = math.atan2(dy, dx)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        overview_cam = {
            "position_world_ned_m": eye,
            "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
            "hfov_deg": 65.0,
            "size_px": [1280, 720],
        }
        # Build 18 synthetic frames at 12 Hz: start, brief transit, then >1.1s joint terminal hold.
        zero = 1_000_000_000
        step_ns = round(1e9 / HZ)
        frames = []
        with tempfile.TemporaryDirectory(prefix="red-sedan-test-") as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", overview_cam)
            sinks = {name: VideoSink(ep / "video" / name, *size, nominal_hz=HZ)
                     for name, size in STREAM_SIZES.items()}
            try:
                hold_since = None
                for i in range(18):
                    stamp = zero + i * step_ns
                    t = (stamp - zero) / 1e9
                    agents = {}
                    for name in NAMES:
                        if i == 0:
                            pos = list(task["agents"][name]["start"]["world_ned_m"])
                        elif i == 1:
                            pos = reference(task, name, MOTION_START + 0.5 * MOTION_DURATION).tolist()
                        else:
                            pos = list(task["agents"][name]["goal"]["world_ned_m"])
                        yaw_rad = math.radians(bearing(pos, aim)) / 2
                        q = [0.0, 0.0, math.sin(yaw_rad), math.cos(yaw_rad)]
                        agents[name] = {
                            "position_world_ned_m": pos,
                            "quaternion_xyzw": q,
                            "velocity_world_ned_mps": [0.0, 0.0, 0.0],
                            "collision": False,
                            "camera": {
                                "position_world_ned_m": pos,
                                "quaternion_xyzw": q,
                                "hfov_deg": 72.0,
                                "size_px": [1280, 720],
                                "red_pixels_in_car_roi": 8000,
                                "first_hit_actor": [task["car"]["label"]] * 5,
                                "simulation_timestamp_ns": stamp,
                            },
                        }
                    aligned = i >= 2
                    hold_since = (hold_since if hold_since is not None else t) if aligned else None
                    hold_s = (t - hold_since) if hold_since is not None else 0.0
                    imgs = {
                        "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                        "Drone2": np.full((720, 1280, 3), [95, 65, 35], np.uint8),
                        "overview": np.full((720, 1280, 3), [45, 55, 65], np.uint8),
                    }
                    imgs["dual_fpv"] = split_view(imgs, t)
                    imgs["demo"] = demo_view(imgs, task, agents, t, hold_s=hold_s)
                    for name, img in imgs.items():
                        sinks[name].add(img.tobytes(), stamp, zero, raw_rgb=True)
                    frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
            finally:
                for sink in sinks.values():
                    sink.close()
            (ep / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(f, allow_nan=False, separators=(",", ":")) for f in frames) + "\n"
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
            media = verify_media(ep, ["overview", "dual_fpv", "demo"])
            self.assertTrue(media["media_verified"])
            self.assertEqual(media["observations"], 18)


if __name__ == "__main__":
    unittest.main()
