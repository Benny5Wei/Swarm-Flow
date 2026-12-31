"""Unit tests for CoFly-S L1-6 S3 (Cabin_Lake Pier Pavilion Split & Merge)."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import DEMO_H, DEMO_W, DemoVideoWriter, HZ, STEP, T_TOTAL_S, overview_camera_spec, reference_pose, render_demo_frame
from evaluator import ALL_MILESTONES, FLEET_COUNTS, euler_to_quat_xyzw, evaluate, local_to_ned, make_task, projection


def build_reference_trajectory(task):
    steps = int(round(T_TOTAL_S * HZ)) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    cam_cfg = task["camera_config"]
    frames = []
    for i in range(steps):
        t = i * STEP
        stamp = zero + i * step_ns
        agents = {}
        for name in task["agents"]:
            pos, yaw = reference_pose(task, name, t)
            if i == 0:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _ = reference_pose(task, name, t + STEP)
                vel = ((nxt - pos) / STEP).tolist()
            agents[name] = {
                "position_world_ned_m": pos.tolist(),
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": euler_to_quat_xyzw(0.0, 0.0, yaw),
                "collision": False,
                "camera": {
                    "position_world_ned_m": pos.tolist(),
                    "quaternion_xyzw": euler_to_quat_xyzw(0.0, cam_cfg["pitch_deg"], yaw),
                    "hfov_deg": cam_cfg["hfov_deg"],
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return frames


class L16S3FishingVillageTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L1-6")
        self.assertEqual(task["variant_id"], "s3_fishing_village")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["task_id"], "L1-6__s3_fishing_village")
        self.assertEqual(task["scene_id"], "fishing_village")
        self.assertEqual(task["backend"], "unrealzoo")
        self.assertEqual(task["map"], "Cabin_Lake")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(ALL_MILESTONES))
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in task["agents"]:
                self.assertNotIn(forbidden, m)

    def test_reference_trajectory_passes_and_overview_frames(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        cam = overview_camera_spec(task)
        for f in frames:
            for n in task["agents"]:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(p["in_frame"], f"{n} out of overview at frame {f['frame']}: {p}")
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(ALL_MILESTONES))

    def test_role_agnostic_swapped_pairs_pass(self):
        task = make_task(drone_count=4)
        frames = build_reference_trajectory(task)
        perm = {"Drone1": "Drone4", "Drone2": "Drone3", "Drone3": "Drone2", "Drone4": "Drone1"}
        swapped = copy.deepcopy(frames)
        for f in swapped:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
        res = evaluate(task, swapped)
        self.assertTrue(res["success"], res)

    def test_insufficient_split_separation_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        bad = copy.deepcopy(frames)
        for f in bad:
            for n in task["agents"]:
                # Collapse everyone to centerline y_right=0
                pos = f["agents"][n]["position_world_ned_m"]
                pos[0] = task["site"]["home_xy_ned_m"][0] + (-2.0 if n in task["roster"]["GroupA"] else 2.0)
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["inter_group_separation_hold"])

    def test_supported_fleets_preserve_surveyed_geometry_and_safety(self):
        for count in FLEET_COUNTS:
            with self.subTest(count=count):
                task = make_task(drone_count=count)
                frames = build_reference_trajectory(task)
                result = evaluate(task, frames)
                self.assertTrue(result["success"], result)
                self.assertEqual(set(result["start"]), set(task["agents"]))
                left, right = task["roster"].values()
                self.assertEqual((len(left), len(right)), ((count + 1) // 2, count // 2))

    def test_displaced_group_member_and_missing_aircraft_are_rejected(self):
        task = make_task(drone_count=5)
        frames = build_reference_trajectory(task)
        left = task["roster"]["GroupA"][0]
        right = task["roster"]["GroupB"][0]
        for frame in frames:
            agents = frame["agents"]
            agents[left], agents[right] = agents[right], agents[left]
        result = evaluate(task, frames)
        self.assertFalse(result["success"])
        self.assertFalse(result["checks"]["roster_side_membership"])
        frames[-1]["agents"].pop(right)
        with self.assertRaisesRegex(ValueError, "configured aircraft roster"):
            evaluate(task, frames)

    def test_missing_rally_hold_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)[:170]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["rally_zone_rejoin_hold"])

    def test_render_and_mp4_smoke(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        dummy_imgs = {k: np.zeros((720, 1280, 3), dtype=np.uint8) for k in ("overview", *task["agents"])}
        frame0 = render_demo_frame(dummy_imgs, task, frames[0]["agents"], 0.0, {"initial_united_formation": {"t_s": 0.0}})
        self.assertEqual(frame0.shape, (DEMO_H, DEMO_W, 3))
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "test.mp4"
            w = DemoVideoWriter(mp4, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
            w.add_bgr(frame0, 1_000_000_000, 1_000_000_000)
            w.close()
            self.assertGreater(mp4.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
