"""Unit tests for CoFly-S L1-6 S2 (CitySample stone tower split and merge)."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import HZ, STEP, T_TOTAL_S, demo_view, overview_camera_spec, reference_pose
from evaluator import ALL_MILESTONES, FLEET_COUNTS, euler_to_quat_xyzw, evaluate, make_task, ned_to_local, projection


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


class L16S2CitySampleTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L1-6")
        self.assertEqual(task["variant_id"], "s2_citysample")
        self.assertEqual(task["scene_slot"], "S2")
        self.assertEqual(task["task_id"], "L1-6__s2_citysample")
        self.assertEqual(task["scene_id"], "citysample")
        self.assertEqual(task["backend"], "airsim")
        self.assertEqual(task["map"], "/Game/Map/Big_City_LVL")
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
                landmark = task["scene_cues"]
                tower_entry, tower_exit = landmark["tower_forward_range_m"]
                left_edge, right_edge = landmark["tower_right_range_m"]
                for name in task["agents"]:
                    first_cam = frames[0]["agents"][name]["camera"]
                    view = projection(landmark["tower_front_ned_m"], first_cam["position_world_ned_m"],
                                      first_cam["quaternion_xyzw"], first_cam["hfov_deg"])
                    self.assertTrue(view["in_frame"] and 0.25 <= view["u"] <= 0.75
                                    and 0.25 <= view["v"] <= 0.75, (name, view))
                    positions = [ned_to_local(task["site"], f["agents"][name]["position_world_ned_m"]) for f in frames]
                    adjacent = [lat for forward, lat, _ in positions if tower_entry <= forward <= tower_exit]
                    self.assertTrue(adjacent)
                    if name in left:
                        self.assertLessEqual(max(adjacent), left_edge - 0.8)
                    else:
                        self.assertGreaterEqual(min(adjacent), right_edge + 0.8)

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
        frames = build_reference_trajectory(task)[:340]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["rally_zone_rejoin_hold"])

    def test_demo_view_render_smoke(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        dummy_imgs = {k: np.zeros((720, 1280, 3), dtype=np.uint8) for k in ("overview", *task["agents"])}
        rgb = demo_view(dummy_imgs, task, frames[0]["agents"], 0.0, {"initial_united_formation": {"t_s": 0.0}})
        self.assertEqual(rgb.shape, (1080, 1920, 3))


if __name__ == "__main__":
    unittest.main()
