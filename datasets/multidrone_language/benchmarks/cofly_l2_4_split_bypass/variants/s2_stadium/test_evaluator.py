"""Unit tests for CoFly-S L2-4 S2 (Stadium) evaluator, controller, and media rendering."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import av
import numpy as np

from controller import HZ, STEP, TOTAL_MOTION_S, DemoVideoWriter, demo_view, overview_camera_spec, reference_pose
from evaluator import (
    NAMES,
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    load_task_spec,
    yaw_quat,
)

from landmark_framing import projection  # noqa: E402


def make_frame_from_poses(task, index, stamp, poses, *, speed=0.0, collision=False):
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in NAMES:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [0.0, speed, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, cam_cfg["pitch_deg"]),
                "hfov_deg": cam_cfg["hfov_deg"],
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def build_reference_trajectory(task):
    steps = int((TOTAL_MOTION_S + 0.4) * HZ) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        spd = 0.0 if (i == 0 or t >= TOTAL_MOTION_S - 2.0) else 2.5
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return frames


class L24S2StadiumTests(unittest.TestCase):
    def test_schema_and_short_prompt(self):
        task = load_task_spec()
        self.assertEqual(task["parent_task_id"], "L2-4")
        self.assertEqual(task["variant_id"], "s2_stadium")
        self.assertEqual(task["scene_slot"], "S2")
        self.assertEqual(task["task_id"], "L2-4__s2_stadium")
        self.assertEqual(task["scene_id"], "stadium")
        self.assertEqual(task["backend"], "unrealzoo")
        self.assertEqual(task["map"], "Stadium")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(PHASE_ORDER))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            self.assertNotIn("Drone", ms)

    def test_reference_trajectory_passes(self):
        task = load_task_spec()
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_permuted_roles_and_autonomous_rally_pass(self):
        task = load_task_spec()
        frames = build_reference_trajectory(task)
        perm = {"Drone1": "Drone4", "Drone2": "Drone3", "Drone3": "Drone2", "Drone4": "Drone1"}
        permuted = copy.deepcopy(frames)
        for f in permuted:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_split"], {"left_channel": ["Drone3", "Drone4"], "right_channel": ["Drone1", "Drone2"]})

    def test_same_side_and_clearance_breach_rejected(self):
        task = load_task_spec()
        frames = build_reference_trajectory(task)
        same_side = copy.deepcopy(frames)
        for f in same_side:
            if abs(f["agents"]["Drone3"]["position_world_ned_m"][1] - task["site"]["pier"]["center_ned_m"][1]) < 2.0:
                f["agents"]["Drone3"]["position_world_ned_m"][0] = 6.5
                f["agents"]["Drone4"]["position_world_ned_m"][0] = 9.0
        res = evaluate(task, same_side)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["opposite_sides_bypass"])

        tight = copy.deepcopy(frames)
        mid = min(range(len(tight)), key=lambda i: abs(tight[i]["agents"]["Drone2"]["position_world_ned_m"][1] - task["site"]["pier"]["center_ned_m"][1]))
        tight[mid]["agents"]["Drone2"]["position_world_ned_m"][0] = 3.0  # clr = 0.6 m < 2.0 m
        self.assertFalse(evaluate(task, tight)["checks"]["channel_clearance"])

    def test_collision_separation_and_overview_framing(self):
        task = load_task_spec()
        frames = build_reference_trajectory(task)
        col = copy.deepcopy(frames)
        col[20]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, col)["checks"]["collision_free"])

        cam = overview_camera_spec(task)
        for f in frames[::5]:
            for n in NAMES:
                p = projection(f["agents"][n]["position_world_ned_m"], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} out of overview at {f['frame']}: {p}")

    def test_demo_view_and_mp4(self):
        task = load_task_spec()
        frames = build_reference_trajectory(task)[:10]
        res = evaluate(task, frames)
        blank = np.full((720, 1280, 3), 64, np.uint8)
        imgs = {n: blank for n in (*NAMES, "overview")}
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "demo_video.mp4"
            w = DemoVideoWriter(mp4, nominal_hz=HZ)
            zero = frames[0]["simulation_timestamp_ns"]
            for f in frames:
                hud = demo_view(imgs, task, f["agents"], f["t_s"], res["phases"])
                self.assertEqual(hud.shape, (1080, 1920, 3))
                w.add_bgr(hud, f["simulation_timestamp_ns"], zero)
            w.close()
            with av.open(str(mp4)) as c:
                self.assertEqual(len(list(c.decode(video=0))), len(frames))


if __name__ == "__main__":
    unittest.main()
