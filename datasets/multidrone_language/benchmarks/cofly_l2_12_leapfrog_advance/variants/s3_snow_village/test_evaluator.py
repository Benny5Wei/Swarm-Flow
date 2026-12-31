"""Unit tests for CoFly-S L2-12 S3 (Snow Village) evaluator, planner, overview geometry, and video round-trip."""
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from controller import (  # noqa: E402
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    overview_camera_spec,
    reference_ned,
    reference_yaw_deg,
    render_demo_frame,
)
from evaluator import DEFAULT_NAMES, euler_zyx_to_quat, evaluate, frame_metrics, load_task_spec  # noqa: E402


def _build_reference_trajectory(task, *, name_perm=None):
    name_perm = name_perm or {n: n for n in DEFAULT_NAMES}
    frames = []
    n_steps = int(round(TOTAL_MOTION_S * HZ)) + 1
    for k in range(n_steps):
        t_s = round(k * STEP, 4)
        agents = {}
        for orig_n in DEFAULT_NAMES:
            out_n = name_perm[orig_n]
            pos = reference_ned(task, orig_n, t_s)
            nxt = reference_ned(task, orig_n, t_s + 0.02)
            vel = (nxt - pos) / 0.02
            yaw = reference_yaw_deg(task, orig_n, t_s)
            agents[out_n] = {
                "position_world_ned_m": pos.tolist(),
                "velocity_world_ned_mps": vel.tolist(),
                "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw),
                "collision": False,
            }
        frames.append({"frame": k, "t_s": t_s, "timestamp_ns": int(round(t_s * 1e9)), "agents": agents})
    return {"frames": frames}


class L212S3Tests(unittest.TestCase):
    def setUp(self):
        self.task = load_task_spec(THIS_DIR / "task_spec.json")

    def test_prompt_and_schema(self):
        self.assertEqual(self.task["parent_task_id"], "L2-12")
        self.assertEqual(self.task["scene_slot"], "S3")
        self.assertEqual(self.task["scene_id"], "snow_village")
        self.assertLessEqual(len(self.task["prompt_zh"]), 55)

    def test_reference_trajectory_and_permuted_ids(self):
        traj = _build_reference_trajectory(self.task)
        res = evaluate(traj, self.task)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["role_swaps"], 2)

        perm = {"Drone1": "Drone3", "Drone2": "Drone4", "Drone3": "Drone1", "Drone4": "Drone2"}
        res_perm = evaluate(_build_reference_trajectory(self.task, name_perm=perm), self.task)
        self.assertTrue(res_perm["success"], res_perm)
        self.assertEqual(res_perm["milestones"], res["milestones"])

    def test_bridge_outside_first_view(self):
        traj = _build_reference_trajectory(self.task)
        self.task["camera"]["pitch_deg"] = -8.0
        result = evaluate(traj, self.task)
        self.assertFalse(result["success"])
        self.assertIn("start_landmark", result["invalid_reason"])

    def test_negative_missing_second_swap(self):
        traj = _build_reference_trajectory(self.task)
        traj["frames"] = [fr for fr in traj["frames"] if fr["t_s"] <= 13.0]
        res = evaluate(traj, self.task)
        self.assertFalse(res["success"])
        self.assertLess(res["role_swaps"], 2)

    def test_overview_projection_and_video_roundtrip(self):
        ov = overview_camera_spec(self.task)
        eye = np.array(ov["position_world_ned_m"], dtype=float)
        yaw = np.radians(ov["ue_yaw_deg"])
        pitch = np.radians(ov["ue_pitch_deg"])
        fwd = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)], dtype=float)
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.0], dtype=float)
        down = np.cross(fwd, right)
        hfov = np.radians(ov["hfov_deg"])
        vfov = 2.0 * np.arctan(np.tan(hfov * 0.5) * (720.0 / 1280.0))

        for label, pt in (
            ("start_landmark", self.task["landmarks"]["start_landmark"]["center_world_ned_m"]),
            ("dest_landmark", self.task["landmarks"]["dest_landmark"]["center_world_ned_m"]),
            ("start_d1", reference_ned(self.task, "Drone1", 0.0)),
            ("rally_d4", reference_ned(self.task, "Drone4", TOTAL_MOTION_S)),
        ):
            v = np.array(pt, dtype=float) - eye
            z_cam = float(np.dot(v, fwd))
            self.assertGreater(z_cam, 1.0, label)
            x_ang = abs(np.arctan2(float(np.dot(v, right)), z_cam))
            y_ang = abs(np.arctan2(float(np.dot(v, down)), z_cam))
            self.assertLess(x_ang, hfov * 0.48, f"{label} out of H-FOV")
            self.assertLess(y_ang, vfov * 0.48, f"{label} out of V-FOV")

        traj = _build_reference_trajectory(self.task)
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "smoke.mp4"
            w = DemoVideoWriter(mp4, nominal_hz=HZ)
            dummy = {"overview": np.zeros((720, 1280, 3), np.uint8), **{n: np.zeros((720, 1280, 3), np.uint8) for n in DEFAULT_NAMES}}
            for fr in traj["frames"][:5]:
                fm = frame_metrics(self.task, fr["agents"])
                img = render_demo_frame(dummy, self.task, fr["agents"], fr["t_s"], {}, fm=fm)
                self.assertEqual(img.shape, (DEMO_H, DEMO_W, 3))
                w.add_bgr(img, fr["timestamp_ns"], 0)
            w.close()
            with av.open(str(mp4)) as container:
                vs = container.streams.video[0]
                self.assertEqual((vs.width, vs.height), (DEMO_W, DEMO_H))


if __name__ == "__main__":
    unittest.main()
