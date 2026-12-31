"""Unit tests for CoFly-S L2-2 shift-relief evaluator and controller (S2 Fishing Village)."""
import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parents[2]))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from controller import DemoVideoWriter, STEP, TOTAL_MOTION_S, reference_pose, render_demo_frame
from evaluator import (
    GROUP_A,
    GROUP_B,
    MILESTONE_ORDER,
    NAMES,
    bearing_deg,
    body_slot_to_ned,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    make_task,
)


def _camera_pose_for(task, pos_ned, yaw_deg):
    rad = math.radians(yaw_deg)
    off_x = 0.40 * math.cos(rad)
    off_y = 0.40 * math.sin(rad)
    cam_pos = [pos_ned[0] + off_x, pos_ned[1] + off_y, pos_ned[2]]
    pitch = float(task["camera"]["mount_pitch_deg"])
    return cam_pos, euler_zyx_to_quat(0.0, pitch, yaw_deg)


def _make_frame(task, index, stamp_ns, pos_map, vel_map, yaw_map, col_map=None):
    cam_cfg = task["camera"]
    col_map = col_map or {}
    agents = {}
    for n in NAMES:
        cam_pos, cam_quat = _camera_pose_for(task, pos_map[n], yaw_map[n])
        agents[n] = {
            "position_world_ned_m": list(pos_map[n]),
            "velocity_world_ned_mps": list(vel_map[n]),
            "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw_map[n]),
            "collision": bool(col_map.get(n, False)),
            "camera": {
                "position_world_ned_m": cam_pos,
                "quaternion_xyzw": cam_quat,
                "hfov_deg": cam_cfg["hfov_deg"],
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * STEP, "agents": agents}


def _simulate_trajectory(task, *, override_fn=None):
    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    total_frames = int(round(TOTAL_MOTION_S / STEP)) + 1
    frames = []
    for idx in range(total_frames):
        t = idx * STEP
        pos_map, vel_map, yaw_map, col_map = {}, {}, {}, {}
        for n in NAMES:
            p, yaw = reference_pose(task, n, t)
            nxt, _ = reference_pose(task, n, min(TOTAL_MOTION_S, t + STEP))
            prv, _ = reference_pose(task, n, max(0.0, t - STEP))
            dt = min(TOTAL_MOTION_S, t + STEP) - max(0.0, t - STEP)
            vel = ((nxt - prv) / dt) if dt > 0 else np.zeros(3)
            pos_map[n] = p.tolist()
            vel_map[n] = vel.tolist()
            yaw_map[n] = yaw
        if override_fn is not None:
            override_fn(t, pos_map, vel_map, yaw_map, col_map)
        frames.append(_make_frame(task, idx, zero_ns + idx * step_ns, pos_map, vel_map, yaw_map, col_map))
    return frames


class HandoverDepartureTests(unittest.TestCase):
    def test_all_reference_scenes(self):
        root = THIS_DIR.parents[1]
        for path in (root / "task_spec.json", *root.glob("variants/s[23]_*/task_spec.json")):
            task = make_task(spec_path=path)
            with self.subTest(task=task["task_id"]):
                result = evaluate(task, _simulate_trajectory(task))
                self.assertTrue(result["success"], result)
                self.assertEqual(result["milestones_reached"], task["milestone_order"])

    def test_backward_flight_fails(self):
        task = make_task()
        frames = _simulate_trajectory(task)
        from controller import TURN_END_S
        for frame in frames:
            if frame["t_s"] > TURN_END_S:
                for name in GROUP_A:
                    yaw = task["agents"][name]["watch"]["yaw_deg"]
                    frame["agents"][name]["quaternion_xyzw"] = euler_zyx_to_quat(0, 0, yaw)
        result = evaluate(task, frames)
        self.assertFalse(result["checks"]["group_a_forward_departure_achieved"])

    def test_destination_missing_fails(self):
        task = make_task()
        frames = _simulate_trajectory(task)
        from controller import RETREAT_END_S
        frames = [frame for frame in frames if frame["t_s"] < RETREAT_END_S - 5.0]
        self.assertFalse(evaluate(task, frames)["success"])

    def test_relief_leaves_watch_fails(self):
        task = make_task()
        frames = _simulate_trajectory(task)
        frames[-1]["agents"]["Drone3"]["camera"]["quaternion_xyzw"] = euler_zyx_to_quat(0, 0, 0)
        self.assertFalse(evaluate(task, frames)["checks"]["zero_observation_gap"])


if __name__ == "__main__":
    unittest.main()
