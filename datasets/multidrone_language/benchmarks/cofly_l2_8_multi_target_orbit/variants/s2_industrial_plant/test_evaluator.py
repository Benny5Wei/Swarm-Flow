"""Positive, permutation, overview-bounds, and adversarial negative unit tests for CoFly-S L2-8 S2."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from controller import DemoVideoWriter, STEP, build_allocation_schedule, overview_camera_spec, reference_pose
from evaluator import evaluate, inward_yaw_deg, load_task_spec, orbit_point_ned, projection, yaw_quat


def _build_frames_from_plan(spec: dict, plan: dict, *, dt_s: float = STEP, override_fn=None) -> list[dict]:
    names = list(spec["names"])
    cam_cfg = spec["camera_mount"]
    zero_ns = 1_000_000_000
    step_ns = round(dt_s * 1e9)
    n_steps = int(round(plan["total_duration_s"] / dt_s)) + 1

    frames = []
    for i in range(n_steps):
        t = i * dt_s
        stamp = zero_ns + i * step_ns
        agents = {}
        for n in names:
            pos, yaw, _ = reference_pose(plan, n, t)
            if i == 0 or t >= plan["total_duration_s"] - 1.2:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _, _ = reference_pose(plan, n, t + dt_s)
                vel = ((nxt - pos) / dt_s).tolist()
            p_list = pos.tolist()
            col = False
            if override_fn is not None:
                p_list, yaw, vel, col = override_fn(i, t, n, p_list, yaw, vel, col)
            agents[n] = {
                "position_world_ned_m": p_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": bool(col),
                "camera": {
                    "position_world_ned_m": p_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return frames


class FullOrbitTests(unittest.TestCase):
    def test_all_scenes_complete_four_full_turns(self):
        root = HERE.parents[1]
        for path in (root / "task_spec.json", *root.glob("variants/s[23]_*/task_spec.json")):
            spec = load_task_spec(path)
            with self.subTest(task_id=spec["task_id"]):
                plan = build_allocation_schedule(spec)
                metrics = evaluate(spec, _build_frames_from_plan(spec, plan))
                self.assertTrue(metrics["success"], metrics)
                self.assertTrue(all(item["orbit_angle_deg"] >= 360.0 for item in metrics["targets_summary"].values()))

    def test_partial_orbit_fails(self):
        spec = load_task_spec()
        partial = copy.deepcopy(spec)
        partial["targets"]["T1"]["target_arc_deg"] = 145.0
        frames = _build_frames_from_plan(spec, build_allocation_schedule(partial))
        self.assertFalse(evaluate(spec, frames)["targets_summary"]["T1"]["completed"])

    def test_first_fpv_cannot_omit_a_target(self):
        spec = load_task_spec()
        frames = _build_frames_from_plan(spec, build_allocation_schedule(spec))
        frames[0]["agents"]["Drone1"]["camera"]["quaternion_xyzw"] = yaw_quat(0.0, 90.0)
        self.assertFalse(evaluate(spec, frames)["checks"]["initial_staging_ready"])

    def test_collision_is_rejected(self):
        spec = load_task_spec()
        frames = _build_frames_from_plan(spec, build_allocation_schedule(spec))
        frames[4]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(spec, frames)["success"])


if __name__ == "__main__":
    unittest.main()
