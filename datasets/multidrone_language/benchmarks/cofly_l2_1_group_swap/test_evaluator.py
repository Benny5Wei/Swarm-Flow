"""Exercise ship/crane sweeps and two rounds of gate/obelisk coverage."""
import copy
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cofly_l2_1_group_swap.evaluator import euler_zyx_to_quat, evaluate, load_task_spec
from cofly_l2_1_group_swap.scan_mission import build_plan, reference_pose


def reference_frames(task):
    plans, end = build_plan(task)
    frames = []
    for i in range(math.ceil(end * 10) + 1):
        t = i / 10
        stamp = 1_000_000_000 + i * 100_000_000
        agents = {}
        for name, plan in plans.items():
            p, yaw, pitch = reference_pose(plan, t)
            later, _, _ = reference_pose(plan, t + 0.1)
            agents[name] = {
                "position_world_ned_m": p.tolist(),
                "velocity_world_ned_mps": ((later - p) / 0.1).tolist(),
                "quaternion_xyzw": euler_zyx_to_quat(0, 0, yaw),
                "collision": False,
                "camera": {
                    "position_world_ned_m": p.tolist(),
                    "quaternion_xyzw": euler_zyx_to_quat(0, pitch, yaw),
                    "hfov_deg": task["camera"]["hfov_deg"],
                    "size_px": task["camera"]["size_px"],
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "agents": agents})
    return frames


class CoverageTests(unittest.TestCase):
    def test_both_scenes(self):
        for path in (HERE / "task_spec.json", HERE / "variants/s2_pyramid/task_spec.json"):
            spec = load_task_spec(path)
            metrics = evaluate(spec, reference_frames(spec))
            self.assertTrue(metrics["success"], metrics)

    def test_scan_with_skipped_ship_sections_fails(self):
        task = load_task_spec()
        abridged = copy.deepcopy(task)
        for name in ("positions_ned_m", "aim_ned_m", "required_anchors_ned_m"):
            abridged["targets"]["Target2"]["scan"][name] = abridged["targets"]["Target2"]["scan"][name][:1]
        self.assertFalse(evaluate(task, reference_frames(abridged))["checks"]["round1_inspection_settled"])

    def test_collision_is_rejected(self):
        task = load_task_spec()
        frames = reference_frames(task)
        frames[7]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, frames)["success"])


if __name__ == "__main__":
    unittest.main()
