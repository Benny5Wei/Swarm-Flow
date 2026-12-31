"""Offline relay overlap, causality, camera evidence, and safety checks."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from native_relay import evaluate

HERE = Path(__file__).resolve().parent
SPECS = [HERE / rel for rel in (
    "task_spec.json", "variants/s2_industrial_plant/task_spec.json", "variants/s3_citysample/task_spec.json",
)]


def episode(task, overlap_frames=15):
    frames = []
    for index in range(overlap_frames + 23):
        stamp = 1_000_000_000 + index * 100_000_000
        after = index >= overlap_frames
        agents = {}
        for role, name in enumerate(task["roster"]):
            agents[name] = {
                "position_world_ned_m": [9.0 if after and role == 0 else 0.0, 4.0 * role, -5.0],
                "velocity_world_ned_mps": [0.0, 0.0, 0.0],
                "collision": False,
                "ground_z_ned_m": 0.0,
                "camera": {
                    "simulation_timestamp_ns": stamp,
                    "landmark_visible": role != 0 or not after,
                    "native_occlusion": role == 0 and after,
                },
            }
        frames.append({"simulation_timestamp_ns": stamp, "agents": agents})
    return {"frames": frames}


class NativeRelayTests(unittest.TestCase):
    def test_native_interruption_with_continuous_view(self):
        for path in SPECS:
            with self.subTest(path=path):
                task = json.loads(path.read_text())
                self.assertTrue(evaluate(task, episode(task))["success"])

    def test_view_loss_and_wrong_blocker_fail(self):
        task = json.loads(SPECS[0].read_text())
        trajectory = episode(task)
        no_blocker = deepcopy(trajectory)
        for frame in no_blocker["frames"]:
            for agent in frame["agents"].values():
                agent["camera"]["native_occlusion"] = False
        self.assertFalse(evaluate(task, no_blocker)["checks"]["receiver_holds_through_occlusion"])
        for agent in trajectory["frames"][17]["agents"].values():
            agent["camera"]["landmark_visible"] = False
        self.assertFalse(evaluate(task, trajectory)["checks"]["unbroken_recording"])

    def test_relay_cannot_happen_before_joint_view(self):
        task = json.loads(SPECS[1].read_text())
        self.assertFalse(evaluate(task, episode(task, overlap_frames=4))["checks"]["receiver_holds_through_occlusion"])

    def test_unsynchronized_camera_and_collision_fail(self):
        task = json.loads(SPECS[2].read_text())
        trajectory = episode(task)
        trajectory["frames"][5]["agents"]["Drone1"]["camera"]["simulation_timestamp_ns"] += 1
        trajectory["frames"][7]["agents"]["Drone2"]["collision"] = True
        self.assertFalse(evaluate(task, trajectory)["checks"]["flight_safety"])


if __name__ == "__main__":
    unittest.main()
