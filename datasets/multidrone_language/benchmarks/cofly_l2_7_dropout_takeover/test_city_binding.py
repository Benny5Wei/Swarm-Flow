"""Verify world-frame bridge scoring and failed-camera rejection."""
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cofly_l2_7_dropout_takeover.city_binding import BridgeBinding, load_task
from cofly_l2_7_dropout_takeover.run_benchmark import fitted_camera
from cofly_l2_7_dropout_takeover.variants.s3_industrial_plant.evaluator import yaw_quat
from cofly_l2_7_dropout_takeover.variants.s3_industrial_plant.test_evaluator import build_reference_trajectory


class CityTakeoverTests(unittest.TestCase):
    def test_world_trajectory_and_camera_loss(self):
        spec = load_task()
        binding = BridgeBinding(spec)
        frames = build_reference_trajectory(spec)
        inverse = copy.copy(binding)
        inverse.rotation = binding.rotation.T
        inverse.offset = -binding.rotation.T @ binding.offset
        inverse.angle = -binding.angle
        for frame in frames:
            frame["agents"] = {name: inverse.local_agent(row) for name, row in frame["agents"].items()}
            for name, row in frame["agents"].items():
                if "camera" not in row:
                    continue
                position, body_yaw, view_yaw, pitch = fitted_camera(binding, name, frame["t_s"])
                heading = math.radians(body_yaw)
                row["camera"].update(
                    position_world_ned_m=[position[0] + 0.46 * math.cos(heading),
                                          position[1] + 0.46 * math.sin(heading), position[2]],
                    quaternion_xyzw=yaw_quat(view_yaw, pitch),
                )
        payload = {"failure_ground_actor": None, "frames": frames}
        score = binding.evaluate(payload)
        self.assertTrue(score["success"], score)
        self.assertLessEqual(score["reconfig_latency_s"], 7.0)

        last = frames[-1]
        failed = last["agents"][spec["dropout"]["nominal_agent"]]
        failed["camera"] = last["agents"]["Drone1"]["camera"]
        self.assertFalse(binding.evaluate(payload)["checks"]["explicit_dropout_event"])


if __name__ == "__main__":
    unittest.main()
