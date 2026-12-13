import copy
import unittest
from pathlib import Path

from swarmcv.core.config import load_json
from swarmcv.evaluator.metrics import EpisodeEvaluator


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_json(ROOT / "configs/experiments/blocks_square_smoke.json")


def sample(t, collision=False, drone2_offset=(0.0, 0.0, 0.0)):
    slots = CONFIG["scenario"]["formation"]["slots_ned_m"]
    vehicles = {}
    for name, slot in slots.items():
        position = list(slot)
        if name == "Drone2":
            position = [position[i] + drone2_offset[i] for i in range(3)]
        vehicles[name] = {
            "position_ned_m": position,
            "velocity_ned_mps": [0.0, 0.0, 0.0],
            "collision": collision and name == "Drone1",
        }
    return {"t_wall_s": t, "vehicles": vehicles}


class EvaluatorTests(unittest.TestCase):
    def test_nominal_goal_is_safe(self):
        result = EpisodeEvaluator(CONFIG).evaluate([sample(0.0), sample(0.1)])
        self.assertTrue(result["success"], result)

    def test_collision_can_never_be_hidden_by_goal_success(self):
        result = EpisodeEvaluator(CONFIG).evaluate([sample(0.0), sample(0.1, collision=True)])
        self.assertFalse(result["success"])
        self.assertIn("collision_detected", result["failure_reasons"])

    def test_pairwise_safety_violation_fails(self):
        unsafe = copy.deepcopy(CONFIG)
        unsafe["safety"]["inter_uav_safe_distance_m"] = 3.0
        result = EpisodeEvaluator(unsafe).evaluate([sample(0.0), sample(0.1, drone2_offset=(1.9, -2.0, 0.0))])
        self.assertFalse(result["success"])
        self.assertIn("inter_uav_separation_violation", result["failure_reasons"])
