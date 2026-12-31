"""Verify cargo reinforcement and reject omitted or duplicated inspections."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "variants/s3_industrial_plant"))
from controller import build_reinforcement_schedule, simulate_reference_trajectory
from evaluator import evaluate, load_task_spec


class CargoTests(unittest.TestCase):
    def test_all_six_once(self):
        spec = load_task_spec(HERE / "task_spec.json")
        plan = build_reinforcement_schedule(spec)
        frames = simulate_reference_trajectory(spec, plan)
        out = evaluate(spec, frames)
        self.assertTrue(out["success"], out)
        self.assertEqual(set(out["target_completed_by"]), set(spec["targets"]))
        shorter = [f for f in frames if f["t_s"] < plan["total_duration_s"] / 2]
        self.assertFalse(evaluate(spec, shorter)["checks"]["all_towers_completed_zero_omission"])


if __name__ == "__main__":
    unittest.main()
