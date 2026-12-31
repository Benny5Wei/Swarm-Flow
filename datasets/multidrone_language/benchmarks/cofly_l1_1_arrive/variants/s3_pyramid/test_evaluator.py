"""Offline regression for this variant's public evaluator entrypoint."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from cofly_l1_1_arrive.test_evaluator import sample_frames
from evaluator import evaluate, load_task_spec


class VariantEvaluatorTests(unittest.TestCase):
    def test_variant_reference(self):
        spec = load_task_spec()
        result = evaluate(spec, sample_frames(spec))
        self.assertTrue(result["success"], result)
        self.assertEqual(result["milestones_reached"], spec["milestone_order"])


if __name__ == "__main__":
    unittest.main()
