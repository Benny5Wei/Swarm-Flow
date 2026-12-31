from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(p for p in HERE.parents if p.name == "benchmarks")))
from cofly_l3_14_multishift_traceback.test_native_mission import check_case


class EvaluatorTests(unittest.TestCase):
    def test_reference_and_collision_rejection(self):
        check_case(self,HERE / "task_spec.json")


if __name__ == "__main__":
    unittest.main()
