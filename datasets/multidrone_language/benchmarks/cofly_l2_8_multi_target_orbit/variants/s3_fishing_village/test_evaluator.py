"""Run the shared full-orbit regression suite."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_8_multi_target_orbit.variants.s2_industrial_plant.test_evaluator import FullOrbitTests

if __name__ == "__main__":
    unittest.main()
