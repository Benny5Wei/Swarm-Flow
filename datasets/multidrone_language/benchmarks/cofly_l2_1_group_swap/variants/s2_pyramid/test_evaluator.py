"""Run the shared two-round scan regressions."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_1_group_swap.test_evaluator import CoverageTests

if __name__ == "__main__":
    unittest.main()
