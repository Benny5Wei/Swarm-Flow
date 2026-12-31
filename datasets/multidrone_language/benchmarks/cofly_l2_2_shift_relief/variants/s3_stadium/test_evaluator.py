"""Run the shared L2-2 handover regression suite."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_2_shift_relief.variants.s2_fishing_village.test_evaluator import HandoverDepartureTests

if __name__ == "__main__":
    unittest.main()
