from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_17_complementary_view import test_evaluator


class VariantTests(test_evaluator.ComplementaryViewTests):
    suite = Path(__file__).parent


if __name__ == "__main__":
    unittest.main()
