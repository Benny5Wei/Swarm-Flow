from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_17_complementary_view import evaluator as suite

TASK_SPEC_PATH = Path(__file__).with_name("task_spec.json")
evaluate = suite.evaluate
resolve_winning_bay = suite.resolve_winning_bay


def load_spec(path=TASK_SPEC_PATH):
    return suite.load_spec(path)


def score_directory(output_dir, spec_path=TASK_SPEC_PATH):
    return suite.score_directory(output_dir, spec_path)
