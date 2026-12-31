"""Pyramid variant of the two-round full-coverage inspection."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from cofly_l2_1_group_swap.evaluator import evaluate, load_task_spec as read_spec, main


def load_task_spec(path=HERE / "task_spec.json"):
    return read_spec(path)


if __name__ == "__main__":
    raise SystemExit(main(HERE / "task_spec.json"))
