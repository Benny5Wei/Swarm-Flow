"""Score the L2-2 watch handover and forward departure."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cofly_l2_2_shift_relief.variants.s2_fishing_village.evaluator import evaluate, main, make_task as build_task


def make_task():
    return build_task(spec_path=HERE / "task_spec.json")


if __name__ == "__main__":
    main(HERE / "task_spec.json")
