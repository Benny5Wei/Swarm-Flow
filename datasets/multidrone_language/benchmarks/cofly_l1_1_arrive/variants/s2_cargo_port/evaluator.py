"""Command-line scorer for this single-landmark scene."""
from pathlib import Path
import sys

DEFAULT_SPEC_PATH = Path(__file__).with_name("task_spec.json")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cofly_l1_1_arrive.evaluator import evaluate, load_task_spec as load_spec, main


def load_task_spec(path: Path = DEFAULT_SPEC_PATH) -> dict:
    return load_spec(path)


__all__ = ["evaluate", "load_task_spec"]

if __name__ == "__main__":
    raise SystemExit(main(DEFAULT_SPEC_PATH))
