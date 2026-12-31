from pathlib import Path
import sys

DEFAULT_SPEC_PATH = Path(__file__).with_name("task_spec.json")
BENCHMARKS = next(path for path in DEFAULT_SPEC_PATH.resolve().parents if path.name == "benchmarks")
sys.path.insert(0, str(BENCHMARKS))
from cofly_l3_14_multishift_traceback.native_mission import (
    evaluate, evaluator_main, load_registry_task, load_task_spec, load_trajectory,
)


def make_task():
    return load_registry_task(DEFAULT_SPEC_PATH)


def score_directory(directory, spec_path=None):
    captured = directory / "task_spec.json"
    spec = load_task_spec(spec_path or (captured if captured.is_file() else DEFAULT_SPEC_PATH))
    return evaluate(spec,load_trajectory(directory / "trajectory.json"))


if __name__ == "__main__":
    evaluator_main(score_directory)
