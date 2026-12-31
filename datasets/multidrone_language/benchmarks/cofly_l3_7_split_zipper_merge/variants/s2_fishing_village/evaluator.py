"""Score recorded vehicle and camera observations for this benchmark."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BENCHMARKS = next(p for p in HERE.parents if p.name == "benchmarks")
sys.path.insert(0, str(BENCHMARKS / "cofly_l3_6_scout_constrained_pass"))
from native_routes import NAMES, evaluate


def load_task_spec(path=HERE / "task_spec.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_task(*, spec=None):
    task = load_task_spec() if spec is None else spec
    if "site" not in task or "scene_proof" not in task:
        raise ValueError("This variant requires a verified native route and first-frame capture")
    return task


def load_trajectory(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["frames"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = evaluate(load_task_spec(args.run / "task_spec.json"), load_trajectory(args.run / "trajectory.json"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(not result["success"])
