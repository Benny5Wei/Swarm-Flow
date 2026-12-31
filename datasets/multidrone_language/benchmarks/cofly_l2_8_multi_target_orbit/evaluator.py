"""Score the selected scene's complete four-landmark orbit."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cofly_l2_8_multi_target_orbit.variants.s2_industrial_plant.evaluator import evaluate, load_frames, load_task_spec as read_spec, write_json


def load_task_spec(path=HERE / "task_spec.json"):
    return read_spec(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(load_task_spec(args.spec), load_frames(args.trajectory))
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)
