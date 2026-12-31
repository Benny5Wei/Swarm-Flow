"""Launcher-facing evaluator for a surveyed city corridor."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cofly_l2_5_morph_bypass"))
from review_score import evaluate, require_frozen_task, score_run


def make_task():
    return require_frozen_task(Path(__file__).with_name("task_spec.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--spec", type=Path)
    args = parser.parse_args()
    result = score_run(args.directory, args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
