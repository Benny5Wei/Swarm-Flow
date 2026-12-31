"""Re-score a captured native L3-6 run and decode its synchronized video streams."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills/multidrone-benchmark/scripts"))
from verify_media import verify_media
from evaluator import evaluate, load_task_spec, load_trajectory


def verify_recording(directory):
    task = load_task_spec(directory / "task_spec.json")
    scored = evaluate(task, load_trajectory(directory / "trajectory.json"))
    if not scored["success"] or scored != json.loads((directory / "metrics.json").read_text()):
        raise ValueError("Recorded metrics disagree with re-scoring or the trajectory failed")
    return verify_media(directory, ["overview", "demo"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_recording(args.directory), ensure_ascii=False))
