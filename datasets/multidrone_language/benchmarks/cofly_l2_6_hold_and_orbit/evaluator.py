"""Evaluate City Sample footage using the matching hold-and-orbit specification."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from cofly_l2_6_hold_and_orbit.variants.s3_industrial_plant.evaluator import evaluate

TASK_SPEC_PATH = HERE / "task_spec.json"


def score_directory(output_dir: Path, spec_path: Path = TASK_SPEC_PATH) -> dict:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    trajectory = json.loads((Path(output_dir) / "trajectory.json").read_text(encoding="utf-8"))
    return evaluate(trajectory, spec)
