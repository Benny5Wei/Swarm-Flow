"""Score the native cargo-port reinforcement benchmark."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cofly_l2_14_cross_group_reinforce.variants.s3_industrial_plant.evaluator import evaluate

TASK_SPEC_PATH = HERE / "task_spec.json"


def score_directory(output_dir, spec_path=TASK_SPEC_PATH):
    spec = json.loads(Path(spec_path).read_text())
    trajectory = json.loads((Path(output_dir) / "trajectory.json").read_text())
    return evaluate(spec, trajectory["frames"])
