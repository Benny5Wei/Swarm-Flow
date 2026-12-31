"""Score the City Sample bridge task from simulator trajectory readback."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cofly_l2_7_dropout_takeover.city_binding import BridgeBinding, load_task


def evaluate(task, trajectory):
    return BridgeBinding(task).evaluate(trajectory)


def score_directory(output_dir, spec_path=HERE / "task_spec.json"):
    run = Path(output_dir)
    frozen = run / "task_spec.json"
    task = load_task(frozen if frozen.is_file() else spec_path)
    return evaluate(task, json.loads((run / "trajectory.json").read_text()))
