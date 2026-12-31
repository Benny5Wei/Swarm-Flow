"""Offline verification for a city corridor's frozen geometry and captured states."""
import json
from pathlib import Path

from review_corridor import evaluate as _evaluate


def load_task_spec(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_frozen_task(path):
    spec = load_task_spec(path)
    site = spec.get("site")
    if not site or not site.get("landmark_actor") or "bounds_r_m" not in site:
        raise ValueError(f"Verified native geometry is pending for {spec['task_id']} {spec['scene_slot']}")
    if not isinstance(spec["agents"], dict) or not all("start" in a for a in spec["agents"].values()):
        raise ValueError(f"Frozen task is missing surveyed staging poses: {path}")
    return spec


def evaluate(spec, trajectory):
    frames = trajectory["frames"] if isinstance(trajectory, dict) else trajectory
    return _evaluate(spec, frames)


def score_run(directory, spec_path=None):
    directory = Path(directory)
    trajectory = directory / "trajectory.json"
    spec = require_frozen_task(spec_path or directory / "task.json")
    return evaluate(spec, json.loads(trajectory.read_text(encoding="utf-8"))["frames"])
