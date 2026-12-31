"""Reference pose entry point for the surveyed city benchmark."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cofly_l2_5_morph_bypass"))
from review_corridor import CorridorPlan


def reference_pose(task, vehicle_name, elapsed_s, release_time_s=None):
    path = CorridorPlan(task)
    return path.targets(elapsed_s, release_time_s)[vehicle_name], path.yaw(vehicle_name, elapsed_s, release_time_s)
