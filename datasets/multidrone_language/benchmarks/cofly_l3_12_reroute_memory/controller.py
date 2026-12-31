"""Reference vehicle and gimbal poses for the surveyed native route."""
from pathlib import Path
import sys

BENCHMARKS = next(p for p in Path(__file__).resolve().parents if p.name == "benchmarks")
sys.path.insert(0, str(BENCHMARKS / "cofly_l3_6_scout_constrained_pass"))
from native_routes import NativePlan


def reference_pose(task, name, time_s, *, release_s=None):
    point, heading, _ = NativePlan(task).pose(name, time_s, release_s)
    return point, heading
