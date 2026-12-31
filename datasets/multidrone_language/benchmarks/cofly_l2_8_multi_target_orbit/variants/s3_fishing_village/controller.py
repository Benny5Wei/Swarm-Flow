"""Use the shared UnrealZoo full-orbit controller."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_8_multi_target_orbit.variants.s2_industrial_plant.controller import build_allocation_schedule, command_drones, reference_pose

__all__ = ["build_allocation_schedule", "command_drones", "reference_pose"]
