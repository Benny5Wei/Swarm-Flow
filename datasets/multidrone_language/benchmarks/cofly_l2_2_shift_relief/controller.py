"""Use the shared UnrealZoo handover controller."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cofly_l2_2_shift_relief.variants.s2_fishing_village.controller import command_drones, reference_pose

__all__ = ["command_drones", "reference_pose"]
