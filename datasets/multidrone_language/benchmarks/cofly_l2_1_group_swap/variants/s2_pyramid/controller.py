"""Pyramid variant of the two-round full-coverage inspection."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from cofly_l2_1_group_swap.controller import command_drones, reference_pose

__all__ = ["command_drones", "reference_pose"]
