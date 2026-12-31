"""Expose the shared two-pass flight controller."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util

_spec = importlib.util.spec_from_file_location("_inspection_controller", ROOT / "controller.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
reference_pose_ned = _module.reference_pose_ned
schedule = _module.schedule
command_drones = _module.command_drones
