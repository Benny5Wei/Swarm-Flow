"""Run the native-patrol test contract from this variant directory."""
from pathlib import Path
import runpy
import sys

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
PatrolTests = runpy.run_path(str(BASE / "test_evaluator.py"))["PatrolTests"]
