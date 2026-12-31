"""Replay the native vehicle test contract for this scenario."""
from pathlib import Path
import runpy
import sys

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
ReidentificationTests = runpy.run_path(str(BASE / "test_evaluator.py"))["ReidentificationTests"]
