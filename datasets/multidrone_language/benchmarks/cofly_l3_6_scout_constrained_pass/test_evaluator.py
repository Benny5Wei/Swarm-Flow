"""Regression tests for the native route success and failure conditions."""
from pathlib import Path
import sys

BENCHMARKS = next(p for p in Path(__file__).resolve().parents if p.name == "benchmarks")
sys.path.insert(0, str(BENCHMARKS / "cofly_l3_6_scout_constrained_pass"))
from test_native_routes import NativeRoutesTests
