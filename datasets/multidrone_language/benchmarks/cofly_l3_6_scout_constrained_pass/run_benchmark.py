"""Launch the selected native benchmark and write a fresh capture."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BENCHMARKS = next(p for p in HERE.parents if p.name == "benchmarks")
sys.path.insert(0, str(BENCHMARKS / "cofly_l3_6_scout_constrained_pass"))
from native_capture import main


if __name__ == "__main__":
    main(HERE / "task_spec.json")
