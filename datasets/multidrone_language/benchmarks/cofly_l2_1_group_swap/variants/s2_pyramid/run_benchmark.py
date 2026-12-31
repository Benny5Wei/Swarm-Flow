"""Pyramid variant of the two-round full-coverage inspection."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from cofly_l2_1_group_swap.run_benchmark import main

if __name__ == "__main__":
    main(HERE / "task_spec.json")
