"""Run City Sample with the hold-and-orbit definition for this slot."""
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    runner = here.parents[1] / "city_run.py"
    os.execv(sys.executable, [sys.executable, "-B", str(runner), "--spec",
                             str(here / "task_spec.json"), *sys.argv[1:]])
