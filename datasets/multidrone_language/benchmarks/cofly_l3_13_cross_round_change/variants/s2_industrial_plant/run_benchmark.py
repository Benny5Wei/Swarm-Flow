"""Use the shared capture loop with the local set of native targets."""
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    runner = here.parents[1] / "run_benchmark.py"
    os.execv(sys.executable, [sys.executable, "-B", str(runner), "--spec",
                             str(here / "task_spec.json"), *sys.argv[1:]])
