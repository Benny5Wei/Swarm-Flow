"""Run the native cargo-port reinforcement benchmark."""
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    runner = here / "variants" / "s3_industrial_plant" / "run_benchmark.py"
    os.execv(sys.executable, [sys.executable, "-B", str(runner), "--spec",
                             str(here / "task_spec.json"), *sys.argv[1:]])
