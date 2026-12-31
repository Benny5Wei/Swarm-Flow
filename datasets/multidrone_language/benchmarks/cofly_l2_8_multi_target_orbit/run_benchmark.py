"""Run the selected UnrealZoo four-landmark orbit."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cofly_l2_8_multi_target_orbit.variants.s2_industrial_plant.run_benchmark import main

if __name__ == "__main__":
    main(HERE / "task_spec.json")
