"""Run the selected original-vehicle re-identification episode."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from cofly_l3_9_reid_complementary.run_native_reid import main

if __name__ == "__main__":
    main(HERE / "task_spec.json")
