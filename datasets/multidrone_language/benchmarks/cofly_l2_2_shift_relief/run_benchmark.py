"""Launch the L2-2 watch handover scene."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cofly_l2_2_shift_relief.variants.s2_fishing_village.run_benchmark import main

if __name__ == "__main__":
    main(HERE / "task_spec.json")
