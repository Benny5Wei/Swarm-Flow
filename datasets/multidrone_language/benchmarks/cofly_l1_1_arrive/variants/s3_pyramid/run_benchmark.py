"""Record the Pyramid variant of the L1-1 fleet approach."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from cofly_l1_1_arrive.variants.s2_cargo_port.run_benchmark import main


if __name__ == "__main__":
    main(HERE / "task_spec.json", default_port=9202)
