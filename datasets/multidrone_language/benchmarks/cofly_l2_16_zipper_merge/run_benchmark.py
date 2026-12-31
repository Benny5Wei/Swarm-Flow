"""Run the audited native-city benchmark and its geometry preflight."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cofly_l2_5_morph_bypass"))
from run_review import main


if __name__ == "__main__":
    main(Path(__file__).with_name("task_spec.json"))
