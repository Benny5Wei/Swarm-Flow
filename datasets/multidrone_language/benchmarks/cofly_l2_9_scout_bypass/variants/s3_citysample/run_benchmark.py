"""Run the audited native-city benchmark and its geometry preflight."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT.parent / "cofly_l2_5_morph_bypass"), str(ROOT)]
from run_review import main
from scout_survey import prepare_task


if __name__ == "__main__":
    main(Path(__file__).with_name("task_spec.json"), prepare_task=prepare_task)
