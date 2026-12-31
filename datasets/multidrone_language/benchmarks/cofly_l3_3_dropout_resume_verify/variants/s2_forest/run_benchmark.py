from pathlib import Path
import sys

DEFAULT_SPEC_PATH = Path(__file__).with_name("task_spec.json")
BENCHMARKS = next(path for path in DEFAULT_SPEC_PATH.resolve().parents if path.name == "benchmarks")
sys.path.insert(0, str(BENCHMARKS))
from cofly_l3_14_multishift_traceback.native_mission import main


if __name__ == "__main__":
    main(DEFAULT_SPEC_PATH)
