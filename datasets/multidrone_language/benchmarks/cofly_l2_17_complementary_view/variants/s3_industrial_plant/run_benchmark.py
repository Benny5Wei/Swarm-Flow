from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_17_complementary_view.run_benchmark import main


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
