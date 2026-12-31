"""Evaluate recorded cross-round native landmark inspection."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_change import NAMES, cli, evaluate, load_task_spec as read_task


def load_task_spec(path=HERE / "task_spec.json"):
    return read_task(path)


if __name__ == "__main__":
    cli(HERE / "task_spec.json")
