"""Run or verify a three-drone UnrealZoo Bench scenario."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'service'))
from scene_catalog import UNREALZOO_SCENES
from unrealzoo_bench import run, verify


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--scene', choices=UNREALZOO_SCENES)
    group.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.verify))
    else:
        print(run(args.scene))
