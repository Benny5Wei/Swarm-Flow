"""Verify an archived UnrealZoo Bench recording offline."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'service'))
from unrealzoo_bench import verify


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path, required=True)
    print(verify(parser.parse_args().verify))
