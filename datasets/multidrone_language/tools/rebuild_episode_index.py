#!/usr/bin/env python3
"""Rebuild or verify episodes.jsonl from immutable, human-approved local archives."""
import argparse
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA/'service'))
import episode_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DATA, help='dataset root containing runs/')
    parser.add_argument('--check', action='store_true', help='read-only; exit 1 if missing or stale')
    args = parser.parse_args()
    try:
        count, changed = episode_index.refresh(args.root, full=True, check_only=args.check)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'index error: {exc}\n')
    status = 'out of date' if changed and args.check else 'updated' if changed else 'up to date'
    print(f'{args.root / episode_index.FILENAME}: {count} episodes, {status}')
    return int(args.check and changed)


if __name__ == '__main__':
    sys.exit(main())
