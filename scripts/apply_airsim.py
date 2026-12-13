#!/usr/bin/env python3
"""Apply the collector patches to the locked Cosys-AirSim checkout and verify it."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
AIRSIM = ROOT / 'Cosys-AirSim'
PATCHES = ROOT / 'patches/cosys-airsim'
MANIFEST = json.loads((PATCHES / 'manifest.json').read_text())


def git(*args, **kwargs):
    return subprocess.run(['git', '-C', AIRSIM, *args], check=True, **kwargs)


def mismatches():
    return [name for name, expected in MANIFEST['sha256'].items()
            if not (AIRSIM / name).is_file()
            or hashlib.sha256((AIRSIM / name).read_bytes()).hexdigest() != expected]


def main():
    revision = git('rev-parse', 'HEAD', stdout=subprocess.PIPE, text=True).stdout.strip()
    if revision != MANIFEST['commit']:
        raise SystemExit(f"Expected Cosys-AirSim at {MANIFEST['commit']}, found {revision}")
    if mismatches():
        paths = list(MANIFEST['sha256'])
        git('diff', '--exit-code', '--quiet', 'HEAD', '--', *paths)
        for patch in MANIFEST['patches']:
            git('apply', '--whitespace=nowarn', PATCHES / patch)
        bad = mismatches()
        if bad:
            raise SystemExit('AirSim verification failed: ' + ', '.join(bad))
    print(f"Verified {len(MANIFEST['sha256'])} patched files at {revision}")


if __name__ == '__main__':
    main()
