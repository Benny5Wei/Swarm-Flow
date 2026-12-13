#!/usr/bin/env python3
"""Check FLIGHT scene-generation prerequisites without starting a simulator."""

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
GIB = 1024**3


def main():
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        memory[key] = int(value.split()[0]) * 1024
    available = memory['MemAvailable']
    blockers = []
    free_disk = shutil.disk_usage(ROOT).free
    if free_disk < 102 * GIB:
        blockers.append('disk_free_below_102_gib_start_threshold')
    gpu = None
    if shutil.which('nvidia-smi'):
        try:
            gpu = subprocess.run(
                ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=15,
            )
        except subprocess.TimeoutExpired:
            pass
    if gpu is None or gpu.returncode != 0:
        blockers.append('gpu_not_accessible')
    generator = ROOT / 'local/third_party/FLIGHT/FLIGHT_eval/generate_env_config_batch.py'
    if not generator.is_file():
        blockers.append('official_generator_not_present')
    sys.path.insert(0, str(ROOT / 'local/third_party/unrealzoo-gym'))
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ('unrealcv', 'numpy', 'gym', 'gym_unrealcv')
    }
    if not all(dependencies.values()):
        blockers.append('python_dependencies_missing_in_current_interpreter')
    report = {
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'status': 'blocked' if blockers else 'preflight_passed_runtime_guard_required',
        'constraint_metric': 'disk_free',
        'minimum_disk_free_gib': 100,
        'disk_stop_threshold_gib': 102,
        'memory_available_gib': round(available / GIB, 2),
        'total_memory_gib': round(memory['MemTotal'] / GIB, 2),
        'disk_free_gib': round(free_disk / GIB, 2),
        'dependencies': dependencies,
        'blockers': blockers,
        'reference_layout_verified': (
            ROOT / 'local/data/FLIGHT/validation/openfly-root.json'
        ).is_file(),
        'reference_dataset': 'SimpleNav/OpenFly_env',
        'generated_scenes': [],
        'simulation_started': False,
        'note': 'Disk floor, not a RAM floor. generate_scenes.py monitors disk every 0.5 seconds.',
    }
    destination = ROOT / 'local/data/FLIGHT/scene-generation-preflight.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return int(bool(blockers))


if __name__ == '__main__':
    raise SystemExit(main())
