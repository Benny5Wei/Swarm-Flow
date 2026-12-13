#!/usr/bin/env python3
"""Offline package QA for a dedicated static ComputerVision RGB-D capture.

This checks package consistency and raw acquisition integrity only. It does not
perform or certify physical-camera registration, detector accuracy, or research
readiness. It requires NumPy and Pillow, and never connects to a simulator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image


PACKET_CASES = (
    ('00000000', 'plane_and_edge_candidates'),
    ('00000001', 'motion_before'),
    ('00000002', 'motion_after_camera_only_translation'),
)
VEHICLES = ('Drone1', 'Drone2')
STREAMS = ('rgb', 'depth', 'state')


class AuditError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def refresh_checksums(package: Path):
    rows = []
    for path in sorted(p for p in package.rglob('*')
                       if p.is_file() and p.name != 'SHA256SUMS.txt'):
        if path.is_symlink():
            raise AuditError(f'symlink is not allowed in package: {path.relative_to(package)}')
        rows.append(f'{sha256(path)}  {path.relative_to(package).as_posix()}')
    (package / 'SHA256SUMS.txt').write_text('\n'.join(rows) + '\n', encoding='ascii')


def verify_checksums(package: Path, excluded_output: Path | None):
    sums_path = package / 'SHA256SUMS.txt'
    if not sums_path.is_file() or sums_path.is_symlink():
        raise AuditError('SHA256SUMS.txt is missing or unsafe')
    declared = {}
    for line in sums_path.read_text(encoding='ascii').splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        if not match:
            raise AuditError('malformed SHA256SUMS.txt entry')
        digest, relative = match.groups()
        if relative in declared:
            raise AuditError(f'duplicate checksum entry: {relative}')
        candidate = (package / relative).resolve()
        if package.resolve() not in candidate.parents or candidate.is_symlink() or not candidate.is_file():
            raise AuditError(f'unsafe or missing checksum target: {relative}')
        if sha256(candidate) != digest:
            raise AuditError(f'checksum mismatch: {relative}')
        declared[relative] = digest

    excluded = {'SHA256SUMS.txt'}
    if excluded_output is not None:
        try:
            relative_output = excluded_output.resolve().relative_to(package.resolve()).as_posix()
            if not excluded_output.exists():
                excluded.add(relative_output)
        except ValueError:
            pass
    actual = set()
    for path in package.rglob('*'):
        if path.is_symlink():
            raise AuditError(f'symlink is not allowed in package: {path.relative_to(package)}')
        if path.is_file():
            relative = path.relative_to(package).as_posix()
            if relative not in excluded:
                actual.add(relative)
    if set(declared) != actual - excluded:
        missing = sorted((actual - excluded) - set(declared))
        stale = sorted(set(declared) - actual)
        raise AuditError(f'checksum inventory mismatch; unlisted={missing}, stale={stale}')
    return {'listed_files': len(declared), 'all_listed_hashes_match': True}


def audit(package: Path, report_path: Path):
    package = package.resolve()
    report_path = report_path.expanduser().resolve()
    if not package.is_dir() or package.is_symlink():
        raise AuditError('package directory is missing or unsafe')
    if report_path.exists() or report_path.is_symlink():
        raise AuditError(f'report exists; refusing overwrite: {report_path}')

    checks = []

    def record(name, passed, detail=None):
        checks.append({'name': name, 'pass': bool(passed), 'detail': detail or {}})
        if not passed:
            raise AuditError(f'failed check: {name}')

    checksum_result = verify_checksums(package, report_path)
    record('package_sha256_inventory', True, checksum_result)

    settings = read_json(package / 'settings.json')
    scene = read_json(package / 'scene_manifest.json')
    acquisition = read_json(package / 'acquisition_report.json')
    index = read_json(package / 'capture_index.json')
    pending = read_json(package / 'static_capture_manifest.pending.json')
    capture_root = package / 'episode/policy/rgbd'

    record('computervision_settings',
           settings.get('SimMode') == 'ComputerVision'
           and settings.get('LocalHostIp') == '127.0.0.1'
           and set(settings.get('Vehicles', {})) == set(VEHICLES)
           and all(v.get('VehicleType') == 'ComputerVision'
                   for v in settings.get('Vehicles', {}).values()))
    record('settings_fingerprint',
           scene['simulator']['settings_sha256'] == sha256(package / 'settings.json'))
    record('static_scene_manifest',
           scene.get('sim_mode') == 'ComputerVision' if 'sim_mode' in scene else
           scene.get('simulator', {}).get('sim_mode') == 'ComputerVision'
           and scene.get('simulator', {}).get('physics_enabled') is False
           and scene.get('physics_enabled_on_spawned_objects') is False
           and len(scene.get('static_objects', [])) >= 2)

    if not capture_root.is_dir() or capture_root.is_symlink():
        raise AuditError('RGB-D archive root is missing or unsafe')
    packet_dirs = sorted(p for p in capture_root.iterdir() if p.is_dir())
    actual_ids = [p.name for p in packet_dirs]
    expected_ids = [item[0] for item in PACKET_CASES]
    record('expected_packet_set', actual_ids == expected_ids,
           {'expected': expected_ids, 'actual': actual_ids})
    indexed_cases = {item.get('capture_id'): item.get('case') for item in index.get('captures', [])}
    expected_cases = dict(PACKET_CASES)
    record('case_index', indexed_cases == expected_cases,
           {'expected': expected_cases, 'actual': indexed_cases})

    capture_set_id = acquisition.get('capture_set_id')
    scene_hash = sha256(package / 'scene_manifest.json')
    record('scene_and_capture_fingerprints',
           index.get('scene_manifest_sha256') == scene_hash
           and scene.get('capture_set_id') == capture_set_id
           and index.get('capture_set_id') == capture_set_id
           and scene_hash == acquisition.get('scene_manifest_sha256'))
    runner_path = package / 'tools/static_cv_capture.py'
    record('runner_source_fingerprint',
           runner_path.is_file()
           and sha256(runner_path) == acquisition.get('source_sha256', {}).get('runner'))
    record('owned_renderer_cleanup_recorded',
           acquisition.get('owned_process_stopped') is True
           and acquisition.get('port') == settings.get('ApiServerPort'))
    record('archive_integrity_recorded',
           acquisition.get('archive_integrity', {}).get('integrity_pass') is True
           and acquisition.get('archive_integrity', {}).get('verified_packets') == len(expected_ids))

    previous = {}
    all_packet_hashes = []
    depth_fractions = {}
    fixture_baseline = None
    motion_positions = {}
    motion_orientations = {}
    camera_config_hashes = None
    for capture_id, expected_case in PACKET_CASES:
        packet_dir = capture_root / capture_id
        packet = read_json(packet_dir / 'packet.json')
        record(f'{capture_id}_case_and_provenance',
               packet.get('capture_id') == capture_id
               and packet.get('acquisition_case') == expected_case
               and packet.get('capture_provenance', {}).get('capture_set_id') == capture_set_id
               and packet.get('capture_provenance', {}).get('scene_manifest_sha256') == scene_hash
               and packet.get('capture_provenance', {}).get('sim_mode') == 'ComputerVision')
        record(f'{capture_id}_fleet',
               tuple(sorted(packet.get('vehicles', {}))) == VEHICLES
               and tuple(packet.get('expected_vehicles', [])) == VEHICLES)

        fixture_evidence = packet.get('static_fixture_readbacks', {})
        stable_fixtures = (fixture_evidence.get('exactly_unchanged') is True
                           and fixture_evidence.get('before') == fixture_evidence.get('after'))
        if fixture_baseline is None:
            fixture_baseline = fixture_evidence.get('before')
        stable_fixtures = stable_fixtures and fixture_evidence.get('before') == fixture_baseline
        record(f'{capture_id}_static_fixture_transforms', stable_fixtures,
               {'fixture_count': len(fixture_evidence.get('before', {}))})

        stamps = []
        capture_config_hashes = {}
        for name in VEHICLES:
            item = packet['vehicles'][name]
            times = item.get('timestamps_ns', {})
            good_times = set(times) == set(STREAMS) and all(type(times[k]) is int and times[k] > 0 for k in STREAMS)
            if good_times:
                for stream in STREAMS:
                    key = (name, stream)
                    if key in previous and times[stream] <= previous[key]:
                        good_times = False
                    previous[key] = times[stream]
                    stamps.append(times[stream])
            record(f'{capture_id}_{name}_strict_timestamps', good_times,
                   {'timestamps_ns': times})
            calibration = packet.get('calibration', {}).get(name)
            if not isinstance(calibration, dict):
                raise AuditError(f'{capture_id}: missing camera calibration record for {name}')
            capture_config_hashes[name] = canonical_sha256(calibration)
            state = item.get('state', {})
            position = state.get('position_local_ned_m')
            orientation = state.get('orientation_xyzw')
            if not isinstance(position, list) or len(position) != 3 or not all(math.isfinite(float(x)) for x in position):
                raise AuditError(f'{capture_id}: invalid local pose for {name}')
            if not isinstance(orientation, list) or len(orientation) != 4 or not all(math.isfinite(float(x)) for x in orientation):
                raise AuditError(f'{capture_id}: invalid orientation for {name}')
            motion_positions.setdefault(name, []).append([float(x) for x in position])
            motion_orientations.setdefault(name, []).append([float(x) for x in orientation])

            files = item.get('files', {})
            if set(files) != {'rgb.png', 'depth.npy', 'valid_mask.npy'}:
                raise AuditError(f'{capture_id}: wrong RGB-D file set for {name}')
            vehicle_dir = packet_dir / name
            with Image.open(vehicle_dir / 'rgb.png') as image:
                rgb_valid = image.mode == 'RGB' and image.size == (640, 360)
            depth = np.load(vehicle_dir / 'depth.npy', allow_pickle=False)
            mask = np.load(vehicle_dir / 'valid_mask.npy', allow_pickle=False)
            depth_valid = (depth.shape == (360, 640) and depth.dtype == np.float32
                           and mask.shape == (360, 640) and mask.dtype == np.bool_)
            if not rgb_valid or not depth_valid:
                raise AuditError(f'{capture_id}: invalid RGB/depth dimensions or dtypes for {name}')
            config = packet.get('config', {})
            expected_mask = (np.isfinite(depth) & (depth > 0)
                             & (depth >= float(config['depth_min_m']))
                             & (depth < float(config['depth_max_m'])))
            fraction = float(mask.mean())
            valid_depth = (fraction > 0 and np.array_equal(expected_mask, mask)
                           and fraction == item.get('valid_depth_fraction'))
            record(f'{capture_id}_{name}_depth_mask', valid_depth,
                   {'valid_depth_fraction': fraction, 'rgb_size': [640, 360],
                    'depth_dtype': str(depth.dtype), 'depth_shape': list(depth.shape)})
            depth_fractions[f'{capture_id}/{name}'] = fraction

            for filename, file_record in files.items():
                path = vehicle_dir / filename
                expected_rel = f'{name}/{filename}'
                if (file_record.get('path') != expected_rel or path.is_symlink()
                        or not path.is_file() or path.stat().st_size != file_record.get('bytes')
                        or sha256(path) != file_record.get('sha256')):
                    raise AuditError(f'{capture_id}: RGB-D file hash/path mismatch: {name}/{filename}')
                all_packet_hashes.append(f'{capture_id}/{expected_rel}')

        actual_spread = max(stamps) - min(stamps)
        record(f'{capture_id}_fleet_timestamp_spread',
               actual_spread == packet.get('timestamp_spread_ns')
               and actual_spread <= int(packet['config']['max_timestamp_spread_ns']),
               {'spread_ns': actual_spread})
        if camera_config_hashes is None:
            camera_config_hashes = capture_config_hashes
        else:
            record(f'{capture_id}_camera_configuration_stable',
                   capture_config_hashes == camera_config_hashes)

    record('camera_configuration_fingerprints',
           index.get('camera_configuration_sha256_by_vehicle') == camera_config_hashes,
           {'sha256_by_vehicle': camera_config_hashes})

    translation = index.get('motion_pair_camera_only_translation', {})
    delta = translation.get('delta_ned_m')
    moved_ok = isinstance(delta, list) and len(delta) == 3
    if moved_ok:
        for name in VEHICLES:
            before = motion_positions[name][1]
            after = motion_positions[name][2]
            actual_delta = [after[i] - before[i] for i in range(3)]
            moved_ok = moved_ok and all(abs(actual_delta[i] - float(delta[i])) <= 1e-3 for i in range(3))
            moved_ok = moved_ok and all(abs(motion_orientations[name][1][i]
                                            - motion_orientations[name][2][i]) <= 1e-3
                                        for i in range(4))
    record('motion_pair_camera_only_pose_delta', moved_ok,
           {'requested_delta_ned_m': delta,
            'observed_local_pose_delta_by_vehicle': {
                name: [motion_positions[name][2][i] - motion_positions[name][1][i] for i in range(3)]
                for name in VEHICLES}})

    qualification = pending.get('rgbd_qualification', {})
    detection = pending.get('detection_contract', {})
    pending_expected = (
        qualification.get('source') == ''
        and qualification.get('max_timestamp_spread_ns') == ''
        and qualification.get('checks') == []
        and detection.get('assertions') == []
    )
    record('independent_calibration_and_detector_remain_pending', pending_expected)

    result = {
        'schema': 'static-cv-package-qa-v1',
        'status': 'PACKAGE_QA_PASS_PENDING_INDEPENDENT_CALIBRATION',
        'capture_set_id': capture_set_id,
        'package_path': str(package),
        'packet_count': len(expected_ids),
        'rgbd_files_hash_verified': len(all_packet_hashes),
        'valid_depth_fraction_by_packet_camera': depth_fractions,
        'checks': checks,
        'physical_registration_verified': False,
        'detector_acceptance': 'pending independent annotations and frozen detector contract',
        'research_ready': False,
        'execution_enabled': False,
        'limitations': [
            'This is offline package consistency QA, not independent calibration acceptance.',
            'Fixture mesh geometry/scale, camera intrinsics, plane/edge/motion tolerances, and detector performance require independent reference data and review.',
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                           encoding='utf-8')
    if package in report_path.parents:
        refresh_checksums(package)
        result['checksum_inventory_updated_after_report'] = True
        report_path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                               encoding='utf-8')
        # Refresh once more because the report now includes the final flag.
        refresh_checksums(package)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.package, args.report)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (AuditError, OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        result = {'schema': 'static-cv-package-qa-v1', 'status': 'PACKAGE_QA_FAILED',
                  'error': f'{type(exc).__name__}: {exc}',
                  'physical_registration_verified': False,
                  'research_ready': False, 'execution_enabled': False}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
