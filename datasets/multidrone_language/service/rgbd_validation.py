"""Independent archive verification and causally filtered policy observations.

This verifier checks transport/storage integrity, NOT physical registration.
No metadata 'pass' flag can promote an archive into calibrated sensor evidence.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image
from rgbd import PROFILE, SCHEMA, RGBDError, sha256, stamp, validate_config


def _array(value, shape, label):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise RGBDError(f'invalid {label}')
    return a


def load_packet(path):
    """Verify immutable files before constructing any observation; no pickle."""
    path = Path(path)
    if not re.fullmatch(r'[0-9]{8}', path.name) or path.is_symlink():
        raise RGBDError('only atomically registered packet directories may be read')
    manifest = path/'packet.json'
    if manifest.is_symlink():
        raise RGBDError('symlink manifest forbidden')
    data = json.loads(manifest.read_text())
    if data.get('schema') != SCHEMA or data.get('profile') != PROFILE or data.get('capture_id') != path.name:
        raise RGBDError('wrong packet schema/profile/id')
    if data.get('depth_unit') != 'metre' or data.get('depth_semantics') != 'optical_axis':
        raise RGBDError('wrong depth unit/semantics')
    config = validate_config(data['config'])
    names = set(data['vehicles'])
    if not names or len(names) > 10 or names != set(data['calibration']) or set(data['expected_vehicles']) != names or len(data['expected_vehicles']) != len(names):
        raise RGBDError('incomplete vehicle/calibration fleet')
    all_stamps, arrays = [], {}
    for name in sorted(names):
        if not re.fullmatch(r'Drone[1-9][0-9]*', name) or (path/name).is_symlink():
            raise RGBDError('invalid vehicle path')
        item, calibration = data['vehicles'][name], data['calibration'][name]
        if calibration['camera_name'] != '0':
            raise RGBDError('wrong onboard camera')
        stamp(item['state_read_wall_ns'])
        w, h = calibration['resolution_wh']
        if any(type(x) is not int or not 1 <= x <= 8192 for x in (w,h)):
            raise RGBDError('invalid resolution')
        times = item['timestamps_ns']
        if set(times) != {'rgb', 'depth', 'state'}:
            raise RGBDError('missing source timestamp')
        times = [stamp(times[k]) for k in ('rgb','depth','state')]
        all_stamps.extend(times)
        if max(times)-min(times) != item['timestamp_spread_ns']:
            raise RGBDError('incorrect per-vehicle spread')
        for key in ('position_local_ned_m', 'velocity_ned_mps'):
            _array(item['state'][key], (3,), key)
        q = _array(item['state']['orientation_xyzw'], (4,), 'orientation')
        if not np.isclose(np.linalg.norm(q),1.,atol=1e-4):
            raise RGBDError('nonunit orientation')
        transform = _array(item['camera_optical_to_body_frd'], (4,4), 'extrinsics')
        if not np.allclose(transform[3],[0,0,0,1]) or not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-4) or not np.isclose(np.linalg.det(transform[:3,:3]),1,atol=1e-4):
            raise RGBDError('invalid rigid camera transform')
        _array(calibration['optical_to_camera_frd'], (3,3), 'optical axes')
        _array(calibration['intrinsics_nominal'], (3,3), 'intrinsics')
        _array(calibration['vehicle_home_world_ned_m'], (3,), 'home')
        _array(calibration['projection_matrix_raw'], (4,4), 'projection')
        _array(calibration['distortion_k1_k2_k3_p1_p2'], (5,), 'distortion')
        for key in ('rgb_camera_pose', 'depth_camera_pose'):
            _array(item[key]['position_local_ned_m'],(3,),key)
            _array(item[key]['orientation_xyzw'],(4,),key)
        if set(item['files']) != {'rgb.png','depth.npy','valid_mask.npy'}:
            raise RGBDError('missing RGB/depth/mask archive file')
        for filename, record in item['files'].items():
            if record['path'] != f'{name}/{filename}':
                raise RGBDError('untrusted archive path')
            file = path/name/filename
            if file.is_symlink() or file.stat().st_size != record['bytes'] or sha256(file) != record['sha256']:
                raise RGBDError('archive size/hash mismatch')
        with Image.open(path/name/'rgb.png') as im:
            if im.mode != 'RGB' or im.size != (w,h):
                raise RGBDError('RGB shape/mode mismatch')
            rgb = np.array(im)
        depth = np.load(path/name/'depth.npy', allow_pickle=False)
        valid = np.load(path/name/'valid_mask.npy', allow_pickle=False)
        if depth.shape != (h,w) or depth.dtype != np.float32 or valid.shape != (h,w) or valid.dtype != np.bool_:
            raise RGBDError('numeric depth/mask shape/dtype mismatch')
        expected = np.isfinite(depth) & (depth > 0) & (depth >= config['depth_min_m']) & (depth < config['depth_max_m'])
        if not expected.any() or not np.array_equal(expected,valid) or float(valid.mean()) != item['valid_depth_fraction']:
            raise RGBDError('invalid depth mask/valid fraction')
        arrays[name] = {'rgb':rgb, 'depth':depth, 'valid_mask':valid}
    spread = max(all_stamps)-min(all_stamps)
    if spread != data['timestamp_spread_ns'] or spread > config['max_timestamp_spread_ns']:
        raise RGBDError('invalid fleet source timestamp spread')
    return data, arrays


def verify_archive(root):
    root = Path(root)
    errors, count, previous, fleet, expected_index = [], 0, {}, None, 0
    for path in sorted(root.iterdir()):
        if path.name.startswith('.pending-'):
            errors.append(f'{path.name}: incomplete packet')
            continue
        if not path.is_dir() or not re.fullmatch(r'[0-9]{8}',path.name):
            errors.append(f'{path.name}: unexpected archive entry')
            continue
        try:
            if int(path.name) != expected_index:
                raise RGBDError('gap or out-of-order capture IDs')
            expected_index += 1
            data, _ = load_packet(path)
            if fleet is None:
                fleet = set(data['vehicles'])
            if set(data['vehicles']) != fleet:
                raise RGBDError('fleet changed between packets')
            for name, item in data['vehicles'].items():
                for stream, ts in item['timestamps_ns'].items():
                    key = (name,stream)
                    if key in previous and ts <= previous[key]:
                        raise RGBDError('non-increasing/stale source timestamps')
                    previous[key] = ts
            count += 1
        except (ValueError, OSError, KeyError, TypeError, RGBDError) as exc:
            errors.append(f'{path.name}: {exc}')
    if not count:
        errors.append('no complete valid packets')
    return {'integrity_pass':not errors, 'verified_packets':count, 'errors':errors,
            'physical_registration_verified':False, 'research_ready':False}


def policy_observation(path, *, cutoff_ns, instruction):
    """Reconstruct nested allowlist: no truth, overview, phase, teacher or future."""
    stamp(cutoff_ns)
    if not isinstance(instruction,str) or not instruction.strip():
        raise RGBDError('policy requires an instruction')
    data, arrays = load_packet(path)
    out = {'capture_id':data['capture_id'], 'instruction':instruction, 'vehicles':{}}
    for name,item in data['vehicles'].items():
        times = item['timestamps_ns']
        if any(ts > cutoff_ns for ts in times.values()):
            raise RGBDError('future observation rejected')
        cal = data['calibration'][name]
        out['vehicles'][name] = {
            **arrays[name], 'timestamps_ns':{k:times[k] for k in ('rgb','depth','state')},
            'state':{k:list(item['state'][k]) for k in ('position_local_ned_m','velocity_ned_mps','orientation_xyzw')},
            'calibration':{k:cal[k] for k in ('resolution_wh','intrinsics_nominal','intrinsics_status',
                'projection_matrix_raw','distortion_k1_k2_k3_p1_p2','vehicle_home_world_ned_m','optical_to_camera_frd')},
            'camera_optical_to_body_frd':item['camera_optical_to_body_frd'],
            'registration_verified':False}
    return out
