"""Opt-in, serial, fail-closed RGB-D acquisition. No simulator lifecycle calls.

DepthPlanar is optical-axis depth in metres. Matching camera names/settings are
NOT a registration certificate. Calibration and research acceptance stay gated.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

import cosysairsim as airsim
import numpy as np
from PIL import Image

from rgbd_contract import PROFILE, validate_config
SCHEMA = 'rgbd-packet-v1'
CAPTURE_PROVENANCE_SCHEMA = 'rgbd-static-capture-provenance-v1'
# optical (right, down, forward) -> AirSim camera (forward, right, down)
OPTICAL_TO_FRD = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])

class RGBDError(RuntimeError):
    pass


def validate_capture_provenance(value):
    """Validate an explicit static ComputerVision capture declaration.

    This is operator-supplied provenance, not simulator attestation. It is
    persisted into every packet so offline tools cannot mistake historical
    untagged transport probes for a dedicated static calibration run.
    """
    keys = {'schema', 'capture_set_id', 'sim_mode', 'scene_id',
            'scene_manifest_sha256', 'deployment_id', 'static_scene_asserted',
            'vehicle_physics_enabled'}
    if not isinstance(value, dict) or set(value) != keys:
        raise RGBDError('complete static ComputerVision capture provenance required')
    if value['schema'] != CAPTURE_PROVENANCE_SCHEMA:
        raise RGBDError('wrong capture provenance schema')
    for key in ('capture_set_id', 'scene_id', 'deployment_id'):
        if not isinstance(value[key], str) or not value[key].strip():
            raise RGBDError(f'{key} must be non-empty text')
    if value['sim_mode'] != 'ComputerVision':
        raise RGBDError('static visual capture requires ComputerVision mode')
    if value['static_scene_asserted'] is not True or value['vehicle_physics_enabled'] is not False:
        raise RGBDError('static scene and disabled vehicle physics must be explicitly asserted')
    digest = value['scene_manifest_sha256']
    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise RGBDError('scene manifest SHA-256 required')
    return dict(value)


def vector(v):
    result = [float(v.x_val), float(v.y_val), float(v.z_val)]
    if not all(math.isfinite(x) for x in result):
        raise RGBDError('nonfinite position/velocity')
    return result


def quaternion(q):
    a = np.array([q.x_val, q.y_val, q.z_val, q.w_val], dtype=float)
    if not np.isfinite(a).all() or not np.isclose(np.linalg.norm(a), 1., atol=1e-4):
        raise RGBDError('invalid quaternion')
    return a.tolist()


def rotation(q):
    x, y, z, w = quaternion(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def stamp(value):
    if type(value) is not int or value <= 0:
        raise RGBDError('missing/nonpositive source timestamp')
    return value


def camera_pose(response):
    return {'position_local_ned_m': vector(response.camera_position),
            'orientation_xyzw': quaternion(response.camera_orientation)}


def write_json(path, data):
    with Path(path).open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class RGBDCapture:
    """One paused fleet cycle; no fallback, retry, teleport or flight commands."""
    def __init__(self, client, names, origins, config, *, size=(1920, 1080), overview=True, capture_provenance=None):
        if (not 1 <= len(names) <= 10 or len(set(names)) != len(names)
                or any(not re.fullmatch(r'Drone[1-9][0-9]*', n) for n in names)
                or set(names) != set(origins)):
            raise ValueError('invalid RGB-D fleet/origins')
        if len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
            raise ValueError('invalid RGB-D resolution')
        self.client, self.names, self.origins = client, list(names), origins
        self.config, self.size, self.overview = validate_config(config), tuple(size), overview
        self.capture_provenance = (validate_capture_provenance(capture_provenance)
                                   if capture_provenance is not None else None)
        self.sequence, self.previous = 0, {}
        self.attempts = self.failures = 0
        self.calibration = {}

    def preflight(self):
        if self.client.simIsPause() is not True:
            raise RGBDError('RGB-D requires an already paused simulator')
        w, h = self.size
        for name in self.names:
            info = self.client.simGetCameraInfo('0', vehicle_name=name)
            fov = float(info.fov)
            distortion = list(self.client.simGetDistortionParams('0', vehicle_name=name))
            projection = np.asarray(info.proj_mat.matrix, dtype=float)
            if not 0 < fov < 180 or len(distortion) != 5 or not np.isfinite(distortion).all():
                raise RGBDError('invalid camera FOV/distortion metadata')
            if projection.shape != (4, 4) or not np.isfinite(projection).all():
                raise RGBDError('invalid camera projection metadata')
            focal = w / (2 * math.tan(math.radians(fov)/2))
            origin = np.asarray(self.origins[name], dtype=float)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise RGBDError('invalid vehicle home transform')
            self.calibration[name] = {
                'camera_name': '0', 'resolution_wh': [w, h], 'horizontal_fov_deg': fov,
                'intrinsics_nominal': [[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]],
                'intrinsics_status': 'analytic_from_fov_unverified',
                'projection_matrix_raw': projection.tolist(), 'distortion_k1_k2_k3_p1_p2': distortion,
                'vehicle_home_world_ned_m': origin.tolist(),
                'local_to_world_rotation': np.eye(3).tolist(),
                'optical_to_camera_frd': OPTICAL_TO_FRD.tolist(),
                'pose_frame': 'vehicle-local NED; world = local + home; body/camera FRD',
                'registration_status': 'unverified_requires_plane_edge_motion_tests'}
        return self.calibration

    def collect(self, states, *, state_read_wall_ns=None):
        self.attempts += 1
        try:
            return self._collect(states, state_read_wall_ns=state_read_wall_ns)
        except Exception:
            self.failures += 1
            raise

    def _collect(self, states, *, state_read_wall_ns=None):
        if set(states) != set(self.names) or set(self.calibration) != set(self.names):
            raise RGBDError('incomplete state fleet or missing camera preflight')
        if self.client.simIsPause() is not True:
            raise RGBDError('simulator is not paused')
        wall_start = time.time_ns()
        packet = {'schema': SCHEMA, 'capture_id': f'{self.sequence:08d}',
                  'profile': PROFILE, 'config': self.config, 'vehicles': {}, 'expected_vehicles': list(self.names),
                  'capture_wall_start_ns': wall_start, 'calibration': self.calibration,
                  'depth_semantics': 'optical_axis', 'depth_unit': 'metre',
                  'registration_verified': False}
        if self.capture_provenance is not None:
            packet['capture_provenance'] = dict(self.capture_provenance)
        groups, timestamps, next_previous = [], [], {}
        for name in self.names:
            requests = [airsim.ImageRequest('0', airsim.ImageType.Scene, False, False),
                        airsim.ImageRequest('0', airsim.ImageType.DepthPlanar, True, False)]
            extra = self.overview and name == 'Drone1'
            if extra:
                requests.append(airsim.ImageRequest('overview', airsim.ImageType.Scene, False, False))
            before = time.monotonic()
            rpc_wall = time.time_ns()
            responses = self.client.simGetImages(requests, vehicle_name=name)
            after = time.monotonic()
            if len(responses) != len(requests):
                raise RGBDError(f'{name}: missing RGB/depth/overview response')
            for r, request in zip(responses, requests):
                if (getattr(r, 'camera_name', None) != request.camera_name or r.message
                        or r.image_type != request.image_type or r.pixels_as_float != request.pixels_as_float
                        or r.compress or type(r.width) is not int or type(r.height) is not int or r.width <= 0 or r.height <= 0):
                    raise RGBDError(f'{name}: wrong camera/type/format metadata')
            rgb, depth = responses[:2]
            w, h = self.size
            if (rgb.width, rgb.height) != self.size or (depth.width, depth.height) != self.size:
                raise RGBDError(f'{name}: RGB-D dimensions do not match configured resolution')
            pixels = np.frombuffer(bytes(rgb.image_data_uint8), dtype=np.uint8)
            numeric = np.asarray(depth.image_data_float, dtype=np.float32)
            if pixels.size != w*h*3 or numeric.ndim != 1 or numeric.size != w*h:
                raise RGBDError(f'{name}: truncated RGB or numeric depth payload')
            numeric = numeric.reshape(h, w)
            valid = np.isfinite(numeric) & (numeric > 0) & (numeric >= self.config['depth_min_m']) & (numeric < self.config['depth_max_m'])
            if not valid.any():
                raise RGBDError(f'{name}: depth has no valid returns')
            state = states[name]
            times = {'rgb': stamp(rgb.time_stamp), 'depth': stamp(depth.time_stamp), 'state': stamp(state.timestamp)}
            for stream, ts in times.items():
                key = (name, stream)
                if key in self.previous and ts <= self.previous[key]:
                    raise RGBDError(f'{name}: stale/non-increasing {stream} timestamp')
                next_previous[key] = ts
            timestamps.extend(times.values())
            k = state.kinematics_estimated
            body_r, camera_r = rotation(k.orientation), rotation(rgb.camera_orientation)
            camera_to_body = np.eye(4)
            camera_to_body[:3, :3] = body_r.T @ camera_r @ OPTICAL_TO_FRD
            camera_to_body[:3, 3] = body_r.T @ (np.array(vector(rgb.camera_position))-np.array(vector(k.position)))
            packet['vehicles'][name] = {
                'timestamps_ns': times, 'state_read_wall_ns': (state_read_wall_ns or {}).get(name),
                'image_rpc_wall_start_ns': rpc_wall, 'image_rpc_wall_end_ns': time.time_ns(),
                'image_rpc_elapsed_s': after-before, 'timestamp_spread_ns': max(times.values())-min(times.values()),
                'rgb_camera_pose': camera_pose(rgb), 'depth_camera_pose': camera_pose(depth),
                'camera_optical_to_body_frd': camera_to_body.tolist(),
                'state': {'position_local_ned_m': vector(k.position), 'velocity_ned_mps': vector(k.linear_velocity),
                          'orientation_xyzw': quaternion(k.orientation)},
                'valid_depth_fraction': float(valid.mean()),
                'rgb': pixels.reshape(h, w, 3), 'depth': numeric, 'valid_mask': valid}
            channels = [(name, '0')] + ([('overview', 'overview')] if extra else [])
            video = [rgb] + ([responses[2]] if extra else [])
            groups.append((name, channels, video, after, after-before))
        spread = max(timestamps)-min(timestamps)
        if spread > self.config['max_timestamp_spread_ns']:
            raise RGBDError(f'fleet RGB/depth/state timestamp spread {spread} exceeds configured limit')
        if self.client.simIsPause() is not True:
            raise RGBDError('simulator resumed during capture')
        packet.update(timestamp_spread_ns=spread, capture_wall_end_ns=time.time_ns())
        self.previous = next_previous
        self.sequence += 1
        return packet, groups


class RGBDArchive:
    """Each complete directory is the atomic index entry; .pending is never read."""
    def __init__(self, episode):
        self.root = Path(episode)/'policy'/'rgbd'
        self.root.mkdir(parents=True, exist_ok=False)
        self.count = self.bytes = 0
        self.first_stamp = self.last_stamp = None
        self.started = time.monotonic()
        self.max_spread = 0

    def append(self, packet):
        capture_id = packet['capture_id']
        if not re.fullmatch(r'[0-9]{8}', capture_id):
            raise RGBDError('invalid capture ID')
        target = self.root/capture_id
        if target.exists():
            raise RGBDError('duplicate capture ID')
        pending = self.root/f'.pending-{capture_id}-{uuid.uuid4().hex}'
        pending.mkdir()
        metadata = {k: v for k, v in packet.items() if k != 'vehicles'}
        metadata['vehicles'] = {}
        for name, data in packet['vehicles'].items():
            if not re.fullmatch(r'Drone[1-9][0-9]*', name):
                raise RGBDError('invalid vehicle name')
            folder = pending/name
            folder.mkdir()
            Image.fromarray(data['rgb']).save(folder/'rgb.png')
            np.save(folder/'depth.npy', data['depth'], allow_pickle=False)
            np.save(folder/'valid_mask.npy', data['valid_mask'], allow_pickle=False)
            entry = {k: v for k, v in data.items() if k not in ('rgb', 'depth', 'valid_mask')}
            entry['files'] = {}
            for filename in ('rgb.png', 'depth.npy', 'valid_mask.npy'):
                path = folder/filename
                with path.open('rb') as f:
                    os.fsync(f.fileno())
                entry['files'][filename] = {'path': f'{name}/{filename}', 'sha256': sha256(path), 'bytes': path.stat().st_size}
            metadata['vehicles'][name] = entry
        write_json(pending/'packet.json', metadata)
        # A failed write leaves a visible .pending directory, never a valid packet.
        for directory in [*(p for p in pending.iterdir() if p.is_dir()), pending]:
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        pending.rename(target)
        fd = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        self.count += 1
        self.bytes += sum(p.stat().st_size for p in target.rglob('*') if p.is_file())
        ts = max(v['timestamps_ns']['state'] for v in packet['vehicles'].values())
        self.first_stamp = ts if self.first_stamp is None else self.first_stamp
        self.last_stamp = ts
        self.max_spread = max(self.max_spread, packet['timestamp_spread_ns'])

    def report(self):
        duration = (self.last_stamp-self.first_stamp)/1e9 if self.count > 1 else 0
        wall = time.monotonic()-self.started
        return {'profile': PROFILE, 'complete_packets': self.count,
                'incomplete_packets': len(list(self.root.glob('.pending-*'))), 'storage_bytes': self.bytes,
                'simulation_elapsed_s': duration, 'measured_simulation_hz': (self.count-1)/duration if duration > 0 else None,
                'wall_elapsed_s': wall, 'wall_packets_per_s': self.count/wall if wall > 0 else None,
                'max_timestamp_spread_ns': self.max_spread,
                'registration_status': 'unverified_requires_plane_edge_motion_tests', 'research_ready': False}
