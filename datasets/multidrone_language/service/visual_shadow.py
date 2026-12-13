"""Fail-closed, replayable RGB-D visual shadow processing.

This module writes diagnostics only. It has no AirSim client, planner, reference,
arming, or vehicle-control interface. Its first detector is deliberately narrow:
a high-contrast green static marker, not a general object detector.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

from rgbd import RGBDError, sha256, write_json
from visual_tasks import VisualTaskError, ground

SHADOW_SCHEMA = 'visual-shadow-record-v1'
DETECTOR_ID = 'green-marker-components'
DETECTOR_VERSION = '0.1.0'
LABELS_VERSION = 'static-marker-labels-v1'


def _canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                       allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


class GreenStaticMarkerDetector:
    """Dependency-light color fiducial baseline; not a learned/general detector.

    It finds connected components of a saturated green target and reports the
    component's fill ratio as a heuristic score, not a calibrated probability.
    A single image cannot establish that a detected target is physically static.
    """
    def __init__(self, *, min_component_pixels=128, green_min=160,
                 red_blue_max=110, channel_margin=60):
        values = (min_component_pixels, green_min, red_blue_max, channel_margin)
        if any(type(v) is not int for v in values):
            raise ValueError('detector thresholds must be integers')
        if min_component_pixels < 1 or not (1 <= green_min <= 255) or not (0 <= red_blue_max < green_min) or not (1 <= channel_margin <= 255):
            raise ValueError('detector thresholds out of range')
        self.config = {
            'min_component_pixels': min_component_pixels,
            'green_min': green_min,
            'red_blue_max': red_blue_max,
            'channel_margin': channel_margin,
            'connectivity': 4,
            'score': 'component_pixels_over_bbox_area_heuristic_not_probability',
        }

    @staticmethod
    def _components(mask):
        """Run-length connected components, 4-connected, without OpenCV/SciPy."""
        parent = []
        previous = []
        runs = []

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for y, row in enumerate(mask):
            edges = np.flatnonzero(np.diff(np.r_[False, row, False].astype(np.int8)))
            current = []
            j = 0
            for x0, x1 in zip(edges[::2].tolist(), edges[1::2].tolist()):
                label = len(parent)
                parent.append(label)
                while j < len(previous) and previous[j][1] <= x0:
                    j += 1
                k = j
                while k < len(previous) and previous[k][0] < x1:
                    # Half-open intervals overlap => 4-connected vertical neighbor.
                    if previous[k][1] > x0:
                        union(label, previous[k][2])
                    k += 1
                current.append((x0, x1, label))
                runs.append((y, x0, x1, label))
            previous = current

        components = {}
        for y, x0, x1, label in runs:
            root = find(label)
            entry = components.get(root)
            if entry is None:
                components[root] = [x0, y, x1, y + 1, x1 - x0]
            else:
                entry[0] = min(entry[0], x0)
                entry[1] = min(entry[1], y)
                entry[2] = max(entry[2], x1)
                entry[3] = max(entry[3], y + 1)
                entry[4] += x1 - x0
        return list(components.values())

    def detect(self, rgb, instruction):
        # `instruction` is accepted for protocol compatibility but intentionally
        # not used: this detector recognizes only the frozen green-marker label.
        del instruction
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise VisualTaskError('marker detector requires uint8 HxWx3 RGB')
        r, g, b = (rgb[:, :, i].astype(np.int16) for i in range(3))
        mask = ((g >= self.config['green_min']) &
                (r <= self.config['red_blue_max']) &
                (b <= self.config['red_blue_max']) &
                (g - r >= self.config['channel_margin']) &
                (g - b >= self.config['channel_margin']))
        detections = []
        for x0, y0, x1, y1, area in self._components(mask):
            if area < self.config['min_component_pixels']:
                continue
            fill = area / ((x1 - x0) * (y1 - y0))
            detections.append({'label': 'green_marker_component',
                               'bbox_xyxy': [int(x0), int(y0), int(x1), int(y1)],
                               'confidence': float(min(1.0, max(0.0, fill)))})
        return sorted(detections, key=lambda item: (-item['confidence'], item['bbox_xyxy']))

    def identity(self):
        source = Path(__file__).read_bytes()
        return {
            'implementation': DETECTOR_ID,
            'version': DETECTOR_VERSION,
            'implementation_sha256': hashlib.sha256(source).hexdigest(),
            'weights_sha256': None,
            'labels_version': LABELS_VERSION,
            'labels': ['green_marker_component'],
            'config': dict(self.config),
            'config_sha256': _canonical_hash(self.config),
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
        }


class ArucoStaticMarkerDetector:
    """Native OpenCV ArUco detector used only by offline shadow replay.

    The helper receives a temporary RGB image and returns decoded marker boxes.
    It has no access to packet metadata, scene manifests, target poses, or any
    control API. ``target_id`` is a public detector-contract setting, not hidden
    scene truth.
    """
    def __init__(self, binary, *, target_id=None, dictionary='DICT_6X6_1000'):
        binary = Path(binary).expanduser().resolve()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise VisualTaskError(f'native ArUco detector is not executable: {binary}')
        if dictionary != 'DICT_6X6_1000':
            raise VisualTaskError('only DICT_6X6_1000 is supported by the frozen detector')
        if target_id is not None and (type(target_id) is not int or not 0 <= target_id < 1000):
            raise VisualTaskError('target_id must be an integer in [0, 999]')
        version = subprocess.run([str(binary), '--version'], check=True,
                                 capture_output=True, text=True, timeout=5).stdout.strip()
        if not version:
            raise VisualTaskError('native ArUco detector did not report an OpenCV version')
        self.binary = binary
        self.config = {'dictionary': dictionary, 'target_id': target_id,
                       'confidence_semantics': 'decoded_marker_identity_not_probability'}
        self.opencv_version = version

    def detect(self, rgb, instruction):
        del instruction
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise VisualTaskError('ArUco detector requires uint8 HxWx3 RGB')
        with tempfile.NamedTemporaryFile(prefix='aruco-shadow-', suffix='.png') as image_file:
            Image.fromarray(rgb, mode='RGB').save(image_file.name, format='PNG', optimize=False)
            completed = subprocess.run([str(self.binary), '--input', image_file.name],
                                       check=False, capture_output=True, text=True, timeout=10)
        if completed.returncode != 0:
            message = completed.stderr.strip() or 'native ArUco detector failed'
            raise VisualTaskError(message)
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise VisualTaskError('native ArUco detector returned invalid JSON') from exc
        if payload.get('schema') != 'aruco-detection-v1' or payload.get('dictionary') != self.config['dictionary']:
            raise VisualTaskError('native ArUco detector returned an unexpected schema')
        if payload.get('image_width') != rgb.shape[1] or payload.get('image_height') != rgb.shape[0]:
            raise VisualTaskError('native ArUco detector image dimensions do not match RGB input')
        detections = []
        for item in payload.get('detections', []):
            marker_id = item.get('id')
            if type(marker_id) is not int or not 0 <= marker_id < 1000:
                raise VisualTaskError('native ArUco detector returned an invalid marker ID')
            if self.config['target_id'] is not None and marker_id != self.config['target_id']:
                continue
            box = item.get('bbox_xyxy')
            if (not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box)):
                raise VisualTaskError('native ArUco detector returned an invalid bbox')
            detections.append({'label': f'fiducial_marker_id_{marker_id}',
                               'marker_id': marker_id, 'bbox_xyxy': box,
                               'confidence': 1.0})
        return sorted(detections, key=lambda item: (item['marker_id'], item['bbox_xyxy']))

    def identity(self):
        source = Path(__file__).read_bytes()
        config = dict(self.config)
        return {
            'implementation': 'opencv-aruco-native-cli',
            'version': '1.0.0',
            'implementation_sha256': hashlib.sha256(source).hexdigest(),
            'weights_sha256': None,
            'labels_version': 'fiducial-marker-labels-v1',
            'labels': ([f"fiducial_marker_id_{self.config['target_id']}" ]
                       if self.config['target_id'] is not None else ['fiducial_marker_id_<decoded>']),
            'label_pattern': r'fiducial_marker_id_(?:0|[1-9][0-9]{0,2})',
            'config': config,
            'config_sha256': _canonical_hash(config),
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                        'opencv': self.opencv_version,
                        'binary_sha256': sha256(self.binary)},
        }


def _draw_overlay(rgb, detections):
    image = Image.fromarray(rgb, mode='RGB')
    draw = ImageDraw.Draw(image)
    for detection in detections:
        x0, y0, x1, y1 = detection['bbox_xyxy']
        label = detection.get('label') or 'object'
        score = detection['confidence']
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 64, 32), width=max(2, image.width // 640))
        draw.text((x0, max(0, y0 - 12)), f'{label} {score:.3f}', fill=(255, 64, 32))
    return image


def source_identity_from_packet(packet_data):
    """Fingerprint available capture/camera metadata without certifying it."""
    if not isinstance(packet_data, dict) or not isinstance(packet_data.get('calibration'), dict):
        raise RGBDError('verified packet calibration metadata required')
    calibration = packet_data['calibration']
    return {
        'capture_profile': packet_data.get('profile'),
        'rgbd_capture_config_sha256': _canonical_hash(packet_data.get('config')),
        'camera_configuration_snapshot_sha256_by_vehicle': {
            name: _canonical_hash(calibration[name]) for name in sorted(calibration)
        },
        'deployment_fingerprint_sha256': None,
        'deployment_binding_status': 'unbound_source_packet_has_no_deployment_manifest',
        'physical_registration_verified': False,
    }


def run_shadow(observation, detector, *, output_root, packet_manifest_sha256,
               source_identity=None, min_confidence=0.35, min_valid_fraction=0.8):
    """Process one allowlisted observation and persist no-overwrite diagnostics."""
    capture_id = observation.get('capture_id')
    if not isinstance(capture_id, str) or len(capture_id) != 8 or not capture_id.isdigit():
        raise RGBDError('invalid capture ID')
    if (not isinstance(packet_manifest_sha256, str) or len(packet_manifest_sha256) != 64 or
            any(c not in '0123456789abcdef' for c in packet_manifest_sha256)):
        raise RGBDError('invalid source packet manifest hash')
    if not callable(getattr(detector, 'identity', None)):
        raise VisualTaskError('detector must expose immutable identity metadata')
    identity = detector.identity()
    if not isinstance(identity, dict) or identity.get('implementation_sha256') is None:
        raise VisualTaskError('detector identity is incomplete')

    root = Path(output_root)
    if root.is_symlink():
        raise RGBDError('shadow output root cannot be a symlink')
    root.mkdir(parents=True, exist_ok=True)
    destination = root / capture_id
    if destination.exists() or destination.is_symlink():
        raise RGBDError('shadow output already exists; refusing overwrite')

    started = time.perf_counter_ns()
    detections = ground(observation, detector, min_confidence=min_confidence,
                        min_valid_fraction=min_valid_fraction)
    elapsed_ns = time.perf_counter_ns() - started
    pending = Path(tempfile.mkdtemp(prefix=f'.pending-{capture_id}-', dir=root))
    try:
        vehicles = {}
        artifacts = {}
        for name, item in observation['vehicles'].items():
            result = detections[name]
            all_boxes = result.get('detections', [])
            overlay_name = f'{name}.overlay.png'
            overlay_path = pending / overlay_name
            _draw_overlay(item['rgb'], all_boxes).save(overlay_path, format='PNG', optimize=False)
            artifacts[overlay_name] = {'sha256': sha256(overlay_path), 'bytes': overlay_path.stat().st_size}
            record = {
                'status': result['status'],
                'candidate_count': result.get('candidate_count', len(all_boxes)),
                'detections': all_boxes,
                'overlay': overlay_name,
                'timestamps_ns': dict(item['timestamps_ns']),
                'rgb_depth_delta_ns': int(item['timestamps_ns']['rgb']) - int(item['timestamps_ns']['depth']),
            }
            if result['status'] in ('observed', 'invalid_depth'):
                record['diagnostic_depth_valid_fraction'] = result['depth_valid_fraction']
            if result['status'] == 'observed':
                # This estimate is retained only for debugging and is explicitly
                # not a calibrated target pose or command input.
                record.update({
                    'diagnostic_depth_m': result['depth_m'],
                    'diagnostic_surface_point_world_ned_m': result['surface_point_world_ned_m'],
                    'localization_scope': 'diagnostic_only_rgbd_registration_unverified',
                })
            vehicles[name] = record

        record = {
            'schema': SHADOW_SCHEMA,
            'mode': 'shadow_only',
            'execution_enabled': False,
            'control_output': None,
            'reference_candidates': None,
            'capture_id': capture_id,
            'source_packet_manifest_sha256': packet_manifest_sha256,
            'source_identity': source_identity or {
                'deployment_fingerprint_sha256': None,
                'deployment_binding_status': 'unbound_source_identity_not_supplied',
                'physical_registration_verified': False,
            },
            'instruction': observation['instruction'],
            'detector': identity,
            'thresholds': {'min_confidence': min_confidence,
                           'min_valid_fraction': min_valid_fraction},
            'rgbd_registration_verified': False,
            'research_ready': False,
            'vehicles': vehicles,
            'artifacts': artifacts,
            'processing_elapsed_ms': elapsed_ns / 1_000_000,
            'scope': 'visual shadow diagnostics only; no control or calibrated localization claim',
        }
        temporary_record = pending / '.record.json.tmp'
        write_json(temporary_record, record)
        os.replace(temporary_record, pending / 'record.json')
        # destination was checked before work; refuse races rather than merging.
        if destination.exists() or destination.is_symlink():
            raise RGBDError('shadow output appeared concurrently; refusing overwrite')
        pending.rename(destination)
        return record
    except Exception:
        # Remove only the uniquely created, private pending directory.
        for path in pending.iterdir():
            if path.is_dir() and not path.is_symlink():
                import shutil
                shutil.rmtree(path)
            else:
                path.unlink()
        pending.rmdir()
        raise
