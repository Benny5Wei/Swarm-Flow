"""RGB-only visual observations. No depth, simulator client, or control API.

Only onboard image bytes and whitelisted capture metadata cross this boundary.
Camera poses are provenance, never supplied to the detector or used to infer 3D.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

PROFILE = 'swarmflow_rgb_visual_v1'


class VisualRGBError(ValueError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


class ArucoStaticMarkerDetector:
    """Native OpenCV ArUco detector for RGB-only collection and replay.

    The helper receives a temporary RGB image and returns decoded marker boxes.
    It has no access to packet metadata, scene manifests, target poses, or any
    control API. ``target_id`` is a public detector-contract setting, not hidden
    scene truth.
    """
    def __init__(self, binary, *, target_id=None, dictionary='DICT_6X6_1000'):
        binary = Path(binary).expanduser().resolve()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise VisualRGBError(f'native ArUco detector is not executable: {binary}')
        if dictionary != 'DICT_6X6_1000':
            raise VisualRGBError('only DICT_6X6_1000 is supported by the frozen detector')
        if target_id is not None and (type(target_id) is not int or not 0 <= target_id < 1000):
            raise VisualRGBError('target_id must be an integer in [0, 999]')
        version = subprocess.run([str(binary), '--version'], check=True,
                                 capture_output=True, text=True, timeout=5).stdout.strip()
        if not version:
            raise VisualRGBError('native ArUco detector did not report an OpenCV version')
        self.binary = binary
        self.config = {'dictionary': dictionary, 'target_id': target_id,
                       'confidence_semantics': 'decoded_marker_identity_not_probability'}
        self.opencv_version = version

    def detect(self, rgb, instruction):
        del instruction
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise VisualRGBError('ArUco detector requires uint8 HxWx3 RGB')
        with tempfile.NamedTemporaryFile(prefix='aruco-shadow-', suffix='.png') as image_file:
            Image.fromarray(rgb, mode='RGB').save(image_file.name, format='PNG', optimize=False)
            completed = subprocess.run([str(self.binary), '--input', image_file.name],
                                       check=False, capture_output=True, text=True, timeout=10)
        if completed.returncode != 0:
            message = completed.stderr.strip() or 'native ArUco detector failed'
            raise VisualRGBError(message)
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise VisualRGBError('native ArUco detector returned invalid JSON') from exc
        if payload.get('schema') != 'aruco-detection-v1' or payload.get('dictionary') != self.config['dictionary']:
            raise VisualRGBError('native ArUco detector returned an unexpected schema')
        if payload.get('image_width') != rgb.shape[1] or payload.get('image_height') != rgb.shape[0]:
            raise VisualRGBError('native ArUco detector image dimensions do not match RGB input')
        detections = []
        for item in payload.get('detections', []):
            marker_id = item.get('id')
            if type(marker_id) is not int or not 0 <= marker_id < 1000:
                raise VisualRGBError('native ArUco detector returned an invalid marker ID')
            if self.config['target_id'] is not None and marker_id != self.config['target_id']:
                continue
            box = item.get('bbox_xyxy')
            if (not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box)):
                raise VisualRGBError('native ArUco detector returned an invalid bbox')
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



def validate_frames(frames, names, *, expected_size=(1920, 1080)):
    """Copy only an exact allowlist, rejecting overview/truth/unknown fields."""
    if not isinstance(frames, dict) or set(frames) != set(names) or not names:
        raise VisualRGBError('RGB packet must contain the complete onboard fleet, never overview')
    result = {}
    keys = {'rgb_bytes', 'width', 'height', 'timestamp_ns', 'state_timestamp_ns',
            'camera_name', 'camera_position', 'camera_orientation'}
    for name, frame in frames.items():
        if not re.fullmatch(r'Drone[1-9][0-9]*', name) or set(frame) != keys:
            raise VisualRGBError('unexpected RGB frame fields or vehicle')
        if (type(frame['width']) is not int or type(frame['height']) is not int or
                (frame['width'], frame['height']) != expected_size or frame['camera_name'] != '0'):
            raise VisualRGBError('RGB camera/dimensions do not match frozen configuration')
        for key in ('timestamp_ns', 'state_timestamp_ns'):
            if type(frame[key]) is not int or frame[key] <= 0:
                raise VisualRGBError('invalid RGB/state timestamp')
        for key, size in (('camera_position', 3), ('camera_orientation', 4)):
            value = frame[key]
            if (not isinstance(value, (list, tuple)) or len(value) != size or
                    any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value)):
                raise VisualRGBError('invalid camera pose metadata')
        data = frame['rgb_bytes']
        if not isinstance(data, bytes) or len(data) != frame['width'] * frame['height'] * 3:
            raise VisualRGBError('invalid packed RGB bytes')
        result[name] = {**frame, 'camera_position': list(frame['camera_position']),
                        'camera_orientation': list(frame['camera_orientation'])}
    return result


def save_packet(root, capture_id, frames, binding):
    directory = Path(root) / capture_id
    directory.mkdir(parents=True, exist_ok=False)
    vehicles = {}
    for name, frame in frames.items():
        image = Image.frombytes('RGB', (frame['width'], frame['height']), frame['rgb_bytes'])
        path = directory / name / 'rgb.png'
        path.parent.mkdir()
        image.save(path, compress_level=1)
        vehicles[name] = {k: v for k, v in frame.items() if k != 'rgb_bytes'}
        vehicles[name].update(rgb_path=f'{name}/rgb.png', rgb_sha256=sha256(path),
                              packed_rgb_sha256=hashlib.sha256(frame['rgb_bytes']).hexdigest())
    timestamps = [f['timestamp_ns'] for f in frames.values()]
    packet = {'schema': 'onboard-rgb-packet-v1', 'profile': PROFILE, 'capture_id': capture_id,
              'vehicles': vehicles, 'source_identity': binding,
              'image_timestamp_spread_ns': max(timestamps) - min(timestamps),
              'max_image_state_delta_ns': max(abs(f['timestamp_ns'] - f['state_timestamp_ns']) for f in frames.values()),
              'synchronization_certified': False}
    write_json(directory / 'packet.json', packet)
    return directory


def process_packet(path, detector, config, output_root, *, expected_size=(1920, 1080)):
    """Detector sees RGB and public text ONLY; no metric/world localization."""
    path = Path(path)
    packet = json.loads((path / 'packet.json').read_text())
    if packet.get('schema') != 'onboard-rgb-packet-v1' or packet.get('capture_id') != path.name:
        raise VisualRGBError('invalid RGB packet identity')
    output = Path(output_root) / path.name
    output.mkdir(parents=True, exist_ok=False)
    vehicles = {}
    for name, item in packet['vehicles'].items():
        if not re.fullmatch(r'Drone[1-9][0-9]*', name) or item['rgb_path'] != f'{name}/rgb.png':
            raise VisualRGBError('unexpected RGB image path')
        image_path = path / item['rgb_path']
        if image_path.is_symlink() or sha256(image_path) != item['rgb_sha256']:
            raise VisualRGBError('RGB hash mismatch')
        with Image.open(image_path) as image:
            if image.mode != 'RGB' or image.size != expected_size:
                raise VisualRGBError('RGB image dimensions/mode mismatch')
            rgb = np.array(image)
        detections = detector.detect(rgb, config['instruction'])
        accepted = []
        for detection in detections:
            box, score = detection.get('bbox_xyxy'), detection.get('confidence')
            if (not isinstance(box, list) or len(box) != 4 or
                    any(type(x) is not int for x in box) or
                    not (0 <= box[0] < box[2] <= rgb.shape[1] and 0 <= box[1] < box[3] <= rgb.shape[0]) or
                    isinstance(score, bool) or not isinstance(score, (int, float)) or
                    not math.isfinite(score) or not 0 <= score <= 1 or
                    detection.get('label') != f"fiducial_marker_id_{config['target_id']}" or
                    detection.get('marker_id', config['target_id']) != config['target_id']):
                raise VisualRGBError('invalid target detection')
            if score >= config['min_confidence']:
                accepted.append({'label': detection['label'], 'marker_id': config['target_id'],
                                 'bbox_xyxy': list(box), 'confidence': score,
                                 'center_xy_pixels': [(box[0]+box[2])/2, (box[1]+box[3])/2]})
        status = 'detected' if len(accepted) == 1 else ('not_found' if not accepted else 'ambiguous')
        overlay = output / f'{name}.overlay.png'
        _draw_overlay(rgb, accepted).save(overlay, compress_level=1)
        vehicles[name] = {'status': status, 'timestamp_ns': item['timestamp_ns'],
                          'detections': accepted, 'overlay_sha256': sha256(overlay)}
    record = {'schema': 'visual-rgb-record-v1', 'capture_id': path.name,
              'observation_modality': 'RGB', 'vehicles': vehicles, 'detector': detector.identity(),
              'packet_manifest_sha256': sha256(path / 'packet.json'),
              'source_identity': packet['source_identity'], 'control_output': None,
              'metric_localization_available': False, 'task_success': None}
    write_json(output / 'record.json', record)
    return record


def audit_rgb_artifacts(episode):
    """Narrow image-retention exception, not research/semantic acceptance.

    Every retained image must be an indexed onboard RGB or derived overlay,
    with matching dimensions and hashes. Extra images and symlinks fail closed.
    """
    root = Path(episode)
    allowed, errors = set(), []
    try:
        session = json.loads((root / 'config/visual/session.json').read_text())
        if session.get('observation_modality') != 'RGB':
            raise VisualRGBError('not an RGB-only visual session')
        summary = json.loads((root / 'diagnostics/visual/summary.json').read_text())
        if not summary.get('healthy') or not summary.get('closed'):
            raise VisualRGBError('visual processing incomplete/unhealthy')
        index = [json.loads(line) for line in (root / 'diagnostics/visual/index.jsonl').read_text().splitlines()]
        if (any(row['status'] not in ('processed','skipped_sampling') for row in index) or
                len(index) != summary['submitted_packets'] or
                summary['submitted_packets'] != summary['processed_packets'] + summary['skipped_sampling_packets'] or
                summary['selected_packets'] != summary['processed_packets']):
            raise VisualRGBError('inconsistent visual accounting')
        processed = [row for row in index if row['status'] == 'processed']
        ids = [row['capture_id'] for row in processed]
        if not ids or len(set(ids)) != len(ids) or len(ids) != summary['processed_packets']:
            raise VisualRGBError('inconsistent RGB record index')
        expected_names = set(session['camera_configuration_sha256_by_vehicle'])
        if not expected_names or any(not re.fullmatch(r'Drone[1-9][0-9]*', name) for name in expected_names):
            raise VisualRGBError('invalid session fleet')
        if _canonical_hash(session['detector']) != session['detector_identity_sha256']:
            raise VisualRGBError('session detector identity mismatch')
        for name, digest in session['implementation_snapshots_sha256'].items():
            if Path(name).name != name or sha256(root / 'config/visual' / name) != digest:
                raise VisualRGBError('visual source snapshot digest mismatch')
        binary_hash = session['detector'].get('runtime', {}).get('binary_sha256')
        if binary_hash and sha256(root / 'config/visual/aruco_marker_detector') != binary_hash:
            raise VisualRGBError('detector binary snapshot digest mismatch')
        task_hash = session.get('task_request_sha256')
        if task_hash is not None and (sha256(root / 'config/visual/task-request.json') != task_hash or
                                     session['runtime_binding'].get('task_request_sha256') != task_hash):
            raise VisualRGBError('frozen task request digest mismatch')
        previous_timestamps={}
        allowed_policy_files=set()
        for row in processed:
            cid = row['capture_id']
            if not re.fullmatch(r'[0-9]{8}', cid):
                raise VisualRGBError('invalid capture ID')
            rec_path = root / 'diagnostics/visual/records' / cid / 'record.json'
            if sha256(rec_path) != row['record_sha256']:
                raise VisualRGBError('visual record digest mismatch')
            record = json.loads(rec_path.read_text())
            packet_path = root / 'policy/rgb' / cid / 'packet.json'
            if sha256(packet_path) != record['packet_manifest_sha256']:
                raise VisualRGBError('RGB packet digest mismatch')
            packet = json.loads(packet_path.read_text())
            allowed_policy_files.add(packet_path.relative_to(root).as_posix())
            if set(packet) != {'schema','profile','capture_id','vehicles','source_identity',
                              'image_timestamp_spread_ns','max_image_state_delta_ns','synchronization_certified'}:
                raise VisualRGBError('unknown fields in policy RGB packet')
            if (packet['schema'] != 'onboard-rgb-packet-v1' or packet['capture_id'] != cid or
                    set(packet['vehicles']) != expected_names or set(record['vehicles']) != expected_names or
                    record['source_identity'] != packet['source_identity'] or
                    packet['source_identity'] != session['runtime_binding'] or
                    _canonical_hash(record['detector']) != session['detector_identity_sha256']):
                raise VisualRGBError('inconsistent RGB identity/fleet')
            image_stamps=[v['timestamp_ns'] for v in packet['vehicles'].values()]
            if (packet['image_timestamp_spread_ns'] != max(image_stamps)-min(image_stamps) or
                    packet['max_image_state_delta_ns'] != max(abs(v['timestamp_ns']-v['state_timestamp_ns']) for v in packet['vehicles'].values())):
                raise VisualRGBError('inconsistent timestamp spread/delta')
            for name, item in packet['vehicles'].items():
                if set(item) != {'width','height','timestamp_ns','state_timestamp_ns','camera_name',
                                 'camera_position','camera_orientation','rgb_path','rgb_sha256','packed_rgb_sha256'}:
                    raise VisualRGBError('unknown fields in policy RGB vehicle')
                allowed_policy_files.add((packet_path.parent/item['rgb_path']).relative_to(root).as_posix())
                if (type(item['timestamp_ns']) is not int or item['timestamp_ns'] <= previous_timestamps.get(name,0) or
                        type(item['state_timestamp_ns']) is not int or item['state_timestamp_ns'] <= 0 or
                        (item['width'],item['height']) != tuple(session['image_dimensions']) or item['camera_name'] != '0'):
                    raise VisualRGBError('invalid/stale RGB capture metadata')
                previous_timestamps[name]=item['timestamp_ns']
                if item['rgb_path'] != f'{name}/rgb.png':
                    raise VisualRGBError('unexpected RGB path')
                for path, expected in ((packet_path.parent / item['rgb_path'], item['rgb_sha256']),
                                       (rec_path.parent / f'{name}.overlay.png', record['vehicles'][name]['overlay_sha256'])):
                    if sha256(path) != expected:
                        raise VisualRGBError('retained image digest mismatch')
                    with Image.open(path) as image:
                        if image.mode != 'RGB' or image.size != tuple(session['image_dimensions']):
                            raise VisualRGBError('retained image mode/dimensions mismatch')
                        image.verify()
                    allowed.add(path.relative_to(root).as_posix())
        for path in (root/'policy').rglob('*'):
            if path.is_file() and path.relative_to(root).as_posix() not in allowed_policy_files:
                raise VisualRGBError('unindexed/unauthorized policy file')
        for path in root.rglob('*'):
            if path.is_symlink():
                raise VisualRGBError('symlink in RGB visual episode')
            if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'} and path.relative_to(root).as_posix() not in allowed:
                raise VisualRGBError('unindexed image in episode: ' + path.relative_to(root).as_posix())
        if (root / 'policy/rgbd').exists():
            raise VisualRGBError('depth archive is not permitted in RGB-only profile')
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    return {'schema': 'rgb-artifact-audit-v1', 'pass': not errors, 'errors': errors,
            'indexed_images': len(allowed), 'research_acceptance': False}
