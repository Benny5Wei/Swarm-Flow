"""Offline-only, fail-closed analysis of declared static RGB-D vision captures.

No simulator, camera, RPC client, vehicle API, or control interface is imported.
The packet provenance is an operator declaration and is never treated as an
independent proof that the scene was static or physically calibrated.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from rgbd import CAPTURE_PROVENANCE_SCHEMA, RGBDError, sha256, write_json
from rgbd_qualification import qualify
from rgbd_validation import load_packet, verify_archive
from visual_shadow import source_identity_from_packet

MANIFEST_SCHEMA = 'visual-static-capture-set-v2'
REPORT_SCHEMA = 'visual-static-detection-report-v2'
_OLD_EVIDENCE = re.compile(r'^(?:render-probe-[0-9]+|plane-probe-[2-7])$')


class StaticCaptureError(ValueError):
    pass


def _digest(text, name):
    if not isinstance(text, str) or not re.fullmatch(r'[0-9a-f]{64}', text):
        raise StaticCaptureError(f'{name} must be lowercase SHA-256')
    return text


def _bbox(value, width, height, name):
    if not isinstance(value, list) or len(value) != 4 or any(type(v) is not int for v in value):
        raise StaticCaptureError(f'{name} must be four integer pixel coordinates')
    x0, y0, x1, y1 = value
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise StaticCaptureError(f'{name} lies outside the image')
    return value


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def _canonical_sha256(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def _identity_declares_label(identity, label):
    labels = identity.get('labels')
    if not isinstance(labels, list) or any(not isinstance(item, str) for item in labels):
        raise StaticCaptureError('detector identity must declare its labels')
    if label in labels:
        return True
    config = identity.get('config')
    if isinstance(config, dict) and type(config.get('target_id')) is int:
        return False
    pattern = identity.get('label_pattern')
    if pattern is None:
        return False
    if not isinstance(pattern, str) or len(pattern) > 256:
        raise StaticCaptureError('detector identity label_pattern is invalid')
    try:
        return re.fullmatch(pattern, label) is not None
    except re.error as exc:
        raise StaticCaptureError('detector identity label_pattern is invalid') from exc


def _validate_manifest(manifest):
    required = {'schema', 'capture_set_id', 'capture_provenance',
                'rgbd_qualification', 'detection_contract'}
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise StaticCaptureError('manifest fields are incomplete or unknown')
    if manifest['schema'] != MANIFEST_SCHEMA:
        raise StaticCaptureError('wrong static capture manifest schema')
    if not isinstance(manifest['capture_set_id'], str) or not manifest['capture_set_id'].strip():
        raise StaticCaptureError('capture_set_id is required')

    provenance = manifest['capture_provenance']
    try:
        provenance = validate_provenance(provenance)
    except (KeyError, TypeError, ValueError) as exc:
        raise StaticCaptureError(f'invalid capture provenance: {exc}') from exc
    if provenance['capture_set_id'] != manifest['capture_set_id']:
        raise StaticCaptureError('capture_set_id does not match packet provenance')

    qualification = manifest['rgbd_qualification']
    if not isinstance(qualification, dict) or set(qualification) != {
            'version', 'source', 'deployment_id', 'max_timestamp_spread_ns', 'checks'}:
        raise StaticCaptureError('complete RGB-D plane/edge/motion assertions required')
    if qualification['version'] != 'rgbd-qualification-v1':
        raise StaticCaptureError('unsupported RGB-D qualification version')
    if qualification['source'] not in ('real_calibration', 'synthetic_test'):
        raise StaticCaptureError('qualification source must be explicit')
    if not isinstance(qualification['deployment_id'], str) or not qualification['deployment_id'].strip():
        raise StaticCaptureError('qualification deployment_id is required')
    if qualification['deployment_id'] != provenance['deployment_id']:
        raise StaticCaptureError('qualification and packet deployment IDs do not match')
    if type(qualification['max_timestamp_spread_ns']) is not int or qualification['max_timestamp_spread_ns'] < 0:
        raise StaticCaptureError('qualification timestamp limit is required')
    if not isinstance(qualification['checks'], list) or not qualification['checks']:
        raise StaticCaptureError('per-vehicle calibration assertions are required')

    detection = manifest['detection_contract']
    if not isinstance(detection, dict) or set(detection) != {
            'instruction', 'min_confidence', 'min_iou', 'target_labels',
            'detector_identity_sha256', 'assertions'}:
        raise StaticCaptureError('complete static detection contract required')
    if not isinstance(detection['instruction'], str) or not detection['instruction'].strip():
        raise StaticCaptureError('public detection instruction is required')
    for key in ('min_confidence', 'min_iou'):
        value = detection[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 < value <= 1:
            raise StaticCaptureError(f'{key} must be explicitly between zero and one')
    target_labels = detection['target_labels']
    if (not isinstance(target_labels, list) or not target_labels or
            any(not isinstance(label, str) or not label.strip() for label in target_labels) or
            len(set(target_labels)) != len(target_labels)):
        raise StaticCaptureError('unique target_labels must be explicitly frozen')
    _digest(detection['detector_identity_sha256'], 'detector_identity_sha256')
    assertions = detection['assertions']
    if not isinstance(assertions, list) or not assertions:
        raise StaticCaptureError('detection assertions are required for every calibration capture')
    return qualification, detection


def validate_provenance(value):
    from rgbd import validate_capture_provenance
    if not isinstance(value, dict):
        raise StaticCaptureError('capture provenance must be an object')
    try:
        return validate_capture_provenance(value)
    except RGBDError as exc:
        raise StaticCaptureError(str(exc)) from exc


def _capture_ids(qualification):
    """Return the explicitly asserted capture IDs, including both motion frames."""
    coverage = {}
    referenced = set()
    check_keys = {
        'plane': {'kind', 'vehicle', 'capture_id', 'roi_xyxy', 'expected_optical_depth_m', 'max_error'},
        'edge': {'kind', 'vehicle', 'capture_id', 'roi_xyxy', 'axis', 'min_rgb_contrast', 'min_depth_step_m', 'max_error'},
        'motion': {'kind', 'vehicle', 'capture_id', 'after_capture_id', 'landmark_world_ned_m',
                   'observed_before_xy', 'observed_after_xy', 'min_motion_pixels', 'max_error'},
    }
    for check in qualification['checks']:
        if not isinstance(check, dict) or check.get('kind') not in check_keys:
            raise StaticCaptureError('unknown calibration check kind')
        kind, vehicle = check['kind'], check.get('vehicle')
        if not isinstance(vehicle, str) or not vehicle:
            raise StaticCaptureError('calibration vehicle is required')
        if set(check) != check_keys[kind]:
            raise StaticCaptureError(f'{kind} calibration assertion is incomplete')
        capture_id = check['capture_id']
        if not isinstance(capture_id, str) or not re.fullmatch(r'[0-9]{8}', capture_id):
            raise StaticCaptureError('calibration capture ID must be explicit')
        referenced.add(capture_id)
        if kind == 'motion':
            after_id = check['after_capture_id']
            if not isinstance(after_id, str) or not re.fullmatch(r'[0-9]{8}', after_id) or after_id == capture_id:
                raise StaticCaptureError('motion requires a distinct explicit after_capture_id')
            referenced.add(after_id)
        coverage.setdefault(vehicle, set()).add(kind)
    if not coverage:
        raise StaticCaptureError('empty calibration coverage')
    missing = {vehicle: sorted({'plane', 'edge', 'motion'} - kinds)
               for vehicle, kinds in coverage.items() if kinds != {'plane', 'edge', 'motion'}}
    if missing:
        raise StaticCaptureError(f'incomplete per-vehicle plane/edge/motion coverage: {missing}')
    return coverage, referenced


def analyze_static_capture_set(archive_root, manifest, *, detector=None):
    """Analyze only local immutable packets and explicit operator assertions."""
    root = Path(archive_root)
    if root.is_symlink() or not root.is_dir():
        raise StaticCaptureError('an existing non-symlink RGB-D archive is required')
    if any(_OLD_EVIDENCE.fullmatch(part) for part in root.parts):
        raise StaticCaptureError('historical render/invalid plane probes are not an accepted capture set')
    qualification, detection_contract = _validate_manifest(manifest)
    provenance = manifest['capture_provenance']

    integrity = verify_archive(root)
    if integrity.get('integrity_pass') is not True:
        raise StaticCaptureError('RGB-D archive integrity verification failed')

    packets = {}
    for capture_id in sorted(root.iterdir(), key=lambda p: p.name):
        if capture_id.is_dir() and re.fullmatch(r'[0-9]{8}', capture_id.name):
            data, arrays = load_packet(capture_id)
            actual_provenance = data.get('capture_provenance')
            if actual_provenance != provenance:
                raise StaticCaptureError(f'{capture_id.name}: packet lacks matching dedicated ComputerVision provenance')
            packets[capture_id.name] = (data, arrays)

    coverage, referenced = _capture_ids(qualification)
    if not referenced.issubset(packets):
        raise StaticCaptureError(f'calibration capture IDs absent from archive: {sorted(referenced-set(packets))}')
    archive_vehicles = set(integrity.get('vehicles', [])) if isinstance(integrity.get('vehicles'), list) else set()
    if not archive_vehicles:
        archive_vehicles = set(packets[next(iter(packets))][0]['vehicles']) if packets else set()
    if set(coverage) != archive_vehicles:
        raise StaticCaptureError('plane/edge/motion assertions must cover exactly every archive vehicle')

    # Every used frame must be annotated for each target label, including negatives.
    assertions = detection_contract['assertions']
    assertion_map = {}
    for item in assertions:
        if not isinstance(item, dict) or item.get('status') not in ('observed', 'not_found'):
            raise StaticCaptureError('each detection assertion needs explicit observed/not_found status')
        expected_fields = ({'capture_id', 'vehicle', 'status', 'target_label', 'bbox_xyxy'}
                           if item['status'] == 'observed' else
                           {'capture_id', 'vehicle', 'status', 'target_label'})
        if set(item) != expected_fields:
            raise StaticCaptureError('detection assertion fields are incomplete or unknown')
        cid, vehicle, target_label = item['capture_id'], item['vehicle'], item['target_label']
        if not isinstance(cid, str) or not re.fullmatch(r'[0-9]{8}', cid) or cid not in referenced:
            raise StaticCaptureError('detection assertion references an undeclared calibration capture')
        if not isinstance(vehicle, str) or vehicle not in coverage:
            raise StaticCaptureError('detection assertion vehicle is not in the calibration fleet')
        if target_label not in detection_contract['target_labels']:
            raise StaticCaptureError('detection assertion target_label is not in the frozen target label set')
        key = (cid, vehicle, target_label)
        if key in assertion_map:
            raise StaticCaptureError('duplicate detection assertion')
        assertion_map[key] = item
    required_assertions = {(cid, vehicle, label) for cid in referenced
                           for vehicle in archive_vehicles
                           for label in detection_contract['target_labels']}
    if set(assertion_map) != required_assertions:
        raise StaticCaptureError('explicit positive/negative assertion required for every referenced vehicle/capture/target label')

    if detector is None:
        raise StaticCaptureError('an explicit frozen detector instance is required')
    if not callable(getattr(detector, 'identity', None)):
        raise StaticCaptureError('detector identity metadata required')
    detector_identity = detector.identity()
    if not isinstance(detector_identity, dict):
        raise StaticCaptureError('detector identity must be a mapping')
    actual_identity_sha256 = _canonical_sha256(detector_identity)
    if actual_identity_sha256 != detection_contract['detector_identity_sha256']:
        raise StaticCaptureError('detector identity does not match the frozen contract hash')
    for label in detection_contract['target_labels']:
        if not _identity_declares_label(detector_identity, label):
            raise StaticCaptureError(f'detector identity does not declare target label: {label}')

    identity_by_vehicle = {}
    for cid, (data, _) in packets.items():
        source_identity = source_identity_from_packet(data)
        for vehicle, digest in source_identity['camera_configuration_snapshot_sha256_by_vehicle'].items():
            if vehicle in identity_by_vehicle and identity_by_vehicle[vehicle] != digest:
                raise StaticCaptureError(f'{vehicle}: camera configuration changed within capture set')
            identity_by_vehicle[vehicle] = digest
    started = time.perf_counter_ns()
    detection_results = []
    min_confidence = float(detection_contract['min_confidence'])
    min_iou = float(detection_contract['min_iou'])
    for (capture_id, vehicle, target_label), expected in sorted(assertion_map.items()):
        data, arrays = packets[capture_id]
        rgb = arrays[vehicle]['rgb']
        height, width = rgb.shape[:2]
        raw_detections = detector.detect(rgb.copy(), detection_contract['instruction'])
        if not isinstance(raw_detections, list):
            raise StaticCaptureError('detector must return a list')
        actual = []
        for item in raw_detections:
            if not isinstance(item, dict):
                raise StaticCaptureError('detector returned a malformed detection')
            confidence = item.get('confidence')
            if (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or
                    not math.isfinite(float(confidence)) or not 0 <= float(confidence) <= 1):
                raise StaticCaptureError('detector returned an invalid confidence')
            box = item.get('bbox_xyxy')
            _bbox(box, width, height, 'detector bbox')
            if item.get('label') is not None and not isinstance(item['label'], str):
                raise StaticCaptureError('detector label must be text')
            if float(confidence) >= min_confidence:
                actual.append({'label': item.get('label'), 'bbox_xyxy': list(box),
                               'confidence': float(confidence)})
        outcome = {'capture_id': capture_id, 'vehicle': vehicle,
                   'target_label': target_label,
                   'source_packet_manifest_sha256': sha256(root/capture_id/'packet.json'),
                   'source_rgb_sha256': data['vehicles'][vehicle]['files']['rgb.png']['sha256'],
                   'expected_status': expected['status'], 'detections': actual,
                   'target_detections': [item for item in actual if item['label'] == target_label],
                   'pass': False}
        target_actual = outcome['target_detections']
        if expected['status'] == 'not_found':
            outcome['pass'] = len(target_actual) == 0
            outcome['measured_status'] = 'not_found' if not target_actual else 'ambiguous' if len(target_actual) > 1 else 'observed'
        else:
            reference = _bbox(expected['bbox_xyxy'], width, height, 'asserted bbox')
            outcome['expected_bbox_xyxy'] = reference
            if len(target_actual) == 1:
                raw_box = target_actual[0].get('bbox_xyxy')
                if isinstance(raw_box, list) and len(raw_box) == 4 and all(type(v) is int for v in raw_box):
                    box = _bbox(raw_box, width, height, 'detector bbox')
                    overlap = _iou(reference, box)
                    outcome.update(measured_status='observed', measured_bbox_xyxy=box, bbox_iou=overlap)
                    outcome['pass'] = overlap >= min_iou
                else:
                    outcome['measured_status'] = 'invalid_bbox'
            else:
                outcome['measured_status'] = 'not_found' if not target_actual else 'ambiguous'
        detection_results.append(outcome)

    # Reuse the existing numerical verifier, but intentionally never promote its
    # output to physical registration or research readiness in this report.
    numeric = qualify(root, qualification)
    processing_ms = (time.perf_counter_ns() - started) / 1_000_000
    return {
        'schema': REPORT_SCHEMA,
        'status': 'analysis_complete',
        'capture_set_id': manifest['capture_set_id'],
        'manifest_sha256': _canonical_sha256(manifest),
        'manifest_source_attestation': 'operator_asserted_not_independently_authenticated',
        'capture_provenance': provenance,
        'capture_provenance_schema': CAPTURE_PROVENANCE_SCHEMA,
        'archive_integrity_pass': True,
        'packet_manifest_sha256_by_capture': {
            cid: sha256(root/cid/'packet.json') for cid in sorted(referenced)},
        'camera_configuration_snapshot_sha256_by_vehicle': identity_by_vehicle,
        'detector': detector_identity,
        'detection_contract': {k: detection_contract[k] for k in (
            'instruction', 'min_confidence', 'min_iou', 'target_labels',
            'detector_identity_sha256')},
        'detection_results': detection_results,
        'detection_assertions_pass': bool(detection_results) and all(r['pass'] for r in detection_results),
        'calibration_coverage_by_vehicle': {name: sorted(kinds) for name, kinds in sorted(coverage.items())},
        'rgbd_numeric_assertions_pass': numeric['numeric_checks_pass'],
        'rgbd_numeric_measurements': numeric['measurements'],
        'physical_registration_verified': False,
        'research_ready': False,
        'execution_enabled': False,
        'control_output': None,
        'processing_elapsed_ms': processing_ms,
        'scope': 'offline static-detection assertions; provenance is declarative; no physical calibration or flight acceptance',
    }
