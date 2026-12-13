"""Observation-only vision attached to newly committed RGB frames.

No simulator client or control callback is accepted here. A bounded worker
reads committed onboard data, never scene truth or overview images. Dropped,
skipped and failed inputs are accounted for, never counted as detections.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import queue
import re
import shutil
import threading
import time

from visual_rgb import (VisualRGBError, sha256, write_json, validate_frames,
                        save_packet, process_packet)
from visual_contract import validate_visual_config
from visual_rgb import ArucoStaticMarkerDetector, _canonical_hash

DATA = Path(__file__).resolve().parents[1]
ARUCO_BINARY = DATA / 'system/detectors/aruco-native-opencv46-20261028/aruco_marker_detector'
ARUCO_SHA256 = '4121b56fa5d68ae5807e4c8eb8ce07928c4e2a72b8ab49f7f352a052a789e097'


class VisualCollection:
    """One episode, one frozen detector, at most two pending RGB snapshots.

    Construct before arming; submit whitelisted onboard RGB snapshots only.
    Detection failures are isolated from the collector and appear in reports.
    Close after the simulator is paused to drain the bounded queue.
    """
    def __init__(self, episode, config, *, scene_id, settings, scene_config,
                 detector_factory=None, task_request=None):
        self.config = validate_visual_config(config)
        self.episode = Path(episode)
        self.archive = self.episode / 'policy/rgb'
        self.root = self.episode / 'diagnostics/visual'
        self.root.mkdir(parents=True, exist_ok=False)
        frozen = self.episode / 'config/visual'
        frozen.mkdir(parents=True, exist_ok=False)
        if detector_factory is None:
            # Request JSON cannot select a command/path. Only this trusted,
            # hash-pinned artifact is executed, from an episode-local copy.
            if not ARUCO_BINARY.is_file() or sha256(ARUCO_BINARY) != ARUCO_SHA256:
                raise VisualRGBError('冻结的 ArUco 检测器缺失或摘要不匹配；拒绝启动视觉采集')
            binary = frozen / 'aruco_marker_detector'
            shutil.copy2(ARUCO_BINARY, binary)
            if sha256(binary) != ARUCO_SHA256:
                raise VisualRGBError('ArUco snapshot hash mismatch')
            self.detector = ArucoStaticMarkerDetector(binary, target_id=self.config['target_id'])
        else:
            # In-process dependency injection for tests, never request-controlled.
            self.detector = detector_factory()
        self.identity = self.detector.identity()
        self.identity_hash = _canonical_hash(self.identity)
        task_request_hash = None
        if task_request is not None:
            if ('visual_task' not in task_request or
                    task_request.get('capture', {}).get('visual') != self.config):
                raise VisualRGBError('task request must match the frozen visual configuration')
            write_json(frozen / 'task-request.json', task_request)
            task_request_hash = sha256(frozen / 'task-request.json')
        self.binding = {
            'task_request_sha256': task_request_hash,
            'scene_id': scene_id,
            'scene_configuration_sha256': _canonical_hash(scene_config),
            'airsim_settings_sha256': _canonical_hash(settings),
            'binding_scope': 'recorded_runtime_configuration_not_independent_registration',
        }
        self.names = sorted(settings['Vehicles'])
        defaults = settings['CameraDefaults']
        rgb_setting = next(x for x in defaults['CaptureSettings'] if x['ImageType'] == 0)
        self.expected_size = (rgb_setting['Width'], rgb_setting['Height'])
        self.camera_hashes = {name: _canonical_hash({'defaults': defaults,
                              'onboard': settings['Vehicles'][name].get('Cameras', {}).get('0', {})})
                              for name in self.names}
        self.binding['camera_configuration_snapshot_sha256_by_vehicle'] = self.camera_hashes
        self.binding['deployment_fingerprint_sha256'] = _canonical_hash(self.binding)
        self.source_hashes = {}
        for filename in ('visual_collection.py', 'visual_contract.py', 'visual_rgb.py', 'rgb_visual_task.py', 'planner.py', 'runtime.py'):
            source = Path(__file__).with_name(filename)
            shutil.copy2(source, frozen / filename)
            self.source_hashes[filename] = sha256(frozen / filename)
        write_json(frozen / 'session.json', {
            'schema': 'visual-collection-session-v2', 'observation_modality': 'RGB',
            'camera_configuration_sha256_by_vehicle': self.camera_hashes,
            'image_dimensions': list(self.expected_size), 'entrypoint': 'runtime.Collector',
            'task_request_sha256': task_request_hash,
            'config': self.config, 'detector': self.identity,
            'detector_identity_sha256': self.identity_hash,
            'runtime_binding': self.binding, 'implementation_snapshots_sha256': self.source_hashes,
            'execution_enabled': False, 'metric_localization_available': False,
            'research_ready': False,
        })
        self._queue = queue.Queue(maxsize=2)
        self._lock = threading.Lock()
        self._index = (self.root / 'index.jsonl').open('x', encoding='utf-8')
        self._closed = False
        self._last_id = -1
        self._last_stamps = {}
        self._stats = dict(submitted_packets=0, selected_packets=0, processed_packets=0,
                           skipped_sampling_packets=0, dropped_backpressure_packets=0,
                           failed_packets=0, bookkeeping_failures=0, processing_elapsed_s=0.,
                           camera_status_counts={}, last_error=None, latest=None)
        self._thread = threading.Thread(target=self._work, name='collection-visual-shadow', daemon=True)
        self._thread.start()

    def _record(self, capture_id, status, **detail):
        # Lock is held by caller. A storage failure degrades visual health, not
        # collection control; do not silently call it a successful observation.
        try:
            self._index.write(json.dumps({'capture_id': capture_id, 'status': status, **detail},
                                         ensure_ascii=False, allow_nan=False) + '\n')
            self._index.flush()
        except Exception as exc:
            self._stats['bookkeeping_failures'] += 1
            self._stats['last_error'] = f'{type(exc).__name__}: {exc}'

    def submit_rgb(self, capture_id, frames):
        """Bounded, nonblocking ingress. No client, scene truth, or overview."""
        with self._lock:
            self._stats['submitted_packets'] += 1
            try:
                if self._closed or not isinstance(capture_id, str) or not re.fullmatch(r'[0-9]{8}', capture_id):
                    raise VisualRGBError('visual ingress requires an open session and complete capture ID')
                if int(capture_id) <= self._last_id:
                    raise VisualRGBError('visual capture IDs must increase; duplicate/reordered packet rejected')
                self._last_id = int(capture_id)
                if (self._stats['submitted_packets'] - 1) % self.config['sample_every_n_packets']:
                    self._stats['skipped_sampling_packets'] += 1
                    self._record(capture_id, 'skipped_sampling')
                    return
                self._stats['selected_packets'] += 1
                snapshot = validate_frames(frames, self.names, expected_size=self.expected_size)
                try:
                    self._queue.put_nowait((capture_id, snapshot))
                except queue.Full:
                    self._stats['dropped_backpressure_packets'] += 1
                    self._record(capture_id, 'dropped_backpressure')
            except Exception as exc:
                self._stats['failed_packets'] += 1
                self._stats['last_error'] = f'{type(exc).__name__}: {exc}'
                self._record(capture_id, 'ingress_error', error=self._stats['last_error'])

    def _process(self, capture_id, frames):
        if _canonical_hash(self.detector.identity()) != self.identity_hash:
            raise VisualRGBError('detector identity changed after collection preflight')
        for filename, expected in self.source_hashes.items():
            if sha256(Path(__file__).with_name(filename)) != expected:
                raise VisualRGBError(f'visual implementation changed during collection: {filename}')
        for name, item in frames.items():
            if item['timestamp_ns'] <= self._last_stamps.get(name, 0):
                raise VisualRGBError('RGB camera timestamps repeated or reordered')
            self._last_stamps[name] = item['timestamp_ns']
        path = save_packet(self.archive, capture_id, frames, self.binding)
        record = process_packet(path, self.detector, self.config, self.root / 'records', expected_size=self.expected_size)
        if _canonical_hash(record['detector']) != self.identity_hash or _canonical_hash(self.detector.identity()) != self.identity_hash:
            raise VisualRGBError('detector changed during inference; diagnostic output is not accepted')
        return record

    def _work(self):
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                capture_id, frames = item
                started = time.monotonic()
                try:
                    record = self._process(capture_id, frames)
                    statuses = {name: item['status'] for name, item in record['vehicles'].items()}
                    record_hash = sha256(self.root / 'records' / capture_id / 'record.json')
                    with self._lock:
                        self._stats['processed_packets'] += 1
                        self._stats['latest'] = {'capture_id': capture_id, 'vehicle_status': statuses}
                        for status in statuses.values():
                            counts = self._stats['camera_status_counts']
                            counts[status] = counts.get(status, 0) + 1
                        self._record(capture_id, 'processed', record=f'records/{capture_id}/record.json',
                                     record_sha256=record_hash,
                                     source_packet_manifest_sha256=record['packet_manifest_sha256'],
                                     vehicle_status=statuses)
                except Exception as exc:
                    with self._lock:
                        self._stats['failed_packets'] += 1
                        self._stats['last_error'] = f'{type(exc).__name__}: {exc}'
                        self._record(capture_id, 'processing_error', error=self._stats['last_error'])
                finally:
                    with self._lock:
                        self._stats['processing_elapsed_s'] += time.monotonic() - started
            finally:
                self._queue.task_done()

    def report(self):
        with self._lock:
            result = copy.deepcopy(self._stats)
            result.update(schema='visual-collection-report-v2', observation_modality='RGB', enabled=True, mode='shadow_only',
                          closed=self._closed, queue_pending_packets=self._queue.qsize(),
                          sample_every_n_packets=self.config['sample_every_n_packets'],
                          detector_identity_sha256=self.identity_hash,
                          artifacts_root='diagnostics/visual',
                          execution_enabled=False, metric_localization_available=False,
                          research_ready=False)
        result['healthy'] = bool(result['selected_packets'] and
                                 result['processed_packets'] == result['selected_packets'] and
                                 not (result['failed_packets'] or result['dropped_backpressure_packets'] or
                                      result['bookkeeping_failures']))
        return result

    def close(self):
        with self._lock:
            if self._closed:
                return self.report_after_close
            self._closed = True
        self._queue.put(None)
        self._thread.join()
        try:
            self._index.close()
        except Exception as exc:
            with self._lock:
                self._stats['bookkeeping_failures'] += 1
                self._stats['last_error'] = f'{type(exc).__name__}: {exc}'
        self.report_after_close = self.report()
        write_json(self.root / 'summary.json', self.report_after_close)
        return self.report_after_close
