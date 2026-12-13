"""Fixture-only checks for offline static capture validation; no simulator use."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rgbd import RGBDArchive
from test_visual_rgbd import fixture
from visual_static_capture import StaticCaptureError, _canonical_sha256, analyze_static_capture_set
from visual_shadow import GreenStaticMarkerDetector


PROVENANCE = {
    'schema': 'rgbd-static-capture-provenance-v1',
    'capture_set_id': 'unit-static-green-v1',
    'sim_mode': 'ComputerVision',
    'scene_id': 'unit-test-static-scene',
    'scene_manifest_sha256': 'c' * 64,
    'deployment_id': 'unit-test-deployment',
    'static_scene_asserted': True,
    'vehicle_physics_enabled': False,
}


def build_capture(episode):
    before, after, qualification = fixture()
    detector = GreenStaticMarkerDetector(min_component_pixels=1)
    # Use the same static green patch in all captures. All data are synthetic
    # unit fixtures; their metadata is not evidence of a real ComputerVision run.
    for packet in (before, after):
        packet['capture_provenance'] = dict(PROVENANCE)
        packet['vehicles']['Drone1']['rgb'][:] = 0
        packet['vehicles']['Drone1']['rgb'][:, 2:] = [0, 220, 0]
    qualification['deployment_id'] = PROVENANCE['deployment_id']
    archive = RGBDArchive(episode)
    archive.append(before)
    archive.append(after)
    manifest = {
        'schema': 'visual-static-capture-set-v2',
        'capture_set_id': PROVENANCE['capture_set_id'],
        'capture_provenance': dict(PROVENANCE),
        'rgbd_qualification': qualification,
        'detection_contract': {
            'instruction': 'observe the green marker',
            'min_confidence': 0.9,
            'min_iou': 0.9,
            'target_labels': ['green_marker_component'],
            'detector_identity_sha256': _canonical_sha256(detector.identity()),
            'assertions': [
                {'capture_id': cid, 'vehicle': 'Drone1', 'status': 'observed',
                 'target_label': 'green_marker_component',
                 'bbox_xyxy': [2, 0, 6, 4]}
                for cid in ('00000000', '00000001')
            ],
        },
    }
    return archive.root, manifest


class StaticCaptureFixtureTests(unittest.TestCase):
    def test_complete_fixture_is_hash_linked_but_never_promoted(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest = build_capture(tmp)
            report = analyze_static_capture_set(archive, manifest,
                                               detector=GreenStaticMarkerDetector(min_component_pixels=1))
            self.assertEqual(report['status'], 'analysis_complete')
            self.assertTrue(report['archive_integrity_pass'])
            self.assertTrue(report['detection_assertions_pass'])
            self.assertTrue(report['rgbd_numeric_assertions_pass'])
            self.assertEqual(report['calibration_coverage_by_vehicle']['Drone1'],
                             ['edge', 'motion', 'plane'])
            self.assertEqual(len(report['packet_manifest_sha256_by_capture']), 2)
            self.assertFalse(report['physical_registration_verified'])
            self.assertFalse(report['research_ready'])
            self.assertFalse(report['execution_enabled'])

    def test_missing_capture_annotation_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest = build_capture(tmp)
            manifest['detection_contract']['assertions'].pop()
            with self.assertRaisesRegex(StaticCaptureError, 'positive/negative assertion'):
                analyze_static_capture_set(archive, manifest)

    def test_missing_edge_run_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest = build_capture(tmp)
            manifest['rgbd_qualification']['checks'] = [
                c for c in manifest['rgbd_qualification']['checks'] if c['kind'] != 'edge']
            with self.assertRaisesRegex(StaticCaptureError, 'incomplete per-vehicle'):
                analyze_static_capture_set(archive, manifest)

    def test_untagged_historical_packets_do_not_count(self):
        before, after, qualification = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            archive = RGBDArchive(tmp)
            archive.append(before)
            archive.append(after)
            qualification['deployment_id'] = PROVENANCE['deployment_id']
            manifest = {
                'schema': 'visual-static-capture-set-v2',
                'capture_set_id': PROVENANCE['capture_set_id'],
                'capture_provenance': dict(PROVENANCE),
                'rgbd_qualification': qualification,
                'detection_contract': {
                    'instruction': 'observe the green marker', 'min_confidence': 0.9,
                    'min_iou': 0.9, 'target_labels': ['green_marker_component'],
                    'detector_identity_sha256': _canonical_sha256(
                        GreenStaticMarkerDetector(min_component_pixels=1).identity()),
                    'assertions': [
                        {'capture_id': cid, 'vehicle': 'Drone1', 'status': 'observed',
                         'target_label': 'green_marker_component',
                         'bbox_xyxy': [2, 0, 6, 4]}
                        for cid in ('00000000', '00000001')
                    ],
                },
            }
            with self.assertRaisesRegex(StaticCaptureError, 'lacks matching dedicated'):
                analyze_static_capture_set(archive.root, manifest)

    def test_historical_probe_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest = build_capture(Path(tmp) / 'plane-probe-2')
            with self.assertRaisesRegex(StaticCaptureError, 'historical render/invalid plane probes'):
                analyze_static_capture_set(archive, manifest)

    def test_non_computervision_or_physical_provenance_rejected(self):
        for field, value in [('sim_mode', 'Multirotor'),
                             ('vehicle_physics_enabled', True),
                             ('static_scene_asserted', False)]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                archive, manifest = build_capture(tmp)
                manifest['capture_provenance'][field] = value
                with self.assertRaises(StaticCaptureError):
                    analyze_static_capture_set(archive, manifest)

    def test_aruco_labels_are_evaluated_independently_with_positive_and_negative_cases(self):
        class ArucoFixtureDetector:
            def identity(self):
                return {'implementation': 'fixture-aruco', 'version': 'test',
                        'labels': ['fiducial_marker_id_<decoded>'],
                        'label_pattern': r'fiducial_marker_id_(?:0|[1-9][0-9]{0,2})'}

            def detect(self, rgb, instruction):
                return [
                    {'label': 'fiducial_marker_id_0', 'bbox_xyxy': [2, 0, 6, 4], 'confidence': 1.0},
                    {'label': 'fiducial_marker_id_2', 'bbox_xyxy': [0, 0, 2, 2], 'confidence': 1.0},
                ]

        detector = ArucoFixtureDetector()
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest = build_capture(tmp)
            contract = manifest['detection_contract']
            contract['target_labels'] = ['fiducial_marker_id_0', 'fiducial_marker_id_1']
            contract['detector_identity_sha256'] = _canonical_sha256(detector.identity())
            contract['assertions'] = [
                {'capture_id': cid, 'vehicle': 'Drone1',
                 'target_label': label, 'status': status, **extra}
                for cid in ('00000000', '00000001')
                for label, status, extra in (
                    ('fiducial_marker_id_0', 'observed', {'bbox_xyxy': [2, 0, 6, 4]}),
                    ('fiducial_marker_id_1', 'not_found', {}),
                )
            ]
            report = analyze_static_capture_set(archive, manifest, detector=detector)
            self.assertTrue(report['detection_assertions_pass'])
            id1_results = [r for r in report['detection_results']
                           if r['target_label'] == 'fiducial_marker_id_1']
            self.assertEqual(len(id1_results), 2)
            self.assertTrue(all(not r['target_detections'] for r in id1_results))
            self.assertTrue(all(any(d['label'] == 'fiducial_marker_id_2' for d in r['detections'])
                                for r in id1_results))

    def test_detector_identity_must_match_the_frozen_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, manifest = build_capture(tmp)
            manifest['detection_contract']['detector_identity_sha256'] = '0' * 64
            with self.assertRaisesRegex(StaticCaptureError, 'does not match the frozen contract hash'):
                analyze_static_capture_set(
                    archive, manifest,
                    detector=GreenStaticMarkerDetector(min_component_pixels=1))


if __name__ == '__main__':
    unittest.main()
