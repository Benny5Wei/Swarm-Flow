"""Pure RGB worker + actual Collector loop. No simulator/flight is launched."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime
import test_service as service_fixtures
from planner import compile_plan, normalize_request, InputError
from visual_rgb import VisualRGBError, audit_rgb_artifacts, process_packet
from visual_contract import validate_visual_config, PROFILE
from visual_collection import VisualCollection

CONFIG = dict(mode='shadow_only', detector='aruco-native', target_id=0,
              instruction='observe public marker ID 0', sample_every_n_packets=1,
              min_confidence=.5)


def request():
    raw = service_fixtures.request(n=1)
    raw['capture'] = {'profile': PROFILE, 'visual': dict(CONFIG)}
    return raw


def frames(i=0):
    return {'Drone1': {'rgb_bytes': bytes(1920*1080*3), 'width':1920, 'height':1080,
                      'timestamp_ns':1000+i*1000, 'state_timestamp_ns':1000+i*1000,
                      'camera_name':'0', 'camera_position':[0.,0.,0.],
                      'camera_orientation':[0.,0.,0.,1.]}}


class Detector:
    def __init__(self):
        self.seen=[]; self.version='1'; self.error=None
        self.entered=self.release=None
    def identity(self):
        return {'implementation':'synthetic-test-detector', 'implementation_sha256':'a'*64,
                'version':self.version, 'weights_sha256':None}
    def detect(self, rgb, instruction):
        assert isinstance(rgb, np.ndarray) and rgb.shape == (1080,1920,3)
        self.seen.append((rgb.shape, instruction))
        if self.entered:
            self.entered.set()
            if not self.release.wait(10): raise RuntimeError('test detector timeout')
        if self.error: raise self.error
        return [{'label':'fiducial_marker_id_0','marker_id':0,'bbox_xyxy':[2,0,6,4],'confidence':1.}]


class VisualConfigTests(unittest.TestCase):
    def test_rgb_profile_preserved_legacy_flight_plan_unchanged(self):
        original=service_fixtures.request(n=1)
        self.assertNotIn('visual', normalize_request(original)['capture'])
        compiled=compile_plan(request())
        self.assertEqual(compiled['request']['capture']['visual'], CONFIG)
        self.assertEqual(compiled['request']['capture']['profile'], PROFILE)
        self.assertEqual(compiled['phases'], compile_plan(original)['phases'])
        self.assertNotIn('rgbd', compiled['request']['capture'])
        settings=runtime.settings_for(compiled['request'])
        self.assertEqual([v['ImageType'] for v in settings['CameraDefaults']['CaptureSettings']], [0])

    def test_depth_and_executable_options_rejected(self):
        for config in [None, {}, dict(CONFIG, execution_enabled=True), dict(CONFIG, mode='execute'),
                       dict(CONFIG, binary='/bin/sh'), dict(CONFIG, target_id=True),
                       dict(CONFIG, target_id=1000), dict(CONFIG, min_valid_fraction=.8),
                       dict(CONFIG, sample_every_n_packets=0), dict(CONFIG, min_confidence=float('nan'))]:
            with self.subTest(config=config), self.assertRaises(ValueError): validate_visual_config(config)
        for change in [{'profile':'swarmflow_rgbd_visual_v1','rgbd':{'depth_min_m':.1,'depth_max_m':100,'max_timestamp_spread_ns':0}},
                       {'rgbd':{}}, {'profile':'legacy_rgb'}]:
            raw=request();raw['capture'].update(change)
            with self.assertRaises(InputError): compile_plan(raw)


class VisualWorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.detector=Detector();self.worker=None
    def tearDown(self):
        if self.worker:
            if self.detector.release:self.detector.release.set()
            self.worker.close()
        self.tmp.cleanup()
    def start(self, **kw):
        self.worker=VisualCollection(self.root,dict(CONFIG,**kw),scene_id='soulcity',
                                     settings=runtime.settings_for(compile_plan(request())['request']),
                                     scene_config={'map':'test-scene'},detector_factory=lambda:self.detector)
        return self.worker
    def submit(self, i):
        self.worker.submit_rgb(f'{i:08d}', frames(i));self.worker._queue.join()
    def test_rgb_only_records_provenance_no_world_localization(self):
        worker=self.start();self.submit(0);self.submit(1);report=worker.close()
        self.assertTrue(report['healthy']);self.assertEqual(report['camera_status_counts'],{'detected':2})
        self.assertFalse(report['execution_enabled']);self.assertFalse(report['metric_localization_available'])
        self.assertFalse(report['research_ready']);self.assertFalse((self.root/'policy/rgbd').exists())
        record=json.loads((worker.root/'records/00000000/record.json').read_text())
        self.assertIsNone(record['task_success']);self.assertIsNone(record['control_output'])
        self.assertEqual(record['vehicles']['Drone1']['detections'][0]['center_xy_pixels'],[4,2])
        self.assertEqual(self.detector.seen,[((1080,1920,3),CONFIG['instruction'])]*2)
        self.assertEqual(len(record['source_identity']['deployment_fingerprint_sha256']),64)
        self.assertTrue(audit_rgb_artifacts(self.root)['pass'])
    def test_overview_truth_and_depth_never_reach_detector(self):
        for field in ['overview','scene_truth','depth']:
            with self.subTest(field=field):
                worker=self.worker or self.start()
                packet=frames();packet['Drone1'][field]='SECRET'
                worker.submit_rgb(f'{worker.report()["submitted_packets"]:08d}',packet)
        self.assertFalse(self.detector.seen);self.assertEqual(worker.close()['failed_packets'],3)
    def test_missing_fleet_and_duplicate_fail(self):
        worker=self.start();worker.submit_rgb('00000000',{})
        self.submit(1);worker.submit_rgb('00000001',frames(1))
        report=worker.close();self.assertEqual(report['failed_packets'],2)
        self.assertEqual(report['processed_packets'],1);self.assertFalse(report['healthy'])
    def test_sampling_accounted(self):
        worker=self.start(sample_every_n_packets=2)
        for i in range(3):self.submit(i)
        report=worker.close();self.assertEqual(report['processed_packets'],2)
        self.assertEqual(report['skipped_sampling_packets'],1);self.assertTrue(report['healthy'])
        self.assertFalse((self.root/'policy/rgb/00000001').exists())
    def test_bounded_queue_drop_visible(self):
        self.detector.entered=threading.Event();self.detector.release=threading.Event()
        worker=self.start();worker.submit_rgb('00000000',frames())
        self.assertTrue(self.detector.entered.wait(5))
        for i in range(1,4):worker.submit_rgb(f'{i:08d}',frames(i))
        self.assertEqual(worker.report()['dropped_backpressure_packets'],1)
        self.detector.release.set();report=worker.close()
        self.assertEqual(report['processed_packets'],3);self.assertFalse(report['healthy'])
    def test_inference_error_isolated(self):
        worker=self.start();self.detector.error=RuntimeError('inference failed');self.submit(0)
        self.detector.error=None;self.submit(1)
        report=worker.close();self.assertEqual(report['failed_packets'],1)
        self.assertEqual(report['processed_packets'],1);self.assertFalse(report['healthy'])
    def test_detector_drift_rejected(self):
        worker=self.start();self.detector.version='2';self.submit(0)
        report=worker.close();self.assertFalse(self.detector.seen)
        self.assertIn('identity changed',report['last_error'])
    def test_stale_rgb_rejected(self):
        worker=self.start();self.submit(0);worker.submit_rgb('00000001',frames())
        report=worker.close();self.assertEqual(report['failed_packets'],1)
        self.assertIn('timestamps',report['last_error'])
    def test_tamper_extra_image_and_missing_overlay_fail_review(self):
        worker=self.start();self.submit(0);worker.close()
        self.assertTrue(audit_rgb_artifacts(self.root)['pass'])
        extra=self.root/'unexpected.png';extra.write_bytes(b'not allowed')
        self.assertFalse(audit_rgb_artifacts(self.root)['pass']);extra.unlink()
        path=self.root/'policy/rgb/00000000/Drone1/rgb.png';path.write_bytes(b'tampered')
        self.assertFalse(audit_rgb_artifacts(self.root)['pass'])
        with self.assertRaises(VisualRGBError):
            process_packet(path.parent.parent,self.detector,CONFIG,self.root/'replay')
    def test_malformed_detector_box_fails(self):
        worker=self.start()
        self.detector.detect=lambda *a:[{'label':'fiducial_marker_id_0','confidence':1.,'bbox_xyxy':[-1,0,4,4]}]
        self.submit(0);self.assertEqual(worker.close()['failed_packets'],1)


class CollectorIngressTests(unittest.TestCase):
    def test_actual_rgb_collector_requests_scene_only_and_never_calls_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=compile_plan(request());cancel=threading.Event()
            c=MagicMock();a=runtime.airsim
            st=NS(timestamp=1000,landed_state=0,kinematics_estimated=NS(position=a.Vector3r(1,2,3),
                  orientation=a.Quaternionr(0,0,0,1),linear_velocity=a.Vector3r(0,0,0)))
            c.getMultirotorState.return_value=st
            c.simGetCollisionInfo.return_value=NS(time_stamp=0,has_collided=False)
            requested=[]
            def get_images(requests, vehicle_name):
                requested.extend(requests)
                return [NS(camera_name=r.camera_name,image_type=r.image_type,pixels_as_float=False,compress=False,
                           message='',width=1920,height=1080,time_stamp=1000,image_data_uint8=bytes(1920*1080*3),
                           camera_position=a.Vector3r(),camera_orientation=a.Quaternionr()) for r in requests]
            c.simGetImages.side_effect=get_images
            manager=MagicMock();manager.ensure.return_value=runtime.settings_for(plan['request'])
            manager.status.return_value={'status':'running'}
            detector=Detector();workers=[]
            def prepare(episode,config,**kw):
                worker=VisualCollection(episode,config,**kw,detector_factory=lambda:detector)
                workers.append(worker);submit=worker.submit_rgb
                def collect(cid, snapshots):
                    self.assertEqual(set(snapshots),{'Drone1'})
                    submit(cid,snapshots);cancel.set()
                worker.submit_rgb=collect
                return worker
            def arm(*args,**kw):self.assertEqual(len(workers),1);return True
            c.armDisarm.side_effect=arm
            sink=MagicMock();sink.stage_timings={}
            sink.metrics.return_value={'frames':1,'source_simulation_fps':50.,'max_source_gap_s':0.}
            rig=MagicMock();rig.offset={};rig.track.return_value={}
            with patch.object(runtime,'client',return_value=c), \
                 patch.object(runtime,'assess_ground',return_value={'pass':True,'ground_world_ned_m':{'Drone1':0}}), \
                 patch.object(runtime,'RGBDCapture',side_effect=AssertionError('depth path called')), \
                 patch.object(runtime,'RGBDArchive',side_effect=AssertionError('depth archive called')), \
                 patch.object(runtime,'IMAGE_CAPTURE_MODE','serial'), \
                 patch.object(runtime,'VisualCollection',side_effect=prepare), \
                 patch.object(runtime,'CameraRig',return_value=rig), \
                 patch.object(runtime,'VideoSink',return_value=sink),patch.object(runtime,'EncoderPipeline'):
                result=runtime.Collector(manager,root,plan,lambda *a:None,lambda **kw:None,cancel).run()
            self.assertTrue(requested);self.assertTrue(all(r.image_type==a.ImageType.Scene for r in requested))
            self.assertEqual(result['visual']['processed_packets'],1,msg=result)
            self.assertTrue(result['visual']['healthy']);self.assertTrue(result['visual']['closed'])
            self.assertTrue(result['checks']['rgb_visual_artifacts_valid']);self.assertFalse(result['pass'])
            self.assertFalse((root/'policy/rgbd').exists());self.assertEqual(len(detector.seen),1)

    def test_detector_failure_before_client_or_arming(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=compile_plan(request());manager=MagicMock()
            manager.ensure.return_value=runtime.settings_for(plan['request'])
            manager.status.return_value={'status':'running'}
            with patch.object(runtime,'client') as client, \
                 patch.object(runtime,'VisualCollection',side_effect=VisualRGBError('detector unavailable')):
                result=runtime.Collector(manager,tmp,plan,lambda *a:None,lambda **kw:None,threading.Event()).run()
            client.assert_not_called();self.assertFalse(result['checks']['visual_shadow_healthy'])
            self.assertIn('detector unavailable',result['error'])


class VisualHTTPTests(unittest.TestCase):
    setUp=service_fixtures.HTTPTests.setUp
    tearDown=service_fixtures.HTTPTests.tearDown
    req=service_fixtures.HTTPTests.req
    def test_visual_module_and_pure_rgb_plan(self):
        status,_,body=self.req('/visual-capture.js')
        self.assertEqual(status,200);self.assertNotIn(b'visualDepthMin',body)
        status,_,body=self.req('/api/plan','POST',request());self.assertEqual(status,200)
        capture=json.loads(body)['request']['capture']
        self.assertEqual(capture['visual'],CONFIG);self.assertNotIn('rgbd',capture)
    def test_review_requires_profile_specific_rgb_retention_consent(self):
        for raw, expected in ((request(),True),(service_fixtures.request(n=1),False)):
            ident,_=self.app.store.create(compile_plan(raw))
            url=f'/api/staged/{ident}/approve'
            with patch.object(self.app.portal,'decide',return_value={'ok':True}) as decide:
                for value in (None,not expected,1 if expected else 0):
                    body={'reviewer_decision':'pass'}
                    if value is not None:body['retain_raw_frames']=value
                    self.assertEqual(self.req(url,'POST',body)[0],400)
                decide.assert_not_called()
                self.assertEqual(self.req(url,'POST',{'reviewer_decision':'pass',
                                                     'retain_raw_frames':expected})[0],200)
                decide.assert_called_once()

    def test_raw_rgb_and_executable_not_public_artifacts(self):
        ident,root=self.app.store.create(compile_plan(request()))
        self.app.store.update(ident,status='pending_review',quality={'pass':False})
        overlay=root/'diagnostics/visual/records/00000000/Drone1.overlay.png'
        overlay.parent.mkdir(parents=True);overlay.write_bytes(b'overlay-test')
        base=f'/api/artifacts/{ident}/'
        self.assertEqual(self.req(base+'diagnostics/visual/records/00000000/Drone1.overlay.png')[0],200)
        self.assertEqual(self.req(base+'policy/rgb/00000000/Drone1/rgb.png')[0],403)
        self.assertEqual(self.req(base+'config/visual/aruco_marker_detector')[0],403)
        self.assertEqual(self.req(base+'%2e%2e/secret.json')[0],403)

if __name__=='__main__':unittest.main()
