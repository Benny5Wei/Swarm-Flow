"""Synthetic engineering fixtures, never perception/flight/identity acceptance evidence."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
import numpy as np
from visual_instruction import InstructionError, canonical_hash
from visual_instruction_sequence import (GUARDS, PARAMETERS, RGBHypothesis,
    normalize_sequence, replay_sequence, sequence_preview)
from test_visual_instruction import request, proposal, FixtureBackend, make_video_episode


def raw(indices=None):
    return {'episode_id':'UI_0123456789abcdef','request':request('A'),'frame_indices':indices or [0,5,10,15]}


def images():
    import cv2
    rng=np.random.default_rng(728)
    original=rng.integers(0,256,(240,400,3),dtype=np.uint8)
    return [Image.fromarray(cv2.warpAffine(original,np.float32([[1,0,2*i],[0,1,i]]),(400,240))) for i in range(4)]


def observations(ims=None):
    out=[]
    for i,im in enumerate(ims or images()):
        out.append({'images':{n:im.copy() for n in request()['fleet']},'evidence':{
            'source_kind':'synthetic_causal_association_unit_fixture', 'source_binding_sha256':'a'*64,
            'frames':{n:{'camera_name':'0','video_sha256':'b'*64,'timestamp_index_sha256':'c'*64,
                'width':im.width,'height':im.height,'frame_index':5*i,'pts':5*i,'time_base':'1/30',
                'simulation_timestamp_ns':1_000_000_000+i*166_666_665,
                'rgb_sha256':hashlib.sha256(im.tobytes()).hexdigest()} for n in request()['fleet']}}})
    return out


def backend():
    p=proposal('A');p['candidates'][0]['bbox_xyxy']=[.2,.2,.7,.8]
    return FixtureBackend(p)


class RequestTests(unittest.TestCase):
    def test_explicit_bounded_selection(self):
        self.assertEqual(normalize_sequence(raw()),raw())
    def test_bad_indices(self):
        for ids in ([0],[0,0],[0,-1],[0,16],[0,True],[0,1.5],[1,2],list(range(9)),[0,15,30,45,60,61],[0,18001]):
            with self.subTest(ids=ids),self.assertRaises(InstructionError):normalize_sequence(raw(ids))
    def test_no_client_seed_bbox_flags_paths_or_live_simulation(self):
        for k,v in [('bbox',[0,0,1,1]),('execution_authorized',True),('seed_record','VI_x')]:
            with self.assertRaises(InstructionError):normalize_sequence({**raw(),k:v})
        r=raw();r['episode_id']='../../etc'
        with self.assertRaises(InstructionError):normalize_sequence(r)
        r=raw();r['request']['source']={'type':'live_scene_rgb'}
        with self.assertRaises(InstructionError):normalize_sequence(r)


class CausalTests(unittest.TestCase):
    def run_preview(self,obs=None,r=None,b=None):
        return sequence_preview(r or raw(),obs or observations(),b or backend())
    def test_known_translation_and_guards(self):
        out=self.run_preview();self.assertEqual(out['status'],'association_candidate',out)
        self.assertEqual(out['parameters_sha256'],canonical_hash(PARAMETERS))
        self.assertEqual(out['processed_frame_indices'],[0,5,10,15])
        np.testing.assert_allclose(out['steps'][-1]['bbox_xyxy'],[.215,.2125,.715,.8125],atol=.002)
        for k,v in GUARDS.items():self.assertEqual(out[k],v)
        self.assertTrue(all(s['hypothesis_id']==out['hypothesis_id'] for s in out['steps']))
        self.assertTrue(all(n['state']=='blocked_pending_evidence' for n in out['seed_preview']['graph']['nodes']))
    def test_model_sees_seed_only_before_later_frames_decoded(self):
        obs=observations();b=backend();original=b.infer;calls=[]
        def infer(payload,ims):
            self.assertEqual(calls,['frame0'])
            self.assertNotIn('source_binding_sha256',json.dumps(payload))
            self.assertEqual(payload['images'][0]['rgb_sha256'],obs[0]['evidence']['frames']['Drone1']['rgb_sha256'])
            calls.append('infer');return original(payload,ims)
        b.infer=infer
        def stream():
            for i,item in enumerate(obs):calls.append(f'frame{i}');yield item
        out=self.run_preview(stream(),b=b)
        self.assertEqual(calls,['frame0','infer','frame1','frame2','frame3'])
        self.assertEqual(out['status'],'association_candidate')
    def test_missing_reference_blocks_without_future_consumption(self):
        r=raw();r['request']['reference_view']=None
        def stream():
            yield observations()[0]
            self.fail('must not read later frames when seed is unresolved')
        out=self.run_preview(stream(),r);self.assertEqual(out['status'],'seed_blocked')
    def test_blank_seed_stops_no_reinitialization(self):
        obs=observations([Image.new('RGB',(400,240))])
        out=self.run_preview(obs)
        self.assertEqual(out['stop_reason'],'seed_insufficient_features')
    def test_repeated_rgb_not_dynamic_verification(self):
        im=images()[0];obs=observations([im,im])
        out=self.run_preview(obs)
        self.assertEqual(out['status'],'static_observation');self.assertEqual(out['processed_frame_indices'],[0,5])
    def test_occlusion_stops_without_reading_or_reacquiring_later_target(self):
        obs=observations([images()[0],Image.new('RGB',(400,240))])
        def stream():
            yield from obs
            self.fail('stopped tracker must not consume or reacquire a later target')
        out=self.run_preview(stream());self.assertEqual(out['status'],'association_stopped')
    def test_mismatched_camera_video_dimensions_or_source_rejected(self):
        for key,val in [('camera_name','1'),('video_sha256','d'*64),('timestamp_index_sha256','d'*64),('width',401)]:
            obs=observations();obs[1]['evidence']['frames']['Drone1'][key]=val
            with self.subTest(key=key),self.assertRaises(InstructionError):self.run_preview(obs)
        obs=observations();obs[1]['evidence']['source_binding_sha256']='d'*64
        with self.assertRaises(InstructionError):self.run_preview(obs)
    def test_nonmonotonic_time_or_large_time_gap_rejected(self):
        for stamp in (0,1_000_000_000,3_000_000_001):
            obs=observations();obs[1]['evidence']['frames']['Drone1']['simulation_timestamp_ns']=stamp
            with self.subTest(stamp=stamp),self.assertRaises(InstructionError):self.run_preview(obs)
        obs=observations();obs[1]['evidence']['frames']['Drone1']['pts']=0
        with self.assertRaises(InstructionError):self.run_preview(obs)
    def test_hash_tampering_or_incomplete_fleet_rejected(self):
        obs=observations();obs[0]['evidence']['frames']['Drone1']['rgb_sha256']='f'*64
        with self.assertRaises(InstructionError):self.run_preview(obs)
        obs=observations();del obs[1]['images']['Drone3']
        with self.assertRaises(InstructionError):self.run_preview(obs)
    def test_frame_order_or_truncation_rejected(self):
        obs=observations();obs[1]['evidence']['frames']['Drone1']['frame_index']=6
        with self.assertRaises(InstructionError):self.run_preview(obs)
        with self.assertRaises(InstructionError):self.run_preview(observations()[:1])
    def test_wrong_opencv_version_rejected(self):
        with patch('cv2.__version__','unfrozen'),self.assertRaises(InstructionError):self.run_preview()
    def test_failed_tracker_cannot_advance_again(self):
        t=RGBHypothesis(images()[0],[.2,.2,.7,.8])
        lost=t.advance(Image.new('RGB',(400,240)))
        self.assertEqual(lost['status'],'stopped')
        self.assertEqual(t.advance(images()[1])['status'],'stopped')


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=make_video_episode(Path(self.tmp.name)/'episode')
        self.raw=raw([0,1])
    def test_real_decoder_preserves_lossy_and_complete_fleet_binding(self):
        with replay_sequence(self.root,self.raw) as seq:obs=list(seq)
        self.assertEqual(len(obs),2)
        self.assertEqual(set(obs[0]['images']),set(request()['fleet']))
        self.assertFalse(obs[0]['evidence']['native_sync_certified'])
        self.assertFalse(obs[0]['evidence']['artifact_integrity_audited'])
        self.assertEqual(obs[0]['evidence']['source_binding_sha256'],obs[1]['evidence']['source_binding_sha256'])
        self.assertIsNone(obs[0]['evidence']['frames']['Drone1']['recorded_hash_matches_decoded_rgb'])
    def test_change_during_model_or_early_stop_rejected(self):
        with self.assertRaises(InstructionError):
            with replay_sequence(self.root,self.raw) as seq:
                next(seq);p=self.root/'manifest.json';p.write_text(p.read_text()+' ')
    def test_symlink_rejected(self):
        p=self.root/'video/Drone1/timestamps.csv';target=self.root/'index.csv';p.rename(target);p.symlink_to(target)
        with self.assertRaises(InstructionError):
            with replay_sequence(self.root,self.raw):pass
    def test_live_sample_wrong_fleet_or_manifest_id_rejected(self):
        original=json.loads((self.root/'manifest.json').read_text())
        for data in ({**original,'status':'collecting'},{**original,'id':'UI_9999999999999999'},{**original,'request':{'drone_count':2}}):
            (self.root/'manifest.json').write_text(json.dumps(data))
            with self.assertRaises(InstructionError):
                with replay_sequence(self.root,self.raw):pass
    def test_external_camera_rejected(self):
        p=self.root/'config/airsim-settings.json';cfg=json.loads(p.read_text());cfg['Vehicles']['Drone2']={'Cameras':{'0':{'External':True}}};p.write_text(json.dumps(cfg))
        with self.assertRaises(InstructionError):
            with replay_sequence(self.root,self.raw):pass
    def test_missing_frame_or_broken_timestamp_rejected(self):
        with self.assertRaises(InstructionError):
            with replay_sequence(self.root,raw([0,5])):pass
        p=self.root/'video/Drone1/timestamps.csv';p.write_text(p.read_text().replace('1033333333','1000000000'))
        with self.assertRaises(InstructionError):
            with replay_sequence(self.root,self.raw):pass
    def test_cross_fleet_timestamp_skew_rejected(self):
        p=self.root/'video/Drone3/timestamps.csv';p.write_text(p.read_text().replace('1000000000','2000000000').replace('1033333333','2033333333'))
        with self.assertRaises(InstructionError):
            with replay_sequence(self.root,self.raw) as seq:next(seq)


class ApiTests(unittest.TestCase):
    def setUp(self):
        from test_service import HTTPTests
        HTTPTests.setUp(self);self.req=lambda *a,**kw:HTTPTests.req(self,*a,**kw)
        self.episode=make_video_episode(Path(self.tmp.name)/'staging/UI_0123456789abcdef')
        self.app.store.entries['UI_0123456789abcdef']=(self.episode,json.loads((self.episode/'manifest.json').read_text()))
        self.app.visual_instruction_backend=backend();self.raw=raw([0,1])
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.tmp.cleanup()
    def post(self,raw=None):return self.req('/api/visual-instructions/sequence-preview','POST',raw or self.raw)
    def test_http_persists_seed_stopped_evidence_without_flight(self):
        with patch.object(self.app,'submit',side_effect=AssertionError('no flight')),patch('server.Collector',side_effect=AssertionError('no collection')):
            status,_,body=self.post()
        self.assertEqual(status,200,body);r=json.loads(body)
        self.assertEqual(r['status'],'association_stopped')
        self.assertFalse(r['target_identity_verified']);self.assertFalse(self.app.visual_instruction_busy)
        folder=self.app.root/'system/visual_instructions'/r['diagnostic_record_id']
        index=json.loads((folder/'evidence-index.json').read_text())
        for path,expected in index['files_sha256'].items():self.assertEqual(hashlib.sha256((folder/path).read_bytes()).hexdigest(),expected)
        self.assertTrue((folder/'frames/00000000/Drone3.png').exists())
    def test_busy_rejected_before_decoding(self):
        self.app.visual_instruction_busy=True
        try:
            with patch('server.replay_sequence',side_effect=AssertionError('no decoding while busy')):
                self.assertEqual(self.post()[0],409)
        finally:self.app.visual_instruction_busy=False
    def test_input_failure_releases_and_records_reservation(self):
        with patch('server.replay_sequence',side_effect=InstructionError('changed source')):
            self.assertEqual(self.post()[0],400)
        self.assertFalse(self.app.visual_instruction_busy)
        self.assertEqual(len(list((self.app.root/'system/visual_instructions').glob('VIS_*/error.json'))),1)
    def test_permission_all_read_roles_no_simulator_access(self):
        for role in ('viewer','reviewer','operator','admin'):
            actor={'username':'test-'+role,'role':role,'authenticated':True}
            with self.subTest(role=role),patch.object(self.app.accounts,'identity',return_value=actor):
                self.assertEqual(self.post()[0],200)
    def test_client_supplied_target_is_rejected(self):
        self.assertEqual(self.post({**self.raw,'bbox_xyxy':[0,0,1,1]})[0],400)
    def test_script_plan_refuses_sequence_fields_even_when_merged_with_valid_script(self):
        from test_service import request as script_request
        for key,value in [('frame_indices',[0,1]),('sequence_request',self.raw),('seed_preview',{}),('target_identity_verified',False)]:
            with self.subTest(key=key):
                status,_,_=self.req('/api/plan','POST',{**script_request(3),key:value})
                self.assertEqual(status,400)
    def test_shared_reservation_visible_in_model_and_other_routes(self):
        original=self.app.visual_instruction_backend.infer
        def infer(*args):
            self.assertEqual(self.app.health()['busy_owner'],'visual_instruction')
            from server import Conflict
            with self.assertRaises(Conflict):self.app.visual_decompose({'episode_id':self.raw['episode_id'],'request':self.raw['request']})
            return original(*args)
        with patch.object(self.app.visual_instruction_backend,'infer',side_effect=infer):
            self.assertEqual(self.post()[0],200)
        self.assertFalse(self.app.visual_instruction_busy)


if __name__=='__main__':unittest.main()
