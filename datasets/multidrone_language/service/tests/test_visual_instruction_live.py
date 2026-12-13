"""Owned-camera adapter tests with fake RGB only; never a simulator capability claim."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_instruction import InstructionError
from visual_instruction_inputs import load_observation
from visual_instruction_live import capture_owned_rgb
from test_visual_instruction import request


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.r=request();self.r['source']={'type':'live_scene_rgb'}
        self.settings={'Vehicles':{n:{} for n in self.r['fleet']},'CameraDefaults':{'CaptureSettings':[{'ImageType':0,'Width':1920,'Height':1080}]}}
        self.path=self.root/'system/console/runtime/test/settings.json';self.path.parent.mkdir(parents=True)
        self.state={'status':'ready','pid':123,'scene_id':'soulcity','settings':str(self.path)}
        self.manager=SimpleNamespace(root=self.root,status=lambda:copy.deepcopy(self.state),process=SimpleNamespace(pid=123,poll=lambda:None))
        self.sync()
        self.calls=[]
        def images(requests,vehicle_name):
            self.calls.append((vehicle_name,requests[0].camera_name,requests[0].image_type))
            return [SimpleNamespace(camera_name='0',message='',compress=False,pixels_as_float=False,image_type=0,
                width=1920,height=1080,time_stamp=1000000000,image_data_uint8=bytes([30,40,50])*1920*1080)]
        self.c=SimpleNamespace(simIsPause=lambda:True,listVehicles=lambda:self.r['fleet'],simGetImages=images)
        self.factory=lambda **kwargs:self.c
    def sync(self):
        self.path.write_text(json.dumps(self.settings));self.manager.signature=json.dumps(['soulcity',self.settings])
    def capture(self):
        return capture_owned_rgb(self.manager,self.r,self.root/'evidence',client_factory=self.factory)
    def test_only_onboard_scene_rgb_with_full_fleet_and_hashes(self):
        out=self.capture()
        self.assertEqual(self.calls,[(n,'0',0) for n in self.r['fleet']])
        self.assertEqual(out['evidence']['source_kind'],'live_paused_owned_scene_onboard_rgb')
        self.assertEqual(out['evidence']['fleet_timestamp_spread_ns'],0)
        self.assertFalse(out['evidence']['research_accepted'])
        self.assertEqual(len(list((self.root/'evidence').glob('*.input.png'))),3)
    def test_foreign_or_stopped_process_rejected_before_rpc(self):
        for state in ({**self.state,'pid':999},{**self.state,'status':'stopped'}):
            self.state=state
            with self.assertRaises(InstructionError):self.capture()
        self.assertFalse(self.calls)
    def test_unpaused_scene_is_not_automatically_paused(self):
        self.c.simIsPause=lambda:False
        with self.assertRaises(InstructionError):self.capture()
        self.assertFalse(self.calls)
    def test_scene_config_mismatch_rejected(self):
        self.path.write_text('{}')
        with self.assertRaises(InstructionError):self.capture()
    def test_external_camera_rejected(self):
        self.settings['Vehicles']['Drone1']['Cameras']={'0':{'External':True}};self.sync()
        with self.assertRaises(InstructionError):self.capture()
    def test_wrong_fleet_rejected(self):
        self.c.listVehicles=lambda:['ForeignDrone']
        with self.assertRaises(InstructionError):self.capture()
    def test_timestamp_skew_rejected(self):
        original=self.c.simGetImages
        def skew(requests,vehicle_name):
            rows=original(requests,vehicle_name)
            if vehicle_name=='Drone3':rows[0].time_stamp+=100000000
            return rows
        self.c.simGetImages=skew
        with self.assertRaises(InstructionError):self.capture()
    def test_wrong_rgb_channel_or_depth_refused(self):
        original=self.c.simGetImages
        def wrong(requests,vehicle_name):
            rows=original(requests,vehicle_name);rows[0].pixels_as_float=True;return rows
        self.c.simGetImages=wrong
        with self.assertRaises(InstructionError):self.capture()
    def test_F_snapshot_binds_measured_state_and_final_png_hashes(self):
        from visual_instruction import canonical_hash
        for i,name in enumerate(self.r['fleet']):self.settings['Vehicles'][name].update(X=100,Y=i*3,Z=4.5)
        self.sync();calls=[]
        def read(vehicle_name):
            calls.append(vehicle_name)
            return SimpleNamespace(timestamp=1000000000,kinematics_estimated=SimpleNamespace(position=SimpleNamespace(x_val=0,y_val=0,z_val=0)))
        self.c.getMultirotorState=read
        evidence=self.capture()['evidence'];v=evidence['formation_verification']
        self.assertEqual(v['status'],'snapshot_match');self.assertEqual(calls,self.r['fleet'])
        self.assertEqual(v['binding']['rgb_frames_sha256'],canonical_hash(evidence['frames']))
        samples=json.loads((self.root/'evidence/formation-self-state.json').read_text())
        self.assertEqual(v['binding']['self_state_sha256'],canonical_hash(samples))
        self.assertFalse(v['entire_maneuver_verified'])
    def test_A_no_self_state_rpc(self):
        self.r['instruction_class']='A';self.r['formation_contract']=None
        self.c.getMultirotorState=lambda **kwargs: self.fail('A must not invent a formation check')
        self.assertEqual(self.capture()['evidence']['formation_verification']['status'],'not_applicable')
    def test_signature_change_during_self_state_is_rejected(self):
        def read(vehicle_name):
            self.manager.signature='changed'
            raise RuntimeError('fixture change')
        self.c.getMultirotorState=read
        with self.assertRaises(InstructionError):self.capture()
        self.assertFalse((self.root/'evidence').exists())
    def test_live_source_not_accepted_as_offline_episode(self):
        with self.assertRaises(InstructionError):load_observation(self.root,self.r)


if __name__=='__main__':unittest.main()
