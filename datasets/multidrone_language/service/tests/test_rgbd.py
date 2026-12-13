"""Synthetic unit tests only: never contact UE or certify physical sensors."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cosysairsim as airsim
import numpy as np
from rgbd import PROFILE, RGBDCapture, RGBDArchive, RGBDError, validate_config
from rgbd_validation import load_packet, policy_observation, verify_archive
from planner import normalize_request, InputError
from runtime import settings_for

CONFIG={'depth_min_m':.1,'depth_max_m':100.,'max_timestamp_spread_ns':100}

def state(ts=1000):
    return NS(timestamp=ts,kinematics_estimated=NS(position=airsim.Vector3r(1,2,3),
        orientation=airsim.Quaternionr(0,0,0,1),linear_velocity=airsim.Vector3r(0,0,0)))

def response(kind=0,ts=1000,camera='0'):
    return NS(camera_name=camera,image_type=kind,pixels_as_float=kind==1,compress=False,
        message='',width=4,height=2,time_stamp=ts,image_data_uint8=bytes(range(24)),
        image_data_float=[2.,3.,0.,float('nan'),float('inf'),101.,4.,5.],
        camera_position=airsim.Vector3r(1,2,3),camera_orientation=airsim.Quaternionr(0,0,0,1))

class FakeClient:
    def __init__(self):
        self.paused=True;self.ts=1000;self.calls=[];self.mutate=None
    def simIsPause(self):return self.paused
    def simGetCameraInfo(self,*args,**kwargs):
        return NS(fov=90.,proj_mat=NS(matrix=np.eye(4).tolist()))
    def simGetDistortionParams(self,*args,**kwargs):return [0.]*5
    def simGetImages(self, requests, vehicle_name):
        self.calls.append((vehicle_name,[(r.camera_name,r.image_type) for r in requests]))
        replies=[response(r.image_type,self.ts,r.camera_name) for r in requests]
        if self.mutate:self.mutate(replies)
        return replies

class RGBDTests(unittest.TestCase):
    def capture(self,n=1):
        client=FakeClient();names=[f'Drone{i+1}' for i in range(n)]
        capture=RGBDCapture(client,names,{name:[0,3*i,0] for i,name in enumerate(names)},CONFIG,size=(4,2))
        capture.preflight()
        return client,capture,{n:state() for n in names}
    def packet(self):
        c,cap,states=self.capture();return cap.collect(states,state_read_wall_ns={'Drone1':2000})[0]
    def test_explicit_config_and_validation(self):
        for c in [None,{},dict(CONFIG,depth_min_m=-1),dict(CONFIG,depth_max_m=float('nan')),
                  dict(CONFIG,max_timestamp_spread_ns=True),dict(CONFIG,unknown=1)]:
            with self.subTest(c=c),self.assertRaises(ValueError):validate_config(c)
    def test_serial_pairs_fleet_and_real_timestamps(self):
        c,cap,states=self.capture(3);c.ts=1020
        packet,groups=cap.collect(states)
        self.assertEqual(packet['timestamp_spread_ns'],20)
        self.assertEqual(packet['vehicles']['Drone1']['timestamps_ns'],{'rgb':1020,'depth':1020,'state':1000})
        self.assertEqual([x[0] for x in c.calls],list(states))
        self.assertEqual(c.calls[0][1],[('0',0),('0',1),('overview',0)])
        self.assertEqual([x[0] for x in groups],list(states))
        self.assertFalse(packet['registration_verified'])
    def test_pause_required(self):
        c,cap,states=self.capture();c.paused=False
        with self.assertRaises(RGBDError):cap.collect(states)
        self.assertFalse(c.calls)
    def test_invalid_depth_and_mask(self):
        data=self.packet()['vehicles']['Drone1']
        np.testing.assert_array_equal(data['valid_mask'],[[True,True,False,False],[False,False,True,True]])
        self.assertTrue(np.isnan(data['depth'][0,3]));self.assertTrue(np.isinf(data['depth'][1,0]))
    def test_missing_depth(self):
        c,cap,states=self.capture();c.mutate=lambda r:r.pop(1)
        with self.assertRaisesRegex(RGBDError,'missing'):cap.collect(states)
    def test_bad_metadata(self):
        for field,value in [('camera_name','wrong'),('image_type',2),('pixels_as_float',False),('compress',True),
                            ('message','failed'),('width',2),('time_stamp',0),('image_data_float',[1])]:
            with self.subTest(field=field):
                c,cap,states=self.capture();c.mutate=lambda r:setattr(r[1],field,value)
                with self.assertRaises(RGBDError):cap.collect(states)
    def test_response_order_rejected(self):
        c,cap,states=self.capture();c.mutate=lambda r:r.reverse()
        with self.assertRaises(RGBDError):cap.collect(states)
    def test_all_invalid_depth_rejected(self):
        c,cap,states=self.capture();c.mutate=lambda r:setattr(r[1],'image_data_float',[float('nan')]*8)
        with self.assertRaises(RGBDError):cap.collect(states)
    def test_timestamp_spread_rejected_not_repaired(self):
        c,cap,states=self.capture();c.ts=1101
        with self.assertRaisesRegex(RGBDError,'spread'):cap.collect(states)
        self.assertEqual(cap.sequence,0)
    def test_stale_frames_rejected(self):
        c,cap,states=self.capture();cap.collect(states)
        with self.assertRaisesRegex(RGBDError,'stale'):cap.collect(states)
    def test_archive_roundtrip_hashes_and_policy_no_leak(self):
        packet=self.packet()
        packet['evaluation']={'target_id':'SECRET'}
        packet['vehicles']['Drone1']['state']['phase']='SECRET'
        packet['calibration']['Drone1']['teacher']='SECRET'
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(packet)
            path=archive.root/'00000000';meta,arrays=load_packet(path)
            np.testing.assert_equal(arrays['Drone1']['depth'],packet['vehicles']['Drone1']['depth'])
            observation=policy_observation(path,cutoff_ns=1000,instruction='观察红色目标')
            self.assertNotIn('SECRET',str(observation));self.assertNotIn('overview',observation['vehicles'])
            self.assertTrue(verify_archive(archive.root)['integrity_pass'])
            self.assertFalse(archive.report()['research_ready'])
            self.assertIsNone(archive.report()['measured_simulation_hz'])
            with self.assertRaisesRegex(RGBDError,'future'):policy_observation(path,cutoff_ns=999,instruction='目标')
            with self.assertRaisesRegex(RGBDError,'duplicate'):archive.append(packet)
    def test_corruption_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);archive.append(self.packet())
            file=archive.root/'00000000/Drone1/depth.npy';file.write_bytes(b'bad')
            self.assertFalse(verify_archive(archive.root)['integrity_pass'])
    def test_wrong_unit_and_path_rejected(self):
        for key,value in [('depth_unit','millimetre'),('depth_semantics','ray')]:
            with tempfile.TemporaryDirectory() as tmp:
                archive=RGBDArchive(tmp);packet=self.packet();packet[key]=value;archive.append(packet)
                with self.assertRaises(RGBDError):load_packet(archive.root/'00000000')
    def test_partial_write_never_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp)
            with patch('rgbd.np.save',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):archive.append(self.packet())
            self.assertFalse((archive.root/'00000000').exists())
            self.assertEqual(archive.report()['incomplete_packets'],1)
            self.assertFalse(verify_archive(archive.root)['integrity_pass'])
    def test_gap_and_empty_archive_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=RGBDArchive(tmp);self.assertFalse(verify_archive(archive.root)['integrity_pass'])
            packet=self.packet();packet['capture_id']='00000002';archive.append(packet)
            self.assertFalse(verify_archive(archive.root)['integrity_pass'])
    def test_requests_legacy_and_opt_in_settings(self):
        request={'scene_id':'soulcity','instruction_class':'A','instruction':'起飞后落地',
                 'drone_count':1,'spawn_positions_ned_m':[{'vehicle_name':'Drone1','x':0,'y':0,'z':0}],
                 'safety_confirmed':True}
        normal=normalize_request(request)
        self.assertNotIn('profile',normal['capture']);self.assertFalse(normal['capture']['retain_raw_frames'])
        self.assertEqual(len(settings_for(normal)['CameraDefaults']['CaptureSettings']),1)
        request['capture']={'profile':PROFILE,'rgbd':CONFIG}
        research=normalize_request(request);self.assertTrue(research['capture']['retain_raw_frames'])
        settings=settings_for(research)['CameraDefaults']['CaptureSettings']
        self.assertEqual([c['ImageType'] for c in settings],[0,1])
        self.assertEqual({k:v for k,v in settings[0].items() if k!='ImageType'}, {k:v for k,v in settings[1].items() if k!='ImageType'})
        request['capture'].pop('rgbd')
        with self.assertRaises(InputError):normalize_request(request)
    def test_extrinsic_optical_convention(self):
        data=self.packet()['vehicles']['Drone1'];transform=np.array(data['camera_optical_to_body_frd'])
        np.testing.assert_allclose(transform @ [0,0,2,1],[2,0,0,1])

if __name__=='__main__':unittest.main()
