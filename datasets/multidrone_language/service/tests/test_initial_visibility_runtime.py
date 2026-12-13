"""Offline UE-adapter / pre-arm orchestration regressions, no simulator access."""
import copy
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import initial_visibility_ue
from initial_visibility import run_gate
from single_target_camera import SingleTargetCameraRig
from test_single_target_phase import task, compile_plan
from test_landmark_framing import FakeSocketCamera


class UEAdapter(unittest.TestCase):
    def query(self, hidden=False, missing_property=False, floor_visible=None):
        class Vector:
            def __init__(self, x, y, z): self.x,self.y,self.z=x,y,z
        class Actor:
            def __init__(self,name,pos): self.name,self.pos=name,pos
            def get_name(self): return self.name
            def get_actor_location(self): return self.pos
            def get_actor_bounds(self, *_): return self.pos,Vector(50,50,100)
            def get_editor_property(self, name):
                if missing_property: raise AttributeError('hidden unavailable')
                assert name=='hidden'
                return hidden
            # Deliberately no is_hidden(): it is not available on this UE build.
        target=Actor('Mailbox',Vector(1000,0,0));drone=Actor('Drone1',Vector(0,0,0));calls=[]
        actors=[target,drone]
        if floor_visible is not None:
            floor=Actor('StaticMeshActor_UAID_70208409E68335F700_2069270985',Vector(0,0,0))
            floor.get_path_name=lambda:'/Game/Map/Big_City_LVL.Big_City_LVL:PersistentLevel.'+floor.name
            floor.static_mesh_component=NS(get_editor_property=lambda key:floor_visible)
            floor.get_components_by_class=lambda _: [floor.static_mesh_component]
            actors.append(floor)
        def trace(world,start,end,channel,complex_trace,ignored,draw,ignore_self):
            calls.append((complex_trace,ignored,ignore_self))
            return NS(to_dict=lambda:{'hit_actor':target,'blocking_hit':True,'initial_overlap':False,'impact_point':end})
        ue=NS(find_object=lambda *_:object(), Actor=Actor, PrimitiveComponent=object, Vector=Vector,
              GameplayStatics=NS(get_all_actors_of_class=lambda *_:actors),
              TraceTypeQuery=NS(TRACE_TYPE_QUERY1=1),DrawDebugTrace=NS(NONE=0),
              SystemLibrary=NS(line_trace_single=trace))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);request={'result_path':str(p/'result.json'),'nonce':'fresh','resolution_sha256':'plan',
                'target_actor_name':'Mailbox','cameras':{'Drone1':{'body_world_ned_m':[0,0,0],'position_world_ned_m':[.46,0,0]}}}
            (p/'request.json').write_text(json.dumps(request))
            with patch.dict('sys.modules',{'unreal':ue}):initial_visibility_ue.run(p/'request.json')
            return json.loads((p/'result.json').read_text()),calls,drone
    def test_actual_hidden_property_and_exact_actor_identity(self):
        r,calls,own=self.query();self.assertNotIn('error',r);self.assertIs(r['target']['hidden'],False)
        self.assertEqual(len(calls),18)
        self.assertTrue(all(ignored==([] if complex_trace else [own]) and ignore_self is False for complex_trace,ignored,ignore_self in calls))
        self.assertEqual({t['actor_name'] for ray in r['vehicles']['Drone1']['rays'] for t in ray['traces']},{'Mailbox'})
    def test_hidden_actor_is_reported_not_assumed_visible(self):
        self.assertIs(self.query(hidden=True)[0]['target']['hidden'],True)
    def test_collision_only_floor_filtered_only_while_not_rendered(self):
        for visible in (False, True):
            r,calls,own=self.query(floor_visible=visible)
            self.assertNotIn('error',r)
            self.assertEqual(len(r['optical_only_ignored_actors']),int(not visible))
            for exact,ignored,_ in calls:
                self.assertEqual(own in ignored,not exact)
                self.assertEqual(len(ignored),int(not exact)+int(not visible))
    def test_floor_allowlist_accepts_only_attached_instance_segmentation_proxy(self):
        import native_surface_target_ue
        name = 'StaticMeshActor_UAID_70208409E68335F700_2069270985'
        path = '/Game/Map/Big_City_LVL.Big_City_LVL:PersistentLevel.' + name
        main = NS(get_editor_property=lambda _: False)
        def proxy(parent, kind='/Script/AirSim.AnnotationComponent', name='InstanceSegmentation_Cube'):
            return NS(get_class=lambda: NS(get_path_name=lambda: kind),
                      get_name=lambda: name, get_attach_parent=lambda: parent)
        for probe in (initial_visibility_ue, native_surface_target_ue):
            for other, ok in (([proxy(main)], True), ([proxy(object())], False),
                              ([proxy(main, kind='/Script/Engine.StaticMeshComponent')], False),
                              ([proxy(main), proxy(main, name='other_annotation')], False)):
                with self.subTest(probe=probe.__name__, expected=ok):
                    floor = NS(get_name=lambda: name, get_path_name=lambda: path,
                               static_mesh_component=main, get_components_by_class=lambda _: [main, *other])
                    self.assertEqual(list(probe.optical_only_floors([floor], object)), [floor] if ok else [])

    def test_unavailable_hidden_property_fails_closed(self):
        r,calls,_=self.query(missing_property=True);self.assertIn('error',r);self.assertFalse(calls)


class Fleet:
    def __init__(self, plan):
        self.plan=plan;self.cameras={};self.timestamp=123456789;self.mode='success';self.cancel=None
        self.landed=0;self.calls=[]
        for i,s in enumerate(plan['request']['spawn_positions_ned_m']):
            f=FakeSocketCamera();f.bp=[-118.,-6.+3*i,5.1];self.cameras[s['vehicle_name']]=f
        self.api=copy.copy(f.api);self.api.ImageRequest=lambda *args:args;self.api.ImageType=NS(Scene=0)
    def simIsPause(self):return True
    def getMultirotorState(self,vehicle_name):
        s=self.cameras[vehicle_name].getMultirotorState();s.timestamp=self.timestamp;s.landed_state=self.landed
        s.kinematics_estimated.linear_velocity=self.api.Vector3r(0,0,0);return s
    def simGetCameraInfo(self,*args,vehicle_name):return self.cameras[vehicle_name].simGetCameraInfo(*args)
    def simSetCameraPose(self,*args,vehicle_name):return self.cameras[vehicle_name].simSetCameraPose(*args)
    def simGetImages(self,*args,vehicle_name):
        self.calls.append(('capture',vehicle_name));im=self.cameras[vehicle_name].response();im.time_stamp=self.timestamp
        if self.mode=='unsynchronized' and vehicle_name=='Drone4':im.time_stamp+=1
        return [im]
    def simRunConsoleCommand(self,cmd):
        self.calls.append(('probe',cmd))
        if self.mode=='cancel':self.cancel.set();return True
        if self.mode=='timeout':return True
        d=Path(cmd[3:]).parent;req=json.loads((d/'geometry-request.json').read_text());r=self.plan['instruction_resolution']
        center=r['actor_world_ned_m'][:];center[2]-=1
        target={'name':r['target_actor_name'],'actor_world_ned_m':r['actor_world_ned_m'],
                'bounds_center_world_ned_m':center,'bounds_extent_m':[.5,.5,1.],'hidden':False}
        evidence={'nonce':req['nonce'],'resolution_sha256':req['resolution_sha256'],'target':target,'vehicles':{}}
        for n in self.cameras:
            evidence['vehicles'][n]={'body_registration_error_m':0.,'rays':[
                {'index':i,'sample_world_ned_m':center,'traces':[{'complex':c,'blocking_hit':True,
                 'actor_name':target['name'],'start_penetrating':False} for c in (False,True)]} for i in range(9)]}
        if self.mode=='ue_error':evidence['error']='mock UE interface exception'
        Path(req['result_path']).write_text(json.dumps(evidence));return True


class GateIntegration(unittest.TestCase):
    def setUp(self):
        self.plan=compile_plan(task(target='邮箱附近',formation='一字'))
        self.client=Fleet(self.plan);self.origins={n:[0,0,0] for n in self.client.cameras}
        self.rig=SingleTargetCameraRig(self.client,self.client.api,self.plan,list(self.origins),self.origins)
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.path=Path(self.temp.name)
        mock=patch('initial_visibility._archive_frame',return_value={'mock_archive':True});mock.start();self.addCleanup(mock.stop)
    def gate(self,**kwargs):return run_gate(self.client,self.client.api,self.plan,self.origins,self.rig,self.path,**kwargs)
    def test_success_sets_verified_only_after_full_fleet_and_first_frame(self):
        r=self.gate();self.assertTrue(r['pass']);self.assertTrue(self.rig.initial_visibility_verified)
        self.assertEqual(len([c for c in self.client.calls if c[0]=='capture']),8)
        for n in self.origins:
            im=self.client.simGetImages(vehicle_name=n)[0];self.rig.observe(n,im,self.plan['phases'][0])
        self.assertEqual(self.rig.first_frame_verified,set(self.origins))
    def test_first_video_timestamp_mismatch_rejected(self):
        self.gate();im=self.client.simGetImages(vehicle_name='Drone1')[0];im.time_stamp+=1
        with self.assertRaisesRegex(RuntimeError,'first flight-video frame'):self.rig.observe('Drone1',im,self.plan['phases'][0])
        self.assertNotIn('Drone1',self.rig.first_frame_verified)
    def test_first_video_pose_mismatch_rejected(self):
        self.gate();im=self.client.simGetImages(vehicle_name='Drone1')[0];im.camera_position.x_val+=.02
        with self.assertRaisesRegex(RuntimeError,'first flight-video frame'):self.rig.observe('Drone1',im,self.plan['phases'][0])
    def test_first_video_orientation_mismatch_rejected(self):
        self.gate();im=self.client.simGetImages(vehicle_name='Drone1')[0];im.camera_orientation=self.client.api.Quaternionr(0,0,1,0)
        with self.assertRaisesRegex(RuntimeError,'first flight-video frame'):self.rig.observe('Drone1',im,self.plan['phases'][0])
    def test_ue_exception_persists_failure_and_cannot_verify(self):
        self.client.mode='ue_error'
        with self.assertRaises(RuntimeError):self.gate()
        r=json.loads((self.path/'initial-visibility-report.json').read_text());self.assertFalse(r['pass']);self.assertFalse(self.rig.initial_visibility_verified)
    def test_timeout_fails_closed(self):
        self.client.mode='timeout'
        with self.assertRaisesRegex(RuntimeError,'超时'):self.gate(timeout_s=0)
        self.assertFalse(self.rig.initial_visibility_verified)
    def test_cancellation_while_awaiting_ue_fails_closed(self):
        self.client.mode='cancel';self.client.cancel=threading.Event()
        with self.assertRaisesRegex(RuntimeError,'取消'):self.gate(cancel=self.client.cancel)
        self.assertFalse(self.rig.initial_visibility_verified)
    def test_airborne_rejected_before_rendering(self):
        self.client.landed=1
        with self.assertRaisesRegex(RuntimeError,'落地静止'):self.gate()
        self.assertFalse(self.client.calls)
    def test_unsynchronized_initial_images_rejected(self):
        self.client.mode='unsynchronized'
        with self.assertRaisesRegex(RuntimeError,'不同步'):self.gate()
        self.assertFalse(self.rig.initial_visibility_verified)


class SpawnVariants(unittest.TestCase):
    def setUp(self):
        from landmark_environment import load_layout
        from test_multidrone_landmark_instruction import ROOT
        self.layout=copy.deepcopy(load_layout(ROOT))
    def test_old_and_new_four_drone_profiles_still_match(self):
        from landmark_environment import validate,matches_request
        profiles=[p for p in self.layout['spawn_profiles'] if p['drone_count']==4]
        self.assertGreaterEqual(len(profiles),2);validate(self.layout)
        for p in profiles:
            self.assertTrue(matches_request(self.layout,{'scene_id':'citysample','drone_count':4,'spawn_positions_ned_m':p['spawn_positions_ned_m']}))
    def test_unregistered_positions_still_rejected(self):
        from landmark_environment import matches_request
        p=copy.deepcopy(next(p for p in self.layout['spawn_profiles'] if p['drone_count']==4));p['spawn_positions_ned_m'][0]['x']+=.1
        self.assertFalse(matches_request(self.layout,{'scene_id':'citysample','drone_count':4,'spawn_positions_ned_m':p['spawn_positions_ned_m']}))
    def test_duplicate_profile_id_rejected(self):
        from landmark_environment import validate,LandmarkEnvironmentError
        self.layout['spawn_profiles'].append(copy.deepcopy(self.layout['spawn_profiles'][0]))
        with self.assertRaises(LandmarkEnvironmentError):validate(self.layout)
    def test_missing_profile_id_rejected(self):
        from landmark_environment import validate,LandmarkEnvironmentError
        self.layout['spawn_profiles'][0].pop('id')
        with self.assertRaises(LandmarkEnvironmentError):validate(self.layout)

if __name__=='__main__':unittest.main()
