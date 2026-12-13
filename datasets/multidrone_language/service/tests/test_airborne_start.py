"""Offline protocol tests. The fake client does not simulate flight physics."""
import copy
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cosysairsim as airsim
import airborne_start as start
from planner import compile_plan, InputError, normalize_request
from runtime import Collector, settings_for


def request(text='保持一字编队悬停0.3秒。', formation='line', n=3, yaw=0, z=-5):
    return {'scene_id':'soulcity', 'instruction_class':'F', 'instruction':text,
            'drone_count':n, 'safety_confirmed':True,
            'initial_state':{'mode':'airborne_formation','formation':formation,
                'center_world_ned_m':[10,20,z], 'heading_degrees':yaw},
            'capture':{'obstacle_avoidance_enabled':False,'third_person_native_resolution':'1920×1080'},
            'collection_context':{'profile_id':'swarmflow_atomic_v1','protocol_version':'20261110-airborne3',
                                  'task_id':'M01','attempt_id':'synthetic-only'}}


class FakeClient:
    def __init__(self, req):
        self.req = req
        self.stamp = 1_000_000_000
        self.armed, self.control, self.calls = set(), set(), []
        self.paused = True
        self.client = NS(call=self.rpc)
        self.drift, self.speed, self.surface, self.overlap = 0., 0., 6., False
        self.sensor_future, self.sensor_label = False, 'flat'

    def rpc(self, method, offsets, name):
        assert method == 'simSweepVehicleMotionV1'
        return [[1, int(self.overlap), 0,0,0, 0,0,0, 1, int(self.overlap),self.drift,0,0] for _ in offsets]

    def getMultirotorState(self, vehicle_name):
        return NS(timestamp=self.stamp, landed_state=airsim.LandedState.Landed,
            kinematics_estimated=NS(position=airsim.Vector3r(self.drift,0,0),
                linear_velocity=airsim.Vector3r(self.speed,0,0), angular_velocity=airsim.Vector3r(),
                orientation=airsim.euler_to_quaternion(0,0,math.radians(self.req['initial_state']['heading_degrees']))))

    def getLidarData(self, lidar_name, vehicle_name):
        origin=next(p for p in self.req['spawn_positions_ned_m'] if p['vehicle_name']==vehicle_name)
        return NS(time_stamp=self.stamp+(1 if self.sensor_future else 0),
            point_cloud=[v for x in range(-4,5) for y in range(-4,5)
                         for v in (float(x)+self.drift,float(y),self.surface-origin['z'])],
            groundtruth=['landing_grid_v1:'+self.sensor_label]*81)

    def enableApiControl(self, enabled, vehicle_name):
        self.calls.append(('control', enabled, vehicle_name))
        (self.control.add if enabled else self.control.discard)(vehicle_name)

    def isApiControlEnabled(self, vehicle_name): return vehicle_name in self.control

    def armDisarm(self, enabled, vehicle_name):
        self.calls.append(('arm', enabled, vehicle_name))
        (self.armed.add if enabled else self.armed.discard)(vehicle_name)
        return True

    def moveByVelocityAsync(self, *args, **kw): self.calls.append(('velocity', args, kw))
    def simContinueForTime(self, seconds):
        assert len(self.armed)==self.req['drone_count'], 'Physics advanced before airborne hold was armed'
        self.calls.append(('step',seconds));self.stamp+=round(seconds*1e9)
    def simPause(self, paused): self.paused=paused
    def simIsPause(self): return self.paused
    def simGetCollisionInfo(self, vehicle_name): return NS(has_collided=False,time_stamp=0)
    def simRunConsoleCommand(self, command): return True
    def reset(self): self.calls.append(('reset',))


class AirbornePlanTests(unittest.TestCase):
    def test_centered_slots_for_all_supported_sizes_and_headings(self):
        for n in range(3,11):
            for form in ('line','column','v','circle') + (('triangle',) if n==3 else ()):
                for yaw in (-180,0,90):
                    raw=request(formation=form,n=n,yaw=yaw)
                    req=normalize_request(raw)
                    rows=req['spawn_positions_ned_m']
                    for k,center in zip(('x','y','z'),(10,20,-5)):
                        self.assertAlmostEqual(sum(p[k] for p in rows)/n,center)
                    self.assertEqual(req,normalize_request(req))
                    if form == 'circle':
                        self.assertGreaterEqual(min(math.dist([a[k] for k in ('x','y','z')],
                            [b[k] for k in ('x','y','z')]) for i,a in enumerate(rows) for b in rows[i+1:]),3-1e-9)
                    config=settings_for(req)
                    for vehicle in config['Vehicles'].values():
                        self.assertEqual(vehicle['Yaw'],yaw)
                        self.assertEqual(vehicle['DefaultVehicleState'],'Armed')
                        self.assertIn('collection_landing_clearance',vehicle['Sensors'])

    def test_no_takeoff_or_initial_reformation_and_no_required_landing(self):
        plan=compile_plan(request('保持一字编队向前飞行3米，悬停1秒。'))
        self.assertEqual(len(plan['phases']),2)
        self.assertEqual(plan['terminal_mode'],'airborne_hold')
        self.assertEqual(plan['phases'][0]['targets']['Drone1'],[13,17,-5])
        self.assertEqual(plan['request']['instruction'],'保持一字编队向前飞行3米，悬停1秒。')

    def test_translation_direction_is_bound_to_initial_heading(self):
        p=compile_plan(request('保持横队向前飞行2米。',yaw=90))
        for row in p['request']['spawn_positions_ned_m']:
            target=p['phases'][0]['targets'][row['vehicle_name']]
            self.assertAlmostEqual(target[0],row['x'])
            self.assertAlmostEqual(target[1],row['y']+2)

    def test_descend_cannot_become_an_implicit_landing(self):
        p=compile_plan(request('保持横队下降10米。'))
        with self.assertRaisesRegex(RuntimeError,'最小净空'):
            start.resolve_surfaces(p,{f'Drone{i}':0 for i in range(1,4)})

    def test_reformation_begins_at_source_and_is_an_actual_action(self):
        p=compile_plan(request('从一字变为三角编队。'))
        self.assertEqual(p['request']['initial_state']['formation'],'line')
        self.assertEqual(len(p['phases']),1)
        self.assertEqual(p['phases'][0]['name'],'编队：triangle')
        self.assertNotEqual(p['phases'][0]['targets']['Drone1'],[10,17,-5])
        with self.assertRaisesRegex(InputError,'初始队形'):
            compile_plan(request('保持三角编队向前飞行1米。'))

    def test_vertical_goals_remain_world_fixed_when_surface_is_resolved(self):
        req=request('保持一字编队上升2米，下降1米，降落。')
        req['capture']['obstacle_avoidance_enabled']=True
        p=compile_plan(req)
        ground={n:8. for n in p['phases'][0]['targets']}
        resolved=start.resolve_surfaces(p,ground)
        self.assertEqual([phase['targets']['Drone1'][2] for phase in resolved['phases']],[-7,-6,8])
        self.assertEqual(p['phases'][-1]['targets']['Drone1'][2],-6)
        self.assertEqual(resolved['terminal_mode'],'land')

    def test_bad_spawn_unknown_semantics_and_takeoff_fail_explicitly(self):
        for text in ('一字起飞3米然后降落。','一字编队飞到邮箱前方。','一字编队不要降落。'):
            with self.subTest(text=text),self.assertRaises(InputError): compile_plan(request(text))
        for key,value in (('formation','random'),('heading_degrees',True),('center_world_ned_m',[0,float('nan'),0])):
            req=request();req['initial_state'][key]=value
            with self.assertRaises(InputError): normalize_request(req)
        req=normalize_request(request());req['spawn_positions_ned_m'][0]['z']+=.01
        with self.assertRaises(InputError):normalize_request(req)
        with self.assertRaises(InputError):normalize_request(request(n=4,formation='triangle'))

    def test_legacy_requests_keep_ground_path(self):
        from test_service import request as legacy
        plan=compile_plan(legacy())
        self.assertNotIn('initialization',plan)
        self.assertIn('起飞',plan['phases'][0]['name'])
        self.assertEqual(plan['phases'][-1]['kind'],'land')


class StartupTests(unittest.TestCase):
    def run_start(self, c, report=None):
        req=c.req
        origins={p['vehicle_name']:[p[k] for k in ('x','y','z')] for p in req['spawn_positions_ned_m']}
        report=report if report is not None else start.new_report(req,'synthetic-episode',44)
        ground=start.initialize(c,req,origins,threading.Event(),airsim,None,report)
        return report,ground

    def test_measured_airborne_gate_works_with_positive_world_z_and_raw_landed_enum(self):
        c=FakeClient(normalize_request(request(yaw=90,z=3)))
        report,ground=self.run_start(c)
        self.assertEqual(set(ground.values()),{6})
        self.assertTrue(report['checks']['all_agents_airborne'])
        self.assertFalse(report['checks']['sensors_ready_and_causal'])
        self.assertFalse(report['pass'])  # No RGB/atomic start yet.
        self.assertGreaterEqual(report['stable_duration_s'],.5)
        self.assertEqual(c.calls[0][0],'control')
        self.assertFalse(any(call[0] in ('takeoff','teleport') for call in c.calls))
        json.dumps(report,allow_nan=False)

    def test_overlap_pose_drift_unstable_control_and_bad_surface_fail(self):
        for field,value in (('overlap',True),('drift',.6),('speed',.2),
                            ('surface',-4),('sensor_future',True),('sensor_label','miss')):
            c=FakeClient(normalize_request(request()));setattr(c,field,value)
            report=start.new_report(c.req,'synthetic',44)
            with self.subTest(field=field),self.assertRaises(RuntimeError):self.run_start(c,report)
            self.assertFalse(report['pass'])

    def test_failed_birth_clearance_keeps_measured_evidence(self):
        c=FakeClient(normalize_request(request(z=3)))
        c.surface=4.559
        report=start.new_report(c.req,'synthetic',44)
        with self.assertRaisesRegex(RuntimeError, r'Drone1.*1\.559m.*2\.00m'):
            self.run_start(c,report)
        row=report['sensors']['Drone1']
        self.assertAlmostEqual(row['clearance_m'],1.559)
        self.assertEqual(row['minimum_clearance_m'],2.)
        self.assertFalse(row['clearance_pass'])
        self.assertIn('Drone1',report['vehicles'])
        self.assertFalse(report['pass'])

    def test_rgb_requires_all_cameras_real_dimensions_and_causal_timestamps(self):
        req=normalize_request(request());n=['Drone1','Drone2','Drone3']
        data=bytes(1920*1080*3)
        def groups(stamp):
            return [('batch',[(k,'0') for k in [*n,'overview']],
                [NS(width=1920,height=1080,time_stamp=stamp,image_data_uint8=data) for _ in range(4)],0,0)]
        self.assertEqual(len(start.verify_rgb(groups(100_000_000),n,req,100_000_000)),4)
        for stamp in (0,1,100_000_001):
            with self.assertRaises(RuntimeError):start.verify_rgb(groups(stamp),n,req,100_000_000)
        bad=groups(100_000_000);bad[0][2].pop()
        with self.assertRaises(RuntimeError):start.verify_rgb(bad,n,req,100_000_000)


class CollectorIntegrationTests(unittest.TestCase):
    def run_fake(self, tmp, bad_start=False, bad_rgb=False, avoidance_enabled=False, framing_active=False, resolution=None, *, site_plan=None, client_factory=FakeClient, configure_fixture=None):
        raw=request();raw['capture']['obstacle_avoidance_enabled']=avoidance_enabled
        if resolution is not None:
            raw['capture'].update(fpv_native_resolution=resolution,third_person_native_resolution=resolution)
        plan=site_plan if site_plan is not None else compile_plan(raw)
        c=client_factory(plan['request']);c.overlap=bad_start
        avoidance=Mock(navigator=None,ground_planes={},stats={'sensor_reads':0,'sensor_failures':0})
        def read_points(client,name,state,position,ground,calibrate_ground=False,peer_names=()):
            assert calibrate_ground is False, 'Airborne reset must never use near-body ground calibration'
            avoidance.stats['sensor_reads']+=1
            return [],{'lidar_timestamp_ns':c.stamp,'lidar_age_s':0}
        avoidance.read_points.side_effect=read_points
        avoidance.apply.side_effect=lambda client,states,positions,ground,commands,**kw:(commands,{})
        manager=Mock();manager.ensure.return_value=settings_for(plan['request'])
        manager.state={}  # No streaming report in this isolated scene-manager fixture.
        if site_plan is not None:
            import numpy as np
            from swarm_navigation import SwarmNavigation
            manager.state={'ambient_population':{'preview_comparison':{'pass':True}}}
            avoidance.navigator=SwarmNavigation();avoidance.world_clouds={n:np.empty((0,3)) for n in c.listVehicles()}
            def navigation(client,states,positions,ground,commands,targets,phase,kind):
                adjusted,_=avoidance.navigator.update(states,positions,commands,targets,phase,kind)
                return adjusted,{}
            avoidance.apply.side_effect=navigation
        manager.status.return_value={'status':'ready'}
        names=[p['vehicle_name'] for p in plan['request']['spawn_positions_ned_m']]
        from capture_quality import capture_dimensions
        width,height=capture_dimensions(plan['request'],'Drone1')
        data=bytes(width*height*3)
        c.image_calls = []
        class Capture:
            def __init__(self,*a,**kw):pass
            def groups(self):
                c.image_calls.append(c.stamp)
                stamp=c.stamp-(1_000_000_000 if bad_rgb else 0)
                yield ('batch',[(n,'0') for n in [*names,'overview']],
                    [NS(width=width,height=height,time_stamp=stamp,image_data_uint8=data) for _ in range(len(names)+1)],0,0)
        class Sink:
            def __init__(self,path,width,height,**kw):self.width=width;self.height=height;self.frames=0;self.count=0;self.times=[];self.stage_timings={}
            def close(self):pass
            def metrics(self):return {'frames':self.frames,'source_simulation_fps':5.,'max_source_gap_s':.2}
        class Encoder:
            def __init__(self,sinks,*a):self.sinks=sinks
            def submit(self,name,response,zero,captured_at):
                self.sinks[name].frames+=1;self.sinks[name].count+=1
                self.sinks[name].times.append(response.time_stamp)
            def close(self):pass
        rig=Mock();rig.track.return_value={};rig.offset=[0,0,0]
        framing=Mock();framing.controller.active.return_value=framing_active;framing.records={}
        framing.report.return_value={'enabled':False}
        if configure_fixture:configure_fixture(manager,avoidance,c,framing)
        with patch('runtime.client',return_value=c),patch('runtime.apply_collection_lighting',return_value={'policy':'synthetic_test'}),\
             patch('runtime.configure_capture_rendering',return_value={'pass':True}),\
             patch('runtime.ObstacleAvoidance',return_value=avoidance),\
             patch('runtime.assess_ground',side_effect=AssertionError('ground gate called')),\
             patch('runtime.ground_plan',side_effect=AssertionError('ground plan called')),\
             patch('runtime.ImageCapture',Capture),patch('runtime.VideoSink',Sink),\
             patch('runtime.EncoderPipeline',Encoder),patch('runtime.CameraRig',return_value=rig),\
             patch('runtime.LandmarkCameraRig',return_value=framing),patch('runtime.av.open') as media:
            collector=Collector(manager,tmp,plan,Mock(),Mock(),threading.Event())
            def open_video(path):
                m=Mock();m.__enter__=Mock(return_value=NS(streams=NS(video=[NS(
                    frames=collector.sinks[Path(path).parent.name].frames,width=width,height=height,average_rate=5)])))
                m.__exit__=Mock(return_value=False);return m
            media.side_effect=open_video
            report=collector.run()
        c.camera_readbacks=framing.observe_state.call_count
        return c,collector,report

    def test_hold_end_preserves_control_and_excludes_startup_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,collector,quality=self.run_fake(tmp)
            self.assertTrue(quality['pass'],quality['error'])
            initial=json.loads((Path(tmp)/'config/airborne-initialization-report.json').read_text())
            window=json.loads((Path(tmp)/'config/atomic-window.json').read_text())
            with (Path(tmp)/'trajectory/all_drones.csv').open() as handle:
                rows=list(csv.DictReader(handle))
            self.assertEqual(min(int(r['simulation_timestamp_ns']) for r in rows),window['atomic_start_timestamp_ns'])
            self.assertEqual(float(rows[0]['simulation_elapsed_s']),0.)
            self.assertGreater(initial['atomic_start_timestamp_ns'],initial['observations'][0]['timestamp_ns'])
            self.assertTrue(initial['pass']);self.assertTrue(window['completed'])
            self.assertEqual(len(c.armed),3);self.assertEqual(len(c.control),3)
            self.assertFalse(any(call[0]=='arm' and call[1] is False for call in c.calls))
            self.assertNotIn('landed_and_disarmed',quality['checks'])
            self.assertIn('atomic_start',[e['name'] for e in collector.events])

    def test_capture_rate_is_decoupled_from_control_and_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,collector,quality=self.run_fake(tmp,framing_active=True)
            self.assertTrue(quality['pass'], quality)
            sampling=quality['rgb_sampling']
            self.assertEqual(sampling['expected_samples'],2)  # t=0 and .2; terminal state at .3
            self.assertEqual(sampling['control_samples'],16)
            self.assertEqual(len(c.image_calls),3)  # one initialization probe, two training batches
            samples=[json.loads(line) for line in (Path(tmp)/'rgb_samples.jsonl').read_text().splitlines()]
            self.assertEqual([row['slot_index'] for row in samples],[0,1])
            self.assertEqual(c.camera_readbacks,(sampling['control_samples']-sampling['captured_samples'])*3)
            self.assertTrue(all(s['frames']==2 for s in quality['streams'].values()))
            self.assertEqual(collector.update.call_args.kwargs['frames'],2)
            # The phase still completes despite high-rate camera prepare clearing its evidence.
            self.assertGreater(sampling['control_samples'],sampling['captured_samples']*5)

    def test_airborne_hold_with_avoidance_does_not_require_landing_qa(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,quality=self.run_fake(tmp,avoidance_enabled=True)
            self.assertTrue(quality['pass'],quality['error'])
            self.assertTrue(quality['checks']['obstacle_avoidance_healthy'])
            self.assertNotIn('safe_landing_verified',quality['checks'])
            initial=json.loads((Path(tmp)/'config/airborne-initialization-report.json').read_text())
            self.assertEqual(set(initial['support_surface_world_ned_z_m'].values()),{6})

    def test_failed_initialization_retains_evidence_without_training_sinks(self):
        for bad_start,bad_rgb in ((True,False),(False,True)):
            with self.subTest(bad_start=bad_start),tempfile.TemporaryDirectory() as tmp:
                c,collector,quality=self.run_fake(tmp,bad_start,bad_rgb)
                self.assertFalse(quality['pass']);self.assertFalse(collector.sinks)
                initial=json.loads((Path(tmp)/'config/airborne-initialization-report.json').read_text())
                self.assertFalse(initial['pass']);self.assertIsNone(initial['atomic_start_timestamp_ns'])
                self.assertFalse((Path(tmp)/'trajectory/all_drones.csv').exists())


if __name__=='__main__':unittest.main()
