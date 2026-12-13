"""Airborne initialization must retain the existing landmark flight contract."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from planner import compile_plan, InputError
from automatic_altitude import resolve, require_resolved
from airborne_start import CHECKS, new_report
from initial_visibility import run_gate
from single_target_camera import SingleTargetCameraRig
from test_initial_visibility_runtime import Fleet
from test_landmark_framing import qyaw
from test_single_target_phase import task

DATA = Path(__file__).resolve().parents[2]


def airborne_request(ground, formation='triangle', yaw=90., z=-5.):
    req = copy.deepcopy(ground)
    rows = req.pop('spawn_positions_ned_m')
    req['initial_state'] = {'mode':'airborne_formation', 'formation':formation,
        'heading_degrees':yaw, 'center_world_ned_m':[
            sum(p[k] for p in rows)/len(rows) for k in ('x','y')]+[z]}
    req['instruction'] = req['instruction'].replace('起飞', '')
    return req


class AirborneLandmark(unittest.TestCase):
    def test_circle_landmark_preserves_centroid_slots_and_stop_contract(self):
        for n in (3,4,5):
            req=airborne_request(self.request(),formation='circle',yaw=68,z=3)
            req['drone_count']=n
            req['instruction']='圆形编队，飞到路口圆柱广告牌前方，停止。'
            plan=compile_plan(req)
            rows=plan['request']['spawn_positions_ned_m']
            initial=req['initial_state']['center_world_ned_m']
            goal=plan['instruction_resolution']['goal_world_ned_xy_m']
            targets=plan['phases'][0]['targets']
            for i,k in enumerate(('x','y')):
                self.assertAlmostEqual(sum(p[k] for p in rows)/n,initial[i])
                self.assertAlmostEqual(sum(p[i] for p in targets.values())/n,goal[i])
                for row in rows:
                    self.assertAlmostEqual(targets[row['vehicle_name']][i]-goal[i],row[k]-initial[i])
            self.assertEqual([p['kind'] for p in plan['phases']],['move','hover'])
            self.assertTrue(all(p['hold_s']==0 for p in plan['phases']))
            self.assertEqual(plan['terminal_contract']['completion_trigger'],'complete_fleet_centroid_arrived_and_stopped')
            self.assertTrue(plan['terminal_contract']['initial_visibility']['all_vehicles_required'])

    def request(self):
        return json.loads((DATA/'system/tree_spawn_visibility_fix_20261110/tree-triangle.request.json').read_text()) | {'safety_confirmed':True}

    def test_same_landmark_goal_arrival_and_motion_policy_without_takeoff(self):
        ground = self.request()
        old = compile_plan(ground)
        req = airborne_request(ground)
        p = compile_plan(req)
        self.assertEqual(p['request']['instruction'], req['instruction'])
        self.assertEqual([x['single_target_role'] for x in p['phases']], ['transit','forward_verify'])
        self.assertTrue(all(x['hold_s']==0 for x in p['phases']))
        for key in ('goal_world_ned_xy_m','landmark_id','arrival_contract','semantic_arrival'):
            self.assertEqual(p['instruction_resolution'][key],old['instruction_resolution'][key])
        self.assertEqual(p['instruction_resolution']['outbound_phase_indices'],[0])
        self.assertEqual(p['instruction_resolution']['formation_motion_policy']['heading_source'], 'current_safe_route_tangent')
        self.assertEqual(p['terminal_contract']['completion_trigger'],'complete_fleet_centroid_arrived_and_stopped')
        self.assertFalse(p['terminal_contract']['return_to_spawn'])
        self.assertEqual(p['terminal_contract']['initial_visibility']['heading_phase_index'],0)
        self.assertFalse(p['execution_ready'])

    def test_unknown_region_forged_slots_and_different_formation_rejected(self):
        req=airborne_request(self.request())
        wrong=copy.deepcopy(req);wrong['initial_state']['center_world_ned_m'][0]+=1
        with self.assertRaises(InputError):compile_plan(wrong)
        wrong=copy.deepcopy(req);wrong['initial_state']['formation']='v'
        with self.assertRaises(InputError):compile_plan(wrong)
        wrong=compile_plan(req)['request'];wrong['spawn_positions_ned_m'][0]['x']+=.1
        with self.assertRaises(InputError):compile_plan(wrong)

    def test_takeoff_return_and_post_stop_actions_not_silently_removed(self):
        req=airborne_request(self.request())
        for text in [self.request()['instruction'], req['instruction']+'返回出生点。',
                     req['instruction']+'拍照。',req['instruction'].replace('停止','落地')]:
            with self.subTest(text=text), self.assertRaises(InputError):
                compile_plan(dict(req,instruction=text))

    def test_measured_altitude_uses_real_ground_not_airborne_home_z(self):
        pending=compile_plan(airborne_request(self.request()))
        names=[p['vehicle_name'] for p in pending['request']['spawn_positions_ned_m']]
        origins={p['vehicle_name']:[p[k] for k in ('x','y','z')] for p in pending['request']['spawn_positions_ned_m']}
        ground=dict.fromkeys(names,5.6)
        clouds={n:np.empty((0,3)) for n in names}
        sensors={n:{'lidar_timestamp_ns':123,'lidar_age_s':0.,'motion_compensated':True} for n in names}
        offsets={n:[.46,0,0] for n in names}
        result=resolve(pending,ground,origins,origins,clouds,sensors,{},camera_offsets=offsets)
        require_resolved(result)
        expected=min(pending['instruction_resolution']['landmark_geometry_3d']['top_world_ned_z_m']-2.,3.6)
        for phase in result['phases']:
            for target in phase['targets'].values(): self.assertAlmostEqual(target[2],expected)
        self.assertEqual(result['request']['spawn_positions_ned_m'],pending['request']['spawn_positions_ned_m'])
        self.assertEqual(len(result['phases']),2)
        # An obstacle at the old fixed-heading slot must cause actual route
        # adjustment (heading or altitude), not rejection of every heading.
        clouds[names[0]]=np.array([result['phases'][0]['targets'][names[0]]])
        report={}
        resolve(pending,ground,origins,origins,clouds,sensors,report,camera_offsets=offsets)
        from automatic_altitude import blocked_segment
        for path in report['observed_route']['vehicle_paths'].values():
            for start,end in zip(path,path[1:]):
                self.assertFalse(blocked_segment(clouds[names[0]],start,end))

    def test_visible_airborne_fleet_requires_current_initialization_and_control(self):
        ground=task(target='邮箱附近',formation='一字')
        # Existing helper uses an explicit ground height; this task requests no height.
        import re
        ground['instruction']=re.sub(r'起飞\d+(?:\.\d+)?米','起飞',ground['instruction'])
        req=airborne_request(ground,formation='line',yaw=0,z=2.)
        plan=compile_plan(req)
        client=Fleet(plan);client.landed=1
        origins={p['vehicle_name']:[p[k] for k in ('x','y','z')] for p in plan['request']['spawn_positions_ned_m']}
        for camera in client.cameras.values():camera.bp=[0,0,0];camera.bq=qyaw(0)
        client.isApiControlEnabled=lambda **kw:True
        original=client.getMultirotorState
        def state(**kw):
            s=original(**kw);s.kinematics_estimated.angular_velocity=client.api.Vector3r(0,0,0);return s
        client.getMultirotorState=state
        report=new_report(plan['request'],'test',45)
        report['checks']={k:k!='sensors_ready_and_causal' for k in CHECKS}
        for valid in (False,True):
            rig=SingleTargetCameraRig(client,client.api,plan,list(origins),origins)
            with tempfile.TemporaryDirectory() as d, patch('initial_visibility._archive_frame',return_value={}):
                if not valid:
                    with self.assertRaisesRegex(RuntimeError,'缺少本次完整初态'):
                        run_gate(client,client.api,plan,origins,rig,d)
                    self.assertFalse(client.calls)
                else:
                    result=run_gate(client,client.api,plan,origins,rig,d,initialization_report=report)
                    self.assertTrue(result['pass'])
                    self.assertFalse(result['check_before_arming'])
                    self.assertTrue(result['check_before_task_recording'])


if __name__=='__main__':unittest.main()
