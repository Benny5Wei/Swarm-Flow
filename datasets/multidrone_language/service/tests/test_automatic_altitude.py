import copy
import json
from pathlib import Path
import unittest
import numpy as np
from planner import compile_plan, InputError
from automatic_altitude import resolve, ground_plan, require_resolved
from landmark_altitude import geometry, observation_plane

DATA = Path(__file__).resolve().parents[2]

def request(key='junction_advert', formation='V形'):
    req = json.loads((DATA/'system/all_landmarks_regression_20261106'/f'{key}.request.json').read_text())
    target = {'junction_advert':'路口圆柱广告牌', 'junction_mailboxes':'路口蓝色邮箱组', 'junction_tree':'广场圆形树池'}[key]
    req['instruction'] = f'{formation}编队起飞，飞到{target}前方，悬停3秒，结束任务。'
    return req


def observations(req, shift=0.):
    origins = {p['vehicle_name']:[p[k] for k in ('x','y','z')] for p in req['spawn_positions_ned_m']}
    ground = {n:p[2]+.3+shift for n,p in origins.items()}
    positions = {n:[p[0],p[1],ground[n]] for n,p in origins.items()}
    clouds = {n:np.empty((0,3)) for n in origins}
    sensors = {n:{'lidar_timestamp_ns':123, 'lidar_age_s':0., 'motion_compensated':True} for n in origins}
    return ground, origins, positions, clouds, sensors


def camera_offsets(req):
    return {p['vehicle_name']:[0.,0.,-.4] for p in req['spawn_positions_ned_m']}


class AutoAltitudeTests(unittest.TestCase):
    def test_geometry_registration_exposes_pending_and_measured_records(self):
        from map_landmark_instruction import load_catalog
        rows={r['landmark_id']:r for r in load_catalog()['landmarks']}
        known=geometry(rows['citysample.native_sfd_long_001'])
        self.assertEqual(known['status'],'registered_actor_bounds')
        self.assertAlmostEqual(known['middle_world_ned_m'][2],-5.878989067077637)
        pending=geometry(rows['citysample.arch_entrance_001'])
        self.assertEqual(pending['status'],'pending_measurement')
        self.assertIsNone(pending['middle_world_ned_m'])

    def test_middle_plane_respects_camera_offset_ground_and_ceiling(self):
        policy={'desired_camera_world_ned_z_m':3.,'minimum_height_m':2.,'maximum_height_m':30.}
        camera_z,body,heights=observation_plane(policy,{'Drone1':5.6,'Drone2':5.6},
                                                {'Drone1':[0.,0.,-.4],'Drone2':[0.,0.,-.6]})
        self.assertAlmostEqual(camera_z,3.)
        self.assertAlmostEqual(body['Drone1'],3.4)
        self.assertAlmostEqual(body['Drone2'],3.6)
        self.assertTrue(all(h>=2 for h in heights.values()))
        policy['desired_camera_world_ned_z_m']=-40.
        with self.assertRaisesRegex(ValueError,'30米上限'):
            observation_plane(policy,{'Drone1':5.6},{'Drone1':[0.,0.,-.4]})

    def test_matrix_pending_original_label_and_contract(self):
        for key, form in [('junction_advert','V形'),('junction_mailboxes','V形'),('junction_tree','三角')]:
            req=request(key,form); before=copy.deepcopy(req); plan=compile_plan(req)
            self.assertEqual(req,before)
            self.assertEqual(plan['request']['instruction'],req['instruction'])
            self.assertFalse(plan['execution_ready'])
            with self.assertRaises(ValueError):require_resolved(plan)
            self.assertFalse(plan['terminal_contract']['return_to_spawn'])
            self.assertNotIn('land',[p['kind'] for p in plan['phases']])
            self.assertTrue(plan['terminal_contract']['semantic_arrival']['complete_fleet_required'])

    def test_registered_middle_altitude_and_ground_shift(self):
        req=request(); pending=compile_plan(req)
        expected_z=pending['instruction_resolution']['landmark_geometry_3d']['middle_world_ned_m'][2]
        for shift in (0.,3.):
            obs=observations(req,shift); report={}
            result=resolve(pending,*obs,report,camera_offsets=camera_offsets(req))
            require_resolved(result)
            expected_camera_z=min(expected_z,min(value-2.+camera_offsets(req)[name][2] for name,value in obs[0].items()))
            self.assertEqual(report['selected_camera_world_ned_z_m'],expected_camera_z)
            self.assertFalse(report['unobserved_space_certified'])
            self.assertEqual(result['instruction_resolution']['goal_world_ned_xy_m'],pending['instruction_resolution']['goal_world_ned_xy_m'])
            arrival=result['instruction_resolution']['arrival_hover_phase_index']
            for name,p in result['phases'][arrival]['targets'].items():
                self.assertAlmostEqual(p[2]+camera_offsets(req)[name][2],expected_camera_z)
                self.assertGreaterEqual(obs[0][name]-p[2],2.)

    def test_obstacle_changes_height_not_goal(self):
        req=request(); pending=compile_plan(req); obs=observations(req)
        end=pending['phases'][pending['instruction_resolution']['arrival_hover_phase_index']]['targets']['Drone1']
        obs[3]['Drone1']=np.array([end])
        report={}
        with self.assertRaisesRegex(ValueError,'无满足'):
            resolve(pending,*obs,report,camera_offsets=camera_offsets(req))
        self.assertTrue(any(r['observed_collision'] for r in report['candidates']))
        self.assertEqual(pending['instruction_resolution']['goal_world_ned_xy_m'],compile_plan(req)['instruction_resolution']['goal_world_ned_xy_m'])

    def test_obstruction_at_spawn_fails_without_fallback(self):
        req=request(); obs=observations(req)
        obs[3]['Drone1']=np.array([obs[2]['Drone1']]);report={}
        with self.assertRaisesRegex(ValueError,'无满足'):resolve(compile_plan(req),*obs,report,camera_offsets=camera_offsets(req))
        self.assertEqual(report['status'],'failed')
        self.assertNotIn('selected_height_m',report)

    def test_missing_stale_and_malformed_observations_rejected(self):
        for kind in ('missing','stale','nan'):
            req=request();obs=observations(req)
            if kind=='missing':obs[4].pop('Drone1')
            if kind=='stale':obs[4]['Drone1']['lidar_age_s']=.6
            if kind=='nan':obs[3]['Drone1']=np.array([[float('nan'),0,0]])
            with self.assertRaises(ValueError):resolve(compile_plan(req),*obs,{})

    def test_explicit_height_unchanged(self):
        req=request();req['instruction']=req['instruction'].replace('起飞','起飞6米')
        result=compile_plan(req)
        self.assertNotIn('automatic_altitude',result['instruction_resolution'])
        self.assertEqual(result['instruction_resolution']['takeoff_height_m'],6.)
        require_resolved(result)

    def test_client_cannot_supply_resolution(self):
        for key in ('automatic_altitude','_resolved_auto_height'):
            req=request();req[key]=6
            with self.assertRaises(InputError):compile_plan(req)
        for height in (float('nan'),float('inf'),0,31):
            with self.assertRaises(InputError):compile_plan(request(),_resolved_auto_height=height)

if __name__=='__main__':unittest.main()
