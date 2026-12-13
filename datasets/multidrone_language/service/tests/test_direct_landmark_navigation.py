"""Coordinate-only direct translations; no simulator or image processing."""
import copy
import math
import unittest
from unittest.mock import patch
from test_single_target_phase import task
from test_map_landmark_instruction import request as numeric_request
from planner import compile_plan, InputError
import map_landmark_instruction as lm
from single_target_test_helpers import numeric_phases

class DirectNavigationTests(unittest.TestCase):
    def check_direct(self, raw):
        original=copy.deepcopy(raw);p=compile_plan(raw);r=p['instruction_resolution']
        self.assertEqual(raw,original)
        self.assertEqual(p['request']['instruction'],raw['instruction'])
        self.assertEqual(r['axis_order'],'simultaneous_xy')
        route=r['route_centroid_world_ned_xy_m']
        start=r['reference_spawn_world_ned_xy_m'];goal=r['goal_world_ned_xy_m']
        d=[goal[k]-start[k] for k in (0,1)]
        self.assertEqual(route[0],start);self.assertEqual(route[-1],goal)
        self.assertAlmostEqual(sum(math.dist(a,b) for a,b in zip(route,route[1:])),math.hypot(*d),places=8)
        for pt in route:
            self.assertAlmostEqual((pt[0]-start[0])*d[1]-(pt[1]-start[1])*d[0],0,places=8)
        for segment, index in enumerate(r['outbound_phase_indices']):
            previous=p['phases'][index-1]['targets'];targets=p['phases'][index]['targets']
            deltas=[[targets[n][k]-previous[n][k] for k in range(3)] for n in targets]
            for delta in deltas:
                for k in range(3):self.assertAlmostEqual(delta[k],deltas[0][k],places=8)
                self.assertAlmostEqual(delta[2],-r['continuous_climb']['outbound_segment_rise_m'][segment])
        nr=copy.deepcopy(raw);nr['instruction']=r['numeric_instruction']
        q=compile_plan(nr,_allow_arrival_end=p['terminal_contract']['terminal_mode']=='arrive_hold')
        self.assertEqual(numeric_phases(p),q['phases'])
        self.assertFalse(r['return_to_spawn']);self.assertFalse(r['visual_processing_enabled'])
        self.assertTrue(p['request']['capture']['obstacle_avoidance_enabled'])
        self.assertTrue(r['navigation_path_contract']['avoidance_may_deviate'])
        self.assertTrue(all(x['camera_mode']=='level_motion_forward' for x in p['phases']))
        self.assertEqual(r['arrival_contract']['maximum_slot_error_m'],.2)
        self.assertTrue(r['arrival_contract']['synchronized_all_vehicles_required'])
        return p

    def test_matrix_single_diagonal_phase(self):
        for n,formation in ((3,'三角'),(4,'纵队'),(4,'横向一字'),(5,'V字'),(6,'圆形')):
            for target in ('长椅','长椅附近','圆顶报刊亭附近','邮箱附近','公交候车亭附近','路边停靠面包车附近'):
                for kind in ('arrival_end','near_land'):
                    with self.subTest(n=n,formation=formation,target=target,kind=kind):
                        if target=='路边停靠面包车附近' and n!=4:
                            # Native vehicle registration currently permits four only.
                            # Do not weaken spawn registration just to expand a test.
                            with self.assertRaisesRegex(InputError,'出生点登记'):
                                compile_plan(task(kind,target,n,formation))
                            continue
                        p=self.check_direct(task(kind,target,n,formation))
                        self.assertEqual(len(p['instruction_resolution']['outbound_phase_indices']),1)

    def test_van_length_and_slots(self):
        p=self.check_direct(task(target='路边停靠面包车附近'));r=p['instruction_resolution']
        self.assertAlmostEqual(r['translation_world_ned_xy_m'][0],-11.23382568359375,places=7)
        self.assertEqual(r['goal_world_ned_xy_m'],r['registered_approach_world_ned_m'][:2])
        self.assertAlmostEqual(r['translation_world_ned_xy_m'][1],15.859686851501465,places=7)
        contract=r['navigation_path_contract']
        self.assertLess(contract['horizontal_route_length_m'],sum(abs(v) for v in r['translation_world_ned_xy_m']))
        self.assertEqual(len(r['outbound_phase_indices']),1)
        self.assertIn('三维爬升直飞(X=-11.233825683594米,Y=15.859686851501米,爬升=6.000000000000米)',r['numeric_instruction'])

    def test_old_camera_route_profile_not_reused_as_direct_preflight(self):
        raw=task('near_land','长椅',4,'横向一字');raw['instruction']=raw['instruction'].replace('起飞8米','起飞6米')
        p=self.check_direct(raw);r=p['instruction_resolution']
        self.assertEqual(len(r['route_centroid_world_ned_xy_m']),2)
        self.assertNotIn('profile_id',r['coordinate_route_selection'])
        self.assertTrue(r['navigation_path_contract']['new_geometry_preflight_required'])

    def test_landing_transfer_is_separate_direct_segment_after_arrival(self):
        p=self.check_direct(task('near_land','长椅',4,'横向一字'));r=p['instruction_resolution']
        path=r['landing_transfer_centroid_world_ned_xy_m']
        self.assertGreater(len(path),1)
        self.assertAlmostEqual(sum(math.dist(a,b) for a,b in zip(path,path[1:])),math.dist(path[0],path[-1]))
        self.assertGreater(min(r['landing_transfer_phase_indices']),r['arrival_hover_phase_index'])
        self.assertEqual(path[0],r['goal_world_ned_xy_m'])
        self.assertEqual(path[-1],r['landing_staging_centroid_world_ned_xy_m'])

    def test_bypass_action_not_erased(self):
        for target in ('长椅','圆顶报刊亭','路边停靠面包车'):
            p=compile_plan(task('bypass_end',target));r=p['instruction_resolution']
            self.assertEqual(r['navigation_path_contract']['nominal_route'],'explicit_bypass_waypoints')
            self.assertGreater(len(r['outbound_phase_indices']),1)
            self.assertGreater(r['navigation_path_contract']['horizontal_route_length_m'],r['navigation_path_contract']['direct_endpoint_distance_m'])
            self.assertTrue(any(x['single_target_role']=='bypass' for x in p['phases']))

    def test_long_direct_legs_are_collinear_not_manhattan(self):
        data=lm.load_catalog();row=next(x for x in data['landmarks'] if x['landmark_id']=='citysample.native_parked_van_001')
        row['teacher_metadata']['target_world_ned_m'][:2]=[-320.,130.]
        with patch.object(lm,'load_catalog',return_value=data):
            p=self.check_direct(task(target='路边停靠面包车前方'))
        self.assertGreater(len(p['instruction_resolution']['outbound_phase_indices']),1)

    def test_short_component_is_not_an_extra_invalid_tiny_axis_leg(self):
        data=lm.load_catalog();row=next(x for x in data['landmarks'] if x['landmark_id']=='citysample.native_parked_van_001')
        row['teacher_metadata']['target_world_ned_m'][:2]=[-117.95,3.5]
        with patch.object(lm,'load_catalog',return_value=data):
            p=self.check_direct(task(target='路边停靠面包车前方'))
        self.assertEqual(len(p['instruction_resolution']['outbound_phase_indices']),1)

    def test_stale_preview_and_client_contract_rejected(self):
        raw=task();p=compile_plan(raw);raw['landmark_resolution_sha256']='0'*64
        with self.assertRaises(InputError):compile_plan(raw)
        for key in ('resolved_plan','instruction_resolution','terminal_contract'):
            r=task();r[key]={}
            with self.assertRaises(InputError):compile_plan(r)
        raw=task();raw['landmark_resolution_sha256']=p['instruction_resolution']['resolution_sha256']
        self.assertEqual(compile_plan(raw),p)

class VectorGrammarTests(unittest.TestCase):
    def test_signed_quadrants_and_cardinal(self):
        for dx,dy in ((3,4),(-3,4),(3,-4),(-3,-4),(0,5),(5,0)):
            raw=numeric_request(f'1架无人机起飞4米，水平直飞(X={dx}米,Y={dy}米)，落地。')
            p=compile_plan(raw);self.assertEqual(len(p['phases']),3)
            a,b=p['phases'][0]['targets']['Drone1'],p['phases'][1]['targets']['Drone1']
            self.assertEqual(b,[a[0]+dx,a[1]+dy,a[2]])

    def test_euclidean_limit_not_component_limit(self):
        for dx,dy in ((0,0),(.05,.05),(100,100),(101,0),(-101,0)):
            with self.subTest(dx=dx,dy=dy),self.assertRaises(InputError):
                compile_plan(numeric_request(f'起飞4米，水平直飞(X={dx}米,Y={dy}米)，落地。'))
        compile_plan(numeric_request('起飞4米，水平直飞(X=60米,Y=80米)，落地。'))

    def test_invalid_numbers_extra_actions_and_order_rejected(self):
        for text in ('起飞4米，水平直飞(X=nan米,Y=4米)，落地。','起飞4米，水平直飞(X=3米,Y=inf米)，落地。',
                     '水平直飞(X=3米,Y=4米)，起飞4米，落地。','起飞4米，落地，水平直飞(X=3米,Y=4米)。',
                     '起飞4米，水平直飞(X=3米,Y=4米)，右转90度，落地。'):
            with self.subTest(text=text),self.assertRaises(InputError):compile_plan(numeric_request(text))

if __name__=='__main__':unittest.main()
