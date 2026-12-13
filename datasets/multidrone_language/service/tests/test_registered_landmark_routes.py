import copy
import math
import unittest
from unittest.mock import patch
from test_multidrone_landmark_instruction import request,compile_plan
import map_landmark_instruction as lm
from registered_landmark_routes import select_registered_route

PATH=[[-118.,-1.5],[-105.,-1.5],[-105.,-13.],[-99.,-13.],[-99.,-11.]]
def profile():
    return {'profile_id':'newsstand_candidate','drone_count':4,'formation_kind':'column',
            'takeoff_height_m':6.,'task_kind':'roundtrip','centroid_waypoints_world_ned_xy_m':copy.deepcopy(PATH)}
def select(p=None,**kw):
    return select_registered_route({'coordinate_route_profiles_v1':[profile() if p is None else p]},PATH[0],PATH[-1],
           **dict({'count':4,'formation':'column','height':6.,'task_kind':'roundtrip'},**kw))

class RegisteredRouteTests(unittest.TestCase):
    def test_valid_immutable(self):
        p=profile();before=copy.deepcopy(p);r=select(p);self.assertEqual(r[0],PATH[1:]);self.assertEqual(p,before);self.assertFalse(r[1]['clearance_certified_by_registration'])
    def test_no_profile_no_effect(self):
        self.assertIsNone(select_registered_route({},PATH[0],PATH[-1],count=4,formation='column',height=6,task_kind='roundtrip'))
    def test_exact_scope(self):
        for kw in ({'count':6},{'formation':'line'},{'height':5},{'task_kind':'near_land'},{'task_kind':'bypass'}):self.assertIsNone(select(**kw))
    def test_invalid_points(self):
        for point in ([True,1],[float('nan'),1],[0,float('inf')],[1],['1',2]):
            p=profile();p['centroid_waypoints_world_ned_xy_m'][1]=point
            with self.subTest(point=point),self.assertRaises(ValueError):select(p)
    def test_endpoint_cannot_shift(self):
        for index in (0,-1):
            p=profile();p['centroid_waypoints_world_ned_xy_m'][index][0]+=.1
            with self.assertRaises(ValueError):select(p)
    def test_diagonal_and_duplicate_rejected(self):
        for point in ([-104,-2],PATH[0],[-117.9,-1.5]):
            p=profile();p['centroid_waypoints_world_ned_xy_m'][1]=point
            with self.assertRaises(ValueError):select(p)
    def test_duplicate_profiles_rejected(self):
        with self.assertRaises(ValueError):
            select_registered_route({'coordinate_route_profiles_v1':[profile(),profile()]},PATH[0],PATH[-1],count=4,formation='column',height=6,task_kind='roundtrip')
    def test_bypass_override_rejected(self):
        p=profile();p['task_kind']='bypass'
        with self.assertRaises(ValueError):select(p,task_kind='bypass')
    def test_numeric_equivalence_arrival_and_return(self):
        data=lm.load_catalog();row=next(r for r in data['landmarks'] if r['landmark_id'].endswith('.newsstand'))
        row['teacher_metadata']['coordinate_route_profiles_v1']=[profile()]
        raw=request(4,'圆顶报刊亭','纵队');raw['instruction']=raw['instruction'].replace('起飞4米','起飞6米')
        with patch.object(lm,'load_catalog',return_value=data):plan=compile_plan(raw)
        r=plan['instruction_resolution'];self.assertEqual(r['route_centroid_world_ned_xy_m'],PATH)
        self.assertEqual(r['goal_world_ned_xy_m'],PATH[-1]);self.assertEqual(plan['request']['instruction'],raw['instruction'])
        numeric=copy.deepcopy(raw);numeric['instruction']=r['numeric_instruction']
        self.assertEqual(plan['phases'],compile_plan(numeric)['phases'])
        arrival=plan['phases'][r['arrival_hover_phase_index']]['targets']
        self.assertAlmostEqual(sum(v[0] for v in arrival.values())/4,-99)
        self.assertAlmostEqual(sum(v[1] for v in arrival.values())/4,-11)
        before_landing=plan['phases'][-2]['targets']
        for spawn in raw['spawn_positions_ned_m']:
            self.assertEqual(before_landing[spawn['vehicle_name']][:2],[spawn['x'],spawn['y']])
        self.assertIn('向后飞行6米，向右飞行11.5米，向后飞行13米',r['numeric_instruction'])

if __name__=='__main__':unittest.main()
