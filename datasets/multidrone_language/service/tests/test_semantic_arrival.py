"""No simulator: independent semantic arrival cannot be satisfied at a safety point."""
import copy
import unittest
from test_single_target_phase import task
from test_landmark_maneuvers import compile_plan, InputError
from semantic_arrival import make_policy, validate_plan, observe
from landmark_arrival import LandmarkArrival
from single_target_task import arrival_terminal_report

class SemanticArrivalTests(unittest.TestCase):
    def plan(self, target='邮箱', count=4, formation='圆形'):
        return compile_plan(task(target=target, count=count, formation=formation))

    def terminal(self, p, positions):
        return arrival_terminal_report(p, positions, {n:0. for n in positions},
            {n:1000000000 for n in positions}, paused=True, camera_verified=True, completed=True)

    def shift(self, p, dx):
        q=copy.deepcopy(p)
        r=q['instruction_resolution']
        r['goal_world_ned_xy_m'][0]+=dx
        q['terminal_contract']['arrival_goal_world_ned_xy_m'][0]+=dx
        for phase in q['phases']:
            if phase['kind']=='hover':
                for pos in phase['targets'].values():pos[0]+=dx
        return q

    def test_plain_name_is_actual_actor_all_shapes(self):
        for count in (3,4,5,6):
            for shape in ('一字','纵队','V字','圆形'):
                with self.subTest(count=count, shape=shape):
                    p=self.plan(count=count,formation=shape);r=p['instruction_resolution']
                    self.assertEqual(r['goal_world_ned_xy_m'],[-99.,2.])
                    self.assertEqual(make_policy(p)['expected_centroid_world_ned_xy_m'],[-99.,2.])
                    self.assertTrue(self.terminal(p,p['phases'][-1]['targets'])['pass'])

    def test_nearby_does_not_expand_with_formation_size(self):
        for count in (3,4,5,6):
            for shape in ('一字','纵队','V字','圆形'):
                p=self.plan(target='邮箱附近',count=count,formation=shape)
                self.assertEqual(p['instruction_resolution']['goal_world_ned_xy_m'],[-103.,2.])
                self.assertEqual(make_policy(p)['reference'],'explicit_registered_approach_centroid_xy')

    def test_exact_real_old_false_positive_rejected(self):
        p=self.plan(target='邮箱附近');q=self.shift(p,-1.7)
        self.assertEqual(q['instruction_resolution']['goal_world_ned_xy_m'],[-104.7,2.])
        with self.assertRaises(ValueError):LandmarkArrival(q)
        self.assertFalse(self.terminal(q,q['phases'][-1]['targets'])['pass'])

    def test_plain_target_cannot_finish_5_7m_short(self):
        p=self.plan();pos=copy.deepcopy(p['phases'][-1]['targets'])
        for value in pos.values():value[0]-=5.7
        result=self.terminal(p,pos)
        self.assertFalse(result['pass'])
        self.assertAlmostEqual(result['semantic_arrival']['actual_actor_xy_distance_m'],5.7)

    def test_mutually_consistent_fake_plan_and_contract_still_rejected(self):
        p=self.plan();q=self.shift(p,-5.7)
        for contract in (q['instruction_resolution']['semantic_arrival'],q['terminal_contract']['semantic_arrival']):
            contract['expected_centroid_world_ned_xy_m']=[-104.7,2.]
        with self.assertRaises(ValueError):LandmarkArrival(q)
        self.assertFalse(self.terminal(q,q['phases'][-1]['targets'])['pass'])

    def test_catalogue_actor_cannot_be_replaced_by_planned_point(self):
        p=self.plan();p['instruction_resolution']['actor_world_ned_m'][0]-=5.7
        with self.assertRaises(ValueError):LandmarkArrival(p)

    def test_only_one_aircraft_at_target_is_not_complete(self):
        p=self.plan();pos=copy.deepcopy(p['phases'][-1]['targets'])
        for n in list(pos)[1:]:pos[n][0]-=4
        self.assertFalse(self.terminal(p,pos)['pass'])
        policy=make_policy(p)
        self.assertFalse(observe(policy,{'Drone1':pos['Drone1']},pos)['pass'])

    def test_center_alone_does_not_override_slot_gate(self):
        p=self.plan();pos=copy.deepcopy(p['phases'][-1]['targets']);pos['Drone1'][0]-=2;pos['Drone2'][0]+=2
        result=self.terminal(p,pos)
        self.assertTrue(result['semantic_arrival']['pass']);self.assertFalse(result['pass'])

    def test_contract_is_fingerprinted_and_old_hash_rejected(self):
        p=self.plan();r=task(target='邮箱',formation='圆形')
        r['landmark_resolution_sha256']=p['instruction_resolution']['resolution_sha256']
        self.assertEqual(compile_plan(r),p)
        r['instruction']=r['instruction'].replace('邮箱','邮箱附近')
        with self.assertRaises(InputError):compile_plan(r)

    def test_bypass_checked_against_bounds_not_approach(self):
        for count in (3,4,5,6):
            p=compile_plan(task('bypass_end','长椅',count,'圆形'))
            validate_plan(p,make_policy(p))
            self.assertTrue(self.terminal(p,p['phases'][-1]['targets'])['pass'])
