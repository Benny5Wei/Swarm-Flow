"""Synthetic arrival regressions; no simulator calls or image processing."""
import copy
import math
import unittest
from unittest.mock import patch
from test_multidrone_landmark_instruction import request, compile_plan, InputError
from landmark_arrival import LandmarkArrival
from map_landmark_instruction import load_catalog
from map_landmark_instruction import orient_formation_offsets
from planner import offsets
from single_target_test_helpers import numeric_phases
from test_landmark_maneuvers import request as registered_request

class CentroidArrivalTests(unittest.TestCase):
    def setUp(self):
        self.plan=compile_plan(request(4,'长椅','纵队'))
        self.r=self.plan['instruction_resolution']
        self.phase=self.r['arrival_hover_phase_index']
        self.targets=self.plan['phases'][self.phase]['targets']
        self.audit=LandmarkArrival(self.plan)

    def observe(self,t,positions=None,speeds=None,stamps=None,phase=None,aligned=True):
        positions=self.targets if positions is None else positions
        speeds={n:0. for n in positions} if speeds is None else speeds
        stamps={n:1_000_000_000+round(t*1e9) for n in positions} if stamps is None else stamps
        return self.audit.observe(self.phase if phase is None else phase,t,positions,speeds,stamps,aligned)

    def test_plain_name_centroid_exact_anchor(self):
        self.assertEqual(self.r['goal_world_ned_xy_m'],[-102.,-6.])
        self.assertEqual(self.r['navigation_target_role'],'landmark_anchor_overhead_centroid_xy')
        self.assertEqual([sum(p[i] for p in self.targets.values())/4 for i in (0,1)],[-102.,-6.])

    def test_explicit_front_keeps_registered_approach(self):
        p=compile_plan(request(4,'长椅前方','纵队'))
        self.assertEqual(p['instruction_resolution']['goal_world_ned_xy_m'],[-106.,-6.])

    def test_formation_is_rotated_to_outbound_heading_without_moving_center(self):
        p=compile_plan(request(4,'长椅','一字'))
        phase=p['phases'][p['instruction_resolution']['arrival_hover_phase_index']]
        points=list(phase['targets'].values())
        center=[sum(point[axis] for point in points)/len(points) for axis in (0,1)]
        reference=[sum(row[key] for row in request(4,'长椅','一字')['spawn_positions_ned_m'])/4
                   for key in ('x','y')]
        goal=p['instruction_resolution']['goal_world_ned_xy_m']
        heading=[goal[axis]-reference[i] for i,axis in enumerate((0,1))]
        lateral=[points[-1][0]-points[0][0],points[-1][1]-points[0][1]]
        self.assertAlmostEqual(center[0],goal[0])
        self.assertAlmostEqual(center[1],goal[1])
        self.assertAlmostEqual(sum(a*b for a,b in zip(heading,lateral)),0,places=6)

    def test_rotated_slots_preserve_shape_size_and_zero_mean(self):
        base=offsets('v',4)
        rotated=orient_formation_offsets(base,(3,4))
        self.assertAlmostEqual(max(math.dist(a,b) for i,a in enumerate(base) for b in base[i+1:]),
                               max(math.dist(a,b) for i,a in enumerate(rotated) for b in rotated[i+1:]))
        self.assertAlmostEqual(sum(p[0] for p in rotated),0)
        self.assertAlmostEqual(sum(p[1] for p in rotated),0)

    def test_even_v_slots_are_symmetric_and_follow_outbound_heading(self):
        raw=request(4,'长椅','V字')
        plan=compile_plan(raw)
        resolution=plan['instruction_resolution']
        goal=resolution['goal_world_ned_xy_m']
        spawns=raw['spawn_positions_ned_m']
        reference=[sum(p[k] for p in spawns)/4 for k in ('x','y')]
        heading=[goal[k]-reference[k] for k in (0,1)]
        length=math.hypot(*heading)
        forward=[v/length for v in heading]
        lateral=[-forward[1],forward[0]]
        phase=plan['phases'][resolution['arrival_hover_phase_index']]
        points=[[phase['targets'][f'Drone{i+1}'][k]-goal[k] for k in (0,1)] for i in range(4)]
        projected=[(sum(p[k]*forward[k] for k in (0,1)),
                    sum(p[k]*lateral[k] for k in (0,1))) for p in points]
        depths=sorted({round(along,6) for along,_ in projected})
        self.assertEqual(len(depths),2)
        self.assertGreater(depths[1],depths[0])
        for depth in depths:
            crosses=[cross for along,cross in projected if round(along,6)==depth]
            self.assertEqual(len(crosses),2)
            self.assertAlmostEqual(sum(crosses),0,places=6)
        self.assertIn('编队朝向(X=',resolution['numeric_instruction'])
        numeric=copy.deepcopy(raw)
        numeric['instruction']=resolution['numeric_instruction']
        self.assertEqual(plan['phases'],compile_plan(numeric)['phases'])

    def test_near_landing_does_not_move_arrival(self):
        r=request(4,'长椅','纵队');r['instruction']=r['instruction'].replace('返回出生点，然后落地','然后在该地标附近着陆')
        p=compile_plan(r);m=p['instruction_resolution']
        self.assertEqual(m['goal_world_ned_xy_m'],[-102.,-6.])
        self.assertAlmostEqual(m['landing_staging_centroid_world_ned_xy_m'][1],-2.)
        self.assertEqual(p['phases'][m['arrival_hover_phase_index']]['targets'],self.targets)
        self.assertTrue(m['landing_transfer_phase_indices'])
        self.assertGreater(min(m['landing_transfer_phase_indices']),m['arrival_hover_phase_index'])
        numeric=copy.deepcopy(r);numeric['instruction']=m['numeric_instruction']
        self.assertEqual(numeric_phases(p),compile_plan(numeric)['phases'])

    def test_all_landmarks_and_counts_center_at_anchor(self):
        for n in (4,5,6):
            for landmark in ('长椅','邮箱','圆顶报刊亭','公交候车亭'):
                raw=request(n,landmark,'V字');raw['spawn_positions_ned_m']=registered_request(n)['spawn_positions_ned_m']
                p=compile_plan(raw);r=p['instruction_resolution']
                self.assertEqual(r['goal_world_ned_xy_m'],r['actor_world_ned_m'][:2])
                LandmarkArrival(p)

    def test_first_vehicle_alone_is_not_arrival(self):
        p=copy.deepcopy(self.targets)
        for n in list(p)[1:]:p[n][0]-=5
        self.assertFalse(self.observe(0,p));self.assertFalse(self.audit.report()['pass'])

    def test_one_vehicle_at_centroid_does_not_complete_fleet(self):
        p=copy.deepcopy(self.targets)
        goal=self.r['goal_world_ned_xy_m']
        p['Drone1'][0:2]=goal[:]
        self.assertFalse(self.observe(0,p))
        self.assertFalse(self.audit.report()['pass'])

    def test_center_without_formation_is_not_arrival(self):
        p=copy.deepcopy(self.targets);p['Drone1'][0]-=8;p['Drone4'][0]+=8
        self.assertFalse(self.observe(0,p));self.assertEqual(self.audit.latest['centroid_xy_error_m'],0)

    def test_all_names_required(self):
        p=copy.deepcopy(self.targets);del p['Drone4']
        self.assertFalse(self.observe(0,p));self.assertEqual(self.audit.invalid_samples,1)

    def test_unsynchronized_rejected(self):
        stamps={n:1000000000 for n in self.targets};stamps['Drone4']+=1
        self.assertFalse(self.observe(0,stamps=stamps))

    def test_duplicate_rejected(self):
        self.assertTrue(self.observe(0));self.assertFalse(self.observe(0))

    def test_nonfinite_rejected(self):
        p=copy.deepcopy(self.targets);p['Drone2'][1]=float('nan')
        self.assertFalse(self.observe(0,p))

    def test_speed_and_height_gate(self):
        self.assertFalse(self.observe(0,speeds={n:.3 for n in self.targets}))
        p=copy.deepcopy(self.targets)
        for v in p.values():v[2]+=1
        self.assertFalse(self.observe(.02,p))

    def test_alignment_gate(self):
        self.assertFalse(self.observe(0,aligned=False))

    def test_continuous_hold_required(self):
        for k in range(150):self.assertTrue(self.observe(k*.02))
        self.assertFalse(self.audit.report()['pass'])
        self.assertTrue(self.observe(3.0));self.assertTrue(self.audit.report()['pass'])

    def test_gap_resets_hold(self):
        for k in range(100):self.observe(k*.02)
        self.assertFalse(self.observe(3.0))
        for k in range(1,100):self.observe(3.0+k*.02)
        self.assertFalse(self.audit.report()['pass'])

    def test_landing_cannot_substitute(self):
        for k in range(200):self.observe(k*.02,phase=self.phase+1)
        self.assertEqual(self.audit.samples,0);self.assertFalse(self.audit.report()['pass'])

    def test_low_altitude_rejected_not_silently_raised(self):
        r=request(4);r['instruction']=r['instruction'].replace('起飞4米','起飞2米')
        with self.assertRaises(InputError):compile_plan(r)

    def test_plan_target_must_match_centroid(self):
        p=copy.deepcopy(self.plan);p['instruction_resolution']['goal_world_ned_xy_m'][0]+=1
        with self.assertRaises(ValueError):LandmarkArrival(p)

if __name__=='__main__':unittest.main()
