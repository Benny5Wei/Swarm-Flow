import copy
import unittest
from test_multidrone_landmark_instruction import request, compile_plan
from landmark_route_geometry import choose_axis_route, framing_corridor, segment_target_clearance


class RouteGeometryTests(unittest.TestCase):
    def test_segment_crossing_not_just_endpoints(self):
        self.assertEqual(segment_target_clearance([-2,0],[2,0],[0,0]),(0.,.5))

    def test_zero_length_segment(self):
        self.assertEqual(segment_target_clearance([1,0],[1,0],[0,0]),(1.,0.))

    def test_line_bench_uses_y_first_without_moving_goal(self):
        p=compile_plan(request(4,'长椅','横向一字'));r=p['instruction_resolution']
        self.assertEqual(r['axis_order'],'yx')
        self.assertEqual(r['goal_world_ned_xy_m'],[-102.,-6.])
        self.assertEqual(r['route_centroid_world_ned_xy_m'],[[-118.,-1.5],[-118.,-6.],[-102.,-6.]])
        scores=r['coordinate_route_selection']['candidate_minimum_body_anchor_xy_distance_m']
        self.assertGreater(scores['yx'],scores['xy'])
        self.assertEqual(r['axis_order'],'yx')

    def test_column_bench_retains_proven_x_first(self):
        p=compile_plan(request(4,'长椅','纵队'))
        self.assertEqual(p['instruction_resolution']['axis_order'],'xy')

    def test_numeric_compiler_equivalence_and_label_unchanged(self):
        raw=request(4,'长椅','横向一字');p=compile_plan(raw)
        numeric=copy.deepcopy(raw);numeric['instruction']=p['instruction_resolution']['numeric_instruction']
        self.assertEqual(p['phases'],compile_plan(numeric)['phases'])
        self.assertEqual(p['request']['instruction'],raw['instruction'])

    def test_near_landing_has_same_arrival_then_independent_transfer(self):
        raw=request(4,'长椅','横向一字');raw['instruction']=raw['instruction'].replace('返回出生点，然后落地','然后在该地标附近着陆')
        p=compile_plan(raw);r=p['instruction_resolution'];self.assertEqual(r['axis_order'],'simultaneous_xy')
        self.assertEqual(r['goal_world_ned_xy_m'],[-102.,-6.]);self.assertTrue(r['landing_transfer_phase_indices'])

    def test_screen_rejects_old_line_route_intermediate_overhead(self):
        p=compile_plan(request(4,'长椅','横向一字'));r=p['instruction_resolution'];phase=r['outbound_phase_indices'][0]
        for n,t in p['phases'][phase]['targets'].items():t[0]=-102.;t[1]=p['phases'][phase-1]['targets'][n][1]
        self.assertFalse(framing_corridor(p)['pass'])

    def test_new_line_four_meter_corridor_passes_nominal(self):
        self.assertTrue(framing_corridor(compile_plan(request(4,'长椅','横向一字')))['pass'])

    def test_eight_meter_pitch_still_rejected(self):
        raw=request(4,'长椅','纵队');raw['instruction']=raw['instruction'].replace('起飞4米','起飞8米')
        self.assertFalse(framing_corridor(compile_plan(raw))['pass'])

    def test_odd_line_cannot_fake_valid_anchor_overhead(self):
        self.assertFalse(framing_corridor(compile_plan(request(5,'长椅','横向一字')))['pass'])

if __name__=='__main__':unittest.main()
