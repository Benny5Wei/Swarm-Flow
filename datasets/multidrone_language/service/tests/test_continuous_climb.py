"""True simultaneous XYZ output and unchanged semantic endpoint; no simulator claims."""
import copy
import math
import unittest
from unittest.mock import Mock, patch
import numpy as np
from test_single_target_phase import task
from planner import compile_plan, InputError
from volume_navigation import VolumeGrid, search_volume, GridCapacityError
from swarm_navigation import SwarmNavigation, NativeSearch
from avoidance import AvoidanceError, ObstacleAvoidance
from test_volume_navigation import state, wall
import test_volume_navigation as volume_tests
from continuous_climb import expand_departure

class PlanTests(unittest.TestCase):
    def test_mailbox_van_counts_formations_arrival_and_landing(self):
        for count,form in ((4,'横向一字'),(5,'V字'),(6,'圆形')):
            for kind in ('arrival_end','near_land','bypass_end'):
                for target in ('邮箱','长椅','公交候车亭'):
                    with self.subTest(count=count,form=form,kind=kind,target=target):
                        raw=task(kind,target,count,form);before=copy.deepcopy(raw)
                        p=compile_plan(raw);r=p['instruction_resolution'];policy=r['continuous_climb']
                        self.assertEqual(raw,before)
                        self.assertEqual(p['request']['instruction'],raw['instruction'])
                        self.assertEqual(policy['departure_clearance_height_m'],2.)
                        self.assertEqual(policy['requested_arrival_height_m'],8.)
                        self.assertEqual(sum(policy['outbound_segment_rise_m']),6.)
                        for spawn in raw['spawn_positions_ned_m']:
                            name=spawn['vehicle_name']
                            self.assertAlmostEqual(p['phases'][0]['targets'][name][2],spawn['z']+.3-2.)
                        i=r['outbound_phase_indices'][0]
                        for n,dest in p['phases'][i]['targets'].items():
                            start=p['phases'][i-1]['targets'][n]
                            self.assertGreater(math.dist(start[:2],dest[:2]),.1)
                            self.assertLess(dest[2],start[2])
                        targets=p['phases'][r['arrival_hover_phase_index']]['targets']
                        center=np.mean(list(targets.values()),axis=0)
                        np.testing.assert_allclose(center[:2],r['semantic_arrival']['expected_centroid_world_ned_xy_m'],atol=1e-8)
                        self.assertAlmostEqual(center[2],np.mean([s['z']+.3 for s in raw['spawn_positions_ned_m']])-8.)
                        self.assertTrue(all(ph['camera_mode']=='level_motion_forward' for ph in p['phases']))
                        self.assertEqual(p['terminal_contract']['initial_visibility']['heading_phase_index'],i)
                        self.assertFalse(policy['continuous_target_visibility_guaranteed'])
                        self.assertFalse(p['terminal_contract']['return_to_spawn'])
        p=compile_plan(task(target='路边停靠面包车附近'))
        self.assertTrue(p['instruction_resolution']['continuous_climb']['enabled'])

    def test_low_height_not_increased_and_long_legs_share_slope(self):
        tokens,height,p=expand_departure(['one'],[[0,0],[10,10]],1.)
        self.assertEqual(tokens,['one']);self.assertEqual(height,1.);self.assertFalse(p['enabled'])
        tokens,height,p=expand_departure(['a','b'],[[0,0],[40,30],[80,60]],12.)
        self.assertEqual(p['outbound_segment_rise_m'],[5.,5.])
        self.assertTrue(all('三维爬升直飞' in s for s in tokens))
        tokens,height,p=expand_departure(['a','b'],[[0,0],[40,30],[80,60]],12.,bypass=True)
        self.assertEqual(p['outbound_segment_rise_m'],[10.,0.]);self.assertEqual(tokens[1],'b')

    def test_deployed_router_recognizes_numeric_climb_without_vision(self):
        import planner
        if not hasattr(planner,'script_lex'):
            self.skipTest('Source-only baseline lacks deployed lexical router')
        from instruction_plan import resolve_plan_request
        raw=task('near_land','邮箱')
        self.assertEqual(resolve_plan_request(raw)[0],'script')
        raw['instruction']=compile_plan(raw)['instruction_resolution']['numeric_instruction']
        self.assertEqual(resolve_plan_request(raw)[0],'script')
        self.assertEqual(planner.script_lex(raw['instruction'])[2],'')
        self.assertNotIn('visual_context',raw)

    def test_numeric_rejects_without_guard_and_out_of_bounds(self):
        raw=task();raw['instruction']='4架无人机一字编队起飞2米，三维爬升直飞(X=4米,Y=3米,爬升=6米)，落地。'
        p=compile_plan(raw)
        self.assertEqual(p['phases'][2]['targets']['Drone1'][2],p['phases'][1]['targets']['Drone1'][2]-6.)
        raw['capture']['obstacle_avoidance_enabled']=False
        with self.assertRaisesRegex(InputError,'物理扫掠'):compile_plan(raw)
        raw['capture']['obstacle_avoidance_enabled']=True
        for field in ('爬升=59','爬升=nan','爬升=-2','爬升=0'):
            r=copy.deepcopy(raw);r['instruction']=raw['instruction'].replace('爬升=6',field)
            with self.assertRaises(InputError):compile_plan(r)

class NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.native=NativeSearch()

    def setup_nav(self, count=4, rise=6., dx=20.):
        nav=SwarmNavigation();nav.allow_ascent=True
        positions={f'Drone{i+1}':np.array([0.,(i-(count-1)/2)*3,-2.]) for i in range(count)}
        targets={n:(p+[dx,10.,-rise]).tolist() for n,p in positions.items()}
        states={n:state(position=p) for n,p in positions.items()}
        commands={n:[0.,0.,0.] for n in positions}
        return nav,positions,targets,states,commands

    def test_clear_volume_is_exact_diagonal_not_voxel_stairs(self):
        start=np.array([0.13,.27,-2.]);goal=np.array([20.23,10.11,-8.])
        g=VolumeGrid([],start,goal,[[0,0,0]])
        self.assertTrue(g.geometric_clear(start,goal))
        route=search_volume(self.native,g,start,goal)
        np.testing.assert_allclose(route[0],start);np.testing.assert_allclose(route[-1],goal)
        self.assertTrue(g.direct_segment)
        for a,b in zip(route,route[1:]):
            self.assertLessEqual(math.dist(a,b),6.000001)
            self.assertTrue(g.clear(a,b))
            np.testing.assert_allclose(np.cross(b-a,goal-start),[0,0,0],atol=1e-9)
            self.assertLess(b[2],a[2]);self.assertGreater(math.dist(a[:2],b[:2]),0.)
        self.assertFalse(g.geometric_clear(start,[0,0,-1.]))
        self.assertFalse(g.geometric_clear(start,[0,0,-39.]))

    def test_all_aircraft_receive_xyz_velocity_and_vertical_rate_limit(self):
        for count in (4,5,6):
            for rise in (.1,6.,30.):
                nav,pos,goals,states,desired=self.setup_nav(count,rise)
                result,info=nav.update(states,pos,desired,goals,2,'move')
                self.assertTrue(nav.enabled)
                self.assertEqual(nav.events[-1]['route_space'],'3d_continuous_climb')
                self.assertFalse(nav.events[-1]['native_astar'])
                for n,v in result.items():
                    self.assertGreater(v[0],0);self.assertGreater(v[1],0);self.assertLess(v[2],0)
                    self.assertLessEqual(np.linalg.norm(v),1.500001);self.assertLessEqual(abs(v[2]),.750001)
                    np.testing.assert_allclose(np.cross(v,np.array(goals[n])-pos[n]),[0,0,0],atol=1e-8)

    def test_climb_requires_guard_before_any_forward_command(self):
        nav,pos,goals,states,desired=self.setup_nav();nav.allow_ascent=False
        with self.assertRaisesRegex(AvoidanceError,'禁止退回无保护'):nav.update(states,pos,desired,goals,2,'move')

    def test_vertical_takeoff_and_reformation_not_treated_as_translation(self):
        nav,pos,goals,states,desired=self.setup_nav()
        vertical={n:(p+[0,0,-6]).tolist() for n,p in pos.items()}
        nav.update(states,pos,desired,vertical,0,'move');self.assertFalse(nav.enabled)
        goals['Drone1'][1]+=2.
        nav.update(states,pos,desired,goals,1,'move');self.assertFalse(nav.enabled)

    def test_real_avoidance_pipeline_uses_physical_sweeps_for_climb(self):
        nav,pos,goals,states,desired=self.setup_nav()
        controller=ObstacleAvoidance();controller.enable_navigation()
        c=volume_tests.GuardTests().client(0)
        # Match estimated per-vehicle local pose for the real guard's divergence check.
        states={n:state() for n in pos}
        for n in pos:controller.preflight_motion(c,n)
        with patch.object(controller,'read_points',return_value=(np.empty((0,3)),{})):
            result,info=controller.apply(c,states,pos,{n:0. for n in pos},desired,targets=goals,phase=2,kind='move')
        self.assertTrue(controller.navigator.enabled)
        self.assertTrue(all(v[0]>0 and v[1]>0 and v[2]<0 for v in result.values()))
        self.assertTrue(any('swarm_navigation' in x for x in info.values()))
        self.assertGreater(c.client.call.call_count,len(pos))

    def test_ground_voxel_rounding_does_not_force_staircase_or_clear_cells(self):
        nav,pos,goals,states,desired=self.setup_nav()
        floor=np.array([[x,y,0.] for x in np.arange(-2,23,.5) for y in np.arange(-8,18,.5)])
        nav.remember_obstacles(floor)
        result,info=nav.update(states,pos,desired,goals,2,'move')
        self.assertEqual(nav.events[-1]['endpoint_connectivity']['validation'],'full_formation_continuous_geometry')
        self.assertFalse(nav.events[-1]['native_astar'])
        a,b=nav.path[0],nav.path[-1]
        for x,y in zip(nav.path,nav.path[1:]):
            np.testing.assert_allclose(np.cross(y-x,b-a),[0,0,0],atol=1e-9)
        self.assertTrue(nav.memory)  # No floor-point erasure to force passage.
        g=VolumeGrid([[1.,4.5,-2.]],a,b,nav.slots)
        self.assertFalse(g.geometric_clear(a,b))  # Raised facility at outer slot.

    def test_physical_obstacle_holds_the_entire_climbing_formation(self):
        nav,pos,goals,states,desired=self.setup_nav()
        controller=ObstacleAvoidance();controller.enable_navigation()
        c=volume_tests.GuardTests().client(0)
        states={n:state() for n in pos}
        for n in pos:controller.preflight_motion(c,n)
        c=volume_tests.GuardTests().client(1)
        with patch.object(controller,'read_points',return_value=(np.empty((0,3)),{})):
            result,info=controller.apply(c,states,pos,{n:0. for n in pos},desired,targets=goals,phase=2,kind='move')
        self.assertTrue(all(v==[0.,0.,0.] for v in result.values()))
        self.assertTrue(all(x['physical_sweep_hold'] for x in info.values()))
        np.testing.assert_allclose(controller.navigator.goal,np.mean(list(goals.values()),axis=0))

    def test_obstacle_forces_3d_detour_and_preserves_exact_goal(self):
        start=np.array([-8.13,.17,-2.]);goal=np.array([8.23,.27,-6.])
        slots=np.array([[0,-4.5,0],[0,4.5,0]])
        g=VolumeGrid(wall(),start,goal,slots)
        route=search_volume(self.native,g,start,goal)
        self.assertIsNotNone(route);self.assertFalse(g.direct_segment)
        np.testing.assert_allclose(route[-1],goal)
        self.assertLess(route[:,2].min(),-9.)
        self.assertTrue(all(g.geometric_clear(a,b) for a,b in zip(route,route[1:])))

    def test_replanning_cannot_lower_floor_or_raise_ceiling(self):
        nav,pos,goals,states,desired=self.setup_nav()
        nav.update(states,pos,desired,goals,2,'move')
        floor=nav.phase_floor_z
        higher={n:p+[4,2,-3] for n,p in pos.items()}
        nav.request_replan();nav._plan(higher,2.)
        self.assertEqual(nav.phase_floor_z,floor)
        g=VolumeGrid([],list(higher.values())[0],list(goals.values())[0],[[0,0,0]],floor_z=floor)
        self.assertEqual(g.zmin,-38.);self.assertEqual(g.zmax,-1.6)
        with self.assertRaises(AvoidanceError):VolumeGrid([],[0,0,-1],[10,0,-8],[[0,0,0]],floor_z=floor)
        with self.assertRaises(GridCapacityError):VolumeGrid([],[0,0,-2],[300,0,-60],[[0,0,0]])

if __name__=='__main__':unittest.main()
