"""Native search and embedded, arbitrary-team-size navigation regressions."""
import sys
import json
import tempfile
import shutil
from collections import deque
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError, ObstacleAvoidance
from swarm_navigation import FormationGrid, NativeSearch, SwarmNavigation, NATIVE, MAX_ROUTE_PHASE_S


def state(stamp=1., velocity=(0.,0.,0.)):
    return NS(timestamp=int(stamp*1e9), kinematics_estimated=NS(
        linear_velocity=NS(**dict(zip(('x_val','y_val','z_val'),velocity)))))


class NativeSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = NativeSearch()

    def test_finite_wall_detour_preserves_exact_endpoints(self):
        start, goal = np.array([.13,.17,-2]), np.array([10.23,.27,-2])
        wall = [[5,y,-2] for y in np.arange(-3,3.1,.2)]
        grid = FormationGrid(wall,start,goal,np.zeros((1,3)),-2)
        path = self.native.search(grid,start,goal)
        self.assertIsNotNone(path)
        np.testing.assert_array_equal(path[0],start[:2])
        np.testing.assert_array_equal(path[-1],goal[:2])
        self.assertGreater(np.max(np.abs(path[:,1])),4.)
        path = grid.simplify(path)
        self.assertTrue(all(grid.clear(a,b) for a,b in zip(path,path[1:])))
        self.assertTrue(all(np.linalg.norm(b-a)<=6.01 for a,b in zip(path,path[1:])))

    def test_one_to_ten_slots_are_all_collision_checked(self):
        for count in range(1,11):
            with self.subTest(count=count):
                slots=np.array([[0,(i-(count-1)/2)*3,0] for i in range(count)])
                # Only the outermost drone encounters this obstacle.
                point=slots[-1]+[5,0,-2]
                grid=FormationGrid([point],[0,0,-2],[10,0,-2],slots,-2)
                self.assertFalse(grid.clear([0,0],[10,0]))
                path=self.native.search(grid,[0,0,-2],[10,0,-2])
                self.assertIsNotNone(path)
                self.assertTrue(all(grid.clear(a,b) for a,b in zip(path,path[1:])))

    def test_raster_blocked_safe_start_uses_verified_flown_connector(self):
        start=np.array([0.,0.,-2.]);goal=np.array([-10.,0.,-2.])
        grid=FormationGrid([[1.7,0,-2]],start,goal,[[0,0,0]],-2)
        self.assertFalse(grid.clear(start,start))
        self.assertTrue(grid.geometric_clear(start,start))
        path=self.native.search(grid,start,goal)
        self.assertIsNotNone(path)
        np.testing.assert_array_equal(path[0],start[:2])
        np.testing.assert_array_equal(path[-1],goal[:2])
        self.assertIsNotNone(self.native.last_start_connector)
        self.assertTrue(grid.geometric_clear(path[0],path[1]))
        self.assertLessEqual(np.linalg.norm(path[1]-path[0]),2.)
        self.assertTrue(all(grid.clear(a,b) for a,b in zip(path[1:],path[2:])))
        self.assertFalse(grid.clear(start,start))  # No obstacle cells erased.

    def test_real_city_stop_map_has_safe_start_connector(self):
        data=json.loads((Path(__file__).parent/'fixtures/native_blocked_start.json').read_text())
        grid=FormationGrid(data['points'],data['start'],data['goal'],data['slots'],data['goal'][2],margin=60)
        self.assertFalse(grid.clear(data['start'],data['start']))
        self.assertTrue(grid.geometric_clear(data['start'],data['start']))
        path=self.native.search(grid,data['start'],data['goal'])
        self.assertIsNotNone(path)
        self.assertIsNotNone(self.native.last_start_connector)
        np.testing.assert_array_equal(path[0],data['start'][:2])
        np.testing.assert_array_equal(path[-1],data['goal'][:2])
        self.assertTrue(grid.geometric_clear(path[0],path[1]))
        self.assertTrue(all(grid.clear(a,b) for a,b in zip(path[1:],path[2:])))

    def test_physically_blocked_start_never_gets_connector(self):
        grid=FormationGrid([[.8,0,-2]],[0,0,-2],[-10,0,-2],[[0,0,0]],-2)
        self.assertIsNone(self.native.search(grid,[0,0,-2],[-10,0,-2]))
        self.assertIsNone(self.native.last_start_connector)

    def test_grid_alignment_is_independent_of_moving_start(self):
        first=FormationGrid([[1.7,0,-2]],[0,0,-2],[10,0,-2],[[0,0,0]],-2)
        second=FormationGrid([[1.7,0,-2]],[.17,.23,-2],[10,0,-2],[[0,0,0]],-2)
        for point in np.random.default_rng(3).uniform([-3,-3],[12,3],(200,2)):
            self.assertEqual(first.clear(point,point),second.clear(point,point))

    def test_occupied_goal_is_not_relocated(self):
        grid=FormationGrid([[10,0,-2]],[0,0,-2],[10,0,-2],[[0,0,0]],-2)
        self.assertIsNone(self.native.search(grid,[0,0,-2],[10,0,-2]))

    def test_sealed_barrier_reports_no_route(self):
        grid=FormationGrid([[5,y,-2] for y in range(-40,41)],[0,0,-2],[10,0,-2],[[0,0,0]],-2)
        self.assertIsNone(self.native.search(grid,[0,0,-2],[10,0,-2]))

    def test_enclosed_goal_diagnostic_is_limited_to_measured_altitude(self):
        wall = ([[x,y,-2] for x in (7.,13.) for y in np.arange(-3,3.1,.2)]
                + [[x,y,-2] for y in (-3.,3.) for x in np.arange(7,13.1,.2)])
        grid=FormationGrid(wall,[0,0,-2],[10,0,-2],[[0,0,0]],-2)
        self.assertIsNone(self.native.search(grid,[0,0,-2],[10,0,-2]))
        diagnostic=grid.no_route_diagnostic([0,0,-2],[10,0,-2])
        self.assertEqual(diagnostic['reason'],'goal_region_disconnected_at_requested_altitude')
        self.assertFalse(diagnostic['goal_component_touches_map_edge'])
        self.assertFalse(diagnostic['start_in_goal_component'])
        json.dumps(diagnostic)

    def test_map_edge_is_not_mistaken_for_enclosed_goal(self):
        grid=FormationGrid([[5,y,-2] for y in range(-100,101)],
                           [0,0,-2],[10,0,-2],[[0,0,0]],-2)
        diagnostic=grid.no_route_diagnostic([0,0,-2],[10,0,-2])
        self.assertEqual(diagnostic['reason'],'no_route_within_bounded_observed_map')
        self.assertTrue(diagnostic['goal_component_touches_map_edge'])

    def test_blocked_endpoint_diagnostics_do_not_claim_enclosure(self):
        grid=FormationGrid([[10,0,-2]],[0,0,-2],[10,0,-2],[[0,0,0]],-2)
        self.assertEqual(grid.no_route_diagnostic([0,0,-2],[10,0,-2])['reason'],
                         'goal_occupied_in_configuration_grid')
        grid=FormationGrid([[0,0,-2]],[0,0,-2],[10,0,-2],[[0,0,0]],-2)
        self.assertEqual(grid.no_route_diagnostic([0,0,-2],[10,0,-2])['reason'],
                         'no_verified_start_connector')

    def test_far_altitude_obstacles_do_not_block_horizontal_route(self):
        grid=FormationGrid([[5,0,20]],[0,0,-2],[10,0,-2],[[0,0,0]],-2)
        self.assertTrue(grid.clear([0,0],[10,0]))

    def test_native_rejects_invalid_input(self):
        import ctypes
        cells=np.zeros((5,5),dtype=np.uint8);out=np.empty((20,2),dtype=np.float64)
        status=self.native.lib.swarmformation_astar(cells.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            5,5,.5,float('nan'),0,1,1,0,0,out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),20)
        self.assertLess(status,0)

    def test_random_grids_match_reachability_without_corner_cutting(self):
        rng=np.random.default_rng(17)
        for _ in range(30):
            grid=FormationGrid([],[-2,-2,-2],[2,2,-2],[[0,0,0]],-2,margin=2.)
            grid.cells[:]=(rng.random(grid.cells.shape)<.3)
            grid.cells[[0,-1],:]=1;grid.cells[:,[0,-1]]=1
            start=tuple(grid.index([-2,-2]));goal=tuple(grid.index([2,2]))
            grid.cells[start]=grid.cells[goal]=0
            queue=deque([start]);seen={start}
            while queue:
                x,y=queue.popleft()
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        nx,ny=x+dx,y+dy
                        if (not dx and not dy) or not (0<nx<grid.cells.shape[0]-1 and 0<ny<grid.cells.shape[1]-1):continue
                        if grid.cells[nx,ny] or (dx and dy and (grid.cells[x+dx,y] or grid.cells[x,y+dy])):continue
                        if (nx,ny) not in seen:seen.add((nx,ny));queue.append((nx,ny))
            path=self.native.search(grid,[-2,-2,-2],[2,2,-2])
            self.assertEqual(path is not None,goal in seen)

    def test_stale_source_manifest_rejected_before_flight(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'native';shutil.copytree(NATIVE,root)
            with (root/'src/bridge.cpp').open('a') as f:f.write('\n// changed source\n')
            with patch('swarm_navigation.NATIVE',root):
                with self.assertRaisesRegex(AvoidanceError,'源码与已编译插件不一致'):NativeSearch()

    def test_missing_binary_fails_before_flight(self):
        with patch('swarm_navigation.NATIVE',Path('/nonexistent-native-search')):
            with self.assertRaisesRegex(AvoidanceError,'解锁前停止'):
                NativeSearch()


class NavigationTests(unittest.TestCase):
    def setup_team(self,count=4):
        names=[f'Drone{i+1}' for i in range(count)]
        positions={n:np.array([0,(i-(count-1)/2)*3,-2.]) for i,n in enumerate(names)}
        targets={n:p+np.array([10,0,0]) for n,p in positions.items()}
        states={n:state() for n in names}
        commands={n:[1,0,0] for n in names}
        return positions, targets, states, commands

    def test_map_persists_and_does_not_erase_geometry_beside_peers(self):
        nav=SwarmNavigation()
        nav.observe({'a':np.array([[3,0,0],[5,0,0]])},{'a':np.array([0,0,-2]),'b':np.array([3,0,-2])},1)
        self.assertEqual(list(nav.memory.values()),[(3.,0.,-2.),(5.,0.,-2.)])
        nav.observe({'a':np.empty((0,3))},{'a':np.array([1,0,-2])},2)
        self.assertEqual(len(nav.memory),2)

    def test_whole_team_brakes_before_search(self):
        p,t,s,c=self.setup_team()
        s['Drone2']=state(1,(.3,0,0))
        nav=SwarmNavigation();result,info=nav.update(s,p,c,t,1,'move')
        self.assertEqual(info['mode'],'braking')
        self.assertTrue(all(v==[0,0,0] for v in result.values()))
        self.assertEqual(nav.stats['replans'],0)

    def test_horizontal_routes_preserve_slots_and_original_goal_for_all_counts(self):
        for count in range(1,11):
            p,t,s,c=self.setup_team(count);nav=SwarmNavigation()
            result,info=nav.update(s,p,c,t,1,'move')
            self.assertTrue(nav.enabled)
            route=nav.stats['routes'][0]
            self.assertEqual(len(route['formation_offsets_ned_m']),count)
            self.assertEqual(route['goal_center_world_ned_m'],[10,0,-2])
            values=list(result.values())
            for v in values:np.testing.assert_allclose(v,values[0],atol=1e-8)
            self.assertLessEqual(np.linalg.norm(values[0]),1.5)

    def test_route_time_budget_is_cost_based_and_bounded(self):
        p,t,states,c=self.setup_team(1);nav=SwarmNavigation()
        t={n:(v+[100,0,0]).tolist() for n,v in p.items()}
        nav.update(states,p,c,t,1,'move')
        self.assertGreater(nav.phase_budget_s,100)
        self.assertLessEqual(nav.phase_budget_s,MAX_ROUTE_PHASE_S)
        nav.update(states,p,c,t,2,'land')
        self.assertEqual(nav.phase_budget_s,100)

    def test_long_city_detour_gets_cost_budget_but_not_unlimited_extension(self):
        p,t,states,c=self.setup_team(3);nav=SwarmNavigation()
        # Use a genuinely long route; a repeated 10 m route with no movement
        # now correctly trips the separate repeated-short-route guard.
        t={n:(v+[100,0,0]).tolist() for n,v in p.items()}
        nav.update(states,p,c,t,1,'move')
        # Recorded City regression was still following a safe route after 240 s.
        nav._plan(p,nav.phase_started+240.)
        self.assertGreater(nav.phase_budget_s,240.)
        self.assertLessEqual(nav.phase_budget_s,MAX_ROUTE_PHASE_S)
        nav._plan(p,nav.phase_started+10000.)
        self.assertEqual(nav.phase_budget_s,MAX_ROUTE_PHASE_S)
        nav.update(states,p,c,t,2,'land')
        self.assertEqual(nav.phase_budget_s,100.)

    def test_takeoff_and_landing_keep_original_controller(self):
        p,t,s,c=self.setup_team()
        for kind, targets in [('land',t),('move',{n:v+[0,0,-20] for n,v in p.items()})]:
            nav=SwarmNavigation();result,info=nav.update(s,p,c,targets,1,kind)
            self.assertIs(result,c);self.assertIsNone(info);self.assertFalse(nav.enabled)

    def test_progresses_waypoints_and_reaches_unchanged_goal(self):
        p,t,s,c=self.setup_team();nav=SwarmNavigation()
        nav.update(s,p,c,t,1,'move')
        for tick in range(20):
            point=np.array(nav.path[nav.index])
            p={n:point+nav.slots[i] for i,n in enumerate(p)}
            s={n:state(2+tick) for n in p}
            result,info=nav.update(s,p,c,t,1,'move')
            if info['mode']=='goal_reached':break
        self.assertEqual(info['mode'],'goal_reached')
        for n in p:np.testing.assert_allclose(p[n],t[n])

    def test_new_geometry_replans_without_erasing_persistent_map(self):
        p,t,s,c=self.setup_team(1);nav=SwarmNavigation()
        nav.update(s,p,c,t,1,'move')
        nav.memory[(12,0,-8)]=(3,0,-2)
        s={n:state(2) for n in p}
        _,info=nav.update(s,p,c,t,1,'move')
        self.assertEqual(nav.stats['replans'],2)
        self.assertEqual(len(nav.memory),1)
        self.assertGreater(np.max(np.abs(nav.path[:,1])),1)

    def test_obstacle_on_later_leg_replans_before_reaching_wall(self):
        p,t,states,c=self.setup_team(1);nav=SwarmNavigation()
        nav.update(states,p,c,t,1,'move')
        self.assertLess(nav.path[nav.index][0],8.)
        nav.memory[(32,0,-8)]=(8.,0.,-2.)
        nav.update({'Drone1':state(2)},p,c,t,1,'move')
        self.assertEqual(nav.stats['replans'],2)
        self.assertGreater(np.max(np.abs(nav.path[:,1])),1.)

    def test_navigation_audit_is_json_serializable(self):
        p,t,states,c=self.setup_team();nav=SwarmNavigation()
        nav.update(states,p,c,t,1,'move')
        json.dumps(nav.stats)
        self.assertEqual(nav.stats['activated_phases'],[1])
        self.assertEqual(nav.stats['completed_phases'],[])
        with self.assertRaisesRegex(AvoidanceError,'尚未到达'):
            nav.complete_phase(1,p)
        nav.complete_phase(1,t)
        self.assertEqual(nav.stats['completed_phases'],[1])
        json.dumps(nav.stats)

    def test_inertial_closed_loop_detours_and_finishes_one_four_ten(self):
        # Synthetic dynamics regression, explicitly not an AirSim/video test.
        for count in (1,4,10):
            with self.subTest(count=count):
                p,targets,_,commands=self.setup_team(count)
                p={n:v+[-10,0,0] for n,v in p.items()}
                targets={n:(v+[20,0,0]).tolist() for n,v in p.items()}
                velocities={n:np.zeros(3) for n in p}
                wall=np.array([[0,y,-2] for y in np.arange(-5,5.1,.2)])
                controller=ObstacleAvoidance();controller.enable_navigation();controller.motion_guard=Mock(check=Mock(return_value=False))
                min_clearance=999.;max_detour=0.
                def read(client,name,sample,pos,ground,**kw):
                    relative=wall-pos
                    return relative[np.linalg.norm(relative,axis=1)<15],{}
                with patch.object(controller,'read_points',side_effect=read):
                    for tick in range(2000):
                        states={n:state(1+tick*.05,velocities[n]) for n in p}
                        result,_=controller.apply(None,states,p,{n:0 for n in p},commands,
                            targets=targets,phase=1,kind='move')
                        for n in p:
                            velocities[n]+=.25*(np.array(result[n])-velocities[n])
                            p[n]+=velocities[n]*.05
                            min_clearance=min(min_clearance,float(np.linalg.norm(wall-p[n],axis=1).min()))
                        max_detour=max(max_detour,abs(float(np.mean(list(p.values()),axis=0)[1])))
                        if max(np.linalg.norm(p[n]-targets[n]) for n in p)<.2 and max(np.linalg.norm(v) for v in velocities.values())<.2:
                            controller.navigator.complete_phase(1,p)
                            break
                    else:self.fail('Stopped without completing the original goal')
                self.assertGreater(min_clearance,.65)
                self.assertGreater(max_detour,5.)
                self.assertEqual(controller.navigator.stats['completed_phases'],[1])

    def test_safe_start_connector_is_flown_with_inertial_tracking(self):
        data=json.loads((Path(__file__).parent/'fixtures/native_blocked_start.json').read_text())
        points=np.asarray(data['points']);slots=np.asarray(data['slots'])
        names=['Drone1','Drone2','Drone3']
        positions={n:np.asarray(data['start'])+slots[i] for i,n in enumerate(names)}
        targets={n:(np.asarray(data['goal'])+slots[i]).tolist() for i,n in enumerate(names)}
        velocities={n:np.zeros(3) for n in names}
        controller=ObstacleAvoidance();controller.enable_navigation();controller.motion_guard=Mock(check=Mock(return_value=False));minimum=100.
        def read(client,name,sample,pos,ground,**kw):return points-pos,{}
        with patch.object(controller,'read_points',side_effect=read):
            for tick in range(3000):
                samples={n:state(1+tick*.05,velocities[n]) for n in names}
                commands,_=controller.apply(None,samples,positions,{n:5 for n in names},
                    {n:[0,0,0] for n in names},targets=targets,phase=1,kind='move')
                for n in names:
                    velocities[n]+=.25*(np.asarray(commands[n])-velocities[n])
                    positions[n]+=velocities[n]*.05
                    minimum=min(minimum,float(np.linalg.norm(points-positions[n],axis=1).min()))
                if max(np.linalg.norm(positions[n]-targets[n]) for n in names)<.2 and max(np.linalg.norm(v) for v in velocities.values())<.2:
                    controller.navigator.complete_phase(1,positions)
                    break
            else:self.fail('Start connector never completed the original goal')
        self.assertGreater(minimum,1.35)
        self.assertIsNotNone(controller.navigator.stats['routes'][0]['verified_start_connector_world_xy_m'])
        self.assertEqual(controller.navigator.stats['completed_phases'],[1])

    def test_unreachable_goal_has_bounded_wait_not_success(self):
        p,t,s,c=self.setup_team(1);nav=SwarmNavigation()
        nav.memory[(40,0,-8)]=(10,0,-2)
        result,info=nav.update(s,p,c,t,1,'move')
        self.assertEqual(info['mode'],'waiting_for_route')
        self.assertEqual(nav.stats['replans'],0)
        with self.assertRaisesRegex(AvoidanceError,'未找到可通行路径'):
            nav.update({'Drone1':state(7)},p,c,t,1,'move')


if __name__=='__main__':unittest.main()
