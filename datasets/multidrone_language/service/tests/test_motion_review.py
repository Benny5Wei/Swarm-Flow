"""No RPC: avoidable route turns and physical formation continuity."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formation_motion import FormationMotion, MAP_CLEARANCE_M, heading, wrap, rotate_slots
from swarm_navigation import SwarmNavigation
from planner import offsets
from test_formation_motion import states_for
import test_persistent_navigation as persistent_tests


class DirectnessTests(unittest.TestCase):
    def setup_nav(self, count=3):
        nav = SwarmNavigation()
        nav.names = [f'Drone{i+1}' for i in range(count)]
        nav.slots = np.asarray(offsets('v', count), dtype=float)
        nav.motion = FormationMotion(nav.slots, 0.)
        nav.goal = np.array([18., 0., -4.])
        nav.allow_ascent = True
        nav.phase = 1
        nav.phase_started = 0.
        return nav

    def test_direct_first_before_grid_capacity_or_reverse_connectors(self):
        for count in (3,4,5):
            with self.subTest(count=count):
                nav=self.setup_nav(count)
                center=np.array([0.,0.,-4.])
                nav._grid=Mock(side_effect=AssertionError('Safe direct route must not need a grid'))
                nav._plan({n:center+nav.slots[i] for i,n in enumerate(nav.names)},1.)
                nav._grid.assert_not_called()
                np.testing.assert_allclose(nav.path[[0,-1]], [center,nav.goal], atol=1e-12)
                self.assertTrue(np.all(np.diff(nav.path,axis=0)[:,0]>0))
                self.assertTrue(np.all(np.linalg.norm(np.diff(nav.path,axis=0),axis=1)<=6.01))
                self.assertEqual(nav.stats['routes'][-1]['route_source'],'verified_direct')
                self.assertFalse(nav.stats['routes'][-1]['native_astar'])

    def test_grid_uturn_is_removed_without_changing_endpoints(self):
        nav=self.setup_nav()
        old=np.array([[0,0,-4],[-2,1,-4],[0,2,-4],[9,0,-4],[18,0,-4]],dtype=float)
        new=nav.motion.optimize_route(old,nav._route_clear)
        np.testing.assert_allclose(new[[0,-1]],old[[0,-1]])
        self.assertAlmostEqual(sum(np.linalg.norm(b-a) for a,b in zip(new,new[1:])),18.)
        self.assertTrue(all(abs(heading(b-a,0))<1e-8 for a,b in zip(new,new[1:])))
        self.assertLess(nav.motion.route_cost(new),nav.motion.route_cost(old))

    def test_real_wall_keeps_detour_and_unchanged_envelope(self):
        nav=self.setup_nav();nav.goal=np.array([20.,0.,-4.])
        nav.remember_obstacles([[8.,y,-4.] for y in np.arange(-8,8.01,.25)])
        old=np.array([[0,0,-4],[0,16,-4],[20,16,-4],[20,0,-4]],dtype=float)
        self.assertFalse(nav.motion.route_clear(old[[0,-1]],nav._route_clear))
        self.assertTrue(nav.motion.route_clear(old,nav._route_clear))
        new=nav.motion.optimize_route(old,nav._route_clear)
        self.assertIsNotNone(new)
        self.assertTrue(nav.motion.route_clear(new,nav._route_clear))
        np.testing.assert_allclose(new[[0,-1]],old[[0,-1]])
        self.assertGreater(sum(np.linalg.norm(b-a) for a,b in zip(new,new[1:])),20.)
        self.assertEqual(MAP_CLEARANCE_M,1.45)
        np.testing.assert_allclose(new[:,2],-4.)

    def test_rotation_arc_can_reject_a_clear_centerline(self):
        nav=self.setup_nav(5)
        center=np.array([0.,0.,-4.]);goal=np.array([0.,18.,-4.])
        swept=center+nav.motion.slots_at(45.)[-1]
        nav.remember_obstacles([swept])
        self.assertFalse(nav.motion.route_clear([center,goal],nav._route_clear))


class MotionContinuityTests(unittest.TestCase):
    def fixture(self):
        nav,names,p,targets=persistent_tests.FlyThroughTests().setup_nav()
        nav.motion=FormationMotion(nav.slots,0.)
        nav.aligned_leg_key=(nav.stats['replans'],1)
        return nav,names,p,targets

    def test_collinear_motion_frame_does_not_stop_or_realign(self):
        nav,names,p,targets=self.fixture()
        velocities={n:[1.2,0.,0.] for n in names}
        states=states_for(names,p,velocities,0.,2.)
        with patch.object(nav.motion,'align',wraps=nav.motion.align) as align:
            commands,info=nav.update(states,p,velocities,targets,1,'move')
            align.assert_not_called()
        self.assertEqual(nav.index,2)
        self.assertEqual(nav.aligned_leg_key,(nav.stats['replans'],2))
        self.assertEqual(nav.motion.turns,0)
        self.assertEqual(nav.motion.heading,0.)
        self.assertTrue(all(c[0]>1.4 for c in commands.values()))
        self.assertEqual(info['mode'],'following')

    def test_three_to_five_aircraft_straight_transit_has_zero_frame_turns(self):
        for count in (3,4,5):
            for shape in ('line','v'):
                with self.subTest(count=count,shape=shape):
                    nav=SwarmNavigation()
                    start=np.array([0.,0.,-4.]);end=np.array([12.,20.,-4.])
                    reference=heading(end-start,0.)
                    nav.configure_motion_frame({'instruction_resolution':{'formation_motion_policy':{
                        'schema':'safe-route-tangent-formation-v1','phase_indices':[2],
                        'initial_heading_degrees':reference}}})
                    names=[f'Drone{i+1}' for i in range(count)]
                    slots=rotate_slots(offsets(shape,count),reference)
                    p={n:start+slots[i] for i,n in enumerate(names)}
                    targets={n:end+slots[i] for i,n in enumerate(names)}
                    velocities={n:np.zeros(3) for n in names}
                    max_turn=max_lateral=0.
                    align_ticks=0
                    for tick in range(1,1601):
                        states=states_for(names,p,velocities,reference,tick*.05)
                        commands,info=nav.update(states,p,velocities,targets,2,'move')
                        align_ticks+=info['mode']=='aligning_formation'
                        max_turn=max(max_turn,abs(wrap(nav.motion.heading-reference)))
                        center=np.mean(list(p.values()),axis=0)
                        direction=(end-start)/np.linalg.norm(end-start)
                        lateral=center-start-np.dot(center-start,direction)*direction
                        max_lateral=max(max_lateral,float(np.linalg.norm(lateral)))
                        velocities={n:np.asarray(commands[n]) for n in names}
                        p={n:p[n]+velocities[n]*.05 for n in names}
                        if nav.mode=='goal_reached':break
                    self.assertEqual(nav.mode,'goal_reached')
                    self.assertEqual(nav.motion.turns,0)
                    self.assertEqual(align_ticks,0)
                    self.assertLess(max_turn,1e-8)
                    self.assertLess(max_lateral,1e-8)
                    self.assertGreater(nav.stats['fly_through_waypoints'],0)
                    self.assertEqual(nav.stats['motion_frame_audit']['misaligned_samples'],0)


    def test_true_corner_still_stops_then_turns_about_fixed_center(self):
        nav,names,p,targets=self.fixture()
        nav.path[2]=[6.,6.,-2.]
        center=nav.path[1].copy()
        p={n:center+nav.slots[i] for i,n in enumerate(names)}
        zero={n:[0.,0.,0.] for n in names}
        commands,info=nav.update(states_for(names,p,zero,0.,2.),p,zero,targets,1,'move')
        self.assertEqual(info['mode'],'braking_for_turn')
        self.assertEqual(nav.index,2)
        commands,info=nav.update(states_for(names,p,zero,0.,2.02),p,zero,targets,1,'move')
        self.assertEqual(info['mode'],'aligning_formation')
        np.testing.assert_allclose(nav.motion.turn_center,center)
        np.testing.assert_allclose(np.mean(list(info['control_targets_world_ned_m'].values()),axis=0),center)


if __name__=='__main__':unittest.main()
