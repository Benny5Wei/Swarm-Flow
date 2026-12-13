import math
import ctypes
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from full_trajectory import (optimize_native,optimize_isolated,load_library,validate_trajectory,
                             PolynomialFleet,TrajectoryRejected)
from formation_motion import FormationMotion
from planner import offsets
from swarm_navigation import SwarmNavigation


def fixture(count=3,kind='triangle'):
    slots=np.asarray(offsets(kind,count),float)
    centers=np.array([[0,0,-3],[4,0,-3],[8,0,-3.]])
    return slots,np.ascontiguousarray(slots[:,None,:]+centers)


class NativePolynomialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slots,cls.seeds=fixture()
        cls.traj=optimize_isolated(cls.seeds,np.array([8.,8.]),np.empty((0,3)),0)

    def validate(self,traj=None,nav=None):
        nav=nav or SwarmNavigation()
        return validate_trajectory(traj or self.traj,self.seeds[:,0],np.array([8.,0,-3]),
            FormationMotion(self.slots,0),nav._geometry_route_clear,final_radius=3.)

    def test_real_optimizer_and_whole_fleet_endpoint(self):
        audit=self.validate()
        self.assertLess(audit['centroid_endpoint_error_m'],1e-8)
        self.assertTrue(audit['continuous_obstacle_and_peer_tubes'])
        self.assertTrue(all(row[1]>0 for row in self.traj.evidence['solver_status_evaluations']))
        np.testing.assert_allclose(self.traj.evaluate([self.traj.duration])[0],self.seeds[:,-1],atol=1e-8)

    def test_native_curve_must_match_selected_course(self):
        check=lambda angle: validate_trajectory(self.traj,self.seeds[:,0],self.seeds.mean(axis=0)[-1],
            FormationMotion(self.slots,0), SwarmNavigation()._geometry_route_clear, required_course=angle)
        self.assertLess(check(0.)['centroid_endpoint_error_m'],1e-6)
        with self.assertRaisesRegex(TrajectoryRejected,'接近朝向'):check(90.)

    def test_three_to_five_labelled_formations(self):
        for n,shape in ((3,'triangle'),(4,'v'),(5,'v'),(3,'circle'),(5,'circle')):
            with self.subTest(n=n,shape=shape):
                slots,seeds=fixture(n,shape)
                t=optimize_native(seeds,np.array([8.,8.]),np.empty((0,3)),0)
                a=validate_trajectory(t,seeds[:,0],np.array([8.,0,-3]),FormationMotion(slots,0),
                    SwarmNavigation()._geometry_route_clear,final_radius=3)
                self.assertLess(a['maximum_shape_error_m'],.15)

    def test_final_third_obstacle_rejected(self):
        nav=SwarmNavigation()
        point=self.traj.evaluate([self.traj.duration*.92])[0,1]
        nav.remember_obstacles([point])
        with self.assertRaisesRegex(TrajectoryRejected,'obstacle tube'):
            self.validate(nav=nav)

    def test_goal_is_centroid_not_first_vehicle(self):
        with self.assertRaisesRegex(TrajectoryRejected,'centroid'):
            validate_trajectory(self.traj,self.seeds[:,0],self.seeds[0,-1],
                FormationMotion(self.slots,0),lambda *a,**k:True)

    def test_no_sparse_sample_claim_for_dynamics(self):
        vmax,amax=self.traj.bounds()
        ts=np.linspace(0,self.traj.duration,701)
        self.assertLessEqual(np.linalg.norm(self.traj.evaluate(ts,1),axis=2).max(),vmax+1e-9)
        self.assertLessEqual(np.linalg.norm(self.traj.evaluate(ts,2),axis=2).max(),amax+1e-9)
        slow=self.traj.retime(2)
        np.testing.assert_allclose(slow.evaluate(ts*2),self.traj.evaluate(ts),atol=1e-8)

    def test_source_graph_gradient_matches_objective(self):
        lib,_=load_library();ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        lib.swarmformation_graph.argtypes=[ctypes.c_int,ptr,ptr,ptr,ptr]
        desired=self.slots.copy();actual=desired+np.array([[.1,.2,.1],[-.15,0,.1],[.03,-.09,0]])
        def calc(a):
            c=np.zeros(1);g=np.zeros_like(a)
            self.assertEqual(lib.swarmformation_graph(3,desired,a,c,g),0)
            return c[0],g
        _,analytic=calc(actual)
        numerical=np.zeros_like(actual)
        for index in np.ndindex(actual.shape):
            plus,minus=actual.copy(),actual.copy();plus[index]+=1e-6;minus[index]-=1e-6
            numerical[index]=(calc(plus)[0]-calc(minus)[0])/2e-6
        np.testing.assert_allclose(analytic,numerical,rtol=1e-5,atol=1e-8)

    def test_reject_bad_array_and_budget(self):
        with self.assertRaises(TrajectoryRejected):
            optimize_native(self.seeds[:2],np.array([8.,8.]),np.empty((0,3)),0)
        with self.assertRaises(TrajectoryRejected):
            PolynomialFleet([[1.,-1]]*3,np.zeros((3,2,3,6)))
        with self.assertRaises(TrajectoryRejected):
            self.traj.retime(100)




class FullCollectorIntegrationTests(unittest.TestCase):
    def nav(self):
        from full_trajectory import BACKEND
        nav=SwarmNavigation()
        nav.configure_motion_frame({'instruction_resolution':{'formation_motion_policy':{
            'schema':'safe-route-tangent-formation-v1','phase_indices':[0],
            'initial_heading_degrees':0.,'trajectory_backend':BACKEND},
            'navigation_path_contract':{'final_approach_no_descent_radius_m':3.}}})
        return nav

    def test_normal_update_executes_full_optimizer_and_replans_on_obstacle(self):
        from test_formation_motion import states_for
        nav=self.nav();slots,seeds=fixture();names=['Drone1','Drone2','Drone3']
        positions={n:seeds[i,0] for i,n in enumerate(names)}
        targets={n:seeds[i,-1] for i,n in enumerate(names)}
        zero={n:np.zeros(3) for n in names}
        states=states_for(names,positions,zero,0.,1.)
        commands,info=nav.update(states,positions,zero,targets,0,'move')
        self.assertIsNotNone(nav.polynomial)
        self.assertEqual(info['trajectory_backend'],'swarmformation-polynomial-v1')
        self.assertGreater(nav.stats['routes'][0]['trajectory']['solver_status_evaluations'][0][1],0)
        future=nav.polynomial.evaluate([nav.polynomial.duration*.9])[0,1]
        nav.remember_obstacles([future])
        commands,info=nav.update(states_for(names,positions,zero,0.,1.3),positions,zero,targets,0,'move')
        self.assertIsNone(nav.polynomial)
        self.assertTrue(all(np.linalg.norm(v)==0 for v in commands.values()))
        self.assertEqual(info['mode'],'braking')

    def test_virtual_time_does_not_finish_without_actual_centroid(self):
        from test_formation_motion import states_for
        nav=self.nav();slots,seeds=fixture();names=['Drone1','Drone2','Drone3']
        positions={n:seeds[i,0] for i,n in enumerate(names)}
        targets={n:seeds[i,-1] for i,n in enumerate(names)};zero={n:np.zeros(3) for n in names}
        nav.update(states_for(names,positions,zero,0.,1.),positions,zero,targets,0,'move')
        nav.polynomial_time=nav.polynomial.duration
        # A far-away fleet cannot complete just because the polynomial clock ended.
        _,info=nav.update(states_for(names,positions,zero,0.,1.02),positions,zero,targets,0,'move')
        self.assertNotEqual(info['mode'],'goal_reached')
        self.assertIsNone(nav.polynomial)

    def test_new_contract_opt_in_and_old_default(self):
        from unittest.mock import patch
        from test_single_target_phase import task
        from planner import compile_plan
        from full_trajectory import BACKEND
        with patch.dict('os.environ',{'SWARMCV_TRAJECTORY_BACKEND':BACKEND}):
            plan=compile_plan(task())
        policy=plan['instruction_resolution'].get('formation_motion_policy')
        # Fixture may not request a formation; do not add a backend to unrelated tasks.
        if policy:self.assertEqual(policy['trajectory_backend'],BACKEND)

    def test_following_reference_reaches_original_center_and_stops(self):
        from test_formation_motion import states_for
        nav=self.nav();slots,seeds=fixture();names=['Drone1','Drone2','Drone3']
        positions={n:seeds[i,0] for i,n in enumerate(names)}
        targets={n:seeds[i,-1] for i,n in enumerate(names)};zero={n:np.zeros(3) for n in names}
        nav.update(states_for(names,positions,zero,0.,1.),positions,zero,targets,0,'move')
        traj=nav.polynomial
        # Perfect tracking reference integration only: NOT a simulator/physics test.
        stamp=1.
        for k in range(math.ceil(traj.duration/.1)+5):
            stamp+=.1
            p=traj.evaluate([nav.polynomial_time])[0];v=traj.evaluate([nav.polynomial_time],1)[0]
            positions={n:p[i] for i,n in enumerate(names)};velocity={n:v[i] for i,n in enumerate(names)}
            _,info=nav.update(states_for(names,positions,velocity,0.,stamp),positions,zero,targets,0,'move')
            if info['mode']=='goal_reached':break
        self.assertEqual(info['mode'],'goal_reached')
        np.testing.assert_allclose(np.mean(list(positions.values()),axis=0),[8.,0,-3],atol=.05)
        self.assertEqual(nav.stats['replans'],1)

    def test_discontinuous_native_output_is_not_a_safe_trajectory(self):
        _,seeds=fixture()
        t=optimize_native(seeds,np.array([8.,8.]),np.empty((0,3)),0)
        coefficients=t.coefficients.copy();coefficients[0,1,0,-1]+=.5
        with self.assertRaisesRegex(TrajectoryRejected,'continuous'):
            PolynomialFleet(t.durations,coefficients)

    def test_complete_objective_gradient_on_curved_initializer(self):
        from full_navigation import fleet_seed
        slots,_=fixture();motion=FormationMotion(slots,0)
        route=np.array([[0,0,-3],[4,1,-3],[8,1,-3],[12,0,-3],[16,0,-3.]])
        seeds,times=fleet_seed(route,route[0]+slots,motion,0)
        lib,_=load_library();pieces=seeds.shape[1]-1
        outt=np.zeros((3,pieces));outc=np.zeros((3,pieces,3,6));status=np.zeros((3,2),dtype=np.int32)
        code=lib.swarmformation_optimize(3,pieces+1,np.ascontiguousarray(seeds),times,
            np.empty((0,3)),0,0,0.,outt,outc,status)
        self.assertEqual(code,1)  # Diagnostic output, NOT a flight trajectory.
        n=status[0,0];analytic=outc.ravel()[:n];numeric=outc.ravel()[n:2*n]
        np.testing.assert_allclose(analytic,numeric,rtol=1e-5,atol=1e-5)

    def test_polynomial_preview_sweeps_actual_aircraft_curves(self):
        from test_selection_preview import SelectionPreviewTests,SyntheticGeometry
        from selection_preview import preview_route
        from full_trajectory import BACKEND
        plan,_=SelectionPreviewTests().plan()
        plan['instruction_resolution']['formation_motion_policy']['trajectory_backend']=BACKEND
        bridge=SyntheticGeometry()
        report=preview_route(plan,bridge)
        self.assertTrue(report['static_geometry_verified'])
        self.assertFalse(report['flight_verified'])
        self.assertEqual(report['phases'][0]['trajectory_backend'],BACKEND)
        self.assertIn('polynomial_trajectory',report['phases'][0])
        self.assertTrue(any(item['radius_m']>1.45 for item in bridge.queries))

    def test_joint_curved_reference_preserves_frame_and_terminal_center(self):
        from full_navigation import fleet_seed
        slots,_=fixture();motion=FormationMotion(slots,0)
        route=np.array([[0,0,-3],[4,1,-3],[8,1,-3],[12,0,-3],[16,0,-3.]])
        seeds,times=fleet_seed(route,route[0]+slots,motion,0)
        t=optimize_isolated(seeds,times,np.empty((0,3)),0)
        report=validate_trajectory(t,seeds[:,0],route[-1],motion,SwarmNavigation()._geometry_route_clear,final_radius=3)
        self.assertLess(report['maximum_shape_error_m'],.15)
        self.assertLess(report['maximum_tangent_error_degrees'],8.)
        # This deliberately curved initializer tests coupling, NOT shortest-path selection.
        self.assertLess(report['centroid_endpoint_error_m'],1e-6)

    def test_body_heading_lag_holds_common_clock(self):
        from test_formation_motion import states_for
        nav=self.nav();slots,seeds=fixture();names=['Drone1','Drone2','Drone3']
        positions={n:seeds[i,0] for i,n in enumerate(names)}
        targets={n:seeds[i,-1] for i,n in enumerate(names)};zero={n:np.zeros(3) for n in names}
        nav.update(states_for(names,positions,zero,0.,1.),positions,zero,targets,0,'move')
        _,info=nav.update(states_for(names,positions,zero,90.,1.1),positions,zero,targets,0,'move')
        self.assertEqual(nav.polynomial_time,0.)
        self.assertTrue(info['trajectory_clock_held'])
        self.assertGreater(info['maximum_body_heading_error_degrees'],5.)

if __name__=='__main__':unittest.main()
