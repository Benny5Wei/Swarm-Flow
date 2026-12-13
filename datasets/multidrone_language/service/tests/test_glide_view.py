"""Regression: five nominal endpoint poses do not prove clearance/view of an inbound ramp."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import test_selection_preview as preview_fixtures
from test_selection_preview import SyntheticGeometry
from selection_preview import PreviewError, PreviewUnverified, preview_route
from formation_motion import MAX_LANDMARK_DESCENT_GRADE, FormationMotion
from swarm_navigation import SwarmNavigation
from route_visibility import assess
from single_target_camera import SingleTargetCameraRig


class GlideTests(unittest.TestCase):
    def test_sloping_ramp_finishes_before_protected_zone(self):
        nav=SwarmNavigation();nav.smooth_landmark_descent=True;nav.goal=np.array([0.,0.,1.6]);nav.final_approach_no_descent_radius_m=3.
        nav.slots=np.array([[2.,0.,0.],[-1.,-2.,0.],[-1.,2.,0.]])
        motion=FormationMotion(nav.slots,0.)
        # The formerly accepted 4 m vertical drop 3.5 m from the goal.
        self.assertFalse(nav._planning_route_clear([-3.5,0.,-2.4],[-3.5,0.,1.6]))
        start=np.array([-55.,-6.,-6.]);r=motion.bounded_approach(start,nav.goal,nav._planning_route_clear,0.,required_heading=0.,smooth_descent=True)
        self.assertIsNotNone(r);np.testing.assert_allclose(r[-1],nav.goal)
        d=np.diff(r,axis=0);self.assertTrue(np.all(d[:,2]<=np.linalg.norm(d[:,:2],axis=1)*MAX_LANDMARK_DESCENT_GRADE+1e-6));self.assertGreater(d[0,2],0.)
        self.assertTrue(all(np.linalg.norm(b[:2]-nav.goal[:2])>3. for a,b in zip(r,r[1:]) if b[2]>a[2]+1e-6))

    def test_next_altitude_has_budget_but_global_limit_remains(self):
        p,_=preview_fixtures.SelectionPreviewTests().plan();bridge=SyntheticGeometry();bridge.route_attempts=8
        self.assertEqual(preview_route(p,bridge)['status'],'ready')
        bridge.route_attempts=32
        with self.assertRaises(PreviewUnverified) as exc:preview_route(p,bridge)
        self.assertEqual(exc.exception.reason,'candidate_budget_exhausted')

    def fixture(self, correct=True):
        p,_=preview_fixtures.SelectionPreviewTests().plan();r=p['instruction_resolution'];names=['Drone1','Drone2','Drone3'];slots=np.array([[2.,0.,0.],[-1.,-2.,0.],[-1.,2.,0.]])
        pts=[[30.,(k-4)*.1,0.] for k in range(9)];r['target_framing']['look_at_world_ned_m']=pts[4]
        rule=p['terminal_contract']['initial_visibility'];rule['headings_degrees']=dict.fromkeys(names,0.);rule['surface_samples']['points_world_ned_m']=pts
        path={n:np.array([slots[i],slots[i]+[8.,0.,0.]]) for i,n in enumerate(names)};reg=r['native_surface_registration']
        def query(rays):
            out=[]
            for ray in rays:
                self.assertEqual(ray['purpose'],'landmark_view'); a,b=np.array(ray['start_world_ned_m']),np.array(ray['end_world_ned_m']);hit=b-.15*(b-a)/np.linalg.norm(b-a)
                out.append(dict(blocked=True,start_penetrating=False,channel='Visibility',hit_position_world_ned_m=hit,component_path=reg['component_path'],hit_item=reg['hit_item'] if correct else reg['hit_item']+1))
            return out
        return p,path,FormationMotion(slots,0.),names,SimpleNamespace(query=query,camera_fovs=dict.fromkeys(names,90.)),{}

    def test_live_visibility_requires_matching_instance_not_just_projection(self):
        ok=assess(*self.fixture());self.assertEqual(ok['minimum_visible_vehicles'],3); self.assertGreater(ok['stations'],2)
        with self.assertRaises(PreviewUnverified) as e:assess(*self.fixture(correct=False))
        self.assertEqual(e.exception.reason,'sampled_fleet_view_lost'); self.assertEqual(e.exception.diagnostics['minimum_visible_vehicles'],0)

    def test_visibility_cannot_accept_pawn_sweep_without_optical_channel(self):
        args=self.fixture();args[-2].query=lambda rays:[{'blocked':False} for _ in rays]
        with self.assertRaisesRegex(PreviewError,'Visibility'):assess(*args)

    def test_runtime_altitude_proxy_is_not_optical_visibility_proof(self):
        args=self.fixture();args[-2].query=lambda rays:self.fail('no visibility raycast in a point cloud')
        r=assess(*args,trace_static=False);self.assertEqual(r['minimum_in_frame_vehicles'],3);self.assertNotIn('minimum_visible_vehicles',r)

    def test_actual_fpv_all_out_of_frame_or_missing_vehicle_rejected(self):
        plan,_,_,names,_,_=self.fixture();rig=SimpleNamespace(smooth_camera=True,plan=plan,records={n:{'measurement_source':'image_metadata','surface_points_in_frame':0} for n in names});i=plan['instruction_resolution']['outbound_phase_indices'][0]
        check=lambda:SingleTargetCameraRig.check_fleet_frame(rig,i,names)
        with self.assertRaisesRegex(RuntimeError,'投影不足'):check()
        rig.records[names[0]]['surface_points_in_frame']=6;check();rig.records[names[-1]]['measurement_source']='camera_state'
        with self.assertRaisesRegex(RuntimeError,'投影不足'):check()
