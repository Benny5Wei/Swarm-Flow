"""Fresh observed obstacles may reject, never replace, swept landing evidence."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from landing import SafeLanding
import test_landing as fixtures
from avoidance import AvoidanceError

class ObservedEnvelopeTests(unittest.TestCase):
    def controller(self, points):
        c=SafeLanding(avoidance=SimpleNamespace())
        c.observed_world=np.asarray(points,dtype=float).reshape(-1,3)
        return c
    def test_raised_curb_rejected_without_widening_ground_filter(self):
        c=self.controller([[.7,0,.066]])  # 0.134m above surveyed plane .2
        self.assertLess(c._observed_clearance([0,0,-4],[0,0,0],.2),1.05)
    def test_support_floor_filtered_but_raised_obstacle_not(self):
        c=self.controller([[0,0,.081],[0,0,.2]])
        self.assertIsNone(c._observed_clearance([0,0,-4],[0,0,0],.2))
        c.observed_world=np.array([[0,0,.079]])
        self.assertLess(c._observed_clearance([0,0,-4],[0,0,0],.2),1.05)
    def test_full_column_not_only_start_or_endpoint(self):
        c=self.controller([[.9,0,-2]])
        self.assertAlmostEqual(c._observed_clearance([0,0,-4],[0,0,0],.2),.9)
    def test_horizontal_approach_also_screened(self):
        c=self.controller([[1,0,-4]])
        self.assertEqual(c._observed_clearance([0,0,-4],[2,0,0],.2),0)
    def test_drift_margin_is_additional_not_relaxed(self):
        c=self.controller([[1.,0,-2]])
        self.assertLess(c._observed_clearance([0,0,-4],[0,0,0],.2),c.stats['observed_clearance_m'])
    def test_empty_cloud_does_not_override_failed_physics(self):
        f=fixtures.LandingTests().fixture(1,blocked=range(81));c=f[0]
        c.avoidance=SimpleNamespace();c._refresh_observed=lambda *a:None
        with self.assertRaises(AvoidanceError):fixtures.LandingTests().begin(f)
    def test_obstructed_requested_site_selects_other_swept_site(self):
        f=fixtures.LandingTests().fixture(1);c=f[0]
        c.avoidance=SimpleNamespace();c.observed_world=np.array([[.7,0,.066]])
        c._refresh_observed=lambda *a:None
        fixtures.LandingTests().begin(f)
        self.assertNotEqual(c.targets['Drone1'][:2],[0,0])
        self.assertIn('observed_approach_or_descent_envelope_blocked',c.stats['candidate_diagnostics'][0]['candidates'][40]['rejected_by'])
    def test_new_obstacle_before_descent_replans_at_altitude(self):
        f=fixtures.LandingTests().fixture(1);c=f[0]
        c.avoidance=SimpleNamespace();c._refresh_observed=lambda *a:None
        fixtures.LandingTests().begin(f)
        c.update(f[1],f[2],f[3],0)
        c.observed_world=np.array([[.7,0,.066]])
        targets=c.update(f[1],f[2],f[3],.3)
        self.assertEqual(c.stage,'reposition')
        self.assertEqual(c.replans,1)
        self.assertEqual(targets['Drone1'][2],-5)
    def test_missing_observation_fails_closed(self):
        from unittest.mock import Mock
        f=fixtures.LandingTests().fixture(1);c=f[0]
        c.avoidance=Mock();c.avoidance.read_points.side_effect=AvoidanceError('stale scan')
        with self.assertRaisesRegex(AvoidanceError,'stale scan'):fixtures.LandingTests().begin(f)
    def test_observed_rejections_keep_original_radius_and_height_limits(self):
        f=fixtures.LandingTests().fixture(1);c=f[0]
        c.avoidance=SimpleNamespace();c._refresh_observed=lambda *a:None
        c.observed_world=np.array([[.7,0,.066]])
        fixtures.LandingTests().begin(f)
        self.assertLessEqual(np.linalg.norm(np.array(c.targets['Drone1'][:2])),4)
        d=c.stats['candidate_diagnostics'][0]
        self.assertEqual(d['maximum_adjustment_m'],4)
        self.assertEqual(d['maximum_ground_height_delta_m'],.12)
    def test_observations_recorded_before_ground_filter_for_candidate_specific_plane(self):
        from avoidance import ObstacleAvoidance
        from test_avoidance import state,scan
        from unittest.mock import Mock
        a=ObstacleAvoidance();client=Mock();client.getLidarData.return_value=scan([1,0,.19])
        a.ground_planes['Drone1']=.2
        filtered,_=a.read_points(client,'Drone1',state(),[0,0,0],0)
        self.assertEqual(len(filtered),0)
        np.testing.assert_allclose(a.world_clouds['Drone1'],[[1,0,.19]])
if __name__=='__main__':unittest.main()
