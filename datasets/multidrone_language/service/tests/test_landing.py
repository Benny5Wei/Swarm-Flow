"""Offline physics-probe protocol and bounded alternate-site policy regressions."""
import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError
from landing import LANDING_SENSOR, SafeLanding, segment_distance


def state(position=(0,0,-5), stamp=2_000_000_000, speed=0):
    return NS(timestamp=stamp,kinematics_estimated=NS(
        position=NS(**dict(zip(('x_val','y_val','z_val'),position))),
        linear_velocity=NS(x_val=speed,y_val=0,z_val=0)))


def grid(center=(0,0), plane=.2, stamp=2_000_000_000, blocked=()):
    points = [[center[0]+x,center[1]+y,plane] for x in range(-4,5) for y in range(-4,5)]
    labels = ['landing_grid_v1:flat']*81
    for i in blocked:
        labels[i] = 'landing_grid_v1:blocked'
    return NS(time_stamp=stamp,point_cloud=np.array(points).ravel().tolist(),groundtruth=labels)


class LandingTests(unittest.TestCase):
    def fixture(self, count=4, blocked=()):
        positions = {f'Drone{i+1}':[0,i*3,-5] for i in range(count)}
        states = {n:state(p) for n,p in positions.items()}
        client = Mock()
        client.getLidarData.side_effect = lambda lidar_name,vehicle_name:grid(positions[vehicle_name][:2],blocked=blocked)
        targets = {n:[*p[:2],0] for n,p in positions.items()}
        controller = SafeLanding()
        return controller, client, states, positions, targets

    def begin(self, fixture):
        controller, client, states, positions, targets = fixture
        controller.begin(client,states,positions,{n:0 for n in targets},{n:.2 for n in targets},targets)
        return controller

    def test_clear_requested_sites_and_all_counts(self):
        for count in range(1,11):
            with self.subTest(count=count):
                f = self.fixture(count)
                c = self.begin(f)
                self.assertEqual(c.targets,f[-1])
                self.assertEqual(c.stage,'reposition')
                self.assertTrue(all(a['horizontal_adjustment_m']==0 for a in c.stats['adjustments']))

    def test_tree_at_original_site_selects_nearby_not_home(self):
        f = self.fixture(blocked=(40,))
        c = self.begin(f)
        for n,p in c.targets.items():
            self.assertGreater(math.dist(p[:2], f[-1][n][:2]),.5)
            self.assertLessEqual(math.dist(p[:2], f[-1][n][:2]),4)
        for i,n in enumerate(c.targets):
            for other in list(c.targets)[:i]:
                self.assertGreaterEqual(segment_distance(f[3][n],c.targets[n],f[3][other],c.targets[other]),2)

    def test_hold_altitude_until_every_vehicle_repositioned_and_settled(self):
        f = self.fixture(blocked=(40,))
        c = self.begin(f)
        targets = c.update(f[1],f[2],f[3],0)
        self.assertTrue(all(p[2]==-5 for p in targets.values()))
        self.assertEqual(c.stage,'reposition')
        # New center sweep must be flat after moving, not the stale blocked ray.
        for n,p in c.targets.items():
            f[3][n][:2] = p[:2]
            f[2][n] = state(f[3][n])
        f[1].getLidarData.side_effect=lambda lidar_name,vehicle_name:grid(f[3][vehicle_name][:2])
        c.update(f[1],f[2],f[3],1)
        c.update(f[1],f[2],f[3],1.2)
        self.assertEqual(c.stage,'reposition')
        targets = c.update(f[1],f[2],f[3],1.3)
        self.assertEqual(c.stage,'descending')
        self.assertTrue(all(p[2]==0 for p in targets.values()))

    def test_reposition_must_stay_in_swept_approach_not_drift_down(self):
        for axis in (1,2):
            f=self.fixture(1,blocked=(40,));c=self.begin(f)
            f[3]['Drone1'][axis]+=.2
            with self.assertRaisesRegex(AvoidanceError,'偏离'):
                c.update(f[1],f[2],f[3],.1)

    def test_no_safe_site_fails_closed(self):
        with self.assertRaisesRegex(AvoidanceError,'没有通过物理扫掠'):
            self.begin(self.fixture(blocked=range(81)))

    def test_rooftop_is_not_new_ground(self):
        f=self.fixture(1)
        f[1].getLidarData.side_effect=None
        f[1].getLidarData.return_value=grid(plane=-2)
        with self.assertRaisesRegex(AvoidanceError,'没有通过物理扫掠'):
            self.begin(f)

    def test_rejection_audit_distinguishes_height_from_physics_failure(self):
        f=self.fixture(1);c=f[0]
        packet=grid(plane=.33)
        packet.groundtruth[0]='landing_grid_v1:path_blocked'
        f[1].getLidarData.side_effect=None;f[1].getLidarData.return_value=packet
        with self.assertRaises(AvoidanceError):self.begin(f)
        report=c.stats['candidate_diagnostics'][-1]
        self.assertEqual(report['eligible_count'],0)
        self.assertEqual(report['maximum_ground_height_delta_m'],.12)
        self.assertEqual(report['maximum_adjustment_m'],4.)
        self.assertEqual(report['candidates'][40]['rejected_by'],['ground_height_mismatch'])
        self.assertIn('physics_sweep_not_flat',report['candidates'][0]['rejected_by'])
        self.assertIn('outside_requested_radius',report['candidates'][0]['rejected_by'])
        self.assertEqual(c.stats['adjustments'],[])

    def test_missing_plugin_stale_and_malformed_fail_closed(self):
        for packet in (grid(stamp=1_000_000_000), NS(time_stamp=2_000_000_000,point_cloud=[0]*243,groundtruth=['out_of_range']*81),
                       NS(time_stamp=2_000_000_000,point_cloud=[float('nan')]*243,groundtruth=['landing_grid_v1:flat']*81)):
            c=SafeLanding(); client=Mock(); client.getLidarData.return_value=packet
            with self.assertRaises(AvoidanceError):
                c.read_grid(client,'Drone1',state(),[0,0,-5])
            self.assertEqual(c.stats['sensor_failures'],1)

    def test_sensor_world_coordinates_and_old_packet_do_not_move_with_body(self):
        c=SafeLanding(); client=Mock(); client.getLidarData.return_value=grid()
        points,_,_=c.read_grid(client,'Drone1',state((.05,0,-5)),[-101.95,-4.5,-.5])
        np.testing.assert_allclose(points[40],[-102,-4.5,4.7])
        with self.assertRaisesRegex(AvoidanceError,'错位'):
            c.read_grid(client,'Drone1',state((.5,0,-5)),[-101.5,-4.5,-.5])

    def test_new_obstacle_during_descent_stops_and_near_ground_keeps_verified_site(self):
        f=self.fixture(1); c=self.begin(f)
        c.update(f[1],f[2],f[3],0)
        c.update(f[1],f[2],f[3],.3)
        f[1].getLidarData.side_effect=lambda **kw:grid(blocked=(40,))
        with self.assertRaisesRegex(AvoidanceError,'新障碍'):
            c.update(f[1],f[2],f[3],.4)
        f[3]['Drone1'][2]=-.3
        f[2]['Drone1']=state(f[3]['Drone1'])
        f[1].reset_mock()
        c.update(f[1],f[2],f[3],.5)
        f[1].getLidarData.assert_not_called()
        f[3]['Drone1'][0]=.2
        with self.assertRaisesRegex(AvoidanceError,'离开'):
            c.update(f[1],f[2],f[3],.6)

    def test_reserved_paths_reject_crossing_and_stationary_peers(self):
        self.assertEqual(segment_distance([0,0],[3,3],[0,3],[3,0]),0)
        self.assertEqual(segment_distance([0,0],[3,0],[0,3],[3,3]),3)
        self.assertAlmostEqual(segment_distance([0,0],[0,0],[1,0],[3,0]),1)
        f=self.fixture(2)
        # Both drones can see only the SAME landing site. No valid assignment.
        def only_shared(lidar_name, vehicle_name):
            packet=grid(f[3][vehicle_name][:2],blocked=range(81))
            index=40 if vehicle_name=='Drone1' else 37
            packet.groundtruth[index]='landing_grid_v1:flat'
            return packet
        f[1].getLidarData.side_effect=only_shared
        with self.assertRaisesRegex(AvoidanceError,'不能同时满足'):
            self.begin(f)

if __name__=='__main__':
    unittest.main()
