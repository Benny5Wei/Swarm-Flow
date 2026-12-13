"""Offline tests for the option embedded in normal collection; never starts UE."""
import math
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avoidance import AvoidanceError, LIDAR_NAME, LIDAR_SETTINGS, ObstacleAvoidance
from planner import compile_plan, InputError
from runtime import settings_for, Collector
from landing import LANDING_SENSOR, LANDING_SETTINGS
from test_landing import grid


def request(count, enabled=None):
    req = {'scene_id': 'soulcity', 'instruction_class': 'F',
           'instruction': f'{count}架无人机一字起飞1米，向前飞行2米，然后落地。',
           'drone_count': count, 'safety_confirmed': True,
           'spawn_positions_ned_m': [{'vehicle_name': f'Drone{i+1}', 'x': 0, 'y': i*3, 'z': -.3}
                                     for i in range(count)]}
    if enabled is not None:
        req['capture'] = {'obstacle_avoidance_enabled': enabled}
    return req


def state(yaw=0, timestamp=2_000_000_000):
    return NS(timestamp=timestamp, kinematics_estimated=NS(
        position=NS(x_val=0, y_val=0, z_val=0),
        linear_velocity=NS(x_val=0, y_val=0, z_val=0),
        orientation=NS(x_val=0, y_val=0, z_val=math.sin(yaw/2), w_val=math.cos(yaw/2))))


def scan(points=(), timestamp=2_000_000_000):
    data = list(points)
    size = LIDAR_SETTINGS['NumberOfChannels'] * LIDAR_SETTINGS['MeasurementsPerCycle'] * 3
    return NS(time_stamp=timestamp, point_cloud=data + [0.]*(size-len(data)))


class OptionTests(unittest.TestCase):
    def test_all_counts_and_both_switch_states(self):
        for n in range(1, 11):
            for enabled in (False, True):
                with self.subTest(n=n, enabled=enabled):
                    req = compile_plan(request(n, enabled))['request']
                    self.assertIs(req['capture']['obstacle_avoidance_enabled'], enabled)
                    vehicles = settings_for(req)['Vehicles']
                    self.assertEqual(len(vehicles), n)
                    for vehicle in vehicles.values():
                        self.assertEqual('Sensors' in vehicle, enabled)
                        if enabled:
                            self.assertEqual(vehicle['Sensors'][LIDAR_NAME], LIDAR_SETTINGS)
                            self.assertEqual(vehicle['Sensors'][LANDING_SENSOR], LANDING_SETTINGS)

    def test_old_requests_remain_disabled(self):
        self.assertIs(compile_plan(request(1))['request']['capture']['obstacle_avoidance_enabled'], False)

    def test_non_boolean_switch_rejected(self):
        for value in ('false', 'true', 0, 1, [], {}):
            with self.subTest(value=value), self.assertRaises(InputError):
                compile_plan(request(1, value))
        req = request(1, True)
        req['capture']['obstacle_avoidance_enabled'] = None
        with self.assertRaises(InputError):
            compile_plan(req)

    def test_frontend_only_embeds_switch_in_existing_collection_form(self):
        root = Path(__file__).resolve().parents[2] / 'frontend'
        html = (root/'index.html').read_text()
        js = (root/'app.js').read_text()
        self.assertIn('id="collectionPanel"', html)
        self.assertIn('id="reviewPanel"', html)
        self.assertNotIn('role="tablist"', html)
        self.assertEqual(html.count('id="obstacleAvoidance"'), 1)
        self.assertLess(html.index('<form id="missionForm">'), html.index('id="obstacleAvoidance"'))
        self.assertLess(html.index('id="obstacleAvoidance"'), html.index('</form>'))
        self.assertNotIn('/api/swarm-expert', js)
        self.assertIn("obstacle_avoidance_enabled:$('obstacleAvoidance').checked", js)


class SteeringTests(unittest.TestCase):
    def setUp(self):
        self.controller = ObstacleAvoidance()
        self.empty = np.empty((0, 3))

    def test_clear_path_unchanged(self):
        command, info = self.controller.steer('Drone1', [2, 0, 0], [0, 0, 0], self.empty, [])
        self.assertEqual(command, [2, 0, 0])
        self.assertFalse(info['adjusted'])

    def test_plans_before_entering_current_velocity_emergency_envelope(self):
        # At 2 m/s the hard stopping segment is 3.4 m. A forward point
        # at 4.3 m is not yet an emergency, but must already trigger steering.
        command, info = self.controller.steer('Drone1',[2,0,0],[2,0,0],np.array([[4.3,0,0]]),[])
        self.assertTrue(info['adjusted'])
        self.assertNotEqual(command,[2,0,0])
        self.assertTrue(self.controller.clear_segment(np.array(command),np.array([[4.3,0,0]]),np.array([.65])))
        # The existing hard envelope is NOT relaxed.
        with self.assertRaisesRegex(AvoidanceError,'制动距离'):
            self.controller.steer('Drone1',[0,0,0],[2,0,0],np.array([[3.8,0,0]]),[])

    def test_brakes_before_turning_then_uses_slow_avoidance(self):
        points=np.array([[4.3,0,0]])
        command, info=self.controller.steer('Drone1',[2,0,0],[2,0,0],points,[])
        self.assertEqual(command,[0,0,0])
        self.assertTrue(info['braking_before_turn'])
        command, info=self.controller.steer('Drone1',[2,0,0],[.4,0,0],points,[])
        self.assertEqual(command,[0,0,0])
        command, info=self.controller.steer('Drone1',[2,0,0],[.05,0,0],points,[])
        self.assertFalse(info['braking_before_turn'])
        self.assertGreater(np.linalg.norm(command),0)
        self.assertLessEqual(np.linalg.norm(command),.5)

    def test_low_speed_inertia_brakes_even_with_clear_sideways_command(self):
        # Hard envelope at 0.5 m/s ends at 0.475 m: 1.2 m remains safe.
        # Planned motion ends at 0.725 m and must brake BEFORE the hard guard.
        points = np.array([[1.2, 0, 0]])
        command, info = self.controller.steer('Drone1', [0, .5, 0], [.5, 0, 0], points, [])
        self.assertEqual(command, [0, 0, 0])
        self.assertTrue(info['braking_before_turn'])
        self.assertTrue(info['blocked'])
        command, info = self.controller.steer('Drone1', [0, .5, 0], [.05, 0, 0], points, [])
        self.assertFalse(info['braking_before_turn'])
        self.assertGreater(command[1], 0)
        with self.assertRaisesRegex(AvoidanceError, '制动距离'):
            self.controller.steer('Drone1', [0, .5, 0], [.5, 0, 0], np.array([[1., 0, 0]]), [])

    def test_planning_cushion_does_not_hug_emergency_boundary(self):
        points = np.array([[.8, 0, 0]])
        command, info = self.controller.steer('Drone1', [0, .5, 0], [0, 0, 0], points, [])
        self.assertEqual(command, [0, 0, 0])
        self.assertTrue(info['blocked'])
        # This is a safe planning hold, not an emergency or a relaxed radius.
        with self.assertRaises(AvoidanceError):
            self.controller.steer('Drone1', [0, .5, 0], [0, 0, 0], np.array([[.6, 0, 0]]), [])

    def test_scaled_candidates_remain_distinct_after_speed_cap(self):
        # Only a 0.125 m/s straight command is allowed in this synthetic narrow
        # corridor. Capping AFTER scaling a 2 m/s target collapsed all choices
        # to the same 0.5 m/s and incorrectly declared it blocked.
        def clear(command, *args, **kwargs):
            return abs(command[1]) < 1e-8 and np.linalg.norm(command) <= .13
        with patch.object(self.controller, 'clear_segment', side_effect=clear):
            command, info = self.controller.steer('Drone1', [2, 0, 0], [0, 0, 0], self.empty, [])
        self.assertAlmostEqual(command[0], .125)
        self.assertFalse(info['blocked'])

    def test_front_obstacle_produces_safe_side_step(self):
        points = np.array([[1.5, 0, 0]])
        command, info = self.controller.steer('Drone1', [2, 0, 0], [0, 0, 0], points, [])
        self.assertTrue(info['adjusted'])
        self.assertTrue(abs(command[1]) > 0 or np.linalg.norm(command) < 2)
        self.assertLessEqual(np.linalg.norm(command), 2)
        self.assertTrue(self.controller.clear_segment(np.array(command), points, np.array([.65])))

    def test_surrounded_stops_instead_of_forcing_through(self):
        points = np.array([[.7*math.cos(a), .7*math.sin(a), 0] for a in np.linspace(0, 2*math.pi, 100)])
        command, info = self.controller.steer('Drone1', [2, 0, 0], [0, 0, 0], points, [])
        self.assertEqual(command, [0, 0, 0])
        self.assertTrue(info['blocked'])

    def test_unsafe_current_braking_distance_freezes(self):
        with self.assertRaises(AvoidanceError):
            self.controller.steer('Drone1', [0, 0, 0], [2, 0, 0], np.array([[2, 0, 0]]), [])

    def test_peer_radius_and_close_obstacle_freeze(self):
        for points, peers in ((np.array([[.5, 0, 0]]), []), (self.empty, [[1.3, 0, 0]])):
            with self.assertRaises(AvoidanceError):
                self.controller.steer('Drone1', [1, 0, 0], [0, 0, 0], points, peers)

    def test_apply_for_one_three_ten_drones(self):
        for n in (1, 3, 10):
            names = [f'Drone{i+1}' for i in range(n)]
            client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
            client.getLidarData.return_value = scan()
            desired = {name: [1, 0, 0] for name in names}
            commands, diagnostics = self.controller.apply(
                client, {name: state() for name in names},
                {name: [0, i*3, -2] for i, name in enumerate(names)},
                {name: 0 for name in names}, desired)
            self.assertEqual(commands, desired)
            self.assertEqual(set(diagnostics), set(names))
            self.assertEqual(client.getLidarData.call_count, n)

    def test_simultaneous_unsafe_candidates_are_coordinated_before_rpc(self):
        client=Mock();client.getLidarData.return_value=scan()
        with patch.object(self.controller,'steer',side_effect=lambda name,desired,*args:(desired,{'adjusted':False})):
            commands,info=self.controller.apply(client,{'a':state(),'b':state()},
                {'a':[0,0,-2],'b':[3,0,-2]},{'a':0,'b':0},{'a':[1,0,0],'b':[-1,0,0]})
        relative=np.asarray(commands['a'])-commands['b']
        self.assertGreaterEqual(np.linalg.norm(np.array([-3,0,0])+relative*1.5),1.8)
        self.assertTrue(info['a']['coordinated_peer_braking'])
        client.moveByVelocityAsync.assert_not_called()

    def test_shared_route_allows_comoving_peers_but_keeps_actual_guard(self):
        positions={'Drone1':np.array([0.,0.,-2.]),'Drone2':np.array([0.,3.,-2.])}
        targets={n:(p+[0,10,0]).tolist() for n,p in positions.items()}
        self.controller.enable_navigation()
        self.controller.motion_guard=Mock(check=Mock(return_value=False))
        with patch.object(self.controller,'read_points',return_value=(np.empty((0,3)),{})):
            commands,info=self.controller.apply(Mock(),{n:state() for n in positions},positions,
                {n:0 for n in positions},{n:[0,1.5,0] for n in positions},targets=targets,phase=1,kind='move')
            self.assertTrue(all(v[1]>1 for v in commands.values()))
            self.assertFalse(any(d.get('route_replanning') for d in info.values()))
            approaching={n:state(timestamp=3_000_000_000) for n in positions}
            approaching['Drone1'].kinematics_estimated.linear_velocity.y_val=1
            approaching['Drone2'].kinematics_estimated.linear_velocity.y_val=-1
            with self.assertRaisesRegex(AvoidanceError,'当前速度预测'):
                self.controller.apply(Mock(),approaching,positions,{n:0 for n in positions},commands,
                    targets=targets,phase=1,kind='move')

    def test_actual_peer_approach_still_emergency_stops(self):
        states={'a':state(),'b':state()}
        states['a'].kinematics_estimated.linear_velocity.x_val=1
        states['b'].kinematics_estimated.linear_velocity.x_val=-1
        with patch.object(self.controller,'read_points',return_value=(np.empty((0,3)),{})), self.assertRaisesRegex(AvoidanceError,'当前速度预测'):
            self.controller.apply(Mock(),states,{'a':[0,0,-2],'b':[3,0,-2]},{'a':0,'b':0},
                                  {'a':[0,0,0],'b':[0,0,0]})


class SensorTests(unittest.TestCase):
    def test_exact_peer_labels_removed_but_nearby_building_is_kept(self):
        data=scan([2,0,0,2.1,0,0]);data.groundtruth=['']*(len(data.point_cloud)//3)
        data.groundtruth[0]='Drone2';data.groundtruth[1]='Building'
        client=Mock();client.getLidarData.return_value=data
        points,_=ObstacleAvoidance().read_points(client,'Drone1',state(),[0,0,-2],0,peer_names=['Drone2'])
        np.testing.assert_allclose(points,[[2.1,0,0]],atol=1e-8)

    def test_body_points_rotated_using_vehicle_not_relative_sensor_pose(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        client.getLidarData.return_value = scan([2, 0, 0])
        points, _ = ObstacleAvoidance().read_points(client, 'Drone1', state(math.pi/2), [0, 0, -2], 0)
        np.testing.assert_allclose(points, [[0, 2, 0]], atol=1e-8)

    def test_only_calibrated_floor_exempt_not_low_obstacles(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        client.getLidarData.return_value = scan([0, 0, 2, 1, 0, 1, 0, 0, -1])
        points, _ = ObstacleAvoidance().read_points(client, 'Drone1', state(), [0, 0, -2], 0)
        np.testing.assert_equal(points, [[1, 0, 1], [0, 0, -1]])

    def test_floor_calibration_accounts_for_landed_body_height(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        c = ObstacleAvoidance()
        client.getLidarData.return_value = scan([0, 0, .3, .1, 0, .3, 1, 0, .1])
        points, _ = c.read_points(client, 'Drone1', state(), [0, 0, 0], 0, calibrate_ground=True)
        self.assertAlmostEqual(c.ground_planes['Drone1'], .3)
        np.testing.assert_allclose(points, [[1, 0, .1]])
        client.getLidarData.return_value = scan([0, 0, 2.3, 1, 0, 1.5])
        points, _ = c.read_points(client, 'Drone1', state(), [0, 0, -2], 0)
        np.testing.assert_allclose(points, [[1, 0, 1.5]])

    def test_exact_self_actor_returns_removed_but_neighbors_and_walls_kept(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        packet = scan([-.0721, -.0967, 0, .12, 0, 0, .13, 0, 0, 0, 0, .2])
        packet.groundtruth = ['Drone1', 'Drone2', 'wall', 'floor'] + ['out_of_range']*(len(packet.point_cloud)//3-4)
        client.getLidarData.return_value = packet
        controller = ObstacleAvoidance()
        points, info = controller.read_points(client, 'Drone1', state(), [0, 0, 0], 0, calibrate_ground=True)
        np.testing.assert_allclose(points, [[.12, 0, 0], [.13, 0, 0]])
        self.assertEqual(info['self_returns_filtered'], 1)
        with self.assertRaises(AvoidanceError):
            controller.steer('Drone1', [0, 0, -1], [0, 0, 0], points, [])

    def test_self_returns_no_longer_block_grounded_takeoff(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        packet = scan([-.0721, -.0967, 0, 0, 0, .2, 3.4, 0, 0])
        packet.groundtruth = ['Drone4', 'floor', 'wall'] + ['out_of_range']*(len(packet.point_cloud)//3-3)
        client.getLidarData.return_value = packet
        controller = ObstacleAvoidance()
        points, _ = controller.read_points(client, 'Drone4', state(), [0, 0, 0], 0, calibrate_ground=True)
        command, _ = controller.steer('Drone4', [0, 0, -.9], [0, 0, 0], points, [])
        self.assertEqual(command, [0, 0, -.9])

    def test_missing_labels_do_not_disable_close_obstacle_protection(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        client.getLidarData.return_value = scan([.12, 0, 0])
        controller = ObstacleAvoidance()
        points, _ = controller.read_points(client, 'Drone1', state(), [0, 0, -2], 0)
        with self.assertRaises(AvoidanceError):
            controller.steer('Drone1', [0, 0, -1], [0, 0, 0], points, [])

    def test_descent_scan_floor_returns_below_fixed_plane_do_not_block_landing(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        controller = ObstacleAvoidance()
        controller.ground_planes['Drone1'] = 5.29
        client.getLidarData.return_value = scan([.08, 0, .022, .28, .34, .12, 1, 0, -.4])
        points, _ = controller.read_points(client, 'Drone1', state(), [0, 0, 5.31], 5.09)
        np.testing.assert_allclose(points, [[1, 0, -.4]])
        command, _ = controller.steer('Drone1', [0, 0, .5], [0, 0, .5], points, [])
        self.assertEqual(command, [0, 0, .5])

    def test_no_floor_during_preflight_fails_closed(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        client.getLidarData.return_value = scan()
        with self.assertRaises(AvoidanceError):
            ObstacleAvoidance().read_points(client, 'Drone1', state(), [0, 0, 0], 0, calibrate_ground=True)

    def test_stale_future_missing_and_malformed_scan_fail_closed(self):
        packets = [scan(timestamp=0), scan(timestamp=1_000_000_000), scan(timestamp=3_000_000_000),
                   NS(time_stamp=2_000_000_000, point_cloud=[]),
                   NS(time_stamp=2_000_000_000, point_cloud=[1, 2]), scan([math.nan, 0, 0])]
        for packet in packets:
            c = ObstacleAvoidance()
            client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
            client.getLidarData.return_value = packet
            with self.assertRaises(AvoidanceError):
                c.read_points(client, 'Drone1', state(), [0, 0, -2], 0)
            self.assertEqual(c.stats['sensor_failures'], 1)

    def test_timestamp_regression_and_rpc_error_fail_closed(self):
        c = ObstacleAvoidance()
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        client.getLidarData.return_value = scan()
        c.read_points(client, 'Drone1', state(), [0, 0, -2], 0)
        client.getLidarData.return_value = scan(timestamp=1_900_000_000)
        with self.assertRaises(AvoidanceError):
            c.read_points(client, 'Drone1', state(), [0, 0, -2], 0)
        client.getLidarData.side_effect = OSError('missing sensor')
        with self.assertRaises(AvoidanceError):
            c.read_points(client, 'Drone1', state(), [0, 0, -2], 0)

    def test_sensor_failure_prevents_arming_and_fails_quality_report(self):
        plan = compile_plan(request(1, True))
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        client.getMultirotorState.return_value = state()
        client.getLidarData.side_effect = OSError('missing sensor')
        manager = Mock()
        manager.ensure.return_value = settings_for(plan['request'])
        manager.status.return_value = {'status': 'ready'}
        with tempfile.TemporaryDirectory() as directory, patch('runtime.client', return_value=client):
            report = Collector(manager, directory, plan, Mock(), Mock(), threading.Event()).run()
        client.armDisarm.assert_not_called()
        client.moveByVelocityAsync.assert_not_called()
        self.assertFalse(report['pass'])
        self.assertFalse(report['checks']['obstacle_avoidance_healthy'])
        self.assertTrue(report['obstacle_avoidance']['emergency_stop'])


class MotionCompensationTests(unittest.TestCase):
    def test_real_failed_takeoff_scan_is_floor_not_near_obstacle(self):
        fixture = json.loads((Path(__file__).parent/'fixtures/takeoff_rolling_scan.json').read_text())
        def ns(value):
            return NS(**{key: ns(v) for key, v in value.items()}) if isinstance(value, dict) else value
        controller, client = ObstacleAvoidance(), Mock()
        sample = ns(fixture['state'])
        controller.ground_planes['Drone1'] = fixture['ground_plane']
        sample.timestamp = fixture['poses'][0]['stamp']-1_000_000_000
        controller.record_pose('Drone1', sample, [*fixture['position'][:2], fixture['ground']])
        for pose in fixture['poses']:
            sample.timestamp = pose['stamp']
            sample.kinematics_estimated.orientation = NS(**dict(zip(('x_val','y_val','z_val','w_val'), pose['q'])))
            controller.record_pose('Drone1', sample, pose['position'])
        packet = scan(timestamp=fixture['scan_timestamp_ns'])
        packet.groundtruth = ['out_of_range']*(len(packet.point_cloud)//3)
        for ray in fixture['rays']:
            i = ray['index']
            packet.point_cloud[3*i:3*i+3] = ray['point']
            packet.groundtruth[i] = ray['label']
        client.getLidarData.return_value = packet
        sample = ns(fixture['state'])
        points, info = controller.read_points(client, 'Drone1', sample, fixture['position'], fixture['ground'])
        # Old current-pose conversion placed the first ground ray just 0.226 m away.
        self.assertGreater(np.linalg.norm(points, axis=1).min(), 3.)
        self.assertTrue(info['motion_compensated'])
        v = sample.kinematics_estimated.linear_velocity
        command, _ = controller.steer('Drone1', [0,0,-2], [v.x_val,v.y_val,v.z_val], points, [])
        self.assertEqual(command, [0,0,-2])

    def test_same_packet_stays_in_world_frame_as_vehicle_moves(self):
        controller, client = ObstacleAvoidance(), Mock()
        # Constant horizontal motion; first ray acquired at t=1.89 at x=1.89.
        for t in (1.7,1.8,1.9,2.):
            sample = state(timestamp=round(t*1e9))
            sample.kinematics_estimated.linear_velocity.x_val = 1
            controller.record_pose('Drone1', sample, [t,0,-2])
        client.getLidarData.return_value = scan([3.11,0,0])  # wall world x=5
        points, _ = controller.read_points(client,'Drone1',sample,[2,0,-2],0)
        np.testing.assert_allclose(points, [[3,0,0]], atol=1e-7)
        sample.timestamp += 50_000_000
        points, _ = controller.read_points(client,'Drone1',sample,[2.05,0,-2],0)
        np.testing.assert_allclose(points, [[2.95,0,0]], atol=1e-7)

    def test_historical_attitude_used_instead_of_latest_yaw(self):
        controller, client = ObstacleAvoidance(), Mock()
        for timestamp, yaw in ((1_700_000_000,0),(1_900_000_000,0),(2_000_000_000,math.pi/2)):
            controller.record_pose('Drone1',state(yaw,timestamp),[0,0,-2])
        client.getLidarData.return_value = scan([2,0,0])
        points, _ = controller.read_points(client,'Drone1',state(math.pi/2),[0,0,-2],0)
        np.testing.assert_allclose(points, [[2,0,0]], atol=1e-7)

    def test_raised_obstacle_and_other_drone_not_filtered_during_ascent(self):
        for label in ('wall','Drone2'):
            controller, client = ObstacleAvoidance(), Mock()
            for t in (1.7,1.8,1.9,2.):
                sample = state(timestamp=round(t*1e9))
                sample.kinematics_estimated.linear_velocity.z_val = -2
                controller.record_pose('Drone1',sample,[0,0,-.4-2*(t-2)])
            # At ray acquisition body z=-.18. Obstacle top world z=-.2:
            # after de-skew it is STILL above floor and only .224 m away.
            packet = scan([.1,0,-.02])
            packet.groundtruth = [label]+['out_of_range']*(len(packet.point_cloud)//3-1)
            client.getLidarData.return_value = packet
            points, _ = controller.read_points(client,'Drone1',sample,[0,0,-.4],0)
            np.testing.assert_allclose(points, [[.1,0,.2]], atol=1e-7)
            with self.assertRaises(AvoidanceError):
                controller.steer('Drone1',[0,0,-2],[0,0,-2],points,[])

    def test_missing_motion_history_fails_closed(self):
        client = Mock(); client.client.call.side_effect = lambda method,offsets,name: [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]; client.getLidarData.return_value = scan([1,0,0])
        sample = state(); sample.kinematics_estimated.linear_velocity.z_val = -2
        with self.assertRaisesRegex(AvoidanceError, '位姿历史'):
            ObstacleAvoidance().read_points(client,'Drone1',sample,[0,0,-2],0)
        controller = ObstacleAvoidance()
        controller.record_pose('Drone1',state(timestamp=1_950_000_000),[0,0,-1.9])
        with self.assertRaisesRegex(AvoidanceError, '位姿历史'):
            controller.read_points(client,'Drone1',sample,[0,0,-2],0)


class CollectorIntegrationTests(unittest.TestCase):
    @staticmethod
    def collection_rpc(method, *args):
        # Test the real transport checks under both serial and batch defaults.
        if method == 'simGetCollectionCaptureCapabilities':
            return {'protocol':1, 'maximum_cameras':11, 'paused_only':1}
        if method == 'simGetCollectionImages':
            requests, vehicles = args
            if len(requests) != len(vehicles):
                raise AssertionError('mismatched capture request')
            return [{'camera_name':r.camera_name, 'image_type':0,
                     'pixels_as_float':False, 'compress':False, 'message':'',
                     'width':1920, 'height':1080, 'time_stamp':2_000_000_000}
                    for r in requests]
        if method == 'simSweepVehicleMotionV1':
            offsets, name = args
            return [[1,0,0,0,0,0,0,0,1,0,0,0,0] for _ in offsets]
        raise AssertionError('unexpected native RPC: '+method)

    def test_airborne_collision_is_evidence_and_unhealthy_not_just_valid_sensor(self):
        plan = compile_plan(request(1, True))
        client = Mock(); client.client.call.side_effect = self.collection_rpc
        calls = 0
        def next_state(**kw):
            nonlocal calls
            calls += 1
            sample = state()
            sample.landed_state = 1
            # 100 settle reads, one ground read, one preflight read, then flight.
            sample.kinematics_estimated.position.z_val = 0 if calls <= 102 else -2
            return sample
        client.getMultirotorState.side_effect = next_state
        client.getLidarData.side_effect = lambda lidar_name,vehicle_name: grid() if lidar_name==LANDING_SENSOR else scan([0,0,.3])
        client.simGetCollisionInfo.return_value = NS(
            has_collided=True, time_stamp=2_000_000_000, object_name='scene_collision_body',
            impact_point=NS(x_val=.49,y_val=.1,z_val=-1.9), normal=NS(x_val=-1,y_val=0,z_val=0))
        manager = Mock(); manager.ensure.return_value = settings_for(plan['request'])
        manager.status.return_value = {'status':'ready'}
        sink = Mock(); sink.stage_timings = {}; sink.metrics.return_value = {'source_simulation_fps':0,'max_source_gap_s':0,'frames':0}
        with tempfile.TemporaryDirectory() as directory, patch('runtime.client',return_value=client), \
             patch('runtime.CameraRig') as rig, patch('runtime.VideoSink',return_value=sink), \
             patch('runtime.EncoderPipeline'):
            rig.return_value.offset = [0,0,0]
            collector = Collector(manager,directory,plan,Mock(),Mock(),threading.Event())
            report = collector.run()
            event = next(e for e in collector.events if e['name']=='airborne_collision')
        self.assertIn('空中碰撞', report['error'])
        self.assertIn('阶段', report['error'])
        self.assertFalse(report['pass'])
        self.assertFalse(report['checks']['obstacle_avoidance_healthy'])
        self.assertEqual(event['object_name'],'scene_collision_body')
        self.assertEqual(report['obstacle_avoidance']['collision_detected']['vehicle_name'],'Drone1')
        client.moveByVelocityAsync.assert_not_called()

    def test_missing_physics_plugin_is_rejected_before_arming(self):
        plan = compile_plan(request(1, True))
        client = Mock(); client.client.call.side_effect = self.collection_rpc; sample = state(); sample.landed_state = 0
        client.getMultirotorState.return_value = sample
        client.getLidarData.return_value = scan([0,0,.3])  # Old rotating sensor, not the versioned grid.
        manager = Mock(); manager.ensure.return_value = settings_for(plan['request'])
        manager.status.return_value = {'status':'ready'}
        with tempfile.TemporaryDirectory() as directory, patch('runtime.client',return_value=client):
            report = Collector(manager,directory,plan,Mock(),Mock(),threading.Event()).run()
        self.assertIn('安全降落探测不可用',report['error'])
        self.assertFalse(report['pass'])
        self.assertFalse(report['checks']['safe_landing_verified'])
        client.armDisarm.assert_not_called()
        client.moveByVelocityAsync.assert_not_called()

    def test_missing_motion_sweep_rpc_is_rejected_before_arming(self):
        plan = compile_plan(request(1, True))
        client = Mock(); sample = state(); sample.landed_state = 0
        client.getMultirotorState.return_value = sample
        client.getLidarData.side_effect = lambda lidar_name,vehicle_name: grid() if lidar_name==LANDING_SENSOR else scan([0,0,.3])
        client.client.call.side_effect = RuntimeError('RPC method unavailable')
        manager = Mock(); manager.ensure.return_value = settings_for(plan['request'])
        manager.status.return_value = {'status':'ready'}
        with tempfile.TemporaryDirectory() as directory, patch('runtime.client',return_value=client):
            report = Collector(manager,directory,plan,Mock(),Mock(),threading.Event()).run()
        self.assertIn('物理扫掠不可用', report['error'])
        self.assertFalse(report['pass'])
        client.armDisarm.assert_not_called()
        client.moveByVelocityAsync.assert_not_called()

    def test_blocked_landing_repositions_without_descending_in_real_collector(self):
        plan = compile_plan(request(1, True))
        plan['phases'] = [plan['phases'][-1]]
        client = Mock(); client.client.call.side_effect = self.collection_rpc; calls = 0; cancel = threading.Event()
        def sample_state(**kw):
            nonlocal calls
            calls += 1
            sample = state(); sample.landed_state = 1
            if calls > 102:
                sample.kinematics_estimated.position.x_val = 2
                sample.kinematics_estimated.position.z_val = -2
            return sample
        client.getMultirotorState.side_effect = sample_state
        # Keep the synthetic FLOOR at world z=.3 after the fixture moves up.
        # A fixed .3m body-relative return would be a real obstacle in mid-air,
        # which the additional landing envelope must correctly reject.
        client.getLidarData.side_effect = lambda lidar_name,vehicle_name: (grid(center=(2 if calls>102 else 0,0),plane=.3,blocked=(40,))
                                                                       if lidar_name==LANDING_SENSOR else scan([0,0,2.3 if calls>102 else .3]))
        client.simGetCollisionInfo.return_value = NS(has_collided=False,time_stamp=0)
        client.simGetImages.return_value = [NS(),NS()]
        steps=0
        def advance(_):
            nonlocal steps
            steps+=1
            if steps>100:cancel.set()
        client.simContinueForTime.side_effect=advance
        manager=Mock();manager.ensure.return_value=settings_for(plan['request']);manager.status.return_value={'status':'ready'}
        sink=Mock();sink.stage_timings={};sink.metrics.return_value={'source_simulation_fps':0,'max_source_gap_s':0,'frames':0}
        with tempfile.TemporaryDirectory() as directory, patch('runtime.client',return_value=client), \
             patch('runtime.CameraRig') as rig, patch('runtime.VideoSink',return_value=sink), \
             patch('runtime.EncoderPipeline'), patch('runtime.ObstacleAvoidance.apply',side_effect=lambda c,s,p,g,commands,**kw:(commands,{})):
            rig.return_value.offset=[0,0,0];rig.return_value.track.return_value={}
            collector=Collector(manager,directory,plan,Mock(),Mock(),cancel)
            report=collector.run()
            self.assertTrue((Path(directory)/'config/landing-adjustments.json').is_file())
        self.assertIn('操作者停止',report['error'])
        self.assertTrue(any(e['name']=='landing_sites_selected' for e in collector.events))
        command=client.moveByVelocityAsync.call_args.args
        self.assertGreater(abs(command[0])+abs(command[1]),0)
        self.assertEqual(command[2],0)  # Before this fix every land tick forced +0.5 m/s down.
        client.armDisarm.assert_called_once_with(True,vehicle_name='Drone1')

    def test_switch_controls_actual_velocity_path_and_lidar_reads(self):
        for enabled, touchdown in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, touchdown=touchdown):
                plan = compile_plan(request(1, enabled))
                if touchdown:
                    plan['phases'] = [plan['phases'][-1]]
                    plan['phases'][0]['targets']['Drone1'][0] = 0
                cancel = threading.Event()
                client = Mock(); client.client.call.side_effect = self.collection_rpc
                sample = state()
                sample.landed_state = 0
                client.getMultirotorState.return_value = sample
                client.getLidarData.side_effect = lambda lidar_name,vehicle_name: grid() if lidar_name==LANDING_SENSOR else scan([0,0,.3])
                client.simGetCollisionInfo.return_value = NS(time_stamp=sample.timestamp if touchdown else 0,
                                                           has_collided=touchdown, normal=NS(z_val=-1))
                client.simGetImages.return_value = [NS(), NS()]
                steps = 0
                def advance(_):
                    nonlocal steps
                    steps += 1
                    if steps > 100:  # Calibration, then exactly one control tick.
                        cancel.set()
                client.simContinueForTime.side_effect = advance
                manager = Mock()
                manager.ensure.return_value = settings_for(plan['request'])
                manager.status.return_value = {'status': 'ready'}
                sink = Mock()
                sink.stage_timings = {}
                sink.metrics.return_value = {'source_simulation_fps': 0, 'max_source_gap_s': 0, 'frames': 0}
                with tempfile.TemporaryDirectory() as directory, \
                     patch('runtime.client', return_value=client), \
                     patch('runtime.CameraRig') as rig, \
                     patch('runtime.VideoSink', return_value=sink), \
                     patch('runtime.EncoderPipeline'), \
                     patch('runtime.ObstacleAvoidance.apply') as apply, \
                     patch('runtime.SafeLanding.begin') as begin, \
                     patch('runtime.SafeLanding.update') as landing_update:
                    rig.return_value.offset = [0, 0, 0]
                    rig.return_value.track.return_value = {}
                    apply.return_value = ({'Drone1': [.1, .2, -.3]}, {'Drone1': {'adjusted': True}})
                    if touchdown:
                        begin.side_effect = None
                        # Wrap constructor with a pre-verified descending state.
                        from landing import SafeLanding
                        controller = SafeLanding()
                        controller.stage = 'reposition'
                        controller.targets = {'Drone1':[0,0,-.3]}
                        controller.planes = {'Drone1':0.}
                        def descend(*args, **kwargs):
                            controller.stage = 'descending'
                            return controller.targets
                        landing_update.side_effect = descend
                        with patch('runtime.SafeLanding', return_value=controller):
                            report = Collector(manager, directory, plan, Mock(), Mock(), cancel).run()
                    else:
                        report = Collector(manager, directory, plan, Mock(), Mock(), cancel).run()
                    self.assertIn('操作者停止', report['error'])
                    client.moveByVelocityAsync.assert_called_once()
                    if touchdown:
                        apply.assert_not_called()
                        self.assertEqual(client.getLidarData.call_count,2)  # Both preflight sensors, no rolling touchdown scan.
                        client.moveByVelocityAsync.assert_called_with(0., 0., 0., .25, vehicle_name='Drone1')
                    elif enabled:
                        apply.assert_called_once()
                        self.assertEqual(client.getLidarData.call_count,2)
                        client.moveByVelocityAsync.assert_called_with(.1, .2, -.3, .25, vehicle_name='Drone1')
                    else:
                        apply.assert_not_called()
                        client.getLidarData.assert_not_called()
                        self.assertEqual(report['obstacle_avoidance'], {'enabled': False})


if __name__ == '__main__':
    unittest.main()
