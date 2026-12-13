"""Safety and configuration tests for the dedicated CV acquisition runner."""
import importlib.util
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

PATH = Path(__file__).resolve().parents[2] / 'tools/static_cv_capture.py'
SPEC = importlib.util.spec_from_file_location('static_cv_capture_under_test', PATH)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class StaticComputerVisionCaptureTests(unittest.TestCase):
    def test_requires_explicit_owned_launch_without_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'new-package'
            with patch.object(runner.subprocess, 'Popen') as popen:
                with self.assertRaisesRegex(ValueError, 'explicit --launch-owned-renderer'):
                    runner.run(output, 41521)
                popen.assert_not_called()
            self.assertFalse(output.exists())

    def test_occupied_port_refuses_before_output_or_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'new-package'
            with patch.object(runner.socket, 'socket') as sock, patch.object(runner.subprocess, 'Popen') as popen:
                sock.return_value.__enter__.return_value.connect_ex.return_value = 0
                with self.assertRaisesRegex(RuntimeError, 'occupied'):
                    runner.run(output, 41521, launch=True)
                popen.assert_not_called()
            self.assertFalse(output.exists())

    def test_settings_are_explicit_physics_free_computervision(self):
        settings = runner.build_settings(41521)
        self.assertEqual(settings['SimMode'], 'ComputerVision')
        self.assertEqual(settings['ApiServerPort'], 41521)
        self.assertEqual(set(settings['Vehicles']), {'Drone1', 'Drone2'})
        self.assertTrue(all(v['VehicleType'] == 'ComputerVision' and v['AutoCreate']
                            for v in settings['Vehicles'].values()))
        self.assertEqual([x['ImageType'] for x in settings['CameraDefaults']['CaptureSettings']], [0, 1])

    def test_fiducial_beacons_are_static_scene_settings_not_image_overlays(self):
        settings = runner.build_settings(41521)
        expected = {target['beacon_name']: target for target in runner.FIDUCIAL_TARGETS}
        self.assertEqual(set(settings['Beacons']), set(expected))
        for name, target in expected.items():
            beacon = settings['Beacons'][name]
            self.assertEqual(beacon['BeaconType'], 'fiducialmarker')
            self.assertEqual(beacon['BeaconPawnName'], str(target['id']))
            self.assertTrue(beacon['AutoCreate'])
            self.assertFalse(beacon['EnableCollisions'])
            self.assertEqual([beacon['X'], beacon['Y'], beacon['Z']], target['position_ned_m'])
            self.assertEqual(beacon['Scale'], target['scale'])

    def test_listener_ownership_requires_owned_socket_inode(self):
        with patch.object(runner.Path, 'iterdir') as iterdir:
            # No live listener can never be accepted.
            with patch.object(runner.Path, 'open', autospec=True) as open_mock:
                from io import StringIO
                open_mock.return_value.__enter__.return_value = StringIO('sl local_address rem_address st tx_queue tr tm->when retrnsmt uid timeout inode\n')
                self.assertFalse(runner.owned_listener(41521, 1234))

    def test_cleanup_only_kills_owned_process_group(self):
        process = Mock(pid=654321, poll=Mock(return_value=None))
        with patch.object(runner.os, 'killpg') as kill:
            runner.stop_owned_process(process)
        kill.assert_called_once_with(process.pid, signal.SIGTERM)
        process.wait.assert_called_once_with(timeout=15)

    def test_cleanup_escalates_only_owned_group_on_timeout(self):
        process = Mock(pid=654321, poll=Mock(return_value=None))
        process.wait.side_effect = [subprocess.TimeoutExpired('owned', 15), 0]
        with patch.object(runner.os, 'killpg') as kill:
            runner.stop_owned_process(process)
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)])

    def test_cleanup_does_not_kill_missing_or_exited_process(self):
        process = Mock(pid=654321, poll=Mock(return_value=0))
        with patch.object(runner.os, 'killpg') as kill:
            runner.stop_owned_process(None)
            runner.stop_owned_process(process)
        kill.assert_not_called()

    def test_frame_step_waits_for_computervision_auto_pause(self):
        client = Mock()
        client.simIsPause.side_effect = [True, False, False, True]
        runner.advance_and_pause(client, frames=3, timeout_s=1)
        client.simContinueForFrames.assert_called_once_with(3)
        client.simPause.assert_not_called()
        client.simContinueForTime.assert_not_called()

    def test_frame_step_fails_closed_if_initially_unpaused(self):
        client = Mock()
        client.simIsPause.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'start paused'):
            runner.advance_and_pause(client)
        client.simContinueForFrames.assert_not_called()

    def test_frame_step_times_out_if_auto_pause_never_arrives(self):
        client = Mock()
        client.simIsPause.side_effect = [True] + [False] * 10
        with self.assertRaisesRegex(TimeoutError, 'did not finish 3-frame step'):
            runner.advance_and_pause(client, timeout_s=0.01)
        client.simContinueForFrames.assert_called_once_with(3)

    def test_common_camera_translation_preserves_rig_baseline_and_orientation(self):
        def pose(y):
            return runner.airsim.Pose(
                runner.airsim.Vector3r(0.0, y, 0.0),
                runner.airsim.Quaternionr(0.0, 0.0, 0.0, 1.0))

        client = Mock()
        # Each simGetVehiclePose reports NED relative to that pawn's own origin.
        client.simGetVehiclePose.side_effect = [pose(0.0), pose(0.0), pose(0.35), pose(0.35)]
        result = runner.translate_vehicle_poses(client, ('Drone1', 'Drone2'), (0.0, 0.35, 0.0))
        self.assertEqual(result['before_by_vehicle']['Drone1']['position_vehicle_local_ned_m'], [0.0, 0.0, 0.0])
        self.assertEqual(result['before_by_vehicle']['Drone2']['position_vehicle_local_ned_m'], [0.0, 0.0, 0.0])
        self.assertEqual(result['after_by_vehicle']['Drone1']['position_vehicle_local_ned_m'], [0.0, 0.35, 0.0])
        self.assertEqual(result['after_by_vehicle']['Drone2']['position_vehicle_local_ned_m'], [0.0, 0.35, 0.0])
        self.assertEqual(result['delta_ned_m'], [0.0, 0.35, 0.0])
        self.assertEqual(client.simSetVehiclePose.call_count, 2)

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'existing'
            output.mkdir()
            with patch.object(runner.socket, 'socket') as sock, patch.object(runner.subprocess, 'Popen') as popen:
                sock.return_value.__enter__.return_value.connect_ex.return_value = 111
                with self.assertRaises(FileExistsError):
                    runner.run(output, 41521, launch=True)
                popen.assert_not_called()

    def test_camera_motion_requires_no_scene_motion_or_vehicle_physics(self):
        text = PATH.read_text(encoding='utf-8')
        self.assertIn("'SimMode': 'ComputerVision'", text)
        self.assertIn('physics_enabled=False', text)
        self.assertIn('simSetVehiclePose', text)
        self.assertNotIn('enableApiControl', text)
        self.assertNotIn('armDisarm', text)
        self.assertNotIn('moveTo', text)


if __name__ == '__main__':
    unittest.main()
