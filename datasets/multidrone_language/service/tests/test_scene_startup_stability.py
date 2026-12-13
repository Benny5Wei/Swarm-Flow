"""Offline regression tests for CitySample startup crash mitigations."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


class SceneStartupStabilityTest(unittest.TestCase):
    def test_citysample_disables_raytracing_and_parallel_rhi_translate(self):
        args = runtime.launch_args_for(runtime.SCENES['citysample'], Path('/tmp/settings.json'), Path('/tmp/ue.log'))
        self.assertNotIn('-NoAsyncLoadingThread', args)
        self.assertIn('-noraytracing', args)
        self.assertIn('-ForceDPCVars=r.RHICmd.ParallelTranslate.Enable=0', args)
        self.assertNotIn('-BindlessOff', args)

    def test_other_scenes_keep_default_launch_mode(self):
        args = runtime.launch_args_for(runtime.SCENES['soulcity'], Path('/tmp/settings.json'), Path('/tmp/ue.log'))
        self.assertNotIn('-NoAsyncLoadingThread', args)
        self.assertNotIn('-noraytracing', args)
        self.assertNotIn('-BindlessOff', args)
        self.assertNotIn('-ForceDPCVars=r.RHICmd.ParallelTranslate.Enable=0', args)

    @patch('runtime.time.sleep')
    @patch('runtime.time.monotonic', side_effect=[0.0, 0.0, 0.5, 1.0])
    def test_stability_window_stays_paused_and_checks_process(self, _monotonic, _sleep):
        manager = runtime.SceneManager()
        manager.process = SimpleNamespace(poll=lambda: None, returncode=None)
        client = MagicMock()
        client.ping.return_value = True
        client.listVehicles.return_value = ['Drone1']

        manager.wait_for_scene_stability(client, ['Drone1'], seconds=1.0)

        self.assertGreaterEqual(client.ping.call_count, 2)
        self.assertGreaterEqual(client.listVehicles.call_count, 2)
        client.simContinueForTime.assert_not_called()
        client.simPause.assert_called_once_with(True)
        self.assertGreaterEqual(manager.state['stability_checks'], 2)

    def test_stability_window_fails_if_ue_exits(self):
        manager = runtime.SceneManager()
        manager.process = SimpleNamespace(poll=lambda: 139, returncode=139)
        client = MagicMock()
        with self.assertRaisesRegex(RuntimeError, '稳定期退出'):
            manager.wait_for_scene_stability(client, ['Drone1'], seconds=0)
        client.ping.assert_not_called()


if __name__ == '__main__':
    unittest.main()
