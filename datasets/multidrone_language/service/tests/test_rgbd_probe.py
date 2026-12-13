"""Probe safety and installed-SDK checks. Never starts a simulator."""
import importlib.util
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np

PATH = Path(__file__).resolve().parents[2] / "tools/rgbd_render_probe.py"
SPEC = importlib.util.spec_from_file_location("rgbd_probe_under_test", PATH)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class ProbeTests(unittest.TestCase):
    def test_downward_pose_uses_installed_sdk(self):
        pose = probe.downward_camera_pose(-.25)
        np.testing.assert_allclose(probe.rotation(pose.orientation) @ [1., 0., 0.],
                                   [0., 0., 1.], atol=1e-12)
        self.assertEqual(probe.vector(pose.position), [1., 0., -.25])

    def test_requires_explicit_launch_before_any_side_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "no_launch"
            with patch.object(probe.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(ValueError, "explicitly authorize"):
                    probe.run(output, 41481)
                popen.assert_not_called()
            self.assertFalse(output.exists())

    def test_occupied_port_never_attaches_or_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "occupied"
            with patch.object(probe.socket, "socket") as socket, patch.object(probe.subprocess, "Popen") as popen:
                socket.return_value.__enter__.return_value.connect_ex.return_value = 0
                with self.assertRaisesRegex(RuntimeError, "occupied port"):
                    probe.run(output, 41481, launch=True)
                popen.assert_not_called()
            self.assertFalse(output.exists())

    def test_cleanup_only_uses_owned_process_group(self):
        process = Mock(pid=123456789)
        process.poll.return_value = None
        with patch.object(probe.os, "killpg") as kill:
            probe.stop_owned_process(process)
            kill.assert_called_once_with(process.pid, signal.SIGTERM)
        process.wait.assert_called_once_with(timeout=12)

    def test_cleanup_escalates_only_owned_process_on_timeout(self):
        process = Mock(pid=123456789)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("owned", 12), 0]
        with patch.object(probe.os, "killpg") as kill:
            probe.stop_owned_process(process)
            self.assertEqual([call.args for call in kill.call_args_list],
                             [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)])

    def test_cleanup_does_not_kill_missing_or_exited_process(self):
        process = Mock(pid=123456789)
        process.poll.return_value = 1
        with patch.object(probe.os, "killpg") as kill:
            probe.stop_owned_process(None)
            probe.stop_owned_process(process)
            kill.assert_not_called()
        process.wait.assert_not_called()

    def test_existing_output_refused_without_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(probe.socket, "socket") as socket, patch.object(probe.subprocess, "Popen") as popen:
                socket.return_value.__enter__.return_value.connect_ex.return_value = 111
                with self.assertRaises(FileExistsError):
                    probe.run(tmp, 41481, launch=True)
                popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
