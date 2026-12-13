import math
from pathlib import Path
import tempfile
import unittest

from swarmcv.expert.swarm_formation.airsim_control_bridge.live.command_limiter import (
    LiveSafetyLimits,
    VelocityCommand,
    limit_velocity_command,
    require_peer_separation,
    require_world_position_safe,
)
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.control_lease import ControlLease
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.flight_recorder import FlightRecorder


class LiveLimiterTests(unittest.TestCase):
    def test_speed_acceleration_and_yaw_are_limited(self):
        limits = LiveSafetyLimits(max_speed_mps=0.5, max_acceleration_mps2=1.0, command_period_s=0.1)
        result = limit_velocity_command(VelocityCommand((4.0, 0.0, 0.0), 99.0), (0.0, 0.0, 0.0), limits)
        self.assertAlmostEqual(math.dist(result.command.velocity_local_ned_mps, (0, 0, 0)), 0.1)
        self.assertEqual(result.command.yaw_rate_deg_s, limits.max_yaw_rate_deg_s)
        self.assertTrue(result.speed_limited)
        self.assertTrue(result.acceleration_limited)
        self.assertTrue(result.yaw_rate_limited)

    def test_nonfinite_and_unsafe_state_fail_closed(self):
        limits = LiveSafetyLimits()
        with self.assertRaises(ValueError):
            VelocityCommand((math.nan, 0.0, 0.0))
        with self.assertRaises(RuntimeError):
            require_world_position_safe((0.0, 0.0, -0.2), limits)
        with self.assertRaises(RuntimeError):
            require_peer_separation((0.0, 0.0, -1.2), {"peer": (1.0, 0.0, -1.2)}, limits)


class LeaseAndRecorderTests(unittest.TestCase):
    def test_lease_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "control.lock"
            with ControlLease(path, "first"):
                with self.assertRaises(RuntimeError):
                    ControlLease(path, "second").acquire()

    def test_recorder_is_append_only_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "episode"
            with FlightRecorder(output) as recorder:
                recorder.record("test", {"forwarded_to_airsim": False})
            text = (output / "flight_events.jsonl").read_text()
            self.assertIn('"event": "test"', text)


if __name__ == "__main__":
    unittest.main()
