import json
import tempfile
import unittest
from pathlib import Path

from swarmcv.expert.swarm_formation.trajectory_safety import (
    TrajectoryAuditLimits,
    audit_episode,
    summarize_batch,
)


SLOTS = (
    (-1.25, -0.7216878365, 0.0),
    (1.25, -0.7216878365, 0.0),
    (0.0, 1.4433756730, 0.0),
)


class TrajectorySafetyAuditTests(unittest.TestCase):
    def write_episode(self, root, *, near_pair=False, excessive_speed=False, large_gap=False):
        episode = Path(root) / "episode-1"
        shadow = episode / "shadow"
        shadow.mkdir(parents=True)
        (episode / "episode.json").write_text(json.dumps({
            "mode": "live_isolated_airsim_read_only_shadow",
            "synthetic_odom_or_cloud": False,
            "docker_network_mode": "none",
            "planner_commands_forwarded_to_airsim": False,
            "goal_center_enu_m": [12.0, 0.0, 0.5],
        }), encoding="utf-8")
        for index, slot in enumerate(SLOTS):
            rows = []
            for sample_index, timestamp in enumerate((10.0, 10.01, 10.02)):
                if large_gap and sample_index == 2:
                    timestamp = 10.20
                position = [12.0 + slot[0], slot[1], 0.5]
                if near_pair and index == 2:
                    position = [13.0, -0.7216878365, 0.5]
                speed = 4.0 if excessive_speed and index == 0 else 0.0
                rows.append({
                    "record_type": "raw_ros_position_command_enu",
                    "vehicle_id": "Drone%d" % (index + 1),
                    "received_ros_time_s": timestamp + 0.001,
                    "header_stamp_s": timestamp,
                    "frame_id": "world",
                    "position_enu_m": position,
                    "velocity_enu_mps": [speed, 0.0, 0.0],
                    "acceleration_enu_mps2": [0.0, 0.0, 0.0],
                    "yaw_enu_rad": 0.0,
                    "trajectory_id": 1,
                    "trajectory_flag": 1,
                    "finite": True,
                })
            (shadow / ("drone_%d_position_commands.jsonl" % index)).write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
        return episode

    def test_safe_episode_passes_all_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = self.write_episode(directory)
            report = audit_episode(episode)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["checks"]["inter_vehicle_separation_passed"])
        self.assertTrue(report["checks"]["terminal_formation_passed"])
        self.assertEqual(report["failure_reasons"], [])
        self.assertEqual(len(report["source_command_files"]["0"]["sha256"]), 64)

    def test_near_pair_is_rejected_after_time_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = self.write_episode(directory, near_pair=True)
            report = audit_episode(episode)
        self.assertEqual(report["status"], "failed")
        pair = report["pairwise_separation"]["pairs"]["Drone2-Drone3"]
        self.assertLess(pair["minimum_separation_m"], 1.5)
        self.assertIn("inter_vehicle_separation:Drone2-Drone3", report["failure_reasons"])

    def test_dynamics_and_command_gap_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = self.write_episode(directory, excessive_speed=True, large_gap=True)
            report = audit_episode(episode)
        checks = report["drone_analysis"]["0"]["checks"]
        self.assertFalse(checks["speed_within_limit"])
        self.assertFalse(checks["command_gaps_within_limit"])
        self.assertIn("drone_0:speed_within_limit", report["failure_reasons"])
        self.assertIn("drone_0:command_gaps_within_limit", report["failure_reasons"])

    def test_batch_summary_requires_every_episode(self):
        limits = TrajectoryAuditLimits()
        reports = [
            {"status": "passed", "episode": "/a", "failure_reasons": [], "pairwise_separation": {"pairs": {}}, "drone_analysis": {}, "terminal_formation": {}},
            {"status": "failed", "episode": "/b", "failure_reasons": ["x"], "pairwise_separation": {"pairs": {}}, "drone_analysis": {}, "terminal_formation": {}},
        ]
        aggregate = summarize_batch(Path("/source"), reports, limits)
        self.assertEqual(aggregate["status"], "failed")
        self.assertEqual(aggregate["passed_episode_count"], 1)


if __name__ == "__main__":
    unittest.main()
