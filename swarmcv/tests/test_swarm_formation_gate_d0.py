import json
import math
import tempfile
import unittest
from pathlib import Path

from swarmcv.expert.swarm_formation.airsim_control_bridge.audit_sink import AuditOnlySink
from swarmcv.expert.swarm_formation.airsim_control_bridge.command_protocol import (
    CommandProtocolError,
    PlannerCommand,
)
from swarmcv.expert.swarm_formation.airsim_control_bridge.coordinate_transform import (
    enu_to_ned,
    ned_to_enu,
    yaw_enu_to_ned,
    yaw_ned_to_enu,
)
from swarmcv.expert.swarm_formation.airsim_control_bridge.replay import audit_episode
from swarmcv.expert.swarm_formation.airsim_control_bridge.safety_supervisor import (
    ObservationState,
    SafetySupervisor,
)


SLOTS = (
    (-1.25, -0.7216878365, 0.5),
    (1.25, -0.7216878365, 0.5),
    (0.0, 1.4433756730, 0.5),
)


def command_row(vehicle="Drone1", timestamp=10.0, position=(-3.0, 0.0, -0.7)):
    return {
        "record_type": "raw_ros_position_command_enu",
        "vehicle_id": vehicle,
        "received_ros_time_s": timestamp + 0.001,
        "header_stamp_s": timestamp,
        "frame_id": "world",
        "position_enu_m": list(position),
        "velocity_enu_mps": [0.1, 0.0, 0.0],
        "acceleration_enu_mps2": [0.0, 0.0, 0.0],
        "yaw_enu_rad": 0.0,
        "trajectory_id": 1,
        "trajectory_flag": 1,
        "finite": True,
    }


class GateD0ProtocolTests(unittest.TestCase):
    def test_enu_ned_round_trip_and_yaw(self):
        value = (2.0, -3.0, 4.0)
        self.assertEqual(ned_to_enu(enu_to_ned(value)), value)
        yaw = -1.2
        self.assertAlmostEqual(yaw_ned_to_enu(yaw_enu_to_ned(yaw)), yaw)

    def test_intent_is_explicitly_non_deliverable(self):
        intent = PlannerCommand.from_record(command_row()).to_audit_intent().to_dict()
        self.assertEqual(intent["delivery_mode"], "audit_only")
        self.assertFalse(intent["forwarded_to_airsim"])
        self.assertEqual(intent["position_ned_m"], (0.0, -3.0, 0.7))

    def test_nonfinite_or_wrong_frame_command_is_rejected(self):
        row = command_row()
        row["frame_id"] = "map"
        with self.assertRaises(CommandProtocolError):
            PlannerCommand.from_record(row)
        row = command_row()
        row["velocity_enu_mps"] = [math.nan, 0.0, 0.0]
        with self.assertRaises(CommandProtocolError):
            PlannerCommand.from_record(row)

    def test_gate_d0_python_has_no_airsim_or_actuator_api(self):
        root = Path("swarmcv/expert/swarm_formation/airsim_control_bridge")
        source = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        for forbidden in (
            "import airsim",
            "import cosysairsim",
            "MultirotorClient",
            "VehicleClient",
            "enableApiControl",
            "armDisarm",
            "takeoffAsync",
            "moveToPositionAsync",
            "moveByVelocity",
        ):
            self.assertNotIn(forbidden, source)

    def test_audit_sink_refuses_forwarded_record(self):
        with tempfile.TemporaryDirectory() as directory:
            with AuditOnlySink(Path(directory) / "audit.jsonl") as sink:
                with self.assertRaises(ValueError):
                    sink.write({"forwarded_to_airsim": True})


class GateD0SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.supervisor = SafetySupervisor()
        self.command = PlannerCommand.from_record(command_row())
        self.observation = ObservationState(
            vehicle_id="Drone1",
            host_timestamp_s=9.9,
            position_enu_m=(-3.0, 0.0, -0.7),
            collision=False,
        )
        self.peers = {"Drone2": (0.0, 0.0, -0.7), "Drone3": (3.0, 0.0, -0.7)}

    def test_safe_command_would_be_accepted_but_not_forwarded(self):
        decision = self.supervisor.evaluate(self.command, self.observation, self.peers)
        self.assertEqual(decision.decision, "WOULD_ACCEPT")
        self.assertFalse(decision.forwarded_to_airsim)

    def test_stale_collision_floor_and_separation_fail_closed(self):
        stale = ObservationState("Drone1", 9.0, (-3.0, 0.0, -0.7), False)
        decision = self.supervisor.evaluate(self.command, stale, self.peers)
        self.assertIn("observation_fresh", decision.reasons)

        collision = ObservationState("Drone1", 9.9, (-3.0, 0.0, -0.7), True, "Pillar")
        decision = self.supervisor.evaluate(self.command, collision, self.peers)
        self.assertIn("collision_free", decision.reasons)

        floor_command = PlannerCommand.from_record(command_row(position=(-3.0, 0.0, -0.81)))
        decision = self.supervisor.evaluate(floor_command, self.observation, self.peers)
        self.assertIn("position_within_bounds", decision.reasons)

        decision = self.supervisor.evaluate(
            self.command, self.observation, {"Drone2": (-2.0, 0.0, -0.7)}
        )
        self.assertIn("inter_uav_separation", decision.reasons)


class GateD0ReplayTests(unittest.TestCase):
    def write_episode(self, root):
        episode = Path(root) / "episode-1"
        shadow = episode / "shadow"
        shadow.mkdir(parents=True)
        (episode / "episode.json").write_text(json.dumps({
            "mode": "live_isolated_airsim_read_only_shadow",
            "synthetic_odom_or_cloud": False,
            "docker_network_mode": "none",
            "planner_commands_forwarded_to_airsim": False,
            "goal_center_enu_m": [0.0, 0.0, 0.5],
            "status": "passed",
        }), encoding="utf-8")
        (episode / "avoidance_analysis.json").write_text(
            json.dumps({"status": "passed"}), encoding="utf-8"
        )
        for index, slot in enumerate(SLOTS):
            rows = []
            for sample_index, timestamp in enumerate((10.0, 10.01, 10.02)):
                rows.append(command_row(
                    vehicle="Drone%d" % (index + 1),
                    timestamp=timestamp,
                    position=slot,
                ))
            (shadow / ("drone_%d_position_commands.jsonl" % index)).write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
        frames = []
        for sequence, timestamp in enumerate((9.99, 10.01, 10.02)):
            vehicles = []
            for index, slot in enumerate(SLOTS):
                vehicles.append({
                    "vehicle_id": "ShadowDrone%d" % (index + 1),
                    "position_enu_m": list(slot),
                    "collision": {"has_collided": False, "object_name": ""},
                })
            frames.append({
                "message_type": "observation",
                "forwarded_to_airsim": False,
                "sequence": sequence,
                "host_timestamp_ns": int(timestamp * 1e9),
                "vehicles": vehicles,
            })
        (episode / "observation_frames.jsonl").write_text(
            "".join(json.dumps(frame) + "\n" for frame in frames), encoding="utf-8"
        )
        return episode

    def test_replay_writes_only_audit_intents(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = self.write_episode(directory)
            output = Path(directory) / "output"
            report = audit_episode(episode, output)
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["gate_d_closed_loop_authorized"])
            rows = [json.loads(line) for line in (output / "actuation_intents.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 9)
            self.assertTrue(all(row["forwarded_to_airsim"] is False for row in rows))
            self.assertTrue(all(row["delivery_mode"] == "audit_only" for row in rows))


if __name__ == "__main__":
    unittest.main()
