import json
import math
import tempfile
import unittest
from pathlib import Path

from swarmcv.expert.swarm_formation.protocol import AirSimState, ContractError, PlannerInput, PlannerReference
from swarmcv.expert.swarm_formation.recording import ShadowRecorder
from swarmcv.expert.swarm_formation.safety import SafetyLimits, validate_shadow_reference


class SwarmFormationContractTests(unittest.TestCase):
    def setUp(self):
        self.state = AirSimState(
            vehicle_id="Drone1",
            timestamp_s=100.0,
            position_ned_m=(2.0, 3.0, -4.0),
            velocity_ned_mps=(1.0, -2.0, 0.5),
            acceleration_ned_mps2=(0.1, 0.2, -0.3),
            yaw_ned_rad=0.0,
        )

    def test_airsim_input_uses_canonical_enu_conversion(self):
        request = PlannerInput.from_airsim(
            sample_id="shadow-001", state=self.state, map_version="course-v1",
            formation_slot_ned_m=(0.0, 2.0, -3.0), goal_ned_m=(20.0, 10.0, -3.0),
        )
        self.assertEqual(request.position_enu_m, (3.0, 2.0, 4.0))
        self.assertEqual(request.velocity_enu_mps, (-2.0, 1.0, -0.5))
        self.assertAlmostEqual(request.yaw_enu_rad, math.pi / 2.0)
        self.assertEqual(request.goal_enu_m, (10.0, 20.0, 3.0))

    def test_ros_position_command_keeps_both_frames(self):
        reference = PlannerReference.from_position_command(
            sample_id="shadow-001", vehicle_id="Drone1", input_timestamp_s=10.0,
            output_timestamp_s=10.05, valid_until_s=10.20,
            position_enu_m=(3.0, 2.0, 4.0), velocity_enu_mps=(-2.0, 1.0, -0.5),
            acceleration_enu_mps2=(0.2, 0.1, 0.3), yaw_enu_rad=math.pi / 2.0,
            trajectory_id=9, trajectory_flag=1,
        )
        self.assertEqual(reference.position_ned_m, (2.0, 3.0, -4.0))
        self.assertEqual(reference.velocity_ned_mps, (1.0, -2.0, 0.5))
        self.assertAlmostEqual(reference.yaw_ned_rad, 0.0)
        self.assertAlmostEqual(reference.planner_latency_s, 0.05)

    def test_rejects_inconsistent_dual_frame_record(self):
        with self.assertRaises(ContractError):
            PlannerReference(
                sample_id="x", vehicle_id="Drone1", input_timestamp_s=0.0,
                output_timestamp_s=0.1, valid_until_s=0.2,
                position_enu_m=(0.0, 1.0, 2.0), velocity_enu_mps=(0.0, 0.0, 0.0),
                acceleration_enu_mps2=(0.0, 0.0, 0.0), yaw_enu_rad=0.0,
                position_ned_m=(0.0, 1.0, 2.0), velocity_ned_mps=(0.0, 0.0, 0.0),
                acceleration_ned_mps2=(0.0, 0.0, 0.0), yaw_ned_rad=0.0,
                trajectory_id=1, trajectory_flag=1,
            )

    def test_shadow_safety_rejects_stale_and_near_peer(self):
        reference = PlannerReference.from_position_command(
            sample_id="shadow-001", vehicle_id="Drone1", input_timestamp_s=1.0,
            output_timestamp_s=1.1, valid_until_s=1.3,
            position_enu_m=(0.0, 0.0, 3.0), velocity_enu_mps=(0.0, 0.0, 0.0),
            acceleration_enu_mps2=(0.0, 0.0, 0.0), yaw_enu_rad=0.0,
            trajectory_id=1, trajectory_flag=1,
        )
        decision = validate_shadow_reference(
            reference, now_s=1.5, peer_positions_ned_m={"Drone2": (0.0, 0.0, -3.1)},
            limits=SafetyLimits(max_output_age_s=0.2, min_inter_uav_separation_m=1.0),
        )
        self.assertFalse(decision.accepted_for_shadow_analysis)
        self.assertIn("stale_planner_output", decision.reasons)
        self.assertIn("planner_output_expired", decision.reasons)
        self.assertIn("inter_uav_separation:Drone2", decision.reasons)

    def test_jsonl_recording_is_append_only_and_parseable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shadow.jsonl"
            recorder = ShadowRecorder(path)
            recorder.append(self.state)
            recorder.append(validate_shadow_reference(
                PlannerReference.from_position_command(
                    sample_id="s", vehicle_id="Drone1", input_timestamp_s=0.0,
                    output_timestamp_s=0.01, valid_until_s=1.0,
                    position_enu_m=(0.0, 0.0, 1.0), velocity_enu_mps=(0.0, 0.0, 0.0),
                    acceleration_enu_mps2=(0.0, 0.0, 0.0), yaw_enu_rad=0.0,
                    trajectory_id=1, trajectory_flag=1,
                ), now_s=0.02, peer_positions_ned_m={}, limits=SafetyLimits(),
            ))
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([record["record_type"] for record in records], ["AirSimState", "safety_decision"])
        self.assertTrue(records[1]["accepted_for_shadow_analysis"])


if __name__ == "__main__":
    unittest.main()
