import ast
import importlib.util
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "expert/swarm_formation/integration"
PATCHES = ROOT / "expert/swarm_formation/patches"
LAUNCH = ROOT / "expert/swarm_formation/ros_adapter/launch"
SCRIPTS = ROOT / "expert/swarm_formation/ros_adapter/scripts"


class SwarmFormationIntegrationOverlayTests(unittest.TestCase):
    def test_virtual_floor_patch_is_optional_and_does_not_edit_upstream_checkout(self):
        patch_path = PATCHES / "0002-add-optional-virtual-floor.patch"
        self.assertTrue(patch_path.is_file())
        patch = patch_path.read_text(encoding="utf-8")
        self.assertIn('node_.param("grid_map/virtual_floor_height", mp_.virtual_floor_height_, -100.0)', patch)
        self.assertIn('node_.param("grid_map/virtual_floor_clearance", mp_.virtual_floor_clearance_, 0.0)', patch)
        self.assertIn("mp_.virtual_floor_height_ + mp_.virtual_floor_clearance_", patch)
        self.assertIn("if (mp_.virtual_floor_height_ > mp_.ground_height_)", patch)
        self.assertIn("occupancy_buffer_inflate_", patch)
        self.assertNotIn(str(ROOT.parent / "downloads/Swarm-Formation"), patch)
        vertical_patch = (PATCHES / "0003-add-optional-vertical-inflation.patch").read_text(encoding="utf-8")
        self.assertIn("grid_map/obstacles_inflation_z", vertical_patch)
        self.assertIn("max(1, (int)ceil", vertical_patch)

    def test_gate_b_launch_defaults_remain_upstream_compatible(self):
        root = ET.parse(LAUNCH / "three_drone_external.launch").getroot()
        defaults = {
            element.attrib["name"]: element.attrib.get("default")
            for element in root.findall("arg")
        }
        self.assertEqual(defaults["virtual_floor_height"], "-100.0")
        self.assertEqual(defaults["virtual_floor_clearance"], "0.0")
        self.assertEqual(defaults["local_update_range_x"], "5.5")
        self.assertEqual(defaults["obstacles_inflation"], "0.1")
        self.assertEqual(defaults["obstacles_inflation_z"], "0.1")
        self.assertEqual(defaults["ground_height"], "-0.01")
        self.assertEqual(defaults["goal_topic_0"], "/move_base_simple/goal")
        self.assertEqual(defaults["goal_topic_1"], "/move_base_simple/goal")
        self.assertEqual(defaults["goal_topic_2"], "/move_base_simple/goal")

    def test_live_verifier_widens_only_shadow_map_and_records_parameters(self):
        source = (INTEGRATION / "verify_live_airsim_shadow.sh").read_text(encoding="utf-8")
        self.assertIn('SWARMCV_LIVE_SHADOW_LOCAL_UPDATE_RANGE_X:-12.0', source)
        self.assertIn('local_update_range_x:=$LOCAL_UPDATE_RANGE_X', source)
        self.assertIn('obstacle_clearance:=$OBSTACLE_CLEARANCE', source)
        self.assertIn('obstacles_inflation_z:=$OBSTACLES_INFLATION_Z', source)
        self.assertIn('virtual_floor_clearance:=$VIRTUAL_FLOOR_CLEARANCE', source)
        self.assertIn('"planner_local_update_range_x_m": $LOCAL_UPDATE_RANGE_X', source)
        self.assertIn('"planner_obstacle_clearance_m": $OBSTACLE_CLEARANCE', source)
        self.assertIn('"planner_obstacles_inflation_z_m": $OBSTACLES_INFLATION_Z', source)
        self.assertIn('"planner_virtual_floor_height_enu_m": $VIRTUAL_FLOOR_HEIGHT', source)
        self.assertIn('"planner_virtual_floor_clearance_m": $VIRTUAL_FLOOR_CLEARANCE', source)
        self.assertIn("--network none", source)
        self.assertIn('"planner_commands_forwarded_to_airsim": false', source)
        self.assertIn('SWARMCV_LIVE_SHADOW_WARMUP_FRAMES:-20', source)
        self.assertIn('SWARMCV_LIVE_SHADOW_PREDECESSOR_SETTLE_S:-2.0', source)
        self.assertIn('SWARMCV_LIVE_SHADOW_VEHICLE_ASSIGNMENT:-name_order', source)
        self.assertIn('SWARMCV_LIVE_SHADOW_OBSERVED_START_RESERVATIONS:-false', source)
        self.assertIn('--observed-start-reservations', source)
        self.assertIn('"observed_start_reservations_enabled"', source)
        self.assertIn('"reservation_source": "real_bridge_odometry"', source)
        self.assertIn('front_to_back)', source)
        self.assertIn('ShadowDrone3:0 ShadowDrone2:1 ShadowDrone1:2', source)
        self.assertIn('three_drone_triangle_front_to_back.yaml', source)
        self.assertIn('triangle_config:=$FORMATION_CONFIG_CONTAINER', source)
        self.assertIn('$FORMATION_CONFIG_HOST:$FORMATION_CONFIG_CONTAINER:ro', source)
        self.assertIn('"formation_slot_assignment"', source)
        self.assertIn('"vehicle_to_planner_id": $VEHICLE_MAP_JSON', source)
        self.assertIn('SWARMCV_LIVE_SHADOW_IPC_DIR:-/tmp/swarmcv-air-$UID-$$', source)
        self.assertIn('"lidar_timestamps_progress"', source)
        self.assertIn('right >= left', source)
        self.assertIn('distinct_count >= minimum_lidar_timestamp_updates', source)
        self.assertIn('live_shadow_readiness_probe.py', source)
        self.assertIn('staged_formation_goal_publisher.py', source)
        self.assertIn('goal_topic_0:=/swarmcv/drone_0/formation_goal', source)
        self.assertIn('goal_topic_1:=/swarmcv/drone_1/formation_goal', source)
        self.assertIn('goal_topic_2:=/swarmcv/drone_2/formation_goal', source)
        self.assertIn('"goal_dispatch_mode": "staged_private_goal_topics"', source)
        self.assertIn('"pre_goal_readiness_passed"', source)
        self.assertNotIn('rostopic pub -1 /move_base_simple/goal', source)

    def test_readiness_probe_is_python38_read_only_and_requires_real_map(self):
        source = (SCRIPTS / "live_shadow_readiness_probe.py").read_text(encoding="utf-8")
        ast.parse(source, filename="live_shadow_readiness_probe.py", feature_version=(3, 8))
        self.assertIn('/grid_map/occupancy_inflate', source)
        self.assertIn('minimum_nonempty_occupancy_messages_per_drone', source)
        self.assertNotIn('import airsim', source)
        self.assertNotIn('rospy.Publisher', source)
        self.assertNotIn('moveBy', source)

    def test_staged_goal_publisher_is_python38_and_has_no_airsim_control(self):
        source = (SCRIPTS / "staged_formation_goal_publisher.py").read_text(encoding="utf-8")
        ast.parse(source, filename="staged_formation_goal_publisher.py", feature_version=(3, 8))
        self.assertIn('from geometry_msgs.msg import PoseStamped', source)
        self.assertIn('from nav_msgs.msg import Odometry', source)
        self.assertIn('--observed-start-reservations', source)
        self.assertIn('/broadcast_traj_to_planner', source)
        self.assertIn('constant_quintic_coefficients', source)
        self.assertIn('first_relayed_real_trajectory_wall_time_ns', source)
        self.assertIn('first_relayed_after_handoff_wall_time_ns', source)
        self.assertIn('reservation_replacement_settle', source)
        self.assertIn('atomic_real_trajectory_replacement', source)
        self.assertIn('reservation_publisher.publish(first_trajectory_messages[key])', source)
        self.assertIn('int(message.traj_id) < 0', source)
        self.assertIn('synthetic_odom_or_cloud', source)
        self.assertIn('/swarmcv/drone_%d/formation_goal', source)
        self.assertIn('/drone_%d_planning/trajectory', source)
        self.assertIn('if index == 2 and args.predecessor_settle > 0', source)
        self.assertNotIn('import airsim', source)
        self.assertNotIn('moveBy', source)
        self.assertNotIn('from quadrotor_msgs.msg import PositionCommand', source)
        self.assertNotIn('/drone_%d_planning/pos_cmd', source)
        self.assertNotIn('rospy.Publisher("/drone_%d_planning/pos_cmd"', source)


    def test_observed_stationary_reservation_helpers(self):
        path = SCRIPTS / "staged_formation_goal_publisher.py"
        spec = importlib.util.spec_from_file_location("staged_goal_helpers", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        self.assertEqual(
            module.constant_quintic_coefficients(2.5),
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.5],
        )
        positions = module.validate_observed_positions(
            {0: (1, 2, 3), 1: (4, 5, 6), 2: (7, 8, 9)}
        )
        self.assertEqual(positions[1], (4.0, 5.0, 6.0))
        self.assertEqual(module.reservation_active_ids((0, 1, 2), (0, 1)), [2])
        with self.assertRaises(ValueError):
            module.validate_observed_positions({0: (1, 2, 3), 1: (4, 5, 6)})
        with self.assertRaises(ValueError):
            module.constant_quintic_coefficients(float("nan"))

    def test_trajectory_safety_analyzer_is_python38_read_only(self):
        path = INTEGRATION / "analyze_shadow_trajectory_safety.py"
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path), feature_version=(3, 8))
        self.assertIn("TrajectoryAuditLimits", source)
        self.assertIn("--min-separation", source)
        self.assertIn("trajectory_safety_repeatability.json", source)
        self.assertNotIn("import airsim", source)
        self.assertNotIn("rospy", source)
        self.assertNotIn("moveBy", source)

    def test_repeatability_analyzer_is_python38_and_requires_all_safety_gates(self):
        source = (INTEGRATION / "analyze_live_shadow_repeatability.py").read_text(encoding="utf-8")
        ast.parse(source, filename="analyze_live_shadow_repeatability.py", feature_version=(3, 8))
        self.assertIn('"zero_first_trajectory_failures"', source)
        self.assertIn('"avoidance_analysis_passed"', source)
        self.assertIn('"all_three_virtual_floor_clearances_passed"', source)
        self.assertIn('"drone_2_virtual_floor_clearance_m"', source)
        self.assertIn('"collection_pid_unchanged"', source)
        self.assertIn('"isolated_pid_unchanged"', source)
        self.assertIn('"commands_not_forwarded"', source)
        self.assertNotIn("import airsim", source)
        self.assertNotIn("rospy", source)

    def test_avoidance_analyzer_parses_as_python_38_and_enforces_floor_clearance(self):
        source = (INTEGRATION / "analyze_live_airsim_avoidance.py").read_text(encoding="utf-8")
        ast.parse(source, filename="analyze_live_airsim_avoidance.py", feature_version=(3, 8))
        self.assertIn("minimum_planned_z - virtual_floor", source)
        self.assertIn("len(floor_safe) == 3", source)
        self.assertIn("PositionCommand was not executed by AirSim", source)


if __name__ == "__main__":
    unittest.main()
