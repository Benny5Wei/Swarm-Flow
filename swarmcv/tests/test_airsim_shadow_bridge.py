import ast
from dataclasses import replace
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

from expert.swarm_formation.airsim_shadow_bridge.host_reader import (
    _append_recorded_frame,
    parse_vehicle_origins,
    filter_world_points_by_min_enu_z,
    quaternion_yaw,
    rotate_vector,
    sensor_points_to_world_ned,
)
from expert.swarm_formation.airsim_shadow_bridge.protocol import (
    CollisionObservation,
    ProtocolError,
    ShadowFrame,
    SOURCE_FIXTURE,
    VehicleObservation,
    iter_socket_frames,
)
from expert.swarm_formation.airsim_shadow_bridge.socket_server import serve_frames


ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "expert/swarm_formation/airsim_shadow_bridge"
FIXTURE = BRIDGE / "fixtures/three_drone_pillar.jsonl"


def sample_vehicle(name="Drone1"):
    return VehicleObservation.from_ned(
        vehicle_id=name,
        airsim_timestamp_ns=123,
        lidar_timestamp_ns=120,
        position_ned_m=(1.0, 2.0, -3.0),
        velocity_ned_mps=(0.1, 0.2, -0.3),
        acceleration_ned_mps2=(0.0, 0.0, 0.0),
        yaw_ned_rad=0.25,
        point_cloud_ned_m=((4.0, 5.0, -1.0),),
        collision=CollisionObservation(False, ""),
    )


def sample_frame(sequence=0):
    return ShadowFrame(
        sequence=sequence,
        host_timestamp_ns=456,
        source=SOURCE_FIXTURE,
        vehicles=(sample_vehicle(),),
        forwarded_to_airsim=False,
    )


class ShadowBridgeProtocolTests(unittest.TestCase):
    def test_fixture_is_valid_and_has_three_auditable_vehicles(self):
        frame = ShadowFrame.from_json_line(FIXTURE.read_bytes())
        self.assertEqual(frame.source, SOURCE_FIXTURE)
        self.assertFalse(frame.forwarded_to_airsim)
        self.assertEqual([vehicle.vehicle_id for vehicle in frame.vehicles], ["Drone1", "Drone2", "Drone3"])
        self.assertTrue(all(len(vehicle.point_cloud_enu_m) == 7 for vehicle in frame.vehicles))
        self.assertEqual(frame.vehicles[0].point_cloud_enu_m[0], (5.0, -0.7216878365, 0.2))

    def test_json_round_trip(self):
        frame = sample_frame()
        self.assertEqual(ShadowFrame.from_json_line(frame.to_json_line()), frame)

    def test_any_control_direction_flag_is_rejected(self):
        payload = sample_frame().to_dict()
        payload["forwarded_to_airsim"] = True
        with self.assertRaisesRegex(ProtocolError, "must be false"):
            ShadowFrame.from_json_line((json.dumps(payload) + "\n").encode())

    def test_mismatched_enu_audit_copy_is_rejected(self):
        payload = sample_frame().to_dict()
        payload["vehicles"][0]["position_enu_m"] = (99.0, 1.0, 3.0)
        with self.assertRaisesRegex(ProtocolError, "does not match"):
            ShadowFrame.from_json_line((json.dumps(payload) + "\n").encode())

    def test_fragmented_socket_stream_and_multiple_frames(self):
        sender, receiver = socket.socketpair()
        encoded = sample_frame(0).to_json_line() + sample_frame(1).to_json_line()
        sender.sendall(encoded[:17])
        sender.sendall(encoded[17:])
        sender.close()
        self.assertEqual([frame.sequence for frame in iter_socket_frames(receiver)], [0, 1])
        receiver.close()

    def test_unix_server_uses_local_socket_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bridge.sock"
            result = []
            thread = threading.Thread(target=lambda: result.append(serve_frames(str(path), [sample_frame()])))
            thread.start()
            for _ in range(100):
                if path.exists():
                    break
                time.sleep(0.01)
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.connect(str(path))
            frames = list(iter_socket_frames(client))
            client.close()
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, [1])
            self.assertEqual(frames[0].sequence, 0)
            self.assertFalse(path.exists())


class ReadOnlyHostTransformTests(unittest.TestCase):
    def test_recorded_frame_is_exact_protocol_ndjson(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.jsonl"
            frame = sample_frame(7)
            _append_recorded_frame(path, frame)
            self.assertEqual(path.read_bytes(), frame.to_json_line())
            self.assertEqual(ShadowFrame.from_json_line(path.read_bytes()), frame)

    def test_vehicle_origins_parse_into_common_world_ned_offsets(self):
        self.assertEqual(
            parse_vehicle_origins(("ShadowDrone1:0:-3:0", "ShadowDrone2:0:0:0")),
            {"ShadowDrone1": (0.0, -3.0, 0.0), "ShadowDrone2": (0.0, 0.0, 0.0)},
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_vehicle_origins(("Drone1:0:0:0", "Drone1:1:0:0"))

    def test_quaternion_rotation_and_yaw(self):
        half = 2 ** -0.5
        quaternion = (0.0, 0.0, half, half)
        rotated = rotate_vector(quaternion, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(rotated[0], 0.0, places=7)
        self.assertAlmostEqual(rotated[1], 1.0, places=7)
        self.assertAlmostEqual(quaternion_yaw(quaternion), 1.5707963267948966, places=7)

    def test_lidar_sensor_and_vehicle_poses_are_applied(self):
        identity = (0.0, 0.0, 0.0, 1.0)
        points = sensor_points_to_world_ned(
            flat_points=(1.0, 0.0, 0.0),
            sensor_position_vehicle_ned=(0.5, 0.0, 0.0),
            sensor_orientation_vehicle_ned=identity,
            vehicle_position_world_ned=(10.0, 20.0, -2.0),
            vehicle_orientation_world_ned=identity,
            max_points=10,
        )
        self.assertEqual(points, ((11.5, 20.0, -2.0),))

    def test_optional_enu_floor_filter_keeps_coordinates_unchanged(self):
        points_ned = ((1.0, 2.0, 0.9), (3.0, 4.0, 0.4), (5.0, 6.0, -1.0))
        self.assertEqual(filter_world_points_by_min_enu_z(points_ned, None), points_ned)
        self.assertEqual(
            filter_world_points_by_min_enu_z(points_ned, -0.5),
            ((3.0, 4.0, 0.4), (5.0, 6.0, -1.0)),
        )

    def test_host_reader_ast_contains_no_actuator_api_calls(self):
        tree = ast.parse((BRIDGE / "host_reader.py").read_text(encoding="utf-8"))
        called_attributes = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        forbidden = {
            "enableApiControl", "armDisarm", "takeoffAsync", "landAsync",
            "moveToPositionAsync", "moveByVelocityAsync", "moveOnPathAsync",
            "simPause", "simContinueForTime", "simContinueForFrames",
        }
        self.assertFalse(called_attributes & forbidden, called_attributes & forbidden)
        self.assertEqual(
            called_attributes & {"getMultirotorState", "getLidarData", "simGetCollisionInfo"},
            {"getMultirotorState", "getLidarData", "simGetCollisionInfo"},
        )

    def test_protocol_source_parses_as_python_38(self):
        for name in ("protocol.py", "socket_server.py", "fixture_replay.py", "host_reader.py", "ros_receiver.py"):
            ast.parse((BRIDGE / name).read_text(encoding="utf-8"), filename=name, feature_version=(3, 8))

    def test_obstacle_manager_is_hard_guarded_from_collection_port(self):
        path = ROOT / "expert" / "swarm_formation" / "isolated_airsim" / "manage_test_obstacle.py"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=path.name, feature_version=(3, 8))
        called_attributes = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertIn("simSpawnObject", called_attributes)
        self.assertIn("simDestroyObject", called_attributes)
        self.assertFalse(called_attributes & {"enableApiControl", "armDisarm", "moveToPositionAsync"})
        self.assertIn("EXPECTED_PORT = 41471", source)
        self.assertIn("FORBIDDEN_COLLECTION_PORT = 41461", source)


if __name__ == "__main__":
    unittest.main()
