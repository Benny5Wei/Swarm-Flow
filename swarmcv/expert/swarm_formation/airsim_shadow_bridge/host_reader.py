#!/usr/bin/env python3
"""Read-only AirSim observation producer for the Gate-C Unix socket.

Safety boundary: this file calls only connection/status, multirotor-state,
LiDAR-data, and collision-info APIs.  It does not request API control, arm,
pause the simulator, move a vehicle, or send a planner reference back.

Do not point this program at the current collection process until the fixture
Gate-C checks pass and a separate isolated AirSim instance has been created.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:
    from .protocol import CollisionObservation, ShadowFrame, SOURCE_AIRSIM, VehicleObservation
    from .socket_server import serve_frames
except ImportError:  # direct script execution
    from protocol import CollisionObservation, ShadowFrame, SOURCE_AIRSIM, VehicleObservation
    from socket_server import serve_frames

Quat = Tuple[float, float, float, float]
Vec3 = Tuple[float, float, float]


def parse_vehicle_origins(values: Sequence[str]) -> Dict[str, Vec3]:
    """Parse NAME:NORTH:EAST:DOWN common-world offsets in metres."""
    result: Dict[str, Vec3] = {}
    for value in values:
        parts = value.rsplit(":", 3)
        if len(parts) != 4 or not parts[0].strip():
            raise ValueError("vehicle origin must use NAME:NORTH:EAST:DOWN")
        name = parts[0].strip()
        if name in result:
            raise ValueError("duplicate vehicle origin: %s" % name)
        try:
            origin = (float(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError as exc:
            raise ValueError("vehicle origin coordinates must be finite numbers") from exc
        if not all(math.isfinite(component) for component in origin):
            raise ValueError("vehicle origin coordinates must be finite numbers")
        result[name] = origin
    return result


def _vector(value: Any) -> Vec3:
    return (float(value.x_val), float(value.y_val), float(value.z_val))


def _quaternion(value: Any) -> Quat:
    result = (float(value.x_val), float(value.y_val), float(value.z_val), float(value.w_val))
    norm = math.sqrt(sum(component * component for component in result))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("invalid zero/non-finite quaternion")
    return tuple(component / norm for component in result)  # type: ignore[return-value]


def quaternion_multiply(left: Quat, right: Quat) -> Quat:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return (
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    )


def rotate_vector(quaternion: Quat, vector: Sequence[float]) -> Vec3:
    x, y, z = (float(vector[0]), float(vector[1]), float(vector[2]))
    rotated = quaternion_multiply(
        quaternion_multiply(quaternion, (x, y, z, 0.0)),
        (-quaternion[0], -quaternion[1], -quaternion[2], quaternion[3]),
    )
    return (rotated[0], rotated[1], rotated[2])


def quaternion_yaw(quaternion: Quat) -> float:
    x, y, z, w = quaternion
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def sensor_points_to_world_ned(
    flat_points: Sequence[float],
    sensor_position_vehicle_ned: Vec3,
    sensor_orientation_vehicle_ned: Quat,
    vehicle_position_world_ned: Vec3,
    vehicle_orientation_world_ned: Quat,
    max_points: int,
) -> Tuple[Vec3, ...]:
    if len(flat_points) % 3 != 0:
        raise ValueError("LiDAR point cloud length must be divisible by three")
    points: List[Vec3] = []
    for offset in range(0, len(flat_points), 3):
        sensor_point = tuple(float(value) for value in flat_points[offset : offset + 3])
        if not all(math.isfinite(value) for value in sensor_point):
            continue
        if abs(sensor_point[0]) + abs(sensor_point[1]) + abs(sensor_point[2]) <= 1e-12:
            continue
        point_vehicle = rotate_vector(sensor_orientation_vehicle_ned, sensor_point)
        point_vehicle = tuple(point_vehicle[index] + sensor_position_vehicle_ned[index] for index in range(3))
        point_world = rotate_vector(vehicle_orientation_world_ned, point_vehicle)
        point_world = tuple(point_world[index] + vehicle_position_world_ned[index] for index in range(3))
        points.append(point_world)  # type: ignore[arg-type]
        if len(points) >= max_points:
            break
    return tuple(points)


def filter_world_points_by_min_enu_z(
    points_world_ned: Sequence[Vec3],
    min_point_enu_z_m: Optional[float],
) -> Tuple[Vec3, ...]:
    """Drop world points below an explicit ENU-Z floor threshold.

    This is an optional perception filter for landed AirSim fixtures whose
    LiDAR is dominated by floor returns. It never changes vehicle odometry or
    the coordinates of retained points. ENU z equals negative NED z.
    """
    if min_point_enu_z_m is None:
        return tuple(points_world_ned)
    threshold = float(min_point_enu_z_m)
    if not math.isfinite(threshold):
        raise ValueError("minimum point ENU z must be finite")
    return tuple(point for point in points_world_ned if -point[2] >= threshold)


class ReadOnlyAirSimSource:
    """Narrow wrapper whose public operation is observation sampling only."""

    def __init__(self, ip: str, port: int, timeout_s: int) -> None:
        try:
            import cosysairsim
        except ImportError as exc:
            raise RuntimeError("cosysairsim is unavailable; use .venv-airsim/bin/python") from exc
        self._client = cosysairsim.MultirotorClient(ip=ip, port=port, timeout_value=timeout_s)
        self._client.confirmConnection()

    def observe(
        self,
        vehicle_name: str,
        lidar_name: str,
        max_points: int,
        vehicle_origin_world_ned: Vec3 = (0.0, 0.0, 0.0),
        min_point_enu_z_m: Optional[float] = None,
    ) -> VehicleObservation:
        state = self._client.getMultirotorState(vehicle_name=vehicle_name)
        lidar = self._client.getLidarData(lidar_name=lidar_name, vehicle_name=vehicle_name)
        collision = self._client.simGetCollisionInfo(vehicle_name=vehicle_name)
        kinematics = state.kinematics_estimated
        # Cosys-AirSim reports each pawn's kinematics in a vehicle-local NED
        # frame whose origin is that pawn's spawn point.  Add the configured
        # spawn offset so all vehicles and clouds share one map/world NED frame.
        vehicle_position_local = _vector(kinematics.position)
        vehicle_position = tuple(
            vehicle_position_local[index] + vehicle_origin_world_ned[index]
            for index in range(3)
        )
        vehicle_orientation = _quaternion(kinematics.orientation)
        world_points = sensor_points_to_world_ned(
            flat_points=lidar.point_cloud,
            sensor_position_vehicle_ned=_vector(lidar.pose.position),
            sensor_orientation_vehicle_ned=_quaternion(lidar.pose.orientation),
            vehicle_position_world_ned=vehicle_position,
            vehicle_orientation_world_ned=vehicle_orientation,
            max_points=max_points,
        )
        world_points = filter_world_points_by_min_enu_z(world_points, min_point_enu_z_m)
        return VehicleObservation.from_ned(
            vehicle_id=vehicle_name,
            airsim_timestamp_ns=int(getattr(state, "timestamp", 0)),
            lidar_timestamp_ns=int(getattr(lidar, "time_stamp", 0)),
            position_ned_m=vehicle_position,
            velocity_ned_mps=_vector(kinematics.linear_velocity),
            acceleration_ned_mps2=_vector(kinematics.linear_acceleration),
            yaw_ned_rad=quaternion_yaw(vehicle_orientation),
            point_cloud_ned_m=world_points,
            collision=CollisionObservation(
                has_collided=bool(collision.has_collided),
                object_name=str(getattr(collision, "object_name", "")),
            ),
        )


def _append_audit(
    path: Optional[Path],
    frame: ShadowFrame,
    vehicle_origins_world_ned: Dict[str, Vec3],
    min_point_enu_z_m: Optional[float],
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "record_type": "shadow_bridge_host_send",
        "schema_version": frame.schema_version,
        "sequence": frame.sequence,
        "host_timestamp_ns": frame.host_timestamp_ns,
        "source": frame.source,
        "vehicle_ids": [vehicle.vehicle_id for vehicle in frame.vehicles],
        "point_count_by_vehicle": {vehicle.vehicle_id: len(vehicle.point_cloud_enu_m) for vehicle in frame.vehicles},
        "collision_by_vehicle": {vehicle.vehicle_id: vehicle.collision.has_collided for vehicle in frame.vehicles},
        "vehicle_origin_world_ned_m": vehicle_origins_world_ned,
        "point_filter_min_enu_z_m": min_point_enu_z_m,
        "forwarded_to_airsim": False,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()


def _append_recorded_frame(path: Optional[Path], frame: ShadowFrame) -> None:
    """Persist the exact validated observation payload sent to the socket.

    The output is optional because a full point-cloud frame is much larger than
    the compact host-send audit.  When enabled, each line is the same protocol
    JSON that ``serve_frames`` writes to the isolated container.
    """
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(frame.to_json_line())
        handle.flush()


def live_frames(
    source: ReadOnlyAirSimSource,
    vehicle_names: Sequence[str],
    lidar_name: str,
    max_points: int,
    rate_hz: float,
    audit_path: Optional[Path],
    vehicle_origins_world_ned: Dict[str, Vec3],
    max_frames: int = 0,
    min_point_enu_z_m: Optional[float] = None,
    record_frames_path: Optional[Path] = None,
) -> Iterator[ShadowFrame]:
    period = 1.0 / rate_hz
    sequence = 0
    while max_frames <= 0 or sequence < max_frames:
        started = time.monotonic()
        observations = tuple(
            source.observe(
                name, lidar_name, max_points, vehicle_origins_world_ned[name], min_point_enu_z_m
            )
            for name in vehicle_names
        )
        frame = ShadowFrame(
            sequence=sequence,
            host_timestamp_ns=time.time_ns(),
            source=SOURCE_AIRSIM,
            vehicles=observations,
            forwarded_to_airsim=False,
        )
        _append_audit(audit_path, frame, vehicle_origins_world_ned, min_point_enu_z_m)
        _append_recorded_frame(record_frames_path, frame)
        yield frame
        sequence += 1
        remaining = period - (time.monotonic() - started)
        if remaining > 0.0:
            time.sleep(remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, help="Unix socket path shared with the isolated container")
    parser.add_argument("--vehicles", nargs="+", required=True)
    parser.add_argument("--lidar-name", required=True)
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--max-points", type=int, default=20000)
    parser.add_argument(
        "--min-point-enu-z",
        type=float,
        default=None,
        help="optional world-ENU floor-return cutoff; retained point coordinates are unchanged",
    )
    parser.add_argument(
        "--vehicle-origin-ned",
        nargs="*",
        default=(),
        metavar="NAME:NORTH:EAST:DOWN",
        help="per-vehicle spawn offsets into one common map NED frame",
    )
    parser.add_argument("--frames", type=int, default=0, help="stop after N frames; 0 means unlimited")
    parser.add_argument("--audit", type=Path)
    parser.add_argument(
        "--record-frames",
        type=Path,
        help="optional NDJSON copy of the exact full observation frames sent to the socket",
    )
    args = parser.parse_args()
    if not 0.0 < args.rate <= 50.0:
        parser.error("--rate must be in (0, 50]")
    if not 1 <= args.max_points <= 100000:
        parser.error("--max-points must be in [1, 100000]")
    if args.min_point_enu_z is not None and not math.isfinite(args.min_point_enu_z):
        parser.error("--min-point-enu-z must be finite")
    if len(set(args.vehicles)) != len(args.vehicles):
        parser.error("--vehicles must be unique")
    if args.frames < 0:
        parser.error("--frames must be non-negative")
    try:
        vehicle_origins = parse_vehicle_origins(args.vehicle_origin_ned)
    except ValueError as exc:
        parser.error(str(exc))
    if not vehicle_origins:
        if len(args.vehicles) > 1:
            parser.error("multi-vehicle reads require --vehicle-origin-ned for a common map frame")
        vehicle_origins = {args.vehicles[0]: (0.0, 0.0, 0.0)}
    if set(vehicle_origins) != set(args.vehicles):
        parser.error("--vehicle-origin-ned names must exactly match --vehicles")
    source = ReadOnlyAirSimSource(args.ip, args.port, args.timeout)
    try:
        count = serve_frames(
            args.socket,
            live_frames(
                source,
                args.vehicles,
                args.lidar_name,
                args.max_points,
                args.rate,
                args.audit,
                vehicle_origins,
                args.frames,
                args.min_point_enu_z,
                args.record_frames,
            ),
        )
        print("sent_frames=%d forwarded_to_airsim=false" % count)
    except KeyboardInterrupt:
        print("stopped_by_user forwarded_to_airsim=false", file=sys.stderr)


if __name__ == "__main__":
    main()
