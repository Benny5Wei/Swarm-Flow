"""Versioned, bounded, read-only protocol for the Gate-C shadow bridge.

Frames are newline-delimited JSON over a Unix domain stream socket.  The
protocol contains observations only.  ``forwarded_to_airsim`` is required to
be false and no actuator message type exists.

This module intentionally has no ROS or AirSim dependency and remains
compatible with Python 3.8 used by ROS Noetic.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import socket
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

SCHEMA_VERSION = "swarmcv.airsim_shadow_observation.v1"
MESSAGE_TYPE = "observation"
SOURCE_FIXTURE = "fixture_replay"
SOURCE_AIRSIM = "airsim_read_only"
ALLOWED_SOURCES = frozenset((SOURCE_FIXTURE, SOURCE_AIRSIM))
MAX_VEHICLES = 16
MAX_POINTS_PER_VEHICLE = 100000
MAX_FRAME_BYTES = 16 * 1024 * 1024

Vec3 = Tuple[float, float, float]


class ProtocolError(ValueError):
    """Raised when a frame violates the bridge contract."""


def _finite(value: Any, field: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ProtocolError("%s must be finite" % field)
    return result


def _vec3(value: Sequence[Any], field: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ProtocolError("%s must contain exactly three values" % field)
    result = tuple(_finite(component, field) for component in value)
    return result  # type: ignore[return-value]


def ned_to_enu(value: Sequence[Any]) -> Vec3:
    north, east, down = _vec3(value, "ned_vector")
    return (east, north, -down)


def wrap_angle_rad(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def yaw_ned_to_enu(value: float) -> float:
    return wrap_angle_rad(math.pi / 2.0 - _finite(value, "yaw_ned_rad"))


def _close_vec(actual: Sequence[float], expected: Sequence[float], tolerance: float = 1e-8) -> bool:
    return all(abs(a - b) <= tolerance for a, b in zip(actual, expected))


def _close_angle(actual: float, expected: float, tolerance: float = 1e-8) -> bool:
    return abs(math.sin(actual) - math.sin(expected)) <= tolerance and abs(math.cos(actual) - math.cos(expected)) <= tolerance


@dataclass(frozen=True)
class CollisionObservation:
    has_collided: bool
    object_name: str = ""

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CollisionObservation":
        collided = payload.get("has_collided")
        if not isinstance(collided, bool):
            raise ProtocolError("collision.has_collided must be boolean")
        return cls(collided, str(payload.get("object_name", "")))


@dataclass(frozen=True)
class VehicleObservation:
    vehicle_id: str
    airsim_timestamp_ns: int
    lidar_timestamp_ns: int
    position_ned_m: Vec3
    velocity_ned_mps: Vec3
    acceleration_ned_mps2: Vec3
    yaw_ned_rad: float
    position_enu_m: Vec3
    velocity_enu_mps: Vec3
    acceleration_enu_mps2: Vec3
    yaw_enu_rad: float
    point_cloud_ned_m: Tuple[Vec3, ...]
    point_cloud_enu_m: Tuple[Vec3, ...]
    collision: CollisionObservation

    def __post_init__(self) -> None:
        vehicle_id = str(self.vehicle_id).strip()
        if not vehicle_id:
            raise ProtocolError("vehicle_id must not be empty")
        object.__setattr__(self, "vehicle_id", vehicle_id)
        timestamp = int(self.airsim_timestamp_ns)
        lidar_timestamp = int(self.lidar_timestamp_ns)
        if timestamp < 0 or lidar_timestamp < 0:
            raise ProtocolError("AirSim state and LiDAR timestamps must be non-negative")
        object.__setattr__(self, "airsim_timestamp_ns", timestamp)
        object.__setattr__(self, "lidar_timestamp_ns", lidar_timestamp)
        for field in (
            "position_ned_m", "velocity_ned_mps", "acceleration_ned_mps2",
            "position_enu_m", "velocity_enu_mps", "acceleration_enu_mps2",
        ):
            object.__setattr__(self, field, _vec3(getattr(self, field), field))
        object.__setattr__(self, "yaw_ned_rad", _finite(self.yaw_ned_rad, "yaw_ned_rad"))
        object.__setattr__(self, "yaw_enu_rad", _finite(self.yaw_enu_rad, "yaw_enu_rad"))
        if not _close_vec(self.position_enu_m, ned_to_enu(self.position_ned_m)):
            raise ProtocolError("position_enu_m does not match position_ned_m")
        if not _close_vec(self.velocity_enu_mps, ned_to_enu(self.velocity_ned_mps)):
            raise ProtocolError("velocity_enu_mps does not match velocity_ned_mps")
        if not _close_vec(self.acceleration_enu_mps2, ned_to_enu(self.acceleration_ned_mps2)):
            raise ProtocolError("acceleration_enu_mps2 does not match acceleration_ned_mps2")
        if not _close_angle(self.yaw_enu_rad, yaw_ned_to_enu(self.yaw_ned_rad)):
            raise ProtocolError("yaw_enu_rad does not match yaw_ned_rad")
        if len(self.point_cloud_ned_m) > MAX_POINTS_PER_VEHICLE:
            raise ProtocolError("point cloud exceeds bounded protocol limit")
        ned_points = tuple(_vec3(point, "point_cloud_ned_m") for point in self.point_cloud_ned_m)
        enu_points = tuple(_vec3(point, "point_cloud_enu_m") for point in self.point_cloud_enu_m)
        if len(ned_points) != len(enu_points):
            raise ProtocolError("NED and ENU point clouds must have equal lengths")
        for index, (ned_point, enu_point) in enumerate(zip(ned_points, enu_points)):
            if not _close_vec(enu_point, ned_to_enu(ned_point), tolerance=1e-6):
                raise ProtocolError("point_cloud_enu_m[%d] does not match NED audit copy" % index)
        object.__setattr__(self, "point_cloud_ned_m", ned_points)
        object.__setattr__(self, "point_cloud_enu_m", enu_points)
        if not isinstance(self.collision, CollisionObservation):
            raise ProtocolError("collision must be a CollisionObservation")

    @classmethod
    def from_ned(
        cls,
        vehicle_id: str,
        airsim_timestamp_ns: int,
        lidar_timestamp_ns: int,
        position_ned_m: Sequence[Any],
        velocity_ned_mps: Sequence[Any],
        acceleration_ned_mps2: Sequence[Any],
        yaw_ned_rad: float,
        point_cloud_ned_m: Iterable[Sequence[Any]],
        collision: CollisionObservation,
    ) -> "VehicleObservation":
        position = _vec3(position_ned_m, "position_ned_m")
        velocity = _vec3(velocity_ned_mps, "velocity_ned_mps")
        acceleration = _vec3(acceleration_ned_mps2, "acceleration_ned_mps2")
        yaw = _finite(yaw_ned_rad, "yaw_ned_rad")
        points = tuple(_vec3(point, "point_cloud_ned_m") for point in point_cloud_ned_m)
        return cls(
            vehicle_id=vehicle_id,
            airsim_timestamp_ns=airsim_timestamp_ns,
            lidar_timestamp_ns=lidar_timestamp_ns,
            position_ned_m=position,
            velocity_ned_mps=velocity,
            acceleration_ned_mps2=acceleration,
            yaw_ned_rad=yaw,
            position_enu_m=ned_to_enu(position),
            velocity_enu_mps=ned_to_enu(velocity),
            acceleration_enu_mps2=ned_to_enu(acceleration),
            yaw_enu_rad=yaw_ned_to_enu(yaw),
            point_cloud_ned_m=points,
            point_cloud_enu_m=tuple(ned_to_enu(point) for point in points),
            collision=collision,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "VehicleObservation":
        collision = payload.get("collision")
        if not isinstance(collision, Mapping):
            raise ProtocolError("collision must be an object")
        return cls(
            vehicle_id=payload.get("vehicle_id", ""),
            airsim_timestamp_ns=payload.get("airsim_timestamp_ns", -1),
            lidar_timestamp_ns=payload.get("lidar_timestamp_ns", -1),
            position_ned_m=payload.get("position_ned_m", ()),
            velocity_ned_mps=payload.get("velocity_ned_mps", ()),
            acceleration_ned_mps2=payload.get("acceleration_ned_mps2", ()),
            yaw_ned_rad=payload.get("yaw_ned_rad", float("nan")),
            position_enu_m=payload.get("position_enu_m", ()),
            velocity_enu_mps=payload.get("velocity_enu_mps", ()),
            acceleration_enu_mps2=payload.get("acceleration_enu_mps2", ()),
            yaw_enu_rad=payload.get("yaw_enu_rad", float("nan")),
            point_cloud_ned_m=tuple(payload.get("point_cloud_ned_m", ())),
            point_cloud_enu_m=tuple(payload.get("point_cloud_enu_m", ())),
            collision=CollisionObservation.from_dict(collision),
        )


@dataclass(frozen=True)
class ShadowFrame:
    sequence: int
    host_timestamp_ns: int
    source: str
    vehicles: Tuple[VehicleObservation, ...]
    forwarded_to_airsim: bool = False
    message_type: str = MESSAGE_TYPE
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        sequence = int(self.sequence)
        timestamp = int(self.host_timestamp_ns)
        if sequence < 0 or timestamp < 0:
            raise ProtocolError("sequence and host_timestamp_ns must be non-negative")
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(self, "host_timestamp_ns", timestamp)
        if self.source not in ALLOWED_SOURCES:
            raise ProtocolError("unsupported source: %r" % (self.source,))
        if self.forwarded_to_airsim is not False:
            raise ProtocolError("forwarded_to_airsim must be false in shadow mode")
        if self.message_type != MESSAGE_TYPE:
            raise ProtocolError("only observation messages are supported")
        if self.schema_version != SCHEMA_VERSION:
            raise ProtocolError("unsupported schema_version: %r" % (self.schema_version,))
        vehicles = tuple(self.vehicles)
        if not vehicles or len(vehicles) > MAX_VEHICLES:
            raise ProtocolError("vehicles must contain 1..%d entries" % MAX_VEHICLES)
        if not all(isinstance(vehicle, VehicleObservation) for vehicle in vehicles):
            raise ProtocolError("vehicles must contain VehicleObservation entries")
        ids = [vehicle.vehicle_id for vehicle in vehicles]
        if len(set(ids)) != len(ids):
            raise ProtocolError("vehicle_id values must be unique per frame")
        object.__setattr__(self, "vehicles", vehicles)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json_line(self) -> bytes:
        encoded = (json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        if len(encoded) > MAX_FRAME_BYTES:
            raise ProtocolError("encoded frame exceeds MAX_FRAME_BYTES")
        return encoded

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ShadowFrame":
        vehicles = payload.get("vehicles")
        if not isinstance(vehicles, list):
            raise ProtocolError("vehicles must be a list")
        if not all(isinstance(item, Mapping) for item in vehicles):
            raise ProtocolError("every vehicles entry must be an object")
        return cls(
            sequence=payload.get("sequence", -1),
            host_timestamp_ns=payload.get("host_timestamp_ns", -1),
            source=payload.get("source", ""),
            vehicles=tuple(VehicleObservation.from_dict(item) for item in vehicles),
            forwarded_to_airsim=payload.get("forwarded_to_airsim"),
            message_type=payload.get("message_type", ""),
            schema_version=payload.get("schema_version", ""),
        )

    @classmethod
    def from_json_line(cls, encoded: bytes) -> "ShadowFrame":
        if len(encoded) > MAX_FRAME_BYTES:
            raise ProtocolError("encoded frame exceeds MAX_FRAME_BYTES")
        try:
            payload = json.loads(encoded.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError("invalid UTF-8 JSON frame") from exc
        if not isinstance(payload, Mapping):
            raise ProtocolError("frame must be a JSON object")
        return cls.from_dict(payload)


def iter_socket_frames(connection: socket.socket) -> Iterator[ShadowFrame]:
    """Parse bounded NDJSON frames without unbounded ``readline`` buffering."""
    buffer = bytearray()
    while True:
        chunk = connection.recv(65536)
        if not chunk:
            if buffer:
                raise ProtocolError("socket closed with a partial frame")
            return
        buffer.extend(chunk)
        if len(buffer) > MAX_FRAME_BYTES and b"\n" not in buffer:
            raise ProtocolError("incoming frame exceeds MAX_FRAME_BYTES")
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                break
            encoded = bytes(buffer[: newline + 1])
            del buffer[: newline + 1]
            if encoded.strip():
                yield ShadowFrame.from_json_line(encoded)
