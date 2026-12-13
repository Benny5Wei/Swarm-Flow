"""Pure fail-closed limits for commands sent to AirSim."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]


def _vec3(value: Sequence[float], name: str) -> Vec3:
    if len(value) != 3:
        raise ValueError("%s must have three components" % name)
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError("%s must be finite" % name)
    return result  # type: ignore[return-value]


def _norm(value: Sequence[float]) -> float:
    return math.sqrt(sum(float(component) ** 2 for component in value))


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return _norm(tuple(float(a) - float(b) for a, b in zip(left, right)))


def _clamp_norm(value: Vec3, maximum: float) -> Vec3:
    norm = _norm(value)
    if norm <= maximum:
        return value
    scale = maximum / norm
    return tuple(component * scale for component in value)  # type: ignore[return-value]


@dataclass(frozen=True)
class LiveSafetyLimits:
    max_speed_mps: float = 0.5
    max_acceleration_mps2: float = 0.75
    max_yaw_rate_deg_s: float = 20.0
    min_altitude_m: float = 0.7
    max_altitude_m: float = 3.0
    min_horizontal_lidar_clearance_m: float = 0.45
    min_inter_uav_separation_m: float = 1.5
    max_tracking_error_m: float = 0.75
    command_period_s: float = 0.10
    world_ned_min_m: Vec3 = (-20.0, -20.0, -3.0)
    world_ned_max_m: Vec3 = (20.0, 25.0, -0.7)

    def __post_init__(self) -> None:
        positives = (
            self.max_speed_mps,
            self.max_acceleration_mps2,
            self.max_yaw_rate_deg_s,
            self.min_altitude_m,
            self.max_altitude_m,
            self.min_horizontal_lidar_clearance_m,
            self.min_inter_uav_separation_m,
            self.max_tracking_error_m,
            self.command_period_s,
        )
        if not all(math.isfinite(v) and v > 0 for v in positives):
            raise ValueError("live limits must be positive and finite")
        if self.min_altitude_m >= self.max_altitude_m:
            raise ValueError("minimum altitude must be below maximum altitude")
        low = _vec3(self.world_ned_min_m, "world_ned_min_m")
        high = _vec3(self.world_ned_max_m, "world_ned_max_m")
        if any(a >= b for a, b in zip(low, high)):
            raise ValueError("invalid world NED geofence")


@dataclass(frozen=True)
class VelocityCommand:
    velocity_local_ned_mps: Vec3
    yaw_rate_deg_s: float = 0.0

    def __post_init__(self) -> None:
        _vec3(self.velocity_local_ned_mps, "velocity_local_ned_mps")
        if not math.isfinite(float(self.yaw_rate_deg_s)):
            raise ValueError("yaw rate must be finite")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class LimitedCommand:
    command: VelocityCommand
    speed_limited: bool
    acceleration_limited: bool
    yaw_rate_limited: bool

    def to_dict(self):
        return asdict(self)


def require_world_position_safe(position_world_ned_m: Sequence[float], limits: LiveSafetyLimits) -> Vec3:
    position = _vec3(position_world_ned_m, "position_world_ned_m")
    if not all(low <= value <= high for value, low, high in zip(position, limits.world_ned_min_m, limits.world_ned_max_m)):
        raise RuntimeError("vehicle is outside live world-NED geofence: %r" % (position,))
    altitude = -position[2]
    if not limits.min_altitude_m <= altitude <= limits.max_altitude_m:
        raise RuntimeError("vehicle altitude %.3fm violates [%.3f, %.3f]m" % (
            altitude, limits.min_altitude_m, limits.max_altitude_m))
    return position


def require_peer_separation(
    position_world_ned_m: Sequence[float],
    peers_world_ned_m: Mapping[str, Sequence[float]],
    limits: LiveSafetyLimits,
) -> float:
    position = _vec3(position_world_ned_m, "position_world_ned_m")
    distances = [_distance(position, _vec3(peer, "peer_position")) for peer in peers_world_ned_m.values()]
    minimum = min(distances) if distances else math.inf
    if minimum < limits.min_inter_uav_separation_m:
        raise RuntimeError("inter-UAV separation %.3fm is below %.3fm" % (
            minimum, limits.min_inter_uav_separation_m))
    return minimum


def limit_velocity_command(
    requested: VelocityCommand,
    previous_velocity_local_ned_mps: Optional[Sequence[float]],
    limits: LiveSafetyLimits,
    dt_s: Optional[float] = None,
) -> LimitedCommand:
    dt = limits.command_period_s if dt_s is None else float(dt_s)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt_s must be positive and finite")
    requested_velocity = _vec3(requested.velocity_local_ned_mps, "velocity")
    speed_limited_velocity = _clamp_norm(requested_velocity, limits.max_speed_mps)
    speed_limited = speed_limited_velocity != requested_velocity
    acceleration_limited = False
    velocity = speed_limited_velocity
    if previous_velocity_local_ned_mps is not None:
        previous = _vec3(previous_velocity_local_ned_mps, "previous_velocity")
        delta = tuple(a - b for a, b in zip(velocity, previous))
        bounded_delta = _clamp_norm(delta, limits.max_acceleration_mps2 * dt)
        acceleration_limited = bounded_delta != delta
        velocity = tuple(a + b for a, b in zip(previous, bounded_delta))  # type: ignore[assignment]
    yaw = max(-limits.max_yaw_rate_deg_s, min(limits.max_yaw_rate_deg_s, float(requested.yaw_rate_deg_s)))
    return LimitedCommand(
        command=VelocityCommand(velocity, yaw),
        speed_limited=speed_limited,
        acceleration_limited=acceleration_limited,
        yaw_rate_limited=yaw != float(requested.yaw_rate_deg_s),
    )
