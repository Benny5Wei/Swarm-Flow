"""Thin live AirSim actuator with actual-state safety checks.

Only this module imports Cosys-AirSim.  Callers must hold ``ControlLease`` and
must use the isolated endpoint.  Every transmitted command is recorded.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Dict, Mapping, Optional, Sequence, Tuple

from .command_limiter import (
    LiveSafetyLimits,
    VelocityCommand,
    limit_velocity_command,
    require_peer_separation,
    require_world_position_safe,
)
from .emergency_stop import emergency_hover

Vec3 = Tuple[float, float, float]


def _vector(value) -> Vec3:
    result = (float(value.x_val), float(value.y_val), float(value.z_val))
    if not all(math.isfinite(component) for component in result):
        raise RuntimeError("AirSim returned a non-finite vector")
    return result


def _add(left: Sequence[float], right: Sequence[float]) -> Vec3:
    return tuple(float(a) + float(b) for a, b in zip(left, right))  # type: ignore[return-value]


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))


@dataclass(frozen=True)
class VehicleSnapshot:
    vehicle: str
    timestamp: int
    position_local_ned_m: Vec3
    position_world_ned_m: Vec3
    velocity_local_ned_mps: Vec3
    collision: bool
    collision_object: str
    landed_state: int
    horizontal_lidar_clearance_m: float
    lidar_point_count: int

    def to_dict(self):
        return asdict(self)


class AirSimActuator:
    def __init__(
        self,
        client,
        vehicle_origins_world_ned_m: Mapping[str, Sequence[float]],
        lidar_name: str,
        limits: LiveSafetyLimits,
        recorder,
    ) -> None:
        self.client = client
        self.origins = {name: tuple(float(v) for v in origin) for name, origin in vehicle_origins_world_ned_m.items()}
        self.lidar_name = lidar_name
        self.limits = limits
        self.recorder = recorder
        self.controlled = []
        self.previous_velocity: Dict[str, Vec3] = {}

    def snapshot(self, vehicle: str) -> VehicleSnapshot:
        state = self.client.getMultirotorState(vehicle_name=vehicle)
        collision = self.client.simGetCollisionInfo(vehicle_name=vehicle)
        lidar = self.client.getLidarData(lidar_name=self.lidar_name, vehicle_name=vehicle)
        local = _vector(state.kinematics_estimated.position)
        velocity = _vector(state.kinematics_estimated.linear_velocity)
        points = tuple(float(value) for value in lidar.point_cloud)
        horizontal = []
        for offset in range(0, len(points) - 2, 3):
            x, y, z = points[offset : offset + 3]
            if not all(math.isfinite(v) for v in (x, y, z)):
                continue
            # Ignore floor/ceiling returns and inspect a rotor/body-height band.
            if abs(z) <= 0.45:
                distance = math.hypot(x, y)
                if distance > 1e-3:
                    horizontal.append(distance)
        snapshot = VehicleSnapshot(
            vehicle=vehicle,
            timestamp=int(state.timestamp),
            position_local_ned_m=local,
            position_world_ned_m=_add(local, self.origins[vehicle]),
            velocity_local_ned_mps=velocity,
            collision=bool(collision.has_collided),
            collision_object=str(collision.object_name),
            landed_state=int(state.landed_state),
            horizontal_lidar_clearance_m=min(horizontal) if horizontal else math.inf,
            lidar_point_count=len(points) // 3,
        )
        self.recorder.record("actual_state", snapshot.to_dict())
        return snapshot

    def snapshots(self, vehicles: Sequence[str]) -> Dict[str, VehicleSnapshot]:
        return {vehicle: self.snapshot(vehicle) for vehicle in vehicles}

    def acquire_vehicle(self, vehicle: str) -> None:
        if vehicle not in self.origins:
            raise ValueError("unknown vehicle %s" % vehicle)
        self.client.enableApiControl(True, vehicle_name=vehicle)
        if not self.client.isApiControlEnabled(vehicle_name=vehicle):
            raise RuntimeError("AirSim API control was not enabled for %s" % vehicle)
        self.client.armDisarm(True, vehicle_name=vehicle)
        self.controlled.append(vehicle)
        self.recorder.record("vehicle_control_acquired", {"vehicle": vehicle})

    def takeoff(self, vehicle: str, timeout_s: float = 20.0) -> VehicleSnapshot:
        self.recorder.record("takeoff_requested", {"vehicle": vehicle, "timeout_s": timeout_s})
        self.client.takeoffAsync(timeout_sec=timeout_s, vehicle_name=vehicle).join()
        snapshot = self.snapshot(vehicle)
        self.recorder.record("takeoff_completed", snapshot.to_dict())
        return snapshot

    def move_to_altitude(self, vehicle: str, altitude_m: float, velocity_mps: float = 0.35) -> VehicleSnapshot:
        if not self.limits.min_altitude_m <= altitude_m <= self.limits.max_altitude_m:
            raise ValueError("requested altitude outside limits")
        current = self.snapshot(vehicle)
        target_z_local = -float(altitude_m) - self.origins[vehicle][2]
        self.recorder.record("altitude_move_requested", {
            "vehicle": vehicle, "target_altitude_m": altitude_m, "target_local_ned_z_m": target_z_local,
        })
        self.client.moveToPositionAsync(
            current.position_local_ned_m[0], current.position_local_ned_m[1], target_z_local,
            min(float(velocity_mps), self.limits.max_speed_mps), timeout_sec=15,
            vehicle_name=vehicle,
        ).join()
        result = self.snapshot(vehicle)
        require_world_position_safe(result.position_world_ned_m, self.limits)
        return result

    def validate_snapshot(self, snapshot: VehicleSnapshot, peers: Mapping[str, Sequence[float]]) -> float:
        require_world_position_safe(snapshot.position_world_ned_m, self.limits)
        minimum_peer_distance = require_peer_separation(snapshot.position_world_ned_m, peers, self.limits)
        if snapshot.collision:
            raise RuntimeError("collision reported for %s with %s" % (snapshot.vehicle, snapshot.collision_object))
        if snapshot.horizontal_lidar_clearance_m < self.limits.min_horizontal_lidar_clearance_m:
            raise RuntimeError("LiDAR clearance %.3fm below %.3fm for %s" % (
                snapshot.horizontal_lidar_clearance_m,
                self.limits.min_horizontal_lidar_clearance_m,
                snapshot.vehicle,
            ))
        return minimum_peer_distance

    def send_velocity(
        self,
        vehicle: str,
        requested: VelocityCommand,
        duration_s: float,
        peers_world_ned_m: Mapping[str, Sequence[float]],
        target_world_ned_m: Optional[Sequence[float]] = None,
    ) -> VehicleSnapshot:
        if not 0 < duration_s <= 0.5:
            raise ValueError("live command duration must be in (0, 0.5] seconds")
        before = self.snapshot(vehicle)
        minimum_peer_distance = self.validate_snapshot(before, peers_world_ned_m)
        tracking_error = None
        if target_world_ned_m is not None:
            tracking_error = _distance(before.position_world_ned_m, target_world_ned_m)
            if tracking_error > self.limits.max_tracking_error_m:
                raise RuntimeError("tracking error %.3fm exceeds %.3fm" % (
                    tracking_error, self.limits.max_tracking_error_m))
        limited = limit_velocity_command(
            requested,
            self.previous_velocity.get(vehicle),
            self.limits,
            duration_s,
        )
        command = limited.command
        payload = {
            "vehicle": vehicle,
            "requested": requested.to_dict(),
            "approved": limited.to_dict(),
            "duration_s": duration_s,
            "minimum_peer_distance_m": minimum_peer_distance if math.isfinite(minimum_peer_distance) else None,
            "tracking_error_m": tracking_error,
            "forwarded_to_airsim": True,
        }
        self.recorder.record("supervisor_approved_command", payload)
        self.client.moveByVelocityAsync(
            *command.velocity_local_ned_mps,
            duration_s,
            yaw_mode=__import__("cosysairsim").YawMode(True, command.yaw_rate_deg_s),
            vehicle_name=vehicle,
        )
        self.previous_velocity[vehicle] = command.velocity_local_ned_mps
        self.recorder.record("airsim_command_sent", payload)
        time.sleep(duration_s)
        return self.snapshot(vehicle)

    def send_velocity_group(
        self,
        requested_by_vehicle: Mapping[str, VelocityCommand],
        duration_s: float,
        target_world_ned_m_by_vehicle: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> Dict[str, VehicleSnapshot]:
        """Atomically supervise and dispatch one short command per vehicle."""
        if not 0 < duration_s <= 0.5:
            raise ValueError("live command duration must be in (0, 0.5] seconds")
        vehicles = tuple(requested_by_vehicle)
        if len(vehicles) < 2:
            raise ValueError("group command requires at least two vehicles")
        before = self.snapshots(vehicles)
        minimum_actual = math.inf
        for index, left in enumerate(vehicles):
            peers = {right: before[right].position_world_ned_m for right in vehicles if right != left}
            minimum_actual = min(minimum_actual, self.validate_snapshot(before[left], peers))
        limited_by_vehicle = {}
        predicted = {}
        for vehicle in vehicles:
            limited = limit_velocity_command(
                requested_by_vehicle[vehicle], self.previous_velocity.get(vehicle), self.limits, duration_s
            )
            limited_by_vehicle[vehicle] = limited
            predicted[vehicle] = tuple(
                before[vehicle].position_world_ned_m[i] + limited.command.velocity_local_ned_mps[i] * duration_s
                for i in range(3)
            )
        minimum_predicted = min(
            _distance(predicted[left], predicted[right])
            for i, left in enumerate(vehicles) for right in vehicles[i + 1 :]
        )
        if minimum_predicted < self.limits.min_inter_uav_separation_m:
            raise RuntimeError("predicted inter-UAV separation %.3fm below %.3fm" % (
                minimum_predicted, self.limits.min_inter_uav_separation_m))
        payload = {
            "vehicles": list(vehicles),
            "duration_s": duration_s,
            "minimum_actual_inter_uav_separation_m": minimum_actual,
            "minimum_predicted_inter_uav_separation_m": minimum_predicted,
            "requested": {v: requested_by_vehicle[v].to_dict() for v in vehicles},
            "approved": {v: limited_by_vehicle[v].to_dict() for v in vehicles},
            "targets_world_ned_m": {
                v: list(target_world_ned_m_by_vehicle[v]) for v in vehicles
            } if target_world_ned_m_by_vehicle else None,
            "forwarded_to_airsim": True,
        }
        self.recorder.record("supervisor_approved_group_command", payload)
        cosysairsim = __import__("cosysairsim")
        for vehicle in vehicles:
            command = limited_by_vehicle[vehicle].command
            self.client.moveByVelocityAsync(
                *command.velocity_local_ned_mps, duration_s,
                yaw_mode=cosysairsim.YawMode(True, command.yaw_rate_deg_s),
                vehicle_name=vehicle,
            )
            self.previous_velocity[vehicle] = command.velocity_local_ned_mps
        self.recorder.record("airsim_group_commands_sent", payload)
        time.sleep(duration_s)
        return self.snapshots(vehicles)

    def hover(self, vehicles: Sequence[str]) -> None:
        emergency_hover(self.client, vehicles, self.recorder, reason="requested_hover")
        time.sleep(0.5)

    def cleanup(self, land: bool = True) -> None:
        vehicles = tuple(reversed(self.controlled))
        emergency_hover(self.client, vehicles, self.recorder, reason="cleanup")
        for vehicle in vehicles:
            try:
                if land:
                    self.client.landAsync(timeout_sec=30, vehicle_name=vehicle).join()
                    self.recorder.record("land_completed", {"vehicle": vehicle})
            except Exception as exc:
                self.recorder.record("cleanup_error", {"vehicle": vehicle, "step": "land", "error": repr(exc)})
            try:
                self.client.armDisarm(False, vehicle_name=vehicle)
                self.recorder.record("disarmed", {"vehicle": vehicle})
            except Exception as exc:
                self.recorder.record("cleanup_error", {"vehicle": vehicle, "step": "disarm", "error": repr(exc)})
            try:
                self.client.enableApiControl(False, vehicle_name=vehicle)
                self.recorder.record("api_control_released", {"vehicle": vehicle})
            except Exception as exc:
                self.recorder.record("cleanup_error", {"vehicle": vehicle, "step": "release", "error": repr(exc)})
        self.controlled.clear()
