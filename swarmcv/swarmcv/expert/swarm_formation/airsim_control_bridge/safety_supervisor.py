"""Fail-closed Gate-D0 safety supervisor for recorded planner commands.

The supervisor has no AirSim/ROS dependency.  A positive decision is named
``WOULD_ACCEPT`` because Gate-D0 never transmits an actuator command.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .command_protocol import PlannerCommand
from .coordinate_transform import finite_vec3

Vec3 = Tuple[float, float, float]


def _norm(value: Sequence[float]) -> float:
    return math.sqrt(sum(float(component) ** 2 for component in value))


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))


@dataclass(frozen=True)
class SafetyLimits:
    max_command_age_s: float = 0.25
    max_observation_age_s: float = 0.25
    max_speed_mps: float = 3.0
    max_acceleration_mps2: float = 6.0
    max_position_step_m: float = 0.10
    max_velocity_step_mps: float = 0.20
    min_inter_uav_separation_m: float = 1.5
    enu_min_m: Vec3 = (-100.0, -100.0, -0.80)
    enu_max_m: Vec3 = (100.0, 100.0, 30.0)

    def __post_init__(self) -> None:
        positive = (
            self.max_command_age_s,
            self.max_observation_age_s,
            self.max_speed_mps,
            self.max_acceleration_mps2,
            self.max_position_step_m,
            self.max_velocity_step_mps,
            self.min_inter_uav_separation_m,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("all safety limits must be positive and finite")
        finite_vec3(self.enu_min_m, "enu_min_m")
        finite_vec3(self.enu_max_m, "enu_max_m")
        if any(low >= high for low, high in zip(self.enu_min_m, self.enu_max_m)):
            raise ValueError("each ENU minimum must be below its maximum")


@dataclass(frozen=True)
class ObservationState:
    vehicle_id: str
    host_timestamp_s: float
    position_enu_m: Vec3
    collision: bool
    collision_object: str = ""

    @classmethod
    def from_record(cls, row: Mapping[str, Any], host_timestamp_s: float) -> "ObservationState":
        collision = row.get("collision", {})
        if not isinstance(collision, Mapping) or not isinstance(collision.get("has_collided"), bool):
            raise ValueError("observation collision state is invalid")
        timestamp = float(host_timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("host observation timestamp must be finite")
        return cls(
            vehicle_id=str(row.get("vehicle_id", "")),
            host_timestamp_s=timestamp,
            position_enu_m=finite_vec3(row.get("position_enu_m"), "position_enu_m"),
            collision=bool(collision.get("has_collided")),
            collision_object=str(collision.get("object_name", "")),
        )


@dataclass(frozen=True)
class SafetyDecision:
    decision: str
    reasons: Tuple[str, ...]
    checks: Mapping[str, bool]
    metrics: Mapping[str, Any]
    forwarded_to_airsim: bool = False

    def __post_init__(self) -> None:
        if self.decision not in ("WOULD_ACCEPT", "REJECT"):
            raise ValueError("invalid safety decision")
        if self.forwarded_to_airsim is not False:
            raise ValueError("Gate-D0 decisions cannot be forwarded")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SafetySupervisor:
    def __init__(self, limits: Optional[SafetyLimits] = None) -> None:
        self.limits = limits or SafetyLimits()

    def evaluate(
        self,
        command: PlannerCommand,
        observation: Optional[ObservationState],
        peer_positions_enu_m: Mapping[str, Sequence[float]],
        previous_command: Optional[PlannerCommand] = None,
    ) -> SafetyDecision:
        limits = self.limits
        command_age = command.received_ros_time_s - command.header_stamp_s
        observation_age = math.inf if observation is None else command.header_stamp_s - observation.host_timestamp_s
        speed = _norm(command.velocity_enu_mps)
        acceleration = _norm(command.acceleration_enu_mps2)
        within_bounds = all(
            low <= value <= high
            for value, low, high in zip(command.position_enu_m, limits.enu_min_m, limits.enu_max_m)
        )
        peer_distances = {
            str(peer): _distance(command.position_enu_m, finite_vec3(position, "peer_position"))
            for peer, position in peer_positions_enu_m.items()
            if str(peer) != command.vehicle_id
        }
        minimum_peer_distance = min(peer_distances.values()) if peer_distances else math.inf
        position_step = 0.0 if previous_command is None else _distance(
            command.position_enu_m, previous_command.position_enu_m
        )
        velocity_step = 0.0 if previous_command is None else _distance(
            command.velocity_enu_mps, previous_command.velocity_enu_mps
        )
        checks = {
            "command_age_nonnegative": command_age >= -1e-6,
            "command_fresh": command_age <= limits.max_command_age_s,
            "observation_available": observation is not None,
            "observation_age_nonnegative": observation_age >= -1e-6,
            "observation_fresh": observation_age <= limits.max_observation_age_s,
            "collision_free": observation is not None and not observation.collision,
            "position_within_bounds": within_bounds,
            "speed_within_limit": speed <= limits.max_speed_mps,
            "acceleration_within_limit": acceleration <= limits.max_acceleration_mps2,
            "position_step_within_limit": position_step <= limits.max_position_step_m,
            "velocity_step_within_limit": velocity_step <= limits.max_velocity_step_mps,
            "inter_uav_separation": minimum_peer_distance >= limits.min_inter_uav_separation_m,
        }
        reasons = tuple(name for name, passed in checks.items() if not passed)
        return SafetyDecision(
            decision="WOULD_ACCEPT" if not reasons else "REJECT",
            reasons=reasons,
            checks=checks,
            metrics={
                "command_age_s": command_age,
                "observation_age_s": observation_age if math.isfinite(observation_age) else None,
                "speed_mps": speed,
                "acceleration_mps2": acceleration,
                "position_step_m": position_step,
                "velocity_step_mps": velocity_step,
                "minimum_peer_distance_m": minimum_peer_distance if math.isfinite(minimum_peer_distance) else None,
                "peer_distances_m": peer_distances,
                "collision_object": "" if observation is None else observation.collision_object,
            },
            forwarded_to_airsim=False,
        )
