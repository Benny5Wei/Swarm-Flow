"""Typed, JSON-serializable host/container contract for Swarm-Formation.

The contract is intentionally ROS- and AirSim-client-free: the host owns AirSim
and sends only state/map observations to a local bridge; the planner returns a
reference that is recorded in shadow mode.  Nothing in this module can issue a
flight command.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence, Tuple

from swarmcv.core.frames import enu_to_ned, ned_to_enu, yaw_enu_to_ned, yaw_ned_to_enu

Vec3 = Tuple[float, float, float]
SCHEMA_VERSION = "swarmcv.swarm_formation.v1"
AIRSIM_FRAME = "airsim_world_ned"
PLANNER_FRAME = "world_enu"


class ContractError(ValueError):
    """Raised when a bridge message violates its explicit data contract."""


def _vec3(value: Sequence[float], field: str) -> Vec3:
    if len(value) != 3:
        raise ContractError(f"{field} must contain exactly three values")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ContractError(f"{field} must contain only finite values")
    return result  # type: ignore[return-value]


def _finite(value: float, field: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{field} must be finite")
    return result


def _nonempty(value: str, field: str) -> str:
    result = str(value).strip()
    if not result:
        raise ContractError(f"{field} must not be empty")
    return result


@dataclass(frozen=True)
class AirSimState:
    """One host-observed vehicle state in AirSim world-NED coordinates."""

    vehicle_id: str
    timestamp_s: float
    position_ned_m: Vec3
    velocity_ned_mps: Vec3
    acceleration_ned_mps2: Vec3
    yaw_ned_rad: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "vehicle_id", _nonempty(self.vehicle_id, "vehicle_id"))
        object.__setattr__(self, "timestamp_s", _finite(self.timestamp_s, "timestamp_s"))
        object.__setattr__(self, "position_ned_m", _vec3(self.position_ned_m, "position_ned_m"))
        object.__setattr__(self, "velocity_ned_mps", _vec3(self.velocity_ned_mps, "velocity_ned_mps"))
        object.__setattr__(self, "acceleration_ned_mps2", _vec3(self.acceleration_ned_mps2, "acceleration_ned_mps2"))
        object.__setattr__(self, "yaw_ned_rad", _finite(self.yaw_ned_rad, "yaw_ned_rad"))


@dataclass(frozen=True)
class PlannerInput:
    """A read-only planner request expressed in ROS/world-ENU coordinates."""

    sample_id: str
    vehicle_id: str
    input_timestamp_s: float
    map_version: str
    position_enu_m: Vec3
    velocity_enu_mps: Vec3
    acceleration_enu_mps2: Vec3
    yaw_enu_rad: float
    formation_slot_enu_m: Vec3
    goal_enu_m: Vec3
    planner_frame_id: str = PLANNER_FRAME
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", _nonempty(self.sample_id, "sample_id"))
        object.__setattr__(self, "vehicle_id", _nonempty(self.vehicle_id, "vehicle_id"))
        object.__setattr__(self, "input_timestamp_s", _finite(self.input_timestamp_s, "input_timestamp_s"))
        object.__setattr__(self, "map_version", _nonempty(self.map_version, "map_version"))
        if self.planner_frame_id != PLANNER_FRAME:
            raise ContractError(f"planner_frame_id must be {PLANNER_FRAME!r}")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported schema_version: {self.schema_version!r}")
        for field in (
            "position_enu_m",
            "velocity_enu_mps",
            "acceleration_enu_mps2",
            "formation_slot_enu_m",
            "goal_enu_m",
        ):
            object.__setattr__(self, field, _vec3(getattr(self, field), field))
        object.__setattr__(self, "yaw_enu_rad", _finite(self.yaw_enu_rad, "yaw_enu_rad"))

    @classmethod
    def from_airsim(
        cls,
        *,
        sample_id: str,
        state: AirSimState,
        map_version: str,
        formation_slot_ned_m: Sequence[float],
        goal_ned_m: Sequence[float],
    ) -> "PlannerInput":
        """Build a planner request using the sole canonical NED→ENU transform."""
        return cls(
            sample_id=sample_id,
            vehicle_id=state.vehicle_id,
            input_timestamp_s=state.timestamp_s,
            map_version=map_version,
            position_enu_m=ned_to_enu(state.position_ned_m),
            velocity_enu_mps=ned_to_enu(state.velocity_ned_mps),
            acceleration_enu_mps2=ned_to_enu(state.acceleration_ned_mps2),
            yaw_enu_rad=yaw_ned_to_enu(state.yaw_ned_rad),
            formation_slot_enu_m=ned_to_enu(_vec3(formation_slot_ned_m, "formation_slot_ned_m")),
            goal_enu_m=ned_to_enu(_vec3(goal_ned_m, "goal_ned_m")),
        )


@dataclass(frozen=True)
class PlannerReference:
    """One parsed ``quadrotor_msgs/PositionCommand`` shadow-mode output.

    The reference preserves both source ENU and host NED values, which makes
    frame conversion auditable in every logged record.
    """

    sample_id: str
    vehicle_id: str
    input_timestamp_s: float
    output_timestamp_s: float
    valid_until_s: float
    position_enu_m: Vec3
    velocity_enu_mps: Vec3
    acceleration_enu_mps2: Vec3
    yaw_enu_rad: float
    position_ned_m: Vec3
    velocity_ned_mps: Vec3
    acceleration_ned_mps2: Vec3
    yaw_ned_rad: float
    trajectory_id: int
    trajectory_flag: int
    planner_frame_id: str = PLANNER_FRAME
    host_frame_id: str = AIRSIM_FRAME
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", _nonempty(self.sample_id, "sample_id"))
        object.__setattr__(self, "vehicle_id", _nonempty(self.vehicle_id, "vehicle_id"))
        for field in ("input_timestamp_s", "output_timestamp_s", "valid_until_s", "yaw_enu_rad", "yaw_ned_rad"):
            object.__setattr__(self, field, _finite(getattr(self, field), field))
        if self.output_timestamp_s < self.input_timestamp_s:
            raise ContractError("output_timestamp_s precedes input_timestamp_s")
        if self.valid_until_s < self.output_timestamp_s:
            raise ContractError("valid_until_s precedes output_timestamp_s")
        if self.planner_frame_id != PLANNER_FRAME or self.host_frame_id != AIRSIM_FRAME:
            raise ContractError("unexpected reference frame")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported schema_version: {self.schema_version!r}")
        for field in (
            "position_enu_m", "velocity_enu_mps", "acceleration_enu_mps2",
            "position_ned_m", "velocity_ned_mps", "acceleration_ned_mps2",
        ):
            object.__setattr__(self, field, _vec3(getattr(self, field), field))
        expected = (
            ("position_ned_m", enu_to_ned(self.position_enu_m)),
            ("velocity_ned_mps", enu_to_ned(self.velocity_enu_mps)),
            ("acceleration_ned_mps2", enu_to_ned(self.acceleration_enu_mps2)),
        )
        for field, converted in expected:
            if any(abs(actual - wanted) > 1e-8 for actual, wanted in zip(getattr(self, field), converted)):
                raise ContractError(f"{field} is inconsistent with ENU source values")
        expected_yaw = yaw_enu_to_ned(self.yaw_enu_rad)
        if abs(math.sin(self.yaw_ned_rad) - math.sin(expected_yaw)) > 1e-8 or abs(math.cos(self.yaw_ned_rad) - math.cos(expected_yaw)) > 1e-8:
            raise ContractError("yaw_ned_rad is inconsistent with yaw_enu_rad")

    @property
    def planner_latency_s(self) -> float:
        return self.output_timestamp_s - self.input_timestamp_s

    @classmethod
    def from_position_command(
        cls,
        *,
        sample_id: str,
        vehicle_id: str,
        input_timestamp_s: float,
        output_timestamp_s: float,
        valid_until_s: float,
        position_enu_m: Sequence[float],
        velocity_enu_mps: Sequence[float],
        acceleration_enu_mps2: Sequence[float],
        yaw_enu_rad: float,
        trajectory_id: int,
        trajectory_flag: int,
    ) -> "PlannerReference":
        """Convert one ROS PositionCommand payload into the host-visible record."""
        position = _vec3(position_enu_m, "position_enu_m")
        velocity = _vec3(velocity_enu_mps, "velocity_enu_mps")
        acceleration = _vec3(acceleration_enu_mps2, "acceleration_enu_mps2")
        yaw = _finite(yaw_enu_rad, "yaw_enu_rad")
        return cls(
            sample_id=sample_id,
            vehicle_id=vehicle_id,
            input_timestamp_s=input_timestamp_s,
            output_timestamp_s=output_timestamp_s,
            valid_until_s=valid_until_s,
            position_enu_m=position,
            velocity_enu_mps=velocity,
            acceleration_enu_mps2=acceleration,
            yaw_enu_rad=yaw,
            position_ned_m=enu_to_ned(position),
            velocity_ned_mps=enu_to_ned(velocity),
            acceleration_ned_mps2=enu_to_ned(acceleration),
            yaw_ned_rad=yaw_enu_to_ned(yaw),
            trajectory_id=int(trajectory_id),
            trajectory_flag=int(trajectory_flag),
        )

    def to_dict(self) -> Mapping[str, Any]:
        return asdict(self)


def record_to_dict(record: AirSimState | PlannerInput | PlannerReference) -> Mapping[str, Any]:
    """Return a JSON-ready record without requiring a ROS/AirSim dependency."""
    return asdict(record)
