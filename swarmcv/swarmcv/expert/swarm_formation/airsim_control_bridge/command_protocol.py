"""Non-deliverable Gate-D0 command and actuation-intent data contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Mapping, Tuple

from .coordinate_transform import enu_to_ned, finite_vec3, yaw_enu_to_ned

Vec3 = Tuple[float, float, float]
COMMAND_RECORD_TYPE = "raw_ros_position_command_enu"
INTENT_SCHEMA_VERSION = "swarmcv.airsim_control_intent.audit.v1"
DELIVERY_MODE = "audit_only"


class CommandProtocolError(ValueError):
    """Raised when a recorded PositionCommand violates the Gate-D0 contract."""


def _finite(value: Any, field: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise CommandProtocolError("%s must be finite" % field)
    return result


@dataclass(frozen=True)
class PlannerCommand:
    vehicle_id: str
    header_stamp_s: float
    received_ros_time_s: float
    position_enu_m: Vec3
    velocity_enu_mps: Vec3
    acceleration_enu_mps2: Vec3
    yaw_enu_rad: float
    trajectory_id: int
    trajectory_flag: int

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> "PlannerCommand":
        if row.get("record_type") != COMMAND_RECORD_TYPE:
            raise CommandProtocolError("unexpected record_type")
        if row.get("finite") is not True:
            raise CommandProtocolError("finite flag must be true")
        if row.get("frame_id") != "world":
            raise CommandProtocolError("frame_id must be world")
        vehicle_id = str(row.get("vehicle_id", "")).strip()
        if not vehicle_id:
            raise CommandProtocolError("vehicle_id must not be empty")
        try:
            return cls(
                vehicle_id=vehicle_id,
                header_stamp_s=_finite(row.get("header_stamp_s"), "header_stamp_s"),
                received_ros_time_s=_finite(row.get("received_ros_time_s"), "received_ros_time_s"),
                position_enu_m=finite_vec3(row.get("position_enu_m"), "position_enu_m"),
                velocity_enu_mps=finite_vec3(row.get("velocity_enu_mps"), "velocity_enu_mps"),
                acceleration_enu_mps2=finite_vec3(row.get("acceleration_enu_mps2"), "acceleration_enu_mps2"),
                yaw_enu_rad=_finite(row.get("yaw_enu_rad"), "yaw_enu_rad"),
                trajectory_id=int(row.get("trajectory_id")),
                trajectory_flag=int(row.get("trajectory_flag")),
            )
        except (TypeError, ValueError) as exc:
            if isinstance(exc, CommandProtocolError):
                raise
            raise CommandProtocolError(str(exc)) from exc

    def to_audit_intent(self) -> "ActuationIntent":
        return ActuationIntent(
            schema_version=INTENT_SCHEMA_VERSION,
            delivery_mode=DELIVERY_MODE,
            forwarded_to_airsim=False,
            vehicle_id=self.vehicle_id,
            source_header_stamp_s=self.header_stamp_s,
            position_ned_m=enu_to_ned(self.position_enu_m),
            velocity_ned_mps=enu_to_ned(self.velocity_enu_mps),
            acceleration_ned_mps2=enu_to_ned(self.acceleration_enu_mps2),
            yaw_ned_rad=yaw_enu_to_ned(self.yaw_enu_rad),
            trajectory_id=self.trajectory_id,
            trajectory_flag=self.trajectory_flag,
        )


@dataclass(frozen=True)
class ActuationIntent:
    schema_version: str
    delivery_mode: str
    forwarded_to_airsim: bool
    vehicle_id: str
    source_header_stamp_s: float
    position_ned_m: Vec3
    velocity_ned_mps: Vec3
    acceleration_ned_mps2: Vec3
    yaw_ned_rad: float
    trajectory_id: int
    trajectory_flag: int

    def __post_init__(self) -> None:
        if self.schema_version != INTENT_SCHEMA_VERSION:
            raise CommandProtocolError("unexpected intent schema")
        if self.delivery_mode != DELIVERY_MODE:
            raise CommandProtocolError("Gate-D0 permits audit_only delivery mode only")
        if self.forwarded_to_airsim is not False:
            raise CommandProtocolError("Gate-D0 intent must never be marked as forwarded")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
