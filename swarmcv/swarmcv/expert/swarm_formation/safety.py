"""Conservative validation for recorded Swarm-Formation shadow outputs.

This is *not* an actuator.  A passed decision only marks a reference suitable
for analysis.  Gate D still requires a separately reviewed command supervisor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence, Tuple

from swarmcv.evaluator.metrics import distance, norm
from .protocol import PlannerReference

Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class SafetyLimits:
    max_output_age_s: float = 0.25
    max_planner_latency_s: float = 0.25
    max_speed_mps: float = 3.0
    max_acceleration_mps2: float = 6.0
    min_inter_uav_separation_m: float = 1.5
    ned_min_m: Vec3 = (-100.0, -100.0, -30.0)
    ned_max_m: Vec3 = (100.0, 100.0, 5.0)

    def __post_init__(self) -> None:
        scalars = (
            self.max_output_age_s,
            self.max_planner_latency_s,
            self.max_speed_mps,
            self.max_acceleration_mps2,
            self.min_inter_uav_separation_m,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in scalars):
            raise ValueError("safety limits must be positive finite values")
        if len(self.ned_min_m) != 3 or len(self.ned_max_m) != 3:
            raise ValueError("NED bounds must be three-dimensional")
        if any(low >= high for low, high in zip(self.ned_min_m, self.ned_max_m)):
            raise ValueError("each NED minimum must be lower than its maximum")


@dataclass(frozen=True)
class SafetyDecision:
    accepted_for_shadow_analysis: bool
    reasons: Tuple[str, ...]


def validate_shadow_reference(
    reference: PlannerReference,
    *,
    now_s: float,
    peer_positions_ned_m: Mapping[str, Sequence[float]],
    limits: SafetyLimits,
) -> SafetyDecision:
    """Check freshness, dynamics, bounds, and current peer separation.

    It never sends/returns an actuator command.  All rejections are intended to
    be logged alongside the raw reference during shadow collection.
    """
    reasons: list[str] = []
    if not math.isfinite(now_s):
        return SafetyDecision(False, ("non_finite_check_time",))
    if now_s - reference.output_timestamp_s > limits.max_output_age_s:
        reasons.append("stale_planner_output")
    if now_s > reference.valid_until_s:
        reasons.append("planner_output_expired")
    if reference.planner_latency_s > limits.max_planner_latency_s:
        reasons.append("planner_latency_exceeded")
    if norm(reference.velocity_ned_mps) > limits.max_speed_mps:
        reasons.append("reference_speed_exceeded")
    if norm(reference.acceleration_ned_mps2) > limits.max_acceleration_mps2:
        reasons.append("reference_acceleration_exceeded")
    if any(value < low or value > high for value, low, high in zip(reference.position_ned_m, limits.ned_min_m, limits.ned_max_m)):
        reasons.append("reference_out_of_bounds")
    for peer_id, position in peer_positions_ned_m.items():
        if peer_id == reference.vehicle_id:
            continue
        try:
            separation = distance(reference.position_ned_m, position)
        except (TypeError, ValueError):
            reasons.append(f"invalid_peer_position:{peer_id}")
            continue
        if separation < limits.min_inter_uav_separation_m:
            reasons.append(f"inter_uav_separation:{peer_id}")
    return SafetyDecision(not reasons, tuple(reasons))
