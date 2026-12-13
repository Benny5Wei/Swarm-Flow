"""Episode-level metrics with safety as a hard gate.

The evaluator intentionally consumes plain logged samples rather than AirSim or
ROS objects. This keeps results auditable and makes it possible to replay the
same episode independent of the original planner process.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

Vec3 = Tuple[float, float, float]


def norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(float(value) * float(value) for value in vector))


def distance(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    return norm([float(a) - float(b) for a, b in zip(lhs, rhs)])


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    location = (len(ordered) - 1) * q
    lower, upper = math.floor(location), math.ceil(location)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (location - lower)


def signed_distance_to_aabb(point: Sequence[float], center: Sequence[float], size: Sequence[float]) -> float:
    """Signed distance to an axis-aligned box: positive outside, negative inside."""
    q = [abs(float(p) - float(c)) - float(s) / 2.0 for p, c, s in zip(point, center, size)]
    outside = norm([max(value, 0.0) for value in q])
    inside = min(max(q), 0.0)
    return outside + inside


def obstacle_clearance(point: Sequence[float], obstacles: Sequence[Mapping[str, Any]], body_radius_m: float) -> float:
    """Return body-envelope clearance for configured axis-aligned box obstacles."""
    if not obstacles:
        return math.inf
    clearances: List[float] = []
    for obstacle in obstacles:
        if obstacle.get("type", "aabb") != "aabb":
            raise ValueError(f"Unsupported obstacle type: {obstacle.get('type')}")
        clearances.append(
            signed_distance_to_aabb(point, obstacle["center_ned_m"], obstacle["size_m"]) - body_radius_m
        )
    return min(clearances)


def _derivative(samples: Sequence[Tuple[float, Sequence[float]]]) -> List[Tuple[float, Vec3]]:
    derived: List[Tuple[float, Vec3]] = []
    for (t0, v0), (t1, v1) in zip(samples, samples[1:]):
        dt = float(t1) - float(t0)
        if dt <= 1e-9:
            continue
        derived.append((t1, tuple((float(b) - float(a)) / dt for a, b in zip(v0, v1))))
    return derived


class EpisodeEvaluator:
    """Evaluate one fully logged episode under a fixed config contract."""

    def __init__(self, config: Mapping[str, Any]):
        self.config = config
        self.names = list(config["vehicles"]["names"])
        self.safety = config["safety"]
        self.body_radius = float(config["vehicles"]["body_radius_m"])
        self.obstacles = list(config["scenario"].get("obstacles", []))
        self.slots = config["scenario"]["formation"]["slots_ned_m"]

    def evaluate(self, samples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not samples:
            return {"success": False, "failure_reasons": ["no_telemetry_samples"]}

        pairwise_distances: List[float] = []
        obstacle_clearances: List[float] = []
        formation_errors: List[float] = []
        collision_events: List[Dict[str, Any]] = []
        speed_values: List[float] = []
        vehicle_velocities: Dict[str, List[Tuple[float, Sequence[float]]]] = {name: [] for name in self.names}

        for sample in samples:
            t = float(sample["t_wall_s"])
            vehicles = sample["vehicles"]
            for name in self.names:
                state = vehicles[name]
                position = state["position_ned_m"]
                velocity = state["velocity_ned_mps"]
                speed_values.append(norm(velocity))
                vehicle_velocities[name].append((t, velocity))
                clearance = obstacle_clearance(position, self.obstacles, self.body_radius)
                obstacle_clearances.append(clearance)
                if state.get("collision", False):
                    collision_events.append({"t_wall_s": t, "vehicle": name})

            for index, lhs in enumerate(self.names):
                for rhs in self.names[index + 1 :]:
                    pairwise_distances.append(
                        distance(vehicles[lhs]["position_ned_m"], vehicles[rhs]["position_ned_m"])
                    )

            squared_errors = [
                distance(vehicles[name]["position_ned_m"], self.slots[name]) ** 2 for name in self.names
            ]
            formation_errors.append(math.sqrt(sum(squared_errors) / len(squared_errors)))

        accelerations: List[float] = []
        jerks: List[float] = []
        for velocity_history in vehicle_velocities.values():
            acceleration_history = _derivative(velocity_history)
            accelerations.extend(norm(accel) for _, accel in acceleration_history)
            jerks.extend(norm(jerk) for _, jerk in _derivative(acceleration_history))

        final = samples[-1]["vehicles"]
        goal_errors = {name: distance(final[name]["position_ned_m"], self.slots[name]) for name in self.names}
        goal_reached = all(error <= float(self.safety["goal_tolerance_m"]) for error in goal_errors.values())
        inter_uav_safe = bool(pairwise_distances) and min(pairwise_distances) > float(self.safety["inter_uav_safe_distance_m"])
        obstacle_safe = not collision_events and min(obstacle_clearances, default=math.inf) >= float(self.safety["obstacle_clearance_m"])
        formation_ok = percentile(formation_errors, 0.95) is not None and percentile(formation_errors, 0.95) <= float(
            self.safety["formation_rmse_tolerance_m"]
        )
        dynamics_ok = (
            max(speed_values, default=0.0) <= float(self.safety["max_speed_mps"])
            and max(accelerations, default=0.0) <= float(self.safety["max_accel_mps2"])
            and max(jerks, default=0.0) <= float(self.safety["max_jerk_mps3"])
        )

        reasons: List[str] = []
        if not goal_reached:
            reasons.append("goal_not_reached")
        if collision_events:
            reasons.append("collision_detected")
        if not inter_uav_safe:
            reasons.append("inter_uav_separation_violation")
        if not obstacle_safe:
            reasons.append("obstacle_clearance_violation")
        if not formation_ok:
            reasons.append("formation_error_violation")
        if not dynamics_ok:
            reasons.append("dynamics_limit_violation")

        return {
            "success": not reasons,
            "failure_reasons": reasons,
            "num_samples": len(samples),
            "goal_reached": goal_reached,
            "goal_error_m": goal_errors,
            "collision_events": collision_events,
            "inter_uav_safe": inter_uav_safe,
            "min_pairwise_distance_m": min(pairwise_distances, default=None),
            "p05_pairwise_distance_m": percentile(pairwise_distances, 0.05),
            "obstacle_safe": obstacle_safe,
            "min_obstacle_clearance_m": min(obstacle_clearances, default=None),
            "formation_ok": formation_ok,
            "formation_rmse_mean_m": statistics.fmean(formation_errors) if formation_errors else None,
            "formation_rmse_p95_m": percentile(formation_errors, 0.95),
            "formation_rmse_max_m": max(formation_errors, default=None),
            "dynamics_ok": dynamics_ok,
            "speed_max_mps": max(speed_values, default=None),
            "acceleration_max_mps2": max(accelerations, default=None),
            "jerk_max_mps3": max(jerks, default=None),
        }
