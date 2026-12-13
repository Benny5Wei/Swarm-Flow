"""Auditable ENU/NED transforms shared by Gate-D0 command conversion."""
from __future__ import annotations

import math
from typing import Any, Sequence, Tuple

Vec3 = Tuple[float, float, float]


def finite_vec3(value: Sequence[Any], field: str = "vector") -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("%s must contain exactly three values" % field)
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError("%s must contain only finite values" % field)
    return result  # type: ignore[return-value]


def wrap_angle_rad(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("angle must be finite")
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def enu_to_ned(value: Sequence[Any]) -> Vec3:
    east, north, up = finite_vec3(value, "enu_vector")
    return (north, east, -up)


def ned_to_enu(value: Sequence[Any]) -> Vec3:
    north, east, down = finite_vec3(value, "ned_vector")
    return (east, north, -down)


def yaw_enu_to_ned(value: float) -> float:
    return wrap_angle_rad(math.pi / 2.0 - float(value))


def yaw_ned_to_enu(value: float) -> float:
    return wrap_angle_rad(math.pi / 2.0 - float(value))
