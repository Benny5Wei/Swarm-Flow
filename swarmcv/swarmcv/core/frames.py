"""Explicit coordinate-frame conversion utilities.

AirSim reports world positions in NED (north, east, down). Legacy ROS planners
usually use ENU (east, north, up). Keep all conversions here and unit-test them;
do not scatter sign changes across bridge code.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

Vec3 = Tuple[float, float, float]


def ned_to_enu(vector: Sequence[float]) -> Vec3:
    """Convert a position, velocity, or acceleration from NED to ENU."""
    x_n, y_e, z_d = (float(vector[0]), float(vector[1]), float(vector[2]))
    return (y_e, x_n, -z_d)


def enu_to_ned(vector: Sequence[float]) -> Vec3:
    """Convert a position, velocity, or acceleration from ENU to NED."""
    x_e, y_n, z_u = (float(vector[0]), float(vector[1]), float(vector[2]))
    return (y_n, x_e, -z_u)


def wrap_angle_rad(angle: float) -> float:
    """Wrap radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_ned_to_enu(yaw_ned_rad: float) -> float:
    """Convert heading using NED x=north and ENU x=east conventions."""
    return wrap_angle_rad(math.pi / 2.0 - float(yaw_ned_rad))


def yaw_enu_to_ned(yaw_enu_rad: float) -> float:
    """Inverse of :func:`yaw_ned_to_enu`."""
    return wrap_angle_rad(math.pi / 2.0 - float(yaw_enu_rad))
