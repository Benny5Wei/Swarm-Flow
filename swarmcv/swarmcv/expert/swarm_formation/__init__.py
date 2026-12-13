"""Read-only contract for the Swarm-Formation expert adapter.

This package has no AirSim command client by design.  It converts and records
planner inputs/outputs for Gate B/C before any closed-loop integration is even
considered.
"""

from .protocol import AirSimState, PlannerInput, PlannerReference
from .safety import SafetyDecision, SafetyLimits, validate_shadow_reference

__all__ = [
    "AirSimState",
    "PlannerInput",
    "PlannerReference",
    "SafetyDecision",
    "SafetyLimits",
    "validate_shadow_reference",
]
