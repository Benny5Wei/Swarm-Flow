"""Gate-D0 audit-only command conversion and safety supervision.

This package deliberately contains no AirSim client and no actuator sink.  It
can only turn recorded planner commands into non-deliverable audit intents.
"""

from .command_protocol import ActuationIntent, PlannerCommand
from .safety_supervisor import SafetyDecision, SafetyLimits, SafetySupervisor

__all__ = [
    "ActuationIntent",
    "PlannerCommand",
    "SafetyDecision",
    "SafetyLimits",
    "SafetySupervisor",
]
