#!/usr/bin/env python3
"""Gate D1: one isolated-AirSim vehicle, low-speed bounded flight."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import time

import cosysairsim

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarmcv.expert.swarm_formation.airsim_control_bridge.live.airsim_actuator import AirSimActuator
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.command_limiter import LiveSafetyLimits, VelocityCommand
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.control_lease import ControlLease
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.flight_recorder import FlightRecorder


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=41471)
    parser.add_argument("--vehicle", default="ShadowDrone1", choices=("ShadowDrone1",))
    parser.add_argument("--altitude", type=float, default=1.2)
    parser.add_argument("--move-speed", type=float, default=0.25)
    parser.add_argument("--move-seconds", type=float, default=1.2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    limits = LiveSafetyLimits(max_speed_mps=0.5, max_acceleration_mps2=0.75)
    origins = {"ShadowDrone1": (0.0, -3.0, 0.0)}
    stop = {"requested": False}
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.__setitem__("requested", True))
    summary = {
        "gate": "D1",
        "status": "failed",
        "closed_loop": True,
        "endpoint": "127.0.0.1:%d" % args.port,
        "vehicles": [args.vehicle],
        "limits": limits.__dict__,
    }
    with ControlLease(ROOT / ".isolated-airsim-control.lock", "Gate D1 single-vehicle bounded flight"):
        with FlightRecorder(args.output_dir) as recorder:
            client = cosysairsim.MultirotorClient(ip="127.0.0.1", port=args.port, timeout_value=5)
            actuator = AirSimActuator(client, origins, "ShadowLidar", limits, recorder)
            error = None
            positions = []
            try:
                client.confirmConnection()
                recorder.record("connection_confirmed", {"endpoint": summary["endpoint"]})
                before = actuator.snapshot(args.vehicle)
                # Ground contact can remain true for one AirSim tick immediately
                # after the previous landing. Wait for a fresh clear sample rather
                # than bypassing the collision gate.
                for _ in range(20):
                    if not before.collision:
                        break
                    time.sleep(0.1)
                    before = actuator.snapshot(args.vehicle)
                if before.collision:
                    raise RuntimeError("preflight collision flag did not clear")
                actuator.acquire_vehicle(args.vehicle)
                actuator.takeoff(args.vehicle)
                start = actuator.move_to_altitude(args.vehicle, args.altitude)
                positions.append(start.position_world_ned_m)
                actuator.hover([args.vehicle])
                steps = max(1, int(round(args.move_seconds / limits.command_period_s)))
                for _ in range(steps):
                    if stop["requested"]:
                        raise KeyboardInterrupt("signal requested emergency stop")
                    state = actuator.send_velocity(
                        args.vehicle,
                        VelocityCommand((args.move_speed, 0.0, 0.0)),
                        limits.command_period_s,
                        {},
                    )
                    positions.append(state.position_world_ned_m)
                actuator.hover([args.vehicle])
                final = actuator.snapshot(args.vehicle)
                displacement = sum((a - b) ** 2 for a, b in zip(final.position_world_ned_m, start.position_world_ned_m)) ** 0.5
                if displacement < 0.12:
                    raise RuntimeError("bounded move displacement %.3fm is too small" % displacement)
                if final.collision:
                    raise RuntimeError("collision after bounded move")
                summary.update({
                    "status": "passed",
                    "start_world_ned_m": start.position_world_ned_m,
                    "final_world_ned_m": final.position_world_ned_m,
                    "displacement_m": displacement,
                    "minimum_horizontal_lidar_clearance_m": min(
                        event for event in [start.horizontal_lidar_clearance_m, final.horizontal_lidar_clearance_m]
                    ),
                    "actual_state_samples": len(positions),
                })
            except BaseException as exc:
                error = exc
                summary["error"] = repr(exc)
                recorder.record("flight_failed", {"error": repr(exc)})
            finally:
                actuator.cleanup(land=True)
                recorder.write_json("gate_d1_report.json", summary)
            if error is not None:
                raise error
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
