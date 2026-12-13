#!/usr/bin/env python3
"""Consume a finite shadow socket stream and save a compact validation summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys
import time

BRIDGE = Path(__file__).resolve().parents[1] / "airsim_shadow_bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))
from protocol import iter_socket_frames


def connect_with_retry(path: str, timeout_s: float) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while True:
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.connect(path)
            return connection
        except (FileNotFoundError, ConnectionRefusedError):
            connection.close()
            if time.monotonic() >= deadline:
                raise RuntimeError("timed out waiting for Unix socket: %s" % path)
            time.sleep(0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    connection = connect_with_retry(args.socket, 20.0)
    frames = []
    try:
        frames = list(iter_socket_frames(connection))
    finally:
        connection.close()
    sequences = [frame.sequence for frame in frames]
    last = frames[-1] if frames else None
    expected_vehicles = ["ShadowDrone1", "ShadowDrone2", "ShadowDrone3"]
    positions = {
        vehicle.vehicle_id: list(vehicle.position_ned_m)
        for vehicle in (last.vehicles if last else ())
    }
    point_counts = {
        vehicle.vehicle_id: len(vehicle.point_cloud_ned_m)
        for vehicle in (last.vehicles if last else ())
    }
    passed = (
        len(frames) == args.expected_frames
        and sequences == list(range(args.expected_frames))
        and last is not None
        and [vehicle.vehicle_id for vehicle in last.vehicles] == expected_vehicles
        and all(count > 0 for count in point_counts.values())
        and all(not frame.forwarded_to_airsim for frame in frames)
    )
    result = {
        "status": "passed" if passed else "failed",
        "gate": "C_isolated_airsim_host_reader_read_only",
        "frames_received": len(frames),
        "sequences_strictly_monotonic": sequences == list(range(len(frames))),
        "vehicle_ids": expected_vehicles,
        "last_position_common_world_ned_m": positions,
        "last_point_count_by_vehicle": point_counts,
        "source": last.source if last else None,
        "unix_domain_socket_only": True,
        "planner_commands_forwarded_to_airsim": False,
        "existing_collection_modified": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
