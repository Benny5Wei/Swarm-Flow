#!/usr/bin/env python3
"""Spawn or remove one audited static obstacle in the isolated AirSim instance.

This is a scene-setup utility, not part of the read-only shadow bridge.  It is
hard-guarded to the dedicated loopback endpoint at 127.0.0.1:41471 and never
calls vehicle-control APIs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence

EXPECTED_IP = "127.0.0.1"
EXPECTED_PORT = 41471
FORBIDDEN_COLLECTION_PORT = 41461
DEFAULT_OBJECT_NAME = "SwarmCV_Test_Pillar"
DEFAULT_ASSET = "1M_Cube_Chamfer"


def _vector(value: Any) -> List[float]:
    return [float(value.x_val), float(value.y_val), float(value.z_val)]


def _quaternion(value: Any) -> List[float]:
    return [float(value.x_val), float(value.y_val), float(value.z_val), float(value.w_val)]


def _finite_triplet(values: Sequence[float], label: str) -> List[float]:
    result = [float(value) for value in values]
    if len(result) != 3 or not all(math.isfinite(value) for value in result):
        raise ValueError("%s must contain three finite values" % label)
    return result


def _wait_until_absent(client: Any, object_name: str, timeout_s: float = 5.0) -> None:
    """Wait for Unreal's queued actor destruction before reusing its name.

    ``simDestroyObject`` queues actor removal on the game thread. Re-spawning
    the same name in the same frame can crash this UE 5.8 Blocks build inside
    ``UWorld::SpawnActor``. Polling creates a hard sequencing boundary.
    """
    deadline = time.monotonic() + timeout_s
    while object_name in set(client.simListSceneObjects()):
        if time.monotonic() >= deadline:
            raise RuntimeError("timed out waiting for object destruction: %s" % object_name)
        time.sleep(0.05)
    time.sleep(0.10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--spawn", action="store_true")
    action.add_argument("--remove", action="store_true")
    parser.add_argument("--ip", default=EXPECTED_IP)
    parser.add_argument("--port", type=int, default=EXPECTED_PORT)
    parser.add_argument("--name", default=DEFAULT_OBJECT_NAME)
    parser.add_argument("--asset", default=DEFAULT_ASSET)
    parser.add_argument(
        "--position-ned",
        type=float,
        nargs=3,
        default=(-0.72, 5.0, -0.6),
        metavar=("NORTH", "EAST", "DOWN"),
    )
    parser.add_argument(
        "--scale",
        type=float,
        nargs=3,
        default=(1.5, 1.5, 3.0),
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.ip != EXPECTED_IP or args.port != EXPECTED_PORT:
        parser.error("this utility is restricted to isolated AirSim 127.0.0.1:41471")
    if args.port == FORBIDDEN_COLLECTION_PORT:
        parser.error("refusing to modify the existing collection AirSim on port 41461")
    if not args.name.strip():
        parser.error("--name must not be empty")
    try:
        position_ned = _finite_triplet(args.position_ned, "--position-ned")
        scale = _finite_triplet(args.scale, "--scale")
    except ValueError as exc:
        parser.error(str(exc))
    if any(value <= 0.0 for value in scale):
        parser.error("--scale values must be positive")

    import cosysairsim

    client = cosysairsim.VehicleClient(ip=args.ip, port=args.port, timeout_value=10)
    client.confirmConnection()
    settings = json.loads(client.getSettingsString())
    if int(settings.get("ApiServerPort", -1)) != EXPECTED_PORT:
        raise RuntimeError("connected AirSim settings do not identify isolated port 41471")
    if settings.get("LocalHostIp") != EXPECTED_IP:
        raise RuntimeError("connected AirSim is not loopback-only")
    if sorted(client.listVehicles()) != ["ShadowDrone1", "ShadowDrone2", "ShadowDrone3"]:
        raise RuntimeError("connected AirSim does not have the isolated three-drone fixture")

    scene_before = set(client.simListSceneObjects())
    removed_existing = False
    if args.name in scene_before:
        removed_existing = bool(client.simDestroyObject(args.name))
        if not removed_existing:
            raise RuntimeError("failed to remove existing object %s" % args.name)
        _wait_until_absent(client, args.name)

    result: Dict[str, Any] = {
        "rpc_endpoint": "%s:%d" % (args.ip, args.port),
        "isolated_instance_only": True,
        "collection_port_refused": FORBIDDEN_COLLECTION_PORT,
        "requested_name": args.name,
        "removed_existing_object": removed_existing,
        "vehicle_control_calls": False,
    }

    if args.remove:
        result.update({
            "status": "removed" if removed_existing else "already_absent",
            "action": "remove",
            "object_present_after": args.name in set(client.simListSceneObjects()),
        })
    else:
        assets = set(client.simListAssets())
        if args.asset not in assets:
            raise RuntimeError("asset is unavailable: %s" % args.asset)
        pose = cosysairsim.Pose(
            position_val=cosysairsim.Vector3r(*position_ned),
            orientation_val=cosysairsim.Quaternionr(0.0, 0.0, 0.0, 1.0),
        )
        scale_vector = cosysairsim.Vector3r(*scale)
        actual_name = client.simSpawnObject(
            args.name,
            args.asset,
            pose,
            scale_vector,
            physics_enabled=False,
        )
        if not actual_name:
            raise RuntimeError("simSpawnObject returned an empty name")
        actual_pose = client.simGetObjectPose(actual_name, ned=True)
        actual_scale = client.simGetObjectScale(actual_name)
        present = actual_name in set(client.simListSceneObjects())
        result.update({
            "status": "spawned" if present else "failed",
            "action": "spawn",
            "asset": args.asset,
            "actual_name": actual_name,
            "physics_enabled": False,
            "requested_pose_common_world_ned": {
                "position_m": position_ned,
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "requested_center_world_enu_m": [position_ned[1], position_ned[0], -position_ned[2]],
            "requested_scale": scale,
            "reported_pose_common_world_ned": {
                "position_m": _vector(actual_pose.position),
                "orientation_xyzw": _quaternion(actual_pose.orientation),
            },
            "reported_scale": _vector(actual_scale),
            "object_present_after": present,
        })
        if not present:
            raise RuntimeError("spawned object is absent from the scene list")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
