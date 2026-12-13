"""AirSim client adapter with snapshot-consistent telemetry logging."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


def import_airsim() -> Any:
    try:
        import cosysairsim as airsim
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "cosysairsim is unavailable. Use ./.venv-airsim/bin/python."
        ) from exc
    return airsim


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def vector3(value: Any) -> list[float]:
    return [float(value.x_val), float(value.y_val), float(value.z_val)]


def quaternion(value: Any) -> list[float]:
    return [float(value.x_val), float(value.y_val), float(value.z_val), float(value.w_val)]


def make_client(airsim_config: Mapping[str, Any]) -> Any:
    airsim = import_airsim()
    client = airsim.MultirotorClient(
        ip=str(airsim_config.get("ip", "127.0.0.1")),
        port=int(airsim_config.get("port", 41451)),
        timeout_value=30,
    )
    client.confirmConnection()
    return client


def sample_snapshot(
    client: Any,
    names: Sequence[str],
    capture_images: bool,
    camera_name: str,
    image_directory: Path | None,
    sequence: int,
    sync_snapshots: bool,
) -> Dict[str, Any]:
    """Read all vehicles while physics is paused, then restore previous progress.

    AirSim pause provides snapshot consistency between one vehicle's image and
    another vehicle's state. It does not itself make an episode deterministic;
    fixed seeds and fixed stepping are recorded separately in the manifest.
    """
    airsim = import_airsim()
    if sync_snapshots:
        client.simPause(True)
    try:
        vehicles: Dict[str, Any] = {}
        for name in names:
            state = client.getMultirotorState(vehicle_name=name)
            kin = state.kinematics_estimated
            collision = client.simGetCollisionInfo(vehicle_name=name)
            imu = client.getImuData(vehicle_name=name)
            entry: Dict[str, Any] = {
                "sim_timestamp_ns": int(getattr(state, "timestamp", 0)),
                "position_ned_m": vector3(kin.position),
                "velocity_ned_mps": vector3(kin.linear_velocity),
                "linear_acceleration_ned_mps2": vector3(kin.linear_acceleration),
                "orientation_xyzw": quaternion(kin.orientation),
                "angular_velocity_radps": vector3(kin.angular_velocity),
                "collision": bool(collision.has_collided),
                "imu": {
                    "linear_acceleration": vector3(imu.linear_acceleration),
                    "angular_velocity": vector3(imu.angular_velocity),
                },
            }
            if capture_images:
                responses = client.simGetImages(
                    [airsim.ImageRequest(camera_name, airsim.ImageType.Scene, pixels_as_float=False, compress=True)],
                    vehicle_name=name,
                )
                if not responses or not responses[0].image_data_uint8:
                    entry["image_error"] = "empty_scene_image"
                elif image_directory is not None:
                    vehicle_dir = image_directory / name
                    vehicle_dir.mkdir(parents=True, exist_ok=True)
                    relative_name = f"{sequence:06d}.png"
                    (vehicle_dir / relative_name).write_bytes(bytes(responses[0].image_data_uint8))
                    entry["image_path"] = str(Path("frames") / name / relative_name)
            vehicles[name] = entry
        return {"vehicles": vehicles}
    finally:
        if sync_snapshots:
            client.simPause(False)


def dump_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
