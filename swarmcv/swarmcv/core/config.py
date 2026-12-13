"""Configuration loading and static four-vehicle validation."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


class ConfigError(ValueError):
    """Raised when an experiment violates the platform data contract."""


def load_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Missing configuration file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc


def resolve_relative_paths(config_path: str | Path, config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve settings_file relative to the project root/current config location.

    Experiment configs in this repository use paths relative to project root. This
    helper also supports a settings file beside the config for portable experiments.
    """
    resolved = dict(config)
    raw = Path(config["settings_file"])
    if raw.is_absolute():
        resolved["settings_file"] = str(raw)
        return resolved
    candidates = [Path.cwd() / raw, Path(config_path).parent / raw]
    for candidate in candidates:
        if candidate.exists():
            resolved["settings_file"] = str(candidate.resolve())
            return resolved
    resolved["settings_file"] = str((Path.cwd() / raw).resolve())
    return resolved


def _distance(a: Iterable[float], b: Iterable[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def validate_static_vehicle_settings(
    settings: Dict[str, Any], expected_names: List[str], min_spawn_distance_m: float
) -> Dict[str, Any]:
    """Validate static creation and non-overlapping configured spawn locations."""
    if settings.get("SimMode") != "Multirotor":
        raise ConfigError("AirSim settings must use SimMode=Multirotor")
    vehicles = settings.get("Vehicles", {})
    missing = [name for name in expected_names if name not in vehicles]
    extra = sorted(set(vehicles) - set(expected_names))
    if missing:
        raise ConfigError(f"Missing static vehicles: {missing}")
    if extra:
        raise ConfigError(f"Unexpected vehicles in benchmark settings: {extra}")

    positions: Dict[str, Tuple[float, float, float]] = {}
    for name in expected_names:
        vehicle = vehicles[name]
        if vehicle.get("VehicleType") != "SimpleFlight":
            raise ConfigError(f"{name}: expected VehicleType=SimpleFlight")
        if vehicle.get("AutoCreate") is not True:
            raise ConfigError(f"{name}: AutoCreate must be true; dynamic spawning is not a benchmark mode")
        positions[name] = (
            float(vehicle.get("X", 0.0)),
            float(vehicle.get("Y", 0.0)),
            float(vehicle.get("Z", 0.0)),
        )

    pairwise: Dict[str, float] = {}
    for index, lhs in enumerate(expected_names):
        for rhs in expected_names[index + 1 :]:
            separation = _distance(positions[lhs], positions[rhs])
            pairwise[f"{lhs}__{rhs}"] = separation
            if separation <= min_spawn_distance_m:
                raise ConfigError(
                    f"Static spawn overlap risk: {lhs}/{rhs} separation={separation:.3f} m "
                    f"<= {min_spawn_distance_m:.3f} m"
                )
    return {"configured_positions_ned_m": positions, "configured_pairwise_distance_m": pairwise}
