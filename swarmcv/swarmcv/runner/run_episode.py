"""Run an AirSim preflight or a four-drone reference-waypoint smoke episode.

This module deliberately contains no formation optimizer. Its purpose is to
validate static spawning, logging, coordinate discipline, and hard-gated metrics
before external Expert adapters are introduced.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping

from swarmcv.core.config import ConfigError, load_json, resolve_relative_paths, validate_static_vehicle_settings
from swarmcv.evaluator.metrics import EpisodeEvaluator
from swarmcv.runner.airsim_client import dump_json, file_sha256, make_client, sample_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment JSON file")
    parser.add_argument("--output", required=True, help="New episode output directory")
    parser.add_argument("--preflight", action="store_true", help="Validate settings and RPC only; do not control vehicles")
    parser.add_argument("--capture-images", action="store_true", help="Override config and save synchronized scene PNGs")
    return parser.parse_args()


def write_jsonl(path: Path, records: List[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def build_manifest(config: Mapping[str, Any], config_path: Path) -> Dict[str, Any]:
    return {
        "experiment_name": config["experiment_name"],
        "seed": config["seed"],
        "map_id": config["scenario"]["map_id"],
        "coordinate_frame": config["scenario"]["coordinate_frame"],
        "vehicle_names": config["vehicles"]["names"],
        "formation": config["scenario"]["formation"]["name"],
        "controller": config["execution"]["controller"],
        "experiment_config": str(config_path.resolve()),
        "experiment_config_sha256": file_sha256(config_path),
        "airsim_settings": config["settings_file"],
        "airsim_settings_sha256": file_sha256(config["settings_file"]),
        "created_at_unix_s": time.time(),
    }


def preflight(config: Mapping[str, Any], client: Any) -> Dict[str, Any]:
    names = list(config["vehicles"]["names"])
    settings = load_json(config["settings_file"])
    static = validate_static_vehicle_settings(
        settings,
        names,
        min_spawn_distance_m=float(config["safety"]["inter_uav_safe_distance_m"]),
    )
    listed = sorted(client.listVehicles())
    missing_runtime = [name for name in names if name not in listed]
    snapshots = sample_snapshot(
        client=client,
        names=[name for name in names if name in listed],
        capture_images=False,
        camera_name=str(config["airsim"]["camera_name"]),
        image_directory=None,
        sequence=0,
        sync_snapshots=bool(config["airsim"].get("sync_snapshots", True)),
    )
    runtime_collisions = {
        name: state["collision"] for name, state in snapshots["vehicles"].items() if state["collision"]
    }
    return {
        "pass": not missing_runtime and not runtime_collisions,
        "expected_vehicles": names,
        "runtime_vehicles": listed,
        "missing_runtime_vehicles": missing_runtime,
        "runtime_collisions": runtime_collisions,
        **static,
    }


def run_reference_episode(config: Mapping[str, Any], client: Any, output_dir: Path, capture_images: bool) -> Dict[str, Any]:
    names = list(config["vehicles"]["names"])
    execution = config["execution"]
    slots = config["scenario"]["formation"]["slots_ned_m"]
    telemetry: List[Dict[str, Any]] = []
    period_s = 1.0 / float(execution["telemetry_hz"])
    image_dir = output_dir / "frames" if capture_images else None

    enabled: List[str] = []
    try:
        for name in names:
            client.enableApiControl(True, vehicle_name=name)
            enabled.append(name)
            if not client.armDisarm(True, vehicle_name=name):
                raise RuntimeError(f"Unable to arm {name}")

        if bool(execution.get("arm_and_takeoff", True)):
            takeoff_futures = [
                client.takeoffAsync(timeout_sec=float(execution["takeoff_timeout_s"]), vehicle_name=name) for name in names
            ]
            for future in takeoff_futures:
                future.join()

        move_futures = [
            client.moveToPositionAsync(
                float(slots[name][0]),
                float(slots[name][1]),
                float(slots[name][2]),
                float(execution["speed_mps"]),
                timeout_sec=float(execution["max_duration_s"]),
                vehicle_name=name,
            )
            for name in names
        ]

        started = time.monotonic()
        sequence = 0
        while time.monotonic() - started <= float(execution["max_duration_s"]):
            snapshot = sample_snapshot(
                client=client,
                names=names,
                capture_images=capture_images,
                camera_name=str(config["airsim"]["camera_name"]),
                image_directory=image_dir,
                sequence=sequence,
                sync_snapshots=bool(config["airsim"].get("sync_snapshots", True)),
            )
            snapshot["t_wall_s"] = time.monotonic() - started
            telemetry.append(snapshot)
            sequence += 1
            errors = [
                sum((snapshot["vehicles"][name]["position_ned_m"][axis] - slots[name][axis]) ** 2 for axis in range(3))
                ** 0.5
                for name in names
            ]
            if max(errors) <= float(config["safety"]["goal_tolerance_m"]):
                break
            time.sleep(period_s)
        for future in move_futures:
            future.join()
    finally:
        if bool(execution.get("land_on_exit", True)):
            for name in enabled:
                try:
                    client.landAsync(timeout_sec=20, vehicle_name=name).join()
                    client.armDisarm(False, vehicle_name=name)
                except Exception:  # pragma: no cover - best-effort safety cleanup
                    pass
        for name in enabled:
            try:
                client.enableApiControl(False, vehicle_name=name)
            except Exception:  # pragma: no cover - best-effort cleanup
                pass

    write_jsonl(output_dir / "telemetry.jsonl", telemetry)
    metrics = EpisodeEvaluator(config).evaluate(telemetry)
    metrics["planner_latency_ms"] = None
    metrics["controller_note"] = "reference_waypoint_smoke; not an Expert result"
    return metrics


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    output_dir = Path(args.output)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_config = load_json(config_path)
    config = resolve_relative_paths(config_path, raw_config)
    random.seed(int(config["seed"]))
    dump_json(output_dir / "manifest.json", build_manifest(config, config_path))

    try:
        client = make_client(config["airsim"])
        result = preflight(config, client)
        dump_json(output_dir / "preflight.json", result)
        if not result["pass"]:
            dump_json(output_dir / "metrics.json", {"success": False, "failure_reasons": ["preflight_failed"]})
            print(json.dumps(result, indent=2), file=sys.stderr)
            return 2
        if args.preflight:
            print(json.dumps(result, indent=2))
            return 0
        capture_images = bool(args.capture_images or config["airsim"].get("capture_images", False))
        metrics = run_reference_episode(config, client, output_dir, capture_images)
        dump_json(output_dir / "metrics.json", metrics)
        print(json.dumps(metrics, indent=2))
        return 0 if metrics["success"] else 3
    except (ConfigError, RuntimeError, OSError) as exc:
        dump_json(output_dir / "metrics.json", {"success": False, "failure_reasons": [repr(exc)]})
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
