#!/usr/bin/env python3
"""Quantify obstacle response in one real-AirSim, planner-only shadow episode.

The obstacle surface is inferred from a no-obstacle/with-obstacle LiDAR
occupancy difference.  PositionCommand is evaluated only as a recorded planner
reference: this script never imports AirSim and never forwards control.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Sequence, Tuple

Point = Tuple[float, float, float]
Voxel = Tuple[int, int, int]
VEHICLES = ("ShadowDrone1", "ShadowDrone2", "ShadowDrone3")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError("missing JSONL file: %s" % path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def finite_point(value: Any, label: str) -> Point:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("%s must be a three-element list" % label)
    point = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in point):
        raise ValueError("%s contains a non-finite coordinate" % label)
    return point  # type: ignore[return-value]


def quantize(point: Point, size: float) -> Voxel:
    return tuple(int(round(value / size)) for value in point)  # type: ignore[return-value]


def in_roi(point: Point, center: Point, half_xy_m: float, half_z_m: float) -> bool:
    return (
        abs(point[0] - center[0]) <= half_xy_m
        and abs(point[1] - center[1]) <= half_xy_m
        and abs(point[2] - center[2]) <= half_z_m
    )


def collect_occupancy(
    frames: Sequence[Mapping[str, Any]],
    center: Point,
    half_xy_m: float,
    half_z_m: float,
    voxel_size_m: float,
) -> Tuple[Counter, Dict[Voxel, Point], List[Point]]:
    persistence: Counter = Counter()
    sums: DefaultDict[Voxel, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    raw_points: List[Point] = []
    for frame in frames:
        seen = set()
        for vehicle in frame.get("vehicles", []):
            for value in vehicle.get("point_cloud_enu_m", []):
                point = finite_point(value, "point_cloud_enu_m")
                if not in_roi(point, center, half_xy_m, half_z_m):
                    continue
                voxel = quantize(point, voxel_size_m)
                seen.add(voxel)
                entry = sums[voxel]
                entry[0] += point[0]
                entry[1] += point[1]
                entry[2] += point[2]
                entry[3] += 1.0
                raw_points.append(point)
        persistence.update(seen)
    means = {
        voxel: (entry[0] / entry[3], entry[1] / entry[3], entry[2] / entry[3])
        for voxel, entry in sums.items()
    }
    return persistence, means, raw_points


def spatial_index(points: Iterable[Point], cell_size_m: float) -> Dict[Voxel, List[Point]]:
    index: DefaultDict[Voxel, List[Point]] = defaultdict(list)
    for point in points:
        index[quantize(point, cell_size_m)].append(point)
    return dict(index)


def has_neighbor_within(
    point: Point,
    index: Mapping[Voxel, Sequence[Point]],
    cell_size_m: float,
    radius_m: float,
) -> bool:
    center = quantize(point, cell_size_m)
    cells = int(math.ceil(radius_m / cell_size_m)) + 1
    radius_sq = radius_m * radius_m
    for dx in range(-cells, cells + 1):
        for dy in range(-cells, cells + 1):
            for dz in range(-cells, cells + 1):
                for candidate in index.get((center[0] + dx, center[1] + dy, center[2] + dz), ()):
                    distance_sq = sum((point[i] - candidate[i]) ** 2 for i in range(3))
                    if distance_sq <= radius_sq:
                        return True
    return False


def largest_component(voxels: Iterable[Voxel], neighbor_cells: int = 3) -> List[Voxel]:
    remaining = set(voxels)
    components: List[List[Voxel]] = []
    while remaining:
        root = remaining.pop()
        queue = deque([root])
        component = [root]
        while queue:
            current = queue.popleft()
            for dx in range(-neighbor_cells, neighbor_cells + 1):
                for dy in range(-neighbor_cells, neighbor_cells + 1):
                    for dz in range(-neighbor_cells, neighbor_cells + 1):
                        if dx == dy == dz == 0:
                            continue
                        neighbor = (current[0] + dx, current[1] + dy, current[2] + dz)
                        if neighbor in remaining:
                            remaining.remove(neighbor)
                            queue.append(neighbor)
                            component.append(neighbor)
        components.append(component)
    return max(components, key=len) if components else []


def infer_obstacle_points(
    baseline_frames: Sequence[Mapping[str, Any]],
    obstacle_frames: Sequence[Mapping[str, Any]],
    center: Point,
    half_xy_m: float,
    half_z_m: float,
    voxel_size_m: float,
    baseline_exclusion_m: float,
    persistence_ratio: float,
) -> Tuple[List[Point], Dict[str, Any]]:
    baseline_counts, _, baseline_raw = collect_occupancy(
        baseline_frames, center, half_xy_m, half_z_m, voxel_size_m
    )
    obstacle_counts, obstacle_means, _ = collect_occupancy(
        obstacle_frames, center, half_xy_m, half_z_m, voxel_size_m
    )
    minimum_frames = max(1, int(math.ceil(len(obstacle_frames) * persistence_ratio)))
    baseline_index = spatial_index(baseline_raw, voxel_size_m)
    candidates = [
        voxel
        for voxel, count in obstacle_counts.items()
        if count >= minimum_frames
        and not has_neighbor_within(
            obstacle_means[voxel], baseline_index, voxel_size_m, baseline_exclusion_m
        )
    ]
    component = largest_component(candidates)
    points = [obstacle_means[voxel] for voxel in component]
    if not points:
        raise RuntimeError("LiDAR difference produced no persistent obstacle points")
    bounds = {
        axis: [min(point[index] for point in points), max(point[index] for point in points)]
        for index, axis in enumerate(("x", "y", "z"))
    }
    detail = {
        "method": "persistent_voxel_occupancy_difference_largest_component",
        "coordinate_frame": "common_world_ENU",
        "baseline_frame_count": len(baseline_frames),
        "obstacle_probe_frame_count": len(obstacle_frames),
        "voxel_size_m": voxel_size_m,
        "minimum_persistent_frames": minimum_frames,
        "baseline_exclusion_radius_m": baseline_exclusion_m,
        "roi_center_enu_m": list(center),
        "roi_half_extent_xy_m": half_xy_m,
        "roi_half_extent_z_m": half_z_m,
        "baseline_roi_voxel_count": len(baseline_counts),
        "obstacle_roi_voxel_count": len(obstacle_counts),
        "candidate_difference_voxel_count": len(candidates),
        "largest_component_voxel_count": len(component),
        "inferred_surface_bounds_enu_m": bounds,
    }
    return points, detail


def point_to_segment_distance(point: Point, start: Point, end: Point) -> float:
    delta = tuple(end[i] - start[i] for i in range(3))
    length_sq = sum(value * value for value in delta)
    if length_sq == 0.0:
        return math.dist(point, start)
    projection = sum((point[i] - start[i]) * delta[i] for i in range(3)) / length_sq
    t = max(0.0, min(1.0, projection))
    closest = tuple(start[i] + t * delta[i] for i in range(3))
    return math.dist(point, closest)


def polyline_minimum_distance(points: Sequence[Point], obstacle_points: Sequence[Point]) -> float:
    if not points:
        raise ValueError("polyline is empty")
    if len(points) == 1:
        return min(math.dist(points[0], obstacle) for obstacle in obstacle_points)
    result = math.inf
    for start, end in zip(points, points[1:]):
        for obstacle in obstacle_points:
            result = min(result, point_to_segment_distance(obstacle, start, end))
    return result


def maximum_line_deviation(points: Sequence[Point], start: Point, end: Point) -> float:
    return max(point_to_segment_distance(point, start, end) for point in points)


def load_commands(episode: Path, drone_index: int) -> List[Point]:
    rows = read_jsonl(episode / "shadow" / ("drone_%d_position_commands.jsonl" % drone_index))
    return [
        finite_point(row["position_enu_m"], "position_enu_m")
        for row in rows
        if row.get("finite") is True
    ]


def initial_positions(frames: Sequence[Mapping[str, Any]]) -> Dict[str, Point]:
    if not frames:
        raise ValueError("episode contains no observation frames")
    positions = {}
    for vehicle in frames[0].get("vehicles", []):
        name = str(vehicle.get("vehicle_id"))
        positions[name] = finite_point(vehicle["position_enu_m"], "position_enu_m")
    if set(positions) != set(VEHICLES):
        raise ValueError("episode does not contain exactly the expected three vehicles")
    return positions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-probe", type=Path, required=True)
    parser.add_argument("--obstacle-probe", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-size", type=float, default=0.10)
    parser.add_argument("--baseline-exclusion", type=float, default=0.20)
    parser.add_argument("--persistence-ratio", type=float, default=0.50)
    parser.add_argument("--roi-half-xy", type=float, default=3.0)
    parser.add_argument("--roi-half-z", type=float, default=4.0)
    parser.add_argument("--direct-conflict-threshold", type=float, default=0.15)
    parser.add_argument("--planned-clearance-threshold", type=float, default=0.30)
    parser.add_argument("--clearance-increase-threshold", type=float, default=0.20)
    parser.add_argument("--detour-threshold", type=float, default=0.20)
    parser.add_argument("--virtual-floor-clearance-threshold", type=float, default=0.30)
    args = parser.parse_args()

    if not 0.0 < args.persistence_ratio <= 1.0:
        parser.error("--persistence-ratio must be in (0, 1]")
    for name in (
        "voxel_size", "baseline_exclusion", "roi_half_xy", "roi_half_z",
        "direct_conflict_threshold", "planned_clearance_threshold",
        "clearance_increase_threshold", "detour_threshold",
        "virtual_floor_clearance_threshold",
    ):
        if getattr(args, name) <= 0.0:
            parser.error("--%s must be positive" % name.replace("_", "-"))

    baseline_frames = read_jsonl(args.baseline_probe / "observation_frames.jsonl")
    probe_frames = read_jsonl(args.obstacle_probe / "observation_frames.jsonl")
    episode_frames = read_jsonl(args.episode / "observation_frames.jsonl")
    metadata_path = args.obstacle_probe / "obstacle.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    center = finite_point(metadata["requested_center_world_enu_m"], "obstacle center")
    obstacle_points, difference = infer_obstacle_points(
        baseline_frames,
        probe_frames,
        center,
        args.roi_half_xy,
        args.roi_half_z,
        args.voxel_size,
        args.baseline_exclusion,
        args.persistence_ratio,
    )

    result_path = args.episode / "result.json"
    episode_result = json.loads(result_path.read_text(encoding="utf-8"))
    episode_metadata = json.loads((args.episode / "episode.json").read_text(encoding="utf-8"))
    virtual_floor_value = episode_metadata.get("planner_virtual_floor_height_enu_m")
    virtual_floor = float(virtual_floor_value) if virtual_floor_value is not None else None
    starts = initial_positions(episode_frames)
    drone_results: Dict[str, Any] = {}
    impacted = []
    safe = []
    floor_safe = []
    commands_complete = True
    for index, vehicle in enumerate(VEHICLES):
        path = load_commands(args.episode, index)
        commands_complete = commands_complete and bool(path)
        if not path:
            drone_results[str(index)] = {
                "vehicle": vehicle,
                "finite_command_count": 0,
                "status": "missing_position_commands",
            }
            continue
        start = starts[vehicle]
        endpoint = path[-1]
        direct_clearance = min(
            point_to_segment_distance(obstacle, start, endpoint)
            for obstacle in obstacle_points
        )
        planned_clearance = polyline_minimum_distance(path, obstacle_points)
        clearance_increase = planned_clearance - direct_clearance
        detour = maximum_line_deviation(path, start, endpoint)
        direct_conflict = direct_clearance <= args.direct_conflict_threshold
        adequate_clearance = planned_clearance >= args.planned_clearance_threshold
        minimum_planned_z = min(point[2] for point in path)
        floor_clearance = (
            minimum_planned_z - virtual_floor if virtual_floor is not None else None
        )
        floor_clearance_met = (
            floor_clearance is None
            or floor_clearance >= args.virtual_floor_clearance_threshold
        )
        material_response = (
            direct_conflict
            and adequate_clearance
            and clearance_increase >= args.clearance_increase_threshold
            and detour >= args.detour_threshold
        )
        if direct_conflict:
            impacted.append(index)
        if adequate_clearance:
            safe.append(index)
        if floor_clearance_met:
            floor_safe.append(index)
        drone_results[str(index)] = {
            "vehicle": vehicle,
            "finite_command_count": len(path),
            "initial_position_enu_m": list(start),
            "planned_endpoint_enu_m": list(endpoint),
            "direct_segment_minimum_distance_to_inferred_surface_m": direct_clearance,
            "planned_polyline_minimum_distance_to_inferred_surface_m": planned_clearance,
            "clearance_increase_over_direct_segment_m": clearance_increase,
            "maximum_planned_deviation_from_direct_segment_m": detour,
            "minimum_planned_z_enu_m": minimum_planned_z,
            "virtual_floor_clearance_m": floor_clearance,
            "virtual_floor_clearance_threshold_met": floor_clearance_met,
            "direct_segment_conflicts_with_obstacle_evidence": direct_conflict,
            "planned_clearance_threshold_met": adequate_clearance,
            "material_avoidance_response": material_response,
        }

    expected_frames = episode_result.get("frames_sent")
    planner_transport_ok = (
        isinstance(expected_frames, int)
        and expected_frames > 0
        and episode_result.get("frames_received") == expected_frames
        and episode_result.get("full_observation_frames_recorded") == expected_frames
        and episode_result.get("docker_network_mode") == "none"
        and episode_result.get("planner_commands_forwarded_to_airsim") is False
        and episode_result.get("existing_collection_modified") is False
    )
    material_drone_ids = [
        int(index)
        for index, detail in drone_results.items()
        if detail.get("material_avoidance_response") is True
    ]
    evidence_passed = (
        planner_transport_ok
        and commands_complete
        and len(impacted) >= 1
        and len(safe) == 3
        and len(floor_safe) == 3
        and len(material_drone_ids) >= 1
        and episode_result.get("status") in ("passed", "passed_with_transient_retries")
    )
    payload = {
        "status": "passed" if evidence_passed else "failed",
        "kind": "real_airsim_lidar_shadow_planner_avoidance_evidence",
        "scope": "planner-only shadow reference; PositionCommand was not executed by AirSim",
        "baseline_probe": str(args.baseline_probe.resolve()),
        "obstacle_probe": str(args.obstacle_probe.resolve()),
        "episode": str(args.episode.resolve()),
        "obstacle_metadata": metadata,
        "lidar_difference": difference,
        "thresholds_m": {
            "direct_conflict_maximum": args.direct_conflict_threshold,
            "planned_clearance_minimum": args.planned_clearance_threshold,
            "clearance_increase_minimum": args.clearance_increase_threshold,
            "planned_detour_minimum": args.detour_threshold,
            "virtual_floor_clearance_minimum": args.virtual_floor_clearance_threshold,
        },
        "drone_analysis": drone_results,
        "directly_impacted_drone_indices": impacted,
        "material_response_drone_indices": material_drone_ids,
        "all_three_drones_emitted_finite_commands": commands_complete,
        "all_three_planned_paths_meet_clearance_threshold": len(safe) == 3,
        "planner_virtual_floor_height_enu_m": virtual_floor,
        "all_three_planned_paths_meet_virtual_floor_clearance": len(floor_safe) == 3,
        "transport_and_isolation_checks_passed": planner_transport_ok,
        "planner_first_trajectory_failure_count": episode_result.get(
            "planner_first_trajectory_failure_count"
        ),
        "claim": (
            "A real isolated-AirSim obstacle was observed in LiDAR and the recorded formation "
            "planner reference showed a measurable detour with clearance. This is not a "
            "closed-loop flight-avoidance result."
            if evidence_passed
            else "The run does not meet the configured evidence thresholds; no avoidance claim."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not evidence_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
