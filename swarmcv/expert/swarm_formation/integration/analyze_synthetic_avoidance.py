#!/usr/bin/env python3
"""Compare isolated baseline and obstacle PositionCommand logs.

This is evidence for Gate B only: it quantifies planner-reference detours around
one known synthetic post.  It is not a flight-safety certificate and has no
AirSim import or control path.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

AFFECTED_DRONES = (0, 1)


def load_records(run_dir: Path) -> Dict[int, List[Dict[str, Any]]]:
    path = run_dir / "shadow" / "synthetic_position_commands.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing synthetic command log: {path}")
    result: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("finite") is True:
                result[int(row["vehicle_id"])].append(row)
    return result


def load_post_center(run_dir: Path) -> Tuple[float, float, float]:
    path = run_dir / "shadow" / "synthetic_scenario.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing synthetic scenario metadata: {path}")
    value = json.loads(path.read_text(encoding="utf-8")).get("pillar_center_enu_m")
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"invalid pillar center in {path}")
    return tuple(float(v) for v in value)


def minimum_distance(rows: Iterable[Dict[str, Any]], post_xyz: Tuple[float, float, float]) -> float:
    return min(math.dist(tuple(row["position_enu_m"]), post_xyz) for row in rows)


def summarise(run_dir: Path, post_xyz: Tuple[float, float, float]) -> Dict[str, Any]:
    records = load_records(run_dir)
    return {
        "run_dir": str(run_dir),
        "finite_command_count_by_drone": {str(i): len(records[i]) for i in range(3)},
        "minimum_3d_distance_to_post_m_by_drone": {
            str(i): minimum_distance(records[i], post_xyz) if records[i] else None for i in range(3)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--obstacle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    post_xyz = load_post_center(args.obstacle)
    baseline = summarise(args.baseline, post_xyz)
    obstacle = summarise(args.obstacle, post_xyz)
    bdist = baseline["minimum_3d_distance_to_post_m_by_drone"]
    odist = obstacle["minimum_3d_distance_to_post_m_by_drone"]
    deltas = {str(i): odist[str(i)] - bdist[str(i)] for i in AFFECTED_DRONES}
    commands_complete = all(obstacle["finite_command_count_by_drone"][str(i)] > 0 for i in range(3))
    # 0.20 m is an evidence threshold only.  It is intentionally lower than
    # any closed-loop safety claim and must not be reused as a flight limit.
    # The report distinguishes a planner response from a fully validated
    # all-vehicle avoidance outcome, which remains outside Gate B.
    any_material_detour = commands_complete and any(deltas[str(i)] >= 0.20 for i in AFFECTED_DRONES)
    all_affected_clearance_increased = commands_complete and all(deltas[str(i)] > 0.0 for i in AFFECTED_DRONES)
    payload = {
        "kind": "synthetic_planner_reference_detour_comparison",
        "scope": "Docker-internal, planner-only Gate B evidence; not an AirSim flight result",
        "post_center_enu_m": list(post_xyz),
        "affected_drones": list(AFFECTED_DRONES),
        "baseline": baseline,
        "obstacle": obstacle,
        "minimum_distance_increase_m_by_affected_drone": deltas,
        "all_three_drones_emitted_finite_commands": commands_complete,
        "material_obstacle_response_observed": any_material_detour,
        "all_affected_drones_showed_increased_clearance": all_affected_clearance_increased,
        "avoidance_validation_status": (
            "partial_planner_response_only" if any_material_detour else "not_observed"
        ),
        "safety_claim": "none; real AirSim shadow, obstacle-clearance validation, and closed-loop gates remain required",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not any_material_detour:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
