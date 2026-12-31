"""Definition and offline observed-state scoring for L3-4 3D Static Corridor-Constrained Traversal."""
import argparse
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
TASK_ID = "L3-4"
LEVEL = "L3"
PRIMARY_DIMENSION = "3d_static_corridor_tight_coupled_reconfiguration"
MAP_ASSET = "/Game/Map/Big_City_LVL"
DEFAULT_SITE_ID = "CITYSAMPLE_FREEWAY_OVERPASS_XM207_Y65"
DEFAULT_HOME_XY_NED_M = [-206.8, 65.2]
DEFAULT_HEADING_DEG = 135.0
DEFAULT_GROUND_Z_NED_M = 5.34
UE_ORIGIN_CM = [-72172.265625, -38796.578125, 599.999755859375]

# Ordered milestones (initial_wide_formation is verified at frame 0; the remaining 5 are reached in order).
INITIAL_MILESTONE = "initial_wide_formation"
PHASE_ORDER = (
    "corridor_adapt_compress",
    "corridor_entry",
    "corridor_throat_pass",
    "corridor_exit",
    "post_corridor_recovery_hold",
)
ALL_MILESTONES = (INITIAL_MILESTONE, *PHASE_ORDER)

# Empirically probed CitySample elevated concrete highway overpass bounds in site-local (forward_m, right_m, agl_m).
# Overpass spans forward s in [23.5, 59.0] m; deck underside ~6.84 m AGL, edge girder ~5.5 m AGL, parapet top ~9.9 m AGL.
# Right carriageway clear width between median trees (right ~ -8.6 m) and barrier/streetlamps (right ~ +7.5 m)
# yields a conservative safe lateral envelope [-5.0, +5.0] m (10.0 m clear width).
CORRIDOR_BOUNDS_LOCAL = {
    "entry_forward_m": 23.5,
    "throat_forward_m": 41.0,
    "exit_forward_m": 59.0,
    "safe_half_width_m": 5.0,
    "physical_half_width_m": 7.5,
    "deck_ceiling_agl_m": 6.84,
    "girder_ceiling_agl_m": 5.50,
    "parapet_top_agl_m": 9.90,
    "safe_ceiling_agl_m": 4.50,
    "min_floor_agl_m": 1.50,
}

WIDE_OFFSETS_Y_M = (-6.75, -2.25, 2.25, 6.75)  # 13.5 m wingspan > 10.0 m safe corridor width
COLUMN_OFFSETS_X_M = (4.5, 1.5, -1.5, -4.5)    # 3.0 m longitudinal spacing, strict order D1 > D2 > D3 > D4
WIDE_ALT_AGL_M = 8.0                            # > 6.84 m overpass deck (collides with overpass if unadapted)
TRANSIT_ALT_AGL_M = 3.0                         # >= 2.5 m below girder/deck ceiling, 3.0 m above asphalt


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _axes(heading_deg):
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    return fwd, right


def local_to_ned(site, local):
    """Site-local metres (forward, right, agl_up) to common AirSim world NED."""
    fwd_m, right_m, agl_m = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    fwd, right = _axes(site["heading_deg"])
    wx = hx + fwd_m * fwd[0] + right_m * right[0]
    wy = hy + fwd_m * fwd[1] + right_m * right[1]
    wz = gz - agl_m
    return [wx, wy, wz]


def ned_to_local(site, world):
    """Common AirSim world NED metres to site-local (forward, right, agl_up)."""
    wx, wy, wz = world
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    dx, dy = wx - hx, wy - hy
    fwd, right = _axes(site["heading_deg"])
    fwd_m = dx * fwd[0] + dy * fwd[1]
    right_m = dx * right[0] + dy * right[1]
    agl_m = gz - wz
    return [fwd_m, right_m, agl_m]


def _wide_slots(center_s, agl_m):
    return {
        name: [float(center_s), float(dy), float(agl_m)]
        for name, dy in zip(NAMES, WIDE_OFFSETS_Y_M)
    }


def _column_slots(center_s, agl_m):
    return {
        name: [float(center_s + dx), 0.0, float(agl_m)]
        for name, dx in zip(NAMES, COLUMN_OFFSETS_X_M)
    }


def make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M, home_xy_ned_m=None, heading_deg=DEFAULT_HEADING_DEG):
    hx, hy = (home_xy_ned_m if home_xy_ned_m is not None else DEFAULT_HOME_XY_NED_M)
    site = {
        "site_id": DEFAULT_SITE_ID,
        "home_xy_ned_m": [float(hx), float(hy)],
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": float(heading_deg),
        "local_axes": ["forward_along_avenue", "right_perpendicular", "agl_up"],
    }

    local_formations = {
        "initial_wide_formation": _wide_slots(4.0, WIDE_ALT_AGL_M),
        "corridor_adapt_compress": _column_slots(15.0, TRANSIT_ALT_AGL_M),
        "corridor_entry": _column_slots(25.0, TRANSIT_ALT_AGL_M),
        "corridor_throat_pass": _column_slots(41.0, TRANSIT_ALT_AGL_M),
        "corridor_exit": _column_slots(64.0, TRANSIT_ALT_AGL_M),
        "post_corridor_recovery_hold": _wide_slots(76.0, WIDE_ALT_AGL_M),
    }

    formations = {}
    for phase, slots in local_formations.items():
        formations[phase] = {
            name: {
                "local_m": pos,
                "world_ned_m": local_to_ned(site, pos),
                "yaw_deg": float(heading_deg),
            }
            for name, pos in slots.items()
        }

    roles = {
        "Drone1": "lead_left_wing",
        "Drone2": "second_inner_left",
        "Drone3": "third_inner_right",
        "Drone4": "tail_right_wing",
    }
    agents = {
        name: {
            "role": roles[name],
            "order_index": idx,
            "start": formations["initial_wide_formation"][name],
            "goal": formations["post_corridor_recovery_hold"][name],
        }
        for idx, name in enumerate(NAMES)
    }

    corridor_world = {
        "entry_center_ned_m": local_to_ned(site, [CORRIDOR_BOUNDS_LOCAL["entry_forward_m"], 0.0, TRANSIT_ALT_AGL_M]),
        "throat_center_ned_m": local_to_ned(site, [CORRIDOR_BOUNDS_LOCAL["throat_forward_m"], 0.0, TRANSIT_ALT_AGL_M]),
        "exit_center_ned_m": local_to_ned(site, [CORRIDOR_BOUNDS_LOCAL["exit_forward_m"], 0.0, TRANSIT_ALT_AGL_M]),
        **CORRIDOR_BOUNDS_LOCAL,
    }

    instruction = (
        "Fly in a 4-drone wide line-abreast formation (13.5 m span at 8.0 m altitude) along the city avenue "
        "toward the elevated highway overpass; compress horizontally into an ordered single-file column "
        "(Drone1 to Drone4) and descend below the bridge deck to pass safely through the static overpass "
        "corridor while preserving order, then climb and restore the 13.5 m wide line-abreast formation "
        "at 8.0 m altitude past the exit and hold steady."
    )

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "title": "L3-4 3D 静态受限通道编队穿越 (3D Static Corridor-Constrained Traversal)",
        "map": MAP_ASSET,
        "instruction": instruction,
        "normalized_instruction": instruction,
        "camera_config": {
            "type": "fixed_downward_front_rgb",
            "pitch_deg": -18.0,
            "hfov_deg": 82.0,
            "size_px": [1280, 720],
            "gimbal_control": False,
        },
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
        },
        "site": site,
        "corridor": corridor_world,
        "parameters": {
            "drone_count": len(NAMES),
            "wide_wingspan_m": WIDE_OFFSETS_Y_M[-1] - WIDE_OFFSETS_Y_M[0],
            "wide_neighbor_spacing_m": 4.5,
            "wide_altitude_agl_m": WIDE_ALT_AGL_M,
            "column_spacing_m": 3.0,
            "transit_altitude_agl_m": TRANSIT_ALT_AGL_M,
            "compress_axis": ["horizontally", "vertically"],
            "corridor_type": "elevated_highway_overpass",
            "nominal_hz": 20,
        },
        "initial_milestone": INITIAL_MILESTONE,
        "phase_order": list(PHASE_ORDER),
        "all_milestones": list(ALL_MILESTONES),
        "formations": formations,
        "agents": agents,
        "criteria": {
            "start_error_m": 0.45,
            "waypoint_error_m": 0.65,
            "goal_error_m": 0.50,
            "heading_error_deg": 15.0,
            "max_start_speed_mps": 0.25,
            "max_hold_speed_mps": 0.20,
            "joint_hold_s": 2.0,
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.0,
            "z_same_layer_m": 1.0,
            "downwash_r_m": 1.5,
            "downwash_h_m": 2.5,
            "min_wide_span_m": 12.5,
            "min_wide_alt_agl_m": 7.4,
            "max_compressed_lateral_span_m": 1.2,
            "corridor_safe_half_width_m": CORRIDOR_BOUNDS_LOCAL["safe_half_width_m"],
            "corridor_safe_ceiling_agl_m": CORRIDOR_BOUNDS_LOCAL["safe_ceiling_agl_m"],
            "corridor_min_floor_agl_m": CORRIDOR_BOUNDS_LOCAL["min_floor_agl_m"],
            "min_order_gap_m": 1.0,
        },
    }


def _agent_metrics(task, name, row, phase):
    site = task["site"]
    target = task["formations"][phase][name]
    c = task["criteria"]
    pos = row["position_world_ned_m"]
    local = ned_to_local(site, pos)
    vel = row["velocity_world_ned_mps"]
    speed = math.hypot(*vel)
    yaw = yaw_degrees(row["quaternion_xyzw"])
    yaw_error = abs(wrap(yaw - target["yaw_deg"]))
    pos_error = math.dist(pos, target["world_ned_m"])
    xy_error = math.hypot(pos[0] - target["world_ned_m"][0], pos[1] - target["world_ned_m"][1])
    if phase == INITIAL_MILESTONE:
        ok = (
            pos_error <= c["start_error_m"]
            and speed <= c["max_start_speed_mps"]
            and yaw_error <= c["heading_error_deg"]
        )
    elif phase == "post_corridor_recovery_hold":
        ok = (
            pos_error <= c["goal_error_m"]
            and speed <= c["max_hold_speed_mps"]
            and yaw_error <= c["heading_error_deg"]
        )
    else:
        ok = pos_error <= c["waypoint_error_m"] and yaw_error <= c["heading_error_deg"]
    return {
        "position_error_m": pos_error,
        "xy_error_m": xy_error,
        "local_pos_m": local,
        "agl_m": local[2],
        "speed_mps": speed,
        "yaw_deg": yaw,
        "heading_error_deg": yaw_error,
        "pass": ok,
    }


def formation_geometry(task, agents):
    """Compute formation geometry, pairwise separation, and Spec 2.3 downwash margin."""
    site = task["site"]
    c = task["criteria"]
    loc = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}
    ys = [loc[n][1] for n in NAMES]
    xs = [loc[n][0] for n in NAMES]
    zs = [loc[n][2] for n in NAMES]
    lateral_span = max(ys) - min(ys)
    longitudinal_span = max(xs) - min(xs)
    min_pair = math.inf
    min_dw_margin = math.inf
    dw_violations = 0
    pairwise = {}
    for i, a in enumerate(NAMES):
        pa = agents[a]["position_world_ned_m"]
        for b in NAMES[i + 1:]:
            pb = agents[b]["position_world_ned_m"]
            d3 = math.dist(pa, pb)
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            pairwise[f"{a}-{b}"] = d3
            min_pair = min(min_pair, d3)
            if dz < c["z_same_layer_m"]:
                margin = dxy - c["min_separation_m"]
            else:
                margin = max(dxy - c["downwash_r_m"], dz - c["downwash_h_m"])
            min_dw_margin = min(min_dw_margin, margin)
            if margin < 0.0:
                dw_violations += 1
    order_gaps = [loc[NAMES[i]][0] - loc[NAMES[i + 1]][0] for i in range(len(NAMES) - 1)]
    return {
        "mean_forward_m": sum(xs) / len(xs),
        "mean_right_m": sum(ys) / len(ys),
        "mean_agl_m": sum(zs) / len(zs),
        "min_agl_m": min(zs),
        "max_agl_m": max(zs),
        "lateral_span_m": lateral_span,
        "longitudinal_span_m": longitudinal_span,
        "max_abs_right_m": max(abs(y) for y in ys),
        "min_order_gap_m": min(order_gaps),
        "order_gaps_m": order_gaps,
        "pairwise_m": pairwise,
        "min_pair_m": min_pair,
        "min_downwash_margin_m": min_dw_margin,
        "downwash_violations": dw_violations,
        "local_by_drone": loc,
    }


def evaluate(task, frames):
    """Score simultaneous observed 4-drone samples for L3-4 static corridor traversal."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    corr = task["corridor"]
    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    min_dw_margin = math.inf
    dw_violations_total = 0
    collisions = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}

    phase_idx = 0
    reached_phases = {}
    hold_from = None
    start_metrics = None
    corridor_frames = 0
    corridor_contained = True
    corridor_order_ok = True
    corridor_max_agl = -math.inf
    corridor_min_agl = math.inf
    corridor_max_abs_right = 0.0
    corridor_max_lateral_span = 0.0
    corridor_min_order_gap = math.inf

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError("Every synchronized sample requires Drone1, Drone2, Drone3, and Drone4")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = formation_geometry(task, agents)
        closest = min(closest, geom["min_pair_m"])
        min_dw_margin = min(min_dw_margin, geom["min_downwash_margin_m"])
        dw_violations_total += geom["downwash_violations"]

        if index == 0:
            start_metrics = {n: _agent_metrics(task, n, agents[n], INITIAL_MILESTONE) for n in NAMES}
            initial_wide_shape_ok = (
                geom["lateral_span_m"] >= c["min_wide_span_m"]
                and geom["min_agl_m"] >= c["min_wide_alt_agl_m"]
            )
            reached_phases[INITIAL_MILESTONE] = {
                "frame": 0,
                "t_s": 0.0,
                "max_position_error_m": max(m["position_error_m"] for m in start_metrics.values()),
                "max_heading_error_deg": max(m["heading_error_deg"] for m in start_metrics.values()),
                "lateral_span_m": geom["lateral_span_m"],
                "mean_agl_m": geom["mean_agl_m"],
                "agents": start_metrics,
            }

        if phase_idx < len(PHASE_ORDER):
            pname = PHASE_ORDER[phase_idx]
            metrics = {n: _agent_metrics(task, n, agents[n], pname) for n in NAMES}
            if all(m["pass"] for m in metrics.values()):
                reached_phases[pname] = {
                    "frame": index,
                    "t_s": (stamp - first_ns) / 1e9,
                    "max_position_error_m": max(m["position_error_m"] for m in metrics.values()),
                    "max_heading_error_deg": max(m["heading_error_deg"] for m in metrics.values()),
                    "lateral_span_m": geom["lateral_span_m"],
                    "mean_agl_m": geom["mean_agl_m"],
                    "min_order_gap_m": geom["min_order_gap_m"],
                    "agents": metrics,
                }
                phase_idx += 1

        # Evaluate 3D corridor containment & ordering whenever any drone is longitudinally inside [entry, exit].
        in_corridor = any(
            corr["entry_forward_m"] <= loc[0] <= corr["exit_forward_m"]
            for loc in geom["local_by_drone"].values()
        )
        if in_corridor:
            corridor_frames += 1
            for loc in geom["local_by_drone"].values():
                if corr["entry_forward_m"] <= loc[0] <= corr["exit_forward_m"]:
                    corridor_max_agl = max(corridor_max_agl, loc[2])
                    corridor_min_agl = min(corridor_min_agl, loc[2])
                    corridor_max_abs_right = max(corridor_max_abs_right, abs(loc[1]))
                    if not (
                        c["corridor_min_floor_agl_m"] <= loc[2] <= c["corridor_safe_ceiling_agl_m"]
                        and abs(loc[1]) <= c["corridor_safe_half_width_m"]
                    ):
                        corridor_contained = False
            corridor_max_lateral_span = max(corridor_max_lateral_span, geom["lateral_span_m"])
            corridor_min_order_gap = min(corridor_min_order_gap, geom["min_order_gap_m"])
            if geom["lateral_span_m"] > c["max_compressed_lateral_span_m"]:
                corridor_contained = False
            if geom["min_order_gap_m"] < c["min_order_gap_m"]:
                corridor_order_ok = False

        final_metrics = {n: _agent_metrics(task, n, agents[n], "post_corridor_recovery_hold") for n in NAMES}
        final_wide_ok = (
            geom["lateral_span_m"] >= c["min_wide_span_m"]
            and geom["min_agl_m"] >= c["min_wide_alt_agl_m"]
        )
        if phase_idx == len(PHASE_ORDER) and all(m["pass"] for m in final_metrics.values()) and final_wide_ok:
            if hold_from is None:
                hold_from = stamp
        else:
            hold_from = None

        for name in NAMES:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            if agent["collision"]:
                collisions.add(name)
            p = agent["position_world_ned_m"]
            if name in last_position:
                path_length[name] += math.dist(last_position[name], p)
            last_position[name] = p
            timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    final_geom = formation_geometry(task, frames[-1]["agents"])
    checks = {
        "initial_wide_formation": all(v["pass"] for v in start_metrics.values()) and initial_wide_shape_ok,
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "corridor_3d_containment": corridor_frames > 0 and corridor_contained,
        "order_preserved_in_corridor": corridor_frames > 0 and corridor_order_ok,
        "post_corridor_recovery_hold": joint_s >= c["joint_hold_s"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= c["min_separation_m"],
        "downwash_safe": dw_violations_total == 0 and min_dw_margin >= 0.0,
        "collision_free": not collisions,
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "joint_terminal_hold_s": joint_s,
        "milestones_reached": [m for m in ALL_MILESTONES if m in reached_phases],
        "milestones": reached_phases,
        "corridor_transit": {
            "frames_in_corridor": corridor_frames,
            "max_agl_m": corridor_max_agl if corridor_frames else None,
            "min_agl_m": corridor_min_agl if corridor_frames else None,
            "min_deck_clearance_m": (corr["deck_ceiling_agl_m"] - corridor_max_agl) if corridor_frames else None,
            "min_girder_clearance_m": (corr["girder_ceiling_agl_m"] - corridor_max_agl) if corridor_frames else None,
            "max_abs_right_m": corridor_max_abs_right if corridor_frames else None,
            "min_wall_clearance_m": (corr["physical_half_width_m"] - corridor_max_abs_right) if corridor_frames else None,
            "max_lateral_span_m": corridor_max_lateral_span if corridor_frames else None,
            "min_order_gap_m": corridor_min_order_gap if corridor_frames else None,
        },
        "final_formation": {
            "lateral_span_m": final_geom["lateral_span_m"],
            "mean_agl_m": final_geom["mean_agl_m"],
            "max_position_error_m": max(m["position_error_m"] for m in final_metrics.values()),
            "max_speed_mps": max(m["speed_mps"] for m in final_metrics.values()),
            "max_heading_error_deg": max(m["heading_error_deg"] for m in final_metrics.values()),
            "agents": final_metrics,
        },
        "min_separation_m": closest,
        "min_downwash_margin_m": min_dw_margin,
        "downwash_violations": dw_violations_total,
        "collisions": sorted(collisions),
        "path_length_m": path_length,
        "start": start_metrics,
    }


def score_run(directory):
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    return evaluate(task, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    define = sub.add_parser("define")
    define.add_argument("output", type=Path)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task())
    else:
        result = score_run(args.directory)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
