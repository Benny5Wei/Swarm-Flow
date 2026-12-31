"""Definition and observed-state evaluator for CoFly-S L1-4b right-side bypass."""
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
DATA = BENCH_DIR.parents[1]
_SVC_DIR = DATA / "service"
if _SVC_DIR.is_dir() and str(_SVC_DIR) not in sys.path:
    sys.path.insert(0, str(_SVC_DIR))

sys.path.insert(0, str(BENCH_DIR.parent / "cofly_l1_4_bypass"))
from city_pier import pier_coordinates

from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

TASK_ID = "L1-4b"
TASK_SPEC_PATH = BENCH_DIR / "task_spec.json"
PHASE_ORDER = (
    "initial_formation",
    "approach_pier",
    "pass_pier_right",
    "clear_pier_corridor",
    "cross_finish_line_hold",
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def load_task_spec(path=TASK_SPEC_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def yaw_quat(yaw_deg, pitch_deg=0.0):
    """Build NED quaternion xyzw from yaw (deg, +N->+E) and pitch (deg, +up/-down)."""
    hy = math.radians(yaw_deg) / 2.0
    hp = math.radians(pitch_deg) / 2.0
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def heading_axes(heading_deg):
    """Return horizontal unit vectors (forward_xy, left_xy, right_xy) in NED."""
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    left = (math.sin(rad), -math.cos(rad))
    return fwd, left, right


def body_slot_to_ned(center_ned, heading_deg, slot_body_m):
    """Map rigid formation slot offset (forward, right, up) into world NED around center_ned."""
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def make_task(ground_z_ned_m=None, split="dev"):
    spec = copy.deepcopy(load_task_spec())
    spec["split"] = split
    if ground_z_ned_m is not None:
        gz = float(ground_z_ned_m)
        spec["site"]["ground_z_ned_m"] = gz
        spec["parameters"]["nominal_agl_m"] = gz - float(spec["parameters"]["flight_z_ned_m"])
    heading = float(spec["site"]["heading_deg"])
    slots = spec["formation"]["slots_body_m"]

    def _slots_at(center_ned):
        return {
            n: {
                "body_m": list(slots[n]),
                "world_ned_m": body_slot_to_ned(center_ned, heading, slots[n]),
                "yaw_deg": heading,
            }
            for n in slots
        }

    s = spec["site"]
    spec["milestones"] = {
        "initial_formation": _slots_at(s["start_center_ned_m"]),
        "approach_pier": _slots_at(s["approach_center_ned_m"]),
        "pass_pier_right": _slots_at(s["abreast_center_ned_m"]),
        "clear_pier_corridor": _slots_at(s["clear_pier_center_ned_m"]),
        "cross_finish_line_hold": _slots_at(s["goal_center_ned_m"]),
    }
    roles = spec["formation"]["roles"]
    spec["agents"] = {
        n: {
            "role": roles[n],
            "start": spec["milestones"]["initial_formation"][n],
            "goal": spec["milestones"]["cross_finish_line_hold"][n],
        }
        for n in slots
    }
    return spec


def _circular_mean_deg(angles_deg):
    sx = sum(math.cos(math.radians(a)) for a in angles_deg)
    sy = sum(math.sin(math.radians(a)) for a in angles_deg)
    return math.degrees(math.atan2(sy, sx))


def _derive_initial_reference(agents):
    """Derive rigid formation body slots, nominal edge lengths, heading, and Z from t=0."""
    names = tuple(agents)
    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    yaws = [yaw_degrees(agents[n]["quaternion_xyzw"]) for n in names]
    heading0 = _circular_mean_deg(yaws)
    fwd_ax, _, right_ax = heading_axes(heading0)
    slots_body = {}
    for n in names:
        dx = positions[n][0] - centroid[0]
        dy = positions[n][1] - centroid[1]
        slots_body[n] = [
            dx * fwd_ax[0] + dy * fwd_ax[1],
            dx * right_ax[0] + dy * right_ax[1],
            0.0,
        ]
    nom_edges = {f"{a}-{b}": math.dist(slots_body[a], slots_body[b])
                 for a, b in itertools.combinations(names, 2)}
    return heading0, centroid[2], slots_body, nom_edges


def frame_geometry(task, agents, *, ref_heading_deg=None, ref_z_ned=None, ref_slots_body=None, ref_nom_edges=None):
    """Compute centroid, rigid slot errors, pier right-side clearance, and exit into the open area behind the pier."""
    names = tuple(task["formation"]["slots_body_m"])
    site = task["site"]
    ground_z = site["ground_z_ned_m"]
    heading_deg = float(site["heading_deg"] if ref_heading_deg is None else ref_heading_deg)
    target_z_ned = float(task["parameters"]["flight_z_ned_m"] if ref_z_ned is None else ref_z_ned)
    slots_body = task["formation"]["slots_body_m"] if ref_slots_body is None else ref_slots_body
    nom = task["formation"]["nominal_edges_m"] if ref_nom_edges is None else ref_nom_edges
    radius = site["pier"]["radius_m"]
    pad = task["criteria"]["pier_zone_pad_m"]
    finish_along = site["finish_along_m"]

    positions = {n: agents[n]["position_world_ned_m"] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    centroid_agl = ground_z - centroid[2]

    slot_keys = list(names)
    slot_targets = {
        sk: body_slot_to_ned(
            [centroid[0], centroid[1], centroid[2]],
            heading_deg,
            slots_body[sk],
        )
        for sk in slot_keys
    }
    best_assign = None
    for perm in itertools.permutations(names):
        errs = {d: math.dist(positions[d], slot_targets[sk]) for d, sk in zip(perm, slot_keys)}
        max_e = max(errs.values())
        sum_sq = sum(e * e for e in errs.values())
        if best_assign is None or (max_e, sum_sq) < best_assign[0]:
            best_assign = ((max_e, sum_sq), perm, errs)
    _, best_perm, slot_errors = best_assign

    heading_errors, speeds, agls = {}, {}, {}
    pier_right_offsets, pier_clearances = {}, {}
    in_pier_zone, in_clr_span, past_pier, past_exit = {}, {}, {}, {}

    for n in names:
        pos = positions[n]
        vel = agents[n]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[n]["quaternion_xyzw"])
        heading_errors[n] = abs(wrap(yaw - heading_deg))
        speeds[n] = math.hypot(*vel)
        agls[n] = ground_z - pos[2]
        along, right_c = pier_coordinates(site, pos)
        right_clr = right_c - radius
        pier_right_offsets[n] = right_c
        pier_clearances[n] = right_clr
        in_pier_zone[n] = abs(along) <= radius + pad
        in_clr_span[n] = abs(along) <= radius
        past_pier[n] = along > radius
        past_exit[n] = along >= finish_along

    centroid_along, centroid_right = pier_coordinates(site, centroid)
    in_open_area = centroid_right < radius
    all_in_downstream_exit = all(past_exit.values()) and in_open_area

    assignment = dict(zip(slot_keys, best_perm, strict=True))
    distances = {f"{a}-{b}": math.dist(positions[a], positions[b])
                 for a, b in itertools.combinations(names, 2)}
    spacing_errors = []
    for edge, distance in nom.items():
        a, b = edge.split("-")
        spacing_errors.append(abs(math.dist(positions[assignment[a]], positions[assignment[b]]) - distance))

    return {
        "centroid_ned_m": centroid,
        "centroid_along_m": centroid_along,
        "centroid_agl_m": centroid_agl,
        "z_dev_from_ref_m": max(abs(positions[n][2] - target_z_ned) for n in names),
        "slot_errors_m": slot_errors,
        "max_slot_error_m": max(slot_errors.values()),
        "heading_errors_deg": heading_errors,
        "max_heading_error_deg": max(heading_errors.values()),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "max_agl_m": max(agls.values()),
        "pier_right_offsets_m": pier_right_offsets,
        "pier_clearances_m": pier_clearances,
        "min_pier_clearance_m": min(pier_clearances.values()),
        "all_on_right_side": all(v > 0.0 for v in pier_right_offsets.values()),
        "all_outside_pier_aabb_right": all(v > 0.0 for v in pier_clearances.values()),
        "in_pier_zone": in_pier_zone,
        "in_clr_span": in_clr_span,
        "all_past_pier": all(past_pier.values()),
        "past_finish": past_exit,
        "in_open_area": in_open_area,
        "all_past_finish": all_in_downstream_exit,
        "finish_crossed_count": sum(1 for v in past_exit.values() if v),
        "trailing_drone_along_m": min(pier_coordinates(site, positions[n])[0] for n in names),
        "pairwise_m": distances,
        "max_spacing_error_m": max(spacing_errors),
        "min_pair_m": min(distances.values()),
    }


def _downwash_safe(positions, c):
    for a, b in itertools.combinations(positions, 2):
        pa, pb = positions[a], positions[b]
        dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        dz = abs(pa[2] - pb[2])
        if dz < c["downwash_same_layer_dz_m"]:
            if dxy < c["min_separation_m"]:
                return False
        elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
            return False
    return True


def evaluate(task, frames):
    """Score synchronized formation telemetry for CoFly-S L1-4b right-side pier bypass."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    names = tuple(task["formation"]["slots_body_m"])
    if set(frames[0]["agents"]) != set(names):
        raise ValueError(f"Every synchronized frame requires {names}")
    c = task["criteria"]
    site = task["site"]
    radius = site["pier"]["radius_m"]
    ref_heading_deg, ref_z_ned, ref_slots_body, ref_nom_edges = _derive_initial_reference(frames[0]["agents"])

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    downwash_ok = True
    airborne_collisions, ground_contacts = set(), set()
    path_length = dict.fromkeys(names, 0.0)
    centroid_path_m = 0.0
    last_position, last_centroid = {}, None

    reached_phases = {}
    phase_idx = 0
    max_slot_err = 0.0
    max_spacing_err = 0.0
    max_heading_err = 0.0
    min_agl = math.inf
    max_agl = -math.inf
    min_pier_clr_span = math.inf
    right_side_always_ok = True
    pier_zone_visited = False
    clr_span_visited = False
    ever_exited_to_open_area = False
    hold_from = None
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(names):
            raise ValueError("Every synchronized sample requires the complete formation")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(
            task,
            agents,
            ref_heading_deg=ref_heading_deg,
            ref_z_ned=ref_z_ned,
            ref_slots_body=ref_slots_body,
            ref_nom_edges=ref_nom_edges,
        )
        max_slot_err = max(max_slot_err, geom["max_slot_error_m"])
        max_spacing_err = max(max_spacing_err, geom["max_spacing_error_m"])
        max_heading_err = max(max_heading_err, geom["max_heading_error_deg"])
        min_agl = min(min_agl, geom["min_agl_m"])
        max_agl = max(max_agl, geom["max_agl_m"])

        if last_centroid is not None:
            centroid_path_m += math.dist(last_centroid, geom["centroid_ned_m"])
        last_centroid = geom["centroid_ned_m"]

        points = {}
        for n in names:
            ag = agents[n]
            if type(ag["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            p = ag["position_world_ned_m"]
            agl = site["ground_z_ned_m"] - p[2]
            if ag["collision"]:
                (airborne_collisions if agl > c["ground_contact_margin_m"] else ground_contacts).add(n)
            if n in last_position:
                path_length[n] += math.dist(last_position[n], p)
            points[n] = p
            last_position[n] = p
            timestamps_ok &= ag["camera"]["simulation_timestamp_ns"] == stamp
            if geom["in_pier_zone"][n]:
                pier_zone_visited = True
                if geom["pier_right_offsets_m"][n] <= 0.0:
                    right_side_always_ok = False
            if geom["in_clr_span"][n]:
                clr_span_visited = True
                if geom["pier_clearances_m"][n] <= 0.0:
                    right_side_always_ok = False
                min_pier_clr_span = min(min_pier_clr_span, geom["pier_clearances_m"][n])

        if geom["all_past_finish"]:
            ever_exited_to_open_area = True

        closest = min(closest, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(points, c)

        agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
        slot_ok = geom["max_slot_error_m"] <= c["max_slot_error_m"]
        spacing_ok = geom["max_spacing_error_m"] <= c["neighbor_spacing_error_m"]
        heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
        corridor_ok = agl_ok
        pier_right_clr_ok = (
            geom["all_on_right_side"]
            and geom["min_pier_clearance_m"] >= c["min_pier_lateral_clearance_m"]
        )

        if index == 0:
            start_before_pier = all(pier_coordinates(site, points[n])[0] < -radius for n in names)
            start_downstream_ok = abs(wrap(ref_heading_deg - site["heading_deg"])) <= 25.0
            expected = frame_geometry(task, agents) if task["formation"].get("verify_initial_template") else geom
            right_shape = (expected["max_slot_error_m"] <= c["start_slot_error_m"]
                           and expected["max_spacing_error_m"] <= c["neighbor_spacing_error_m"])
            start_ok = (
                start_before_pier
                and start_downstream_ok
                and agl_ok
                and right_shape
                and geom["max_speed_mps"] <= c["start_speed_mps"]
                and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                and geom["min_pair_m"] >= c["min_separation_m"]
            )
            start_summary = {
                "centroid_ned_m": geom["centroid_ned_m"],
                "centroid_agl_m": geom["centroid_agl_m"],
                "initial_heading_deg": ref_heading_deg,
                "max_slot_error_m": geom["max_slot_error_m"],
                "max_speed_mps": geom["max_speed_mps"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "min_pier_clearance_m": geom["min_pier_clearance_m"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_formation"] = {
                    "frame": index,
                    "t_s": 0.0,
                    "centroid_x_ned_m": geom["centroid_ned_m"][0],
                    "max_slot_error_m": geom["max_slot_error_m"],
                }
                phase_idx = 1

        t_s = (stamp - first_ns) / 1e9
        along = geom["centroid_along_m"]

        if phase_idx == 1 and along >= -radius - 2.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_right_clr_ok:
            reached_phases["approach_pier"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "min_pier_clearance_m": geom["min_pier_clearance_m"],
            }
            phase_idx = 2

        if phase_idx == 2 and along >= 0.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_right_clr_ok:
            reached_phases["pass_pier_right"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "min_pier_clearance_m": geom["min_pier_clearance_m"],
            }
            phase_idx = 3

        if phase_idx == 3 and geom["all_past_pier"] and slot_ok and spacing_ok and heading_ok and corridor_ok and geom["all_outside_pier_aabb_right"]:
            reached_phases["clear_pier_corridor"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "trailing_drone_along_m": geom["trailing_drone_along_m"],
            }
            phase_idx = 4

        terminal_ok = (
            geom["all_past_finish"]
            and geom["max_slot_error_m"] <= c["hold_slot_error_m"]
            and spacing_ok
            and heading_ok
            and corridor_ok
            and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
        )
        if phase_idx == 4 and terminal_ok:
            reached_phases["cross_finish_line_hold"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_along_m": along,
                "trailing_drone_along_m": geom["trailing_drone_along_m"],
            }
            phase_idx = 5

        if phase_idx == len(PHASE_ORDER) and terminal_ok:
            hold_from = stamp if hold_from is None else hold_from
        else:
            hold_from = None

        final_summary = {
            "centroid_ned_m": geom["centroid_ned_m"],
            "centroid_agl_m": geom["centroid_agl_m"],
            "max_slot_error_m": geom["max_slot_error_m"],
            "max_spacing_error_m": geom["max_spacing_error_m"],
            "max_speed_mps": geom["max_speed_mps"],
            "max_heading_error_deg": geom["max_heading_error_deg"],
            "all_past_finish": geom["all_past_finish"],
        }
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    if not clr_span_visited:
        min_pier_clr_span = 0.0

    checks = {
        "initial_formation": bool(start_summary and start_summary["pass"]),
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "passed_on_right_side": (
            pier_zone_visited
            and clr_span_visited
            and right_side_always_ok
            and min_pier_clr_span >= c["min_pier_lateral_clearance_m"]
        ),
        "altitude_and_corridor_clearance": (
            min_agl >= c["min_agl_m"]
            and max_agl <= c["max_agl_m"]
        ),
        "formation_rigidity_maintained": (
            max_slot_err <= c["max_slot_error_m"]
            and max_spacing_err <= c["neighbor_spacing_error_m"]
            and max_heading_err <= c["heading_error_deg"]
        ),
        "all_crossed_finish_line_and_hold": (
            ever_exited_to_open_area and joint_s >= c["joint_hold_s"]
        ),
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest >= c["min_separation_m"] and downwash_ok,
        "collision_free": not airborne_collisions and not ground_contacts,
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "min_pier_lateral_clearance_m": min_pier_clr_span,
        "min_agl_m": min_agl,
        "max_agl_m": max_agl,
        "max_slot_error_m": max_slot_err,
        "max_spacing_error_m": max_spacing_err,
        "max_heading_error_deg": max_heading_err,
        "all_crossed_finish_line": ever_exited_to_open_area,
        "joint_terminal_hold_s": joint_s,
        "min_separation_m": closest,
        "downwash_safe": downwash_ok,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "centroid_path_length_m": centroid_path_m,
        "path_length_m": path_length,
        "phases_reached": list(reached_phases),
        "phases": reached_phases,
        "start": start_summary,
        "final": final_summary,
    }


def load_trajectory(path):
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.loads(p.read_text(encoding="utf-8"))
    return data["frames"] if isinstance(data, dict) else data


def score_run(directory):
    d = Path(directory)
    task_file = d / "task_spec.json" if (d / "task_spec.json").is_file() else d / "task.json"
    traj_file = d / "trajectory.json" if (d / "trajectory.json").is_file() else d / "trajectory.jsonl"
    return evaluate(load_task_spec(task_file), load_trajectory(traj_file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    define = sub.add_parser("define")
    define.add_argument("output", type=Path)
    define.add_argument("--ground-z", type=float, default=None)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task(ground_z_ned_m=args.ground_z))
    else:
        result = score_run(args.directory)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
