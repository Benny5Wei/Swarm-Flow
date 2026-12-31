"""Role-agnostic, observation-driven evaluator for CoFly-S L1-6 S3 (Cabin_Lake Pier Pavilion Split & Merge)."""
import argparse
import json
import math
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
DATA = BENCH_DIR.parents[3]
_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

sys.path.insert(0, str(BENCH_DIR.parents[1]))
from fleet_geometry import FLEET_COUNTS, configure_fleet, observed_groups
TASK_ID = "L1-6"
DEFAULT_SPEC_PATH = BENCH_DIR / "task_spec.json"

INITIAL_MILESTONE = "initial_united_formation"
PHASE_ORDER = (
    "split_flank_entry",
    "split_flank_cruise_end",
    "rally_zone_rejoin",
    "rally_hold",
)
ALL_MILESTONES = (INITIAL_MILESTONE, *PHASE_ORDER)


def load_task_spec(path=None, drone_count=None):
    p = Path(path) if path is not None else DEFAULT_SPEC_PATH
    task = json.loads(p.read_text(encoding="utf-8"))
    if drone_count is not None and drone_count != task["parameters"]["drone_count"]:
        configure_fleet(task, drone_count, local_to_ned, ned_to_ue_cm)
    return task


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def make_task(split="dev", *, drone_count=None):
    spec = load_task_spec(drone_count=drone_count)
    spec["split"] = split
    return spec


def _axes(heading_deg):
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    return fwd, right


def local_to_ned(site, local):
    fwd_m, right_m, agl_m = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    fwd, right = _axes(site["heading_deg"])
    return [
        hx + fwd_m * fwd[0] + right_m * right[0],
        hy + fwd_m * fwd[1] + right_m * right[1],
        gz - agl_m,
    ]


def ned_to_local(site, world):
    wx, wy, wz = world
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    dx, dy = wx - hx, wy - hy
    fwd, right = _axes(site["heading_deg"])
    return [
        dx * fwd[0] + dy * fwd[1],
        dx * right[0] + dy * right[1],
        gz - wz,
    ]


def ned_to_ue_cm(pt_ned_m):
    return [float(pt_ned_m[0]) * 100.0, float(pt_ned_m[1]) * 100.0, -float(pt_ned_m[2]) * 100.0]


def ue_cm_to_ned(pt_ue_cm):
    return [float(pt_ue_cm[0]) / 100.0, float(pt_ue_cm[1]) / 100.0, -float(pt_ue_cm[2]) / 100.0]


def euler_to_quat_xyzw(roll_deg, pitch_deg, yaw_deg):
    r = math.radians(float(roll_deg)) / 2.0
    p = math.radians(float(pitch_deg)) / 2.0
    y = math.radians(float(yaw_deg)) / 2.0
    sr, cr = math.sin(r), math.cos(r)
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def _abreast_metrics(task, agents, loc, *, check_speed_limit=None):
    c = task["criteria"]
    heading_deg = float(task["site"]["heading_deg"])
    names = tuple(task["agents"])
    ordered = sorted(names, key=lambda n: loc[n][1])
    ys = [loc[n][1] for n in ordered]
    xs = [loc[n][0] for n in ordered]
    zs = [loc[n][2] for n in ordered]
    adj_gaps = [ys[i + 1] - ys[i] for i in range(len(ordered) - 1)]
    long_spread = max(xs) - min(xs)
    vert_spread = max(zs) - min(zs)
    spacing_diff = max(adj_gaps) - min(adj_gaps)
    speeds = {n: math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in names}
    yaws = {n: yaw_degrees(agents[n]["quaternion_xyzw"]) for n in names}
    hdg_errs = {n: abs(wrap(yaws[n] - heading_deg)) for n in names}

    geom_ok = (
        long_spread <= c.get("max_abreast_longitudinal_spread_m", 1.2)
        and vert_spread <= c.get("max_abreast_vertical_spread_m", 0.8)
        and min(adj_gaps) >= c.get("min_abreast_adj_spacing_m", 2.0)
        and max(adj_gaps) <= c.get("max_abreast_adj_spacing_m", 5.5)
        and spacing_diff <= c.get("max_abreast_spacing_diff_m", 1.2)
        and max(hdg_errs.values()) <= c["heading_error_deg"]
    )
    if check_speed_limit is not None:
        geom_ok &= max(speeds.values()) <= check_speed_limit

    per_agent = {
        n: {
            "local_pos_m": loc[n],
            "agl_m": loc[n][2],
            "speed_mps": speeds[n],
            "yaw_deg": yaws[n],
            "heading_error_deg": hdg_errs[n],
            "pass": geom_ok,
        }
        for n in names
    }
    return {
        "pass": geom_ok,
        "longitudinal_spread_m": long_spread,
        "vertical_spread_m": vert_spread,
        "adjacent_gaps_m": adj_gaps,
        "max_speed_mps": max(speeds.values()),
        "max_heading_error_deg": max(hdg_errs.values()),
        "agents": per_agent,
    }


def split_merge_metrics(task, agents):
    site = task["site"]
    c = task["criteria"]
    tc = task["track_corridor"]
    names = tuple(task["agents"])
    loc = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in names}

    positions = {name: agents[name]["position_world_ned_m"] for name in task["agents"]}
    left_pair, right_pair, a_intra, b_intra = observed_groups(task, positions, {n: p[1] for n, p in loc.items()})
    a_ys = [loc[n][1] for n in left_pair]
    b_ys = [loc[n][1] for n in right_pair]
    inter_group_center_sep = abs(sum(b_ys) / len(b_ys) - sum(a_ys) / len(a_ys))
    inter_group_min_gap = min(b_ys) - max(a_ys)

    deadband = c["group_side_deadband_m"]
    split_sides_ok = all(loc[n][1] <= -deadband for n in left_pair) and all(loc[n][1] >= deadband for n in right_pair)

    all_in_rally_zone = all(
        tc["rally_zone_min_forward_m"] <= loc[n][0] <= tc["rally_zone_max_forward_m"]
        and abs(loc[n][1]) <= tc["rally_zone_half_width_m"]
        and tc["rally_zone_min_agl_m"] <= loc[n][2] <= tc["rally_zone_max_agl_m"]
        for n in names
    )

    min_pair = math.inf
    min_dw_margin = math.inf
    dw_violations = 0
    for i, a in enumerate(names):
        pa = agents[a]["position_world_ned_m"]
        for b in names[i + 1:]:
            pb = agents[b]["position_world_ned_m"]
            d3 = math.dist(pa, pb)
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            min_pair = min(min_pair, d3)
            margin = dxy - c["min_separation_m"] if dz < c["z_same_layer_m"] else max(dxy - c["downwash_r_m"], dz - c["downwash_h_m"])
            min_dw_margin = min(min_dw_margin, margin)
            if margin < 0.0:
                dw_violations += 1

    xs = [loc[n][0] for n in names]
    ys = [loc[n][1] for n in names]
    zs = [loc[n][2] for n in names]
    return {
        "left_pair": left_pair,
        "right_pair": right_pair,
        "mean_forward_m": sum(xs) / len(xs),
        "mean_right_m": sum(ys) / len(ys),
        "mean_agl_m": sum(zs) / len(zs),
        "lateral_span_m": max(ys) - min(ys),
        "inter_group_center_sep_m": inter_group_center_sep,
        "inter_group_min_lateral_gap_m": inter_group_min_gap,
        "group_a_intra_dist_m": a_intra,
        "group_b_intra_dist_m": b_intra,
        "roster_sides_ok": split_sides_ok,
        "all_in_rally_zone": all_in_rally_zone,
        "min_pair_m": min_pair,
        "min_downwash_margin_m": min_dw_margin,
        "downwash_violations": dw_violations,
        "local_by_drone": loc,
    }


class _FlankWindow:
    """Track one uninterrupted partition and keep metrics from a qualifying window."""

    def __init__(self, criteria, center):
        self.criteria = criteria
        self.center = center
        self.partition = None
        self.entered = False
        self.complete = False
        self.duration = self.advance = self.min_gap = 0.0

    def update(self, geom, stamp):
        c = self.criteria
        gap = geom["inter_group_min_lateral_gap_m"]
        split = (
            geom["roster_sides_ok"]
            and gap >= c["min_inter_group_lateral_sep_m"]
            and geom["inter_group_center_sep_m"] >= c["min_inter_group_lateral_sep_m"]
            and geom["group_a_intra_dist_m"] <= c["max_intra_group_dist_m"]
            and geom["group_b_intra_dist_m"] <= c["max_intra_group_dist_m"]
        )
        pair = (geom["left_pair"], geom["right_pair"])
        forward = geom["mean_forward_m"]
        if not split or pair != self.partition:
            if self.complete:
                self.partition = None
                return
            self.entered = False
            self.partition = pair if split else None
            self.start_ns = stamp
            self.start_forward = forward
            self.window_gap = gap
        if not split:
            return

        self.entered |= forward >= 4.0
        self.window_gap = min(self.window_gap, gap)
        duration = (stamp - self.start_ns) / 1e9
        advance = forward - self.start_forward
        qualifies = (
            duration >= c["min_flank_hold_s"]
            and advance >= c["min_flank_advance_m"]
            and self.start_forward <= self.center <= forward - 1.0
        )
        if qualifies or (not self.complete and duration >= self.duration):
            self.duration, self.advance, self.min_gap = duration, advance, self.window_gap
        self.complete |= qualifies


def evaluate(task, frames):
    if isinstance(frames, dict):
        frames = frames["frames"]
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    score = _SplitMergeScore(task, frames)
    for index, frame in enumerate(frames):
        score.observe(index, frame)
    return score.result()


class _SplitMergeScore:
    def __init__(self, task, frames):
        self.task = task
        self.frames = frames
        c = self.task["criteria"]
        self.tc = self.task["track_corridor"]
        self.first_ns = self.frames[0]["simulation_timestamp_ns"]
        self.previous = self.first_ns
        self.timestamps_ok = True
        self.max_gap_s = 0.0
        self.closest = math.inf
        self.min_dw_margin = math.inf
        self.dw_violations_total = 0
        self.collisions = set()
        self.names = tuple(task["agents"])
        roster = tuple(task["roster"].values())
        members = [name for group in roster for name in group]
        if (len(roster) != 2 or not all(roster) or sorted(members) != sorted(self.names)
                or task["parameters"]["drone_count"] != len(self.names)
                or any(task["agents"][name]["group"] != group
                       for group, names in task["roster"].items() for name in names)):
            raise ValueError("A fleet requires two nonempty assigned groups covering every aircraft once")
        self.path_length = dict.fromkeys(self.names, 0.0)
        self.last_position = {}

        self.phase_idx = 0
        self.reached_phases = {}
        self.start_metrics = None
        self.initial_united_ok = False

        self.flank = _FlankWindow(c, self.tc["center_circle_forward_m"])
        self.max_inter_group_sep_m = 0.0
        self.split_violation_in_flank = False

        self.hold_from = None
        self.final_metrics = None

    def observe(self, index, frame):
        c = self.task["criteria"]
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - self.first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(self.names):
            raise ValueError("Every synchronized sample must contain the configured aircraft roster")
        gap = (stamp - self.previous) / 1e9
        if index > 0:
            self.max_gap_s = max(self.max_gap_s, gap)
        self.timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        geom = split_merge_metrics(self.task, agents)
        loc = geom["local_by_drone"]
        self.closest = min(self.closest, geom["min_pair_m"])
        self.min_dw_margin = min(self.min_dw_margin, geom["min_downwash_margin_m"])
        self.dw_violations_total += geom["downwash_violations"]
        self.max_inter_group_sep_m = max(self.max_inter_group_sep_m, geom["inter_group_min_lateral_gap_m"])

        if index == 0:
            start_ab = _abreast_metrics(self.task, agents, loc, check_speed_limit=c["max_start_speed_mps"])
            self.start_metrics = start_ab["agents"]
            self.initial_united_ok = (
                start_ab["pass"]
                and -2.0 <= geom["mean_forward_m"] <= 4.0
                and abs(geom["mean_right_m"]) <= 3.0
                and self.tc["rally_zone_min_agl_m"] <= geom["mean_agl_m"] <= self.tc["rally_zone_max_agl_m"]
                and geom["inter_group_min_lateral_gap_m"] <= c["max_united_inter_group_gap_m"]
            )
            if self.initial_united_ok:
                self.reached_phases[INITIAL_MILESTONE] = {
                    "frame": 0,
                    "t_s": 0.0,
                    "lateral_span_m": geom["lateral_span_m"],
                    "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
                }

        self.flank.update(geom, stamp)
        if self.phase_idx == 1 and self.flank.start_ns == stamp:
            self.reached_phases.pop("split_flank_entry")
            self.phase_idx = 0

        if self.tc["flank_entry_forward_m"] + 2.0 <= geom["mean_forward_m"] <= self.tc["flank_end_forward_m"] - 1.0:
            if not geom["roster_sides_ok"]:
                self.split_violation_in_flank = True

        if self.phase_idx == 0 and self.initial_united_ok and self.flank.entered:
            self.reached_phases["split_flank_entry"] = {
                "frame": index,
                "t_s": t_s,
                "left_pair": list(geom["left_pair"]),
                "right_pair": list(geom["right_pair"]),
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
            }
            self.phase_idx = 1

        if self.phase_idx == 1 and self.flank.complete:
            self.reached_phases["split_flank_cruise_end"] = {
                "frame": index,
                "t_s": t_s,
                "left_pair": list(geom["left_pair"]),
                "right_pair": list(geom["right_pair"]),
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
                "mean_forward_m": geom["mean_forward_m"],
            }
            self.phase_idx = 2

        rally_ab = _abreast_metrics(self.task, agents, loc, check_speed_limit=None)
        if self.phase_idx == 2 and geom["all_in_rally_zone"] and rally_ab["pass"]:
            self.reached_phases["rally_zone_rejoin"] = {
                "frame": index,
                "t_s": t_s,
                "mean_forward_m": geom["mean_forward_m"],
                "lateral_span_m": geom["lateral_span_m"],
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
            }
            self.phase_idx = 3

        rally_hold_ab = _abreast_metrics(self.task, agents, loc, check_speed_limit=c["max_hold_speed_mps"])
        self.final_metrics = rally_hold_ab["agents"]
        if self.phase_idx == 3 and geom["all_in_rally_zone"] and rally_hold_ab["pass"]:
            self.reached_phases["rally_hold"] = {
                "frame": index,
                "t_s": t_s,
                "max_speed_mps": rally_hold_ab["max_speed_mps"],
                "max_heading_error_deg": rally_hold_ab["max_heading_error_deg"],
                "inter_group_lateral_gap_m": geom["inter_group_min_lateral_gap_m"],
            }
            self.phase_idx = 4

        if self.phase_idx == len(PHASE_ORDER) and geom["all_in_rally_zone"] and rally_hold_ab["pass"]:
            if self.hold_from is None:
                self.hold_from = stamp
        else:
            self.hold_from = None

        for name in self.names:
            agent = agents[name]
            if type(agent["collision"]) is not bool:
                raise ValueError("Missing collision observation")
            if agent["collision"]:
                self.collisions.add(name)
            p = agent["position_world_ned_m"]
            if name in self.last_position:
                self.path_length[name] += math.dist(self.last_position[name], p)
            self.last_position[name] = p
            self.timestamps_ok &= agent["camera"]["simulation_timestamp_ns"] == stamp
        self.previous = stamp

    def result(self):
        c = self.task["criteria"]
        joint_s = (self.previous - self.hold_from) / 1e9 if self.hold_from is not None else 0.0
        final_geom = split_merge_metrics(self.task, self.frames[-1]["agents"])

        checks = {
            "initial_united_formation": self.initial_united_ok,
            "ordered_milestones_reached": self.phase_idx == len(PHASE_ORDER),
            "roster_side_membership": (
                not self.split_violation_in_flank
                and "split_flank_entry" in self.reached_phases
                and "split_flank_cruise_end" in self.reached_phases
            ),
            "inter_group_separation_hold": self.flank.complete,
            "rally_zone_rejoin_hold": joint_s >= c["joint_hold_s"] and final_geom["all_in_rally_zone"],
            "continuous_synchronized_sampling": self.timestamps_ok,
            "separation": self.closest >= c["min_separation_m"],
            "downwash_safe": self.dw_violations_total == 0 and self.min_dw_margin >= 0.0,
            "collision_free": not self.collisions,
        }
        return {
            "success": all(checks.values()),
            "task_id": self.task.get("task_id", TASK_ID),
            "parent_task_id": self.task.get("parent_task_id", TASK_ID),
            "variant_id": self.task.get("variant_id", "s3_fishing_village"),
            "scene_slot": self.task.get("scene_slot", "S3"),
            "scene_id": self.task.get("scene_id", "fishing_village"),
            "checks": checks,
            "frames": len(self.frames),
            "duration_s": (self.previous - self.first_ns) / 1e9,
            "max_sample_gap_s": self.max_gap_s,
            "flank_split": {
                "max_continuous_hold_s": self.flank.duration,
                "required_hold_s": c["min_flank_hold_s"],
                "forward_advance_during_hold_m": self.flank.advance,
                "max_inter_group_lateral_gap_m": self.max_inter_group_sep_m,
                "min_inter_group_lateral_gap_during_hold_m": self.flank.min_gap,
                "split_violation_in_flank": self.split_violation_in_flank,
            },
            "joint_terminal_hold_s": joint_s,
            "milestones_reached": [m for m in ALL_MILESTONES if m in self.reached_phases],
            "milestones": self.reached_phases,
            "final_formation": {
                "all_in_rally_zone": final_geom["all_in_rally_zone"],
                "lateral_span_m": final_geom["lateral_span_m"],
                "inter_group_lateral_gap_m": final_geom["inter_group_min_lateral_gap_m"],
                "max_speed_mps": max(m["speed_mps"] for m in self.final_metrics.values()),
                "max_heading_error_deg": max(m["heading_error_deg"] for m in self.final_metrics.values()),
                "agents": self.final_metrics,
            },
            "min_separation_m": self.closest,
            "min_downwash_margin_m": self.min_dw_margin,
            "downwash_violations": self.dw_violations_total,
            "collisions": sorted(self.collisions),
            "path_length_m": self.path_length,
            "start": self.start_metrics,
        }


def _load_frames(directory):
    json_path = directory / "trajectory.json"
    jsonl_path = directory / "trajectory.jsonl"
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        return payload["frames"] if isinstance(payload, dict) else payload
    if jsonl_path.is_file():
        return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise FileNotFoundError(f"Neither trajectory.json nor trajectory.jsonl found in {directory}")


def score_run(directory, spec_path=None):
    directory = Path(directory)
    if spec_path is not None:
        task = load_task_spec(spec_path)
    elif (directory / "task_spec.json").is_file():
        task = load_task_spec(directory / "task_spec.json")
    elif (directory / "task.json").is_file():
        task = load_task_spec(directory / "task.json")
    else:
        task = load_task_spec()
    return evaluate(task, _load_frames(directory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p_def = sub.add_parser("define")
    p_def.add_argument("output", type=Path)
    p_def.add_argument("--drone-count", type=int, choices=FLEET_COUNTS)
    p_score = sub.add_parser("score")
    p_score.add_argument("directory", type=Path)
    p_score.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task(drone_count=args.drone_count))
    else:
        result = score_run(args.directory, spec_path=args.spec)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
