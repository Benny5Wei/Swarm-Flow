"""Score the continuous column-to-abreast transition through a City Sample alley."""
import argparse
import copy
from itertools import permutations
import json
import math
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
DATA = BENCH_DIR.parents[1]
_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

TASK_ID = "L1-5"
DEFAULT_SPEC_PATH = BENCH_DIR / "task_spec.json"

PHASE_ORDER = (
    "initial_column_formation",
    "column_through_passage",
    "post_passage_morph_started",
    "abreast_line_formed",
    "continued_abreast_forward_cruise",
)


def load_task_spec(path=None):
    """Load the frozen CoFly-S L1-5 task specification JSON."""
    p = Path(path) if path is not None else DEFAULT_SPEC_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def roster(task):
    """Use the same configured participants for capture and both formation templates."""
    names = tuple(task["parameters"]["drone_names"])
    if len(names) not in (3, 4) or len(set(names)) != len(names):
        raise ValueError("Alley morph requires three or four distinct drones")
    for phase in ("column", "abreast"):
        if set(task["formations"][phase]["slots_body_m"]) != set(names):
            raise ValueError(f"{phase} slots do not match the drone roster")
    return names


NAMES = roster(load_task_spec())


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def make_task(ground_z_ned_m=None, split="dev"):
    """Build a task specification copy optionally updated with live measured ground_z_ned_m."""
    spec = copy.deepcopy(load_task_spec())
    spec["split"] = split
    if ground_z_ned_m is not None:
        gz = float(ground_z_ned_m)
        spec["site"]["ground_z_ned_m"] = gz
        spec["parameters"]["nominal_agl_m"] = gz - float(spec["parameters"]["flight_z_ned_m"])
    return spec


def yaw_quat(yaw_deg, pitch_deg=0.0):
    """Build NED quaternion xyzw from yaw (deg, +N->+E) and pitch (deg, +up/-down)."""
    hy = math.radians(float(yaw_deg)) / 2.0
    hp = math.radians(float(pitch_deg)) / 2.0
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
    """Map body-frame offset (forward, right, up) into world NED around center_ned."""
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def world_to_body_offset(origin_ned, heading_deg, point_ned):
    """Project world NED point into body-aligned (forward_m, right_m, up_m) relative to origin_ned."""
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    dx = point_ned[0] - origin_ned[0]
    dy = point_ned[1] - origin_ned[1]
    return [
        dx * fwd_ax[0] + dy * fwd_ax[1],
        dx * right_ax[0] + dy * right_ax[1],
        origin_ned[2] - point_ned[2],
    ]


def forward_speed_mps(heading_deg, vel_ned):
    """Scalar velocity projection along the departure heading."""
    fwd_ax, _, _ = heading_axes(heading_deg)
    return float(vel_ned[0]) * fwd_ax[0] + float(vel_ned[1]) * fwd_ax[1]


def _circular_mean_deg(angles_deg):
    sx = sum(math.cos(math.radians(a)) for a in angles_deg)
    sy = sum(math.sin(math.radians(a)) for a in angles_deg)
    return math.degrees(math.atan2(sy, sx))


def _best_formation_slot_errors(positions, ref_center, heading_deg, slot_bodies):
    """Permutation-invariant slot matching around ref_center for telemetry inspection."""
    targets = [body_slot_to_ned(ref_center, heading_deg, sb) for sb in slot_bodies]
    best_max = math.inf
    best_errs = None
    for perm in permutations(targets):
        errs = {n: math.dist(positions[n], t) for n, t in zip(positions, perm, strict=True)}
        mx = max(errs.values())
        if mx < best_max:
            best_max = mx
            best_errs = errs
    return best_errs


def _downwash_safe(positions, c):
    names = tuple(positions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                if dxy < c["min_separation_m"]:
                    return False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                return False
    return True


def world_to_route(site, north_east_down):
    return world_to_body_offset(site["origin_ned_m"], site["heading_deg"], north_east_down)


def frame_geometry(task, agents, *, ref_heading_deg=None):
    """Compute permutation-invariant formations, forward speeds, and alley clearance."""
    site = task["site"]
    c = task["criteria"]
    ground_z = float(site["ground_z_ned_m"])
    nominal_heading = float(site["heading_deg"])
    heading_deg = nominal_heading if ref_heading_deg is None else float(ref_heading_deg)
    target_z = float(task["parameters"]["flight_z_ned_m"])

    passage = site["passage"]
    entry, exit = passage["forward_range_m"]
    left_wall, right_wall = passage["right_range_m"]
    pad = float(c["passage_zone_pad_m"])

    names = tuple(task["parameters"]["drone_names"])
    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in names}
    centroid = [sum(positions[n][k] for n in names) / len(names) for k in range(3)]
    ref_center = [centroid[0], centroid[1], target_z]

    col_slots = [task["formations"]["column"]["slots_body_m"][n] for n in names]
    abr_slots = [task["formations"]["abreast"]["slots_body_m"][n] for n in names]
    col_errs = _best_formation_slot_errors(positions, ref_center, heading_deg, col_slots)
    abr_errs = _best_formation_slot_errors(positions, ref_center, heading_deg, abr_slots)

    body_coords = {}
    fwd_speeds = {}
    speeds = {}
    heading_errs = {}
    agls = {}
    in_passage = {}
    passage_clear_by_drone = {}
    passage_violations = {}
    progress = []

    for name in names:
        pos = positions[name]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        body_coords[name] = world_to_body_offset(ref_center, heading_deg, pos)
        fwd_speeds[name] = forward_speed_mps(heading_deg, vel)
        speeds[name] = math.hypot(*vel)
        heading_errs[name] = abs(wrap(yaw - heading_deg))
        agls[name] = ground_z - pos[2]
        forward, right, _ = world_to_route(site, pos)
        progress.append(forward)
        in_band = entry - pad <= forward <= exit + pad
        in_passage[name] = in_band
        passage_clear_by_drone[name] = not in_band or left_wall <= right <= right_wall
        if not passage_clear_by_drone[name]:
            passage_violations[name] = {
                "position_ned_m": pos,
                "side_margin_m": min(right - left_wall, right_wall - right),
            }

    fwd_vals = [body_coords[n][0] for n in names]
    right_vals = [body_coords[n][1] for n in names]
    z_vals = [positions[n][2] for n in names]

    fwd_sorted = sorted(fwd_vals, reverse=True)
    order_gaps = [fwd_sorted[i] - fwd_sorted[i + 1] for i in range(len(fwd_sorted) - 1)]
    right_sorted = sorted(right_vals)
    lateral_gaps = [right_sorted[i + 1] - right_sorted[i] for i in range(len(right_sorted) - 1)]

    min_pair = math.inf
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = math.dist(positions[a], positions[b])
            pairwise[f"{a}-{b}"] = d
            min_pair = min(min_pair, d)

    return {
        "centroid_ned_m": centroid,
        "centroid_forward_m": sum(progress) / len(progress),
        "centroid_agl_m": ground_z - centroid[2],
        "centroid_fwd_speed_mps": sum(fwd_speeds.values()) / len(names),
        "min_agent_fwd_speed_mps": min(fwd_speeds.values()),
        "fwd_speeds_mps": fwd_speeds,
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "column_slot_errors_m": col_errs,
        "max_column_slot_error_m": max(col_errs.values()),
        "abreast_slot_errors_m": abr_errs,
        "max_abreast_slot_error_m": max(abr_errs.values()),
        "lateral_span_m": max(right_vals) - min(right_vals),
        "longitudinal_span_m": max(fwd_vals) - min(fwd_vals),
        "z_spread_m": max(z_vals) - min(z_vals),
        "order_gaps_m": order_gaps,
        "min_order_gap_m": min(order_gaps),
        "max_order_gap_m": max(order_gaps),
        "order_gap_spread_m": max(order_gaps) - min(order_gaps),
        "lateral_gaps_m": lateral_gaps,
        "min_lateral_gap_m": min(lateral_gaps),
        "max_lateral_gap_m": max(lateral_gaps),
        "lateral_gap_spread_m": max(lateral_gaps) - min(lateral_gaps),
        "heading_errors_deg": heading_errs,
        "max_heading_error_deg": max(heading_errs.values()),
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "max_agl_m": max(agls.values()),
        "trailing_forward_m": min(progress),
        "all_upstream_of_passage": max(progress) < entry,
        "any_in_passage": any(in_passage.values()),
        "all_passage_clear": all(passage_clear_by_drone.values()),
        "passage_violations": passage_violations,
        "all_past_passage_exit": min(progress) >= exit + pad,
        "pairwise_m": pairwise,
        "min_pair_m": min_pair,
    }


def formation_matches(geom, c):
    agl_ok = c["min_agl_m"] <= geom["min_agl_m"] <= geom["max_agl_m"] <= c["max_agl_m"]
    z_spread_ok = geom["z_spread_m"] <= float(c["formation_max_z_spread_m"])
    heading_ok = geom["max_heading_error_deg"] <= float(c["heading_error_deg"])

    column_ok = (
        z_spread_ok
        and geom["lateral_span_m"] <= float(c["column_max_lateral_span_m"])
        and float(c["column_min_order_gap_m"]) <= geom["min_order_gap_m"]
        and geom["max_order_gap_m"] <= float(c["column_max_order_gap_m"])
        and geom["order_gap_spread_m"] <= float(c["column_max_order_gap_spread_m"])
        and heading_ok
        and agl_ok
    )
    abreast_ok = (
        z_spread_ok
        and float(c["abreast_min_lateral_span_m"]) <= geom["lateral_span_m"] <= float(c["abreast_max_lateral_span_m"])
        and geom["longitudinal_span_m"] <= float(c["abreast_max_longitudinal_span_m"])
        and geom["min_lateral_gap_m"] >= float(c["min_separation_m"])
        and geom["max_lateral_gap_m"] <= float(c["abreast_max_spacing_m"])
        and geom["lateral_gap_spread_m"] <= float(c["abreast_max_spacing_spread_m"])
        and heading_ok
        and agl_ok
    )
    return column_ok, abreast_ok


def evaluate(task, frames):
    """Score the synchronized telemetry for CoFly-S L1-5."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    score = _MorphScore(task, frames)
    for index, frame in enumerate(frames):
        score.observe(index, frame)
    return score.result()


class _MorphScore:
    def __init__(self, task, frames):
        self.task = task
        self.names = roster(task)
        self.frames = frames
        c = self.task["criteria"]
        self.site = self.task["site"]
        nominal_heading = float(self.site["heading_deg"])
        self.nominal_agl = float(self.task["parameters"]["nominal_agl_m"])

        first_agents = self.frames[0]["agents"]
        if set(first_agents) != set(self.names):
            raise ValueError(f"Frame 0: expected {self.names}, got {sorted(first_agents)}")
        self.ref_heading_deg = _circular_mean_deg(
            [yaw_degrees(first_agents[n]["quaternion_xyzw"]) for n in self.names]
        )
        self.heading_aligned_to_city = abs(wrap(self.ref_heading_deg - nominal_heading)) <= float(c["start_heading_error_deg"])

        self.first_ns = self.frames[0]["simulation_timestamp_ns"]
        self.prev_ns = self.first_ns
        self.timestamps_ok = True
        self.max_gap_s = 0.0
        self.closest_3d = math.inf
        self.downwash_ok = True
        self.airborne_collisions, self.ground_contacts = set(), set()
        self.path_length = dict.fromkeys(self.names, 0.0)
        self.last_pos = {}

        self.min_agl_overall = math.inf
        self.max_agl_overall = -math.inf

        self.reached_phases = {}
        self.phase_idx = 0
        self.start_summary = None

        self.passage_entered = False
        self.passage_clearance_ok = True
        self.first_passage_violation = None
        self.column_maintained_until_passage_exit = True
        self.cruising = False
        self.stalls = dict.fromkeys(self.names, 0.0)
        self.passage_passage_min_center_speed = math.inf
        self.passage_passage_min_agent_speed = math.inf
        self.passage_passage_max_lat_span = 0.0
        self.passage_passage_frames = 0

        self.morph_frames = 0
        self.morph_min_center_speed = math.inf
        self.morph_min_agent_speed = math.inf
        self.morph_speed_ok = True
        self.morph_min_sep = math.inf

        self.post_morph_cruise_frames = 0
        self.post_morph_cruise_dist_m = 0.0
        self.post_morph_prev_forward = None
        self.post_morph_min_center_speed = math.inf
        self.post_morph_min_agent_speed = math.inf
        self.post_morph_min_span = math.inf
        self.post_morph_max_long_span = 0.0
        self.post_morph_speed_ok = True
        self.post_morph_formation_ok = True

    def observe(self, index, frame):
        c = self.task["criteria"]
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - self.first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(self.names):
            raise ValueError(f"Frame {index}: expected {self.names}, got {sorted(agents)}")

        gap = (stamp - self.prev_ns) / 1e9
        if index > 0:
            self.max_gap_s = max(self.max_gap_s, gap)
        self.timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap <= float(c["max_sample_gap_s"]))
        self.prev_ns = stamp

        points = {}
        for name in self.names:
            row = agents[name]
            if type(row["collision"]) is not bool:
                raise ValueError(f"Frame {index} {name}: missing boolean collision")
            p = row["position_world_ned_m"]
            agl = float(self.site["ground_z_ned_m"]) - p[2]
            if row["collision"]:
                (self.airborne_collisions if agl > float(c["ground_contact_margin_m"]) else self.ground_contacts).add(name)
            if name in self.last_pos:
                self.path_length[name] += math.dist(self.last_pos[name], p)
            self.last_pos[name] = p
            points[name] = p
            self.timestamps_ok &= row["camera"]["simulation_timestamp_ns"] == stamp

        geom = frame_geometry(self.task, agents, ref_heading_deg=self.ref_heading_deg)
        self.min_agl_overall = min(self.min_agl_overall, geom["min_agl_m"])
        self.max_agl_overall = max(self.max_agl_overall, geom["max_agl_m"])
        self.closest_3d = min(self.closest_3d, geom["min_pair_m"])
        self.downwash_ok &= _downwash_safe(points, c)

        column_ok, abreast_ok = formation_matches(geom, c)

        if not geom["all_passage_clear"]:
            self.passage_clearance_ok = False
            if self.first_passage_violation is None:
                self.first_passage_violation = {"frame":index,"t_s":t_s,"agents":geom["passage_violations"]}
        if geom["any_in_passage"]:
            self.passage_entered = True
            self.passage_passage_frames += 1
            self.passage_passage_min_center_speed = min(self.passage_passage_min_center_speed, geom["centroid_fwd_speed_mps"])
            self.passage_passage_min_agent_speed = min(self.passage_passage_min_agent_speed, geom["min_agent_fwd_speed_mps"])
            self.passage_passage_max_lat_span = max(self.passage_passage_max_lat_span, geom["lateral_span_m"])

        # Phase 0: initial single-file column upstream of the alley
        if index == 0:
            start_agl_err = max(abs(a - self.nominal_agl) for a in geom["agls_m"].values())
            start_ok = (
                self.heading_aligned_to_city
                and geom["all_upstream_of_passage"]
                and column_ok
                and geom["lateral_span_m"] <= float(c["start_max_lateral_span_m"])
                and start_agl_err <= float(c["start_agl_error_m"])
                and geom["max_speed_mps"] <= float(c["start_speed_mps"])
                and geom["max_heading_error_deg"] <= float(c["start_heading_error_deg"])
            )
            self.start_summary = {
                "centroid_ned_m": geom["centroid_ned_m"],
                "centroid_agl_m": geom["centroid_agl_m"],
                "lateral_span_m": geom["lateral_span_m"],
                "longitudinal_span_m": geom["longitudinal_span_m"],
                "min_order_gap_m": geom["min_order_gap_m"],
                "max_speed_mps": geom["max_speed_mps"],
                "max_heading_error_deg": geom["max_heading_error_deg"],
                "all_upstream_of_passage": geom["all_upstream_of_passage"],
                "pass": start_ok,
            }
            if start_ok and self.phase_idx == 0:
                self.reached_phases["initial_column_formation"] = {
                    "frame": index,
                    "t_s": t_s,
                    "centroid_forward_m": geom["centroid_forward_m"],
                    "lateral_span_m": geom["lateral_span_m"],
                }
                self.phase_idx = 1

        # Strict column enforcement before and while passing through the alley (no pre-passage morphing!)
        if self.phase_idx == 1:
            self.cruising |= self.passage_entered or geom["centroid_fwd_speed_mps"] >= c["min_cruise_center_speed_mps"]
            if self.cruising:
                for name, speed in geom["fwd_speeds_mps"].items():
                    prev = self.frames[index - 1]["agents"][name]["position_world_ned_m"]
                    progress = world_to_body_offset(prev, self.ref_heading_deg, points[name])[0]
                    moving = speed > c["stall_speed_mps"] and progress > c["stall_speed_mps"] * gap
                    self.stalls[name] = 0.0 if moving else self.stalls[name] + gap
                    if self.stalls[name] > c["max_stall_s"]:
                        self.column_maintained_until_passage_exit = False
                        self.morph_speed_ok = False

        if not geom["all_past_passage_exit"]:
            if not column_ok:
                self.column_maintained_until_passage_exit = False

        # Phase 1 -> 2: all drones exit the alley in continuous forward column
        if (
            self.phase_idx == 1
            and self.passage_entered
            and self.passage_clearance_ok
            and self.column_maintained_until_passage_exit
            and geom["all_past_passage_exit"]
            and column_ok
            and geom["centroid_fwd_speed_mps"] >= float(c["min_morph_center_speed_mps"])
            and geom["min_agent_fwd_speed_mps"] >= float(c["min_morph_agent_speed_mps"])
        ):
            self.reached_phases["column_through_passage"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_forward_m": geom["centroid_forward_m"],
                "trailing_forward_m": geom["trailing_forward_m"],
                "lateral_span_m": geom["lateral_span_m"],
                "centroid_fwd_speed_mps": geom["centroid_fwd_speed_mps"],
            }
            self.phase_idx = 2

        self._morph(index, t_s, geom, abreast_ok)

    def _morph(self, index, t_s, geom, abreast_ok):
        c = self.task["criteria"]
        if self.phase_idx in (2, 3):
            self.morph_frames += 1
            self.morph_min_center_speed = min(self.morph_min_center_speed, geom["centroid_fwd_speed_mps"])
            self.morph_min_agent_speed = min(self.morph_min_agent_speed, geom["min_agent_fwd_speed_mps"])
            self.morph_min_sep = min(self.morph_min_sep, geom["min_pair_m"])
            if (
                geom["centroid_fwd_speed_mps"] < float(c["min_morph_center_speed_mps"])
                or geom["min_agent_fwd_speed_mps"] < float(c["min_morph_agent_speed_mps"])
            ):
                self.morph_speed_ok = False

        # Phase 2 -> 3: lateral expansion starts downstream of passage without stopping
        if (
            self.phase_idx == 2
            and geom["all_past_passage_exit"]
            and geom["lateral_span_m"] >= float(c["morph_trigger_lateral_span_m"])
            and self.morph_speed_ok
        ):
            self.reached_phases["post_passage_morph_started"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_forward_m": geom["centroid_forward_m"],
                "lateral_span_m": geom["lateral_span_m"],
                "centroid_fwd_speed_mps": geom["centroid_fwd_speed_mps"],
            }
            self.phase_idx = 3

        # Phase 3 -> 4: wide line-abreast formation achieved while still moving forward
        if (
            self.phase_idx == 3
            and geom["all_past_passage_exit"]
            and abreast_ok
            and geom["centroid_fwd_speed_mps"] >= float(c["min_morph_center_speed_mps"])
            and geom["min_agent_fwd_speed_mps"] >= float(c["min_morph_agent_speed_mps"])
        ):
            self.reached_phases["abreast_line_formed"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_forward_m": geom["centroid_forward_m"],
                "lateral_span_m": geom["lateral_span_m"],
                "longitudinal_span_m": geom["longitudinal_span_m"],
                "min_lateral_gap_m": geom["min_lateral_gap_m"],
                "centroid_fwd_speed_mps": geom["centroid_fwd_speed_mps"],
            }
            self.post_morph_prev_forward = geom["centroid_forward_m"]
            self.phase_idx = 4

        # Phase 4 -> 5: continued forward cruise in wide abreast line for >= min_post_morph_cruise_dist_m
        elif self.phase_idx >= 4:
            self.post_morph_cruise_frames += 1
            self.post_morph_min_center_speed = min(self.post_morph_min_center_speed, geom["centroid_fwd_speed_mps"])
            self.post_morph_min_agent_speed = min(self.post_morph_min_agent_speed, geom["min_agent_fwd_speed_mps"])
            self.post_morph_min_span = min(self.post_morph_min_span, geom["lateral_span_m"])
            self.post_morph_max_long_span = max(self.post_morph_max_long_span, geom["longitudinal_span_m"])

            # Only require continuous forward cruise & formation until min_post_morph_cruise_dist_m is reached;
            # once the required downstream cruise leg has completed, hold/deceleration or continued flight is valid.
            if self.phase_idx == 4:
                if not abreast_ok:
                    self.post_morph_formation_ok = False
                if (
                    geom["centroid_fwd_speed_mps"] < float(c["min_cruise_center_speed_mps"])
                    or geom["min_agent_fwd_speed_mps"] < float(c["min_cruise_agent_speed_mps"])
                ):
                    self.post_morph_speed_ok = False
                forward = geom["centroid_forward_m"]
                if self.post_morph_prev_forward is not None:
                    self.post_morph_cruise_dist_m += forward - self.post_morph_prev_forward
                self.post_morph_prev_forward = forward
                if (
                    self.post_morph_formation_ok
                    and self.post_morph_speed_ok
                    and self.post_morph_cruise_dist_m >= float(c["min_post_morph_cruise_dist_m"])
                ):
                    self.reached_phases["continued_abreast_forward_cruise"] = {
                        "frame": index,
                        "t_s": t_s,
                        "centroid_forward_m": forward,
                        "post_morph_cruise_dist_m": self.post_morph_cruise_dist_m,
                        "lateral_span_m": geom["lateral_span_m"],
                        "centroid_fwd_speed_mps": geom["centroid_fwd_speed_mps"],
                    }
                    self.phase_idx = 5

    def result(self):
        c = self.task["criteria"]
        final_geom = frame_geometry(self.task, self.frames[-1]["agents"], ref_heading_deg=self.ref_heading_deg)
        final_summary = {
            "centroid_ned_m": final_geom["centroid_ned_m"],
            "centroid_agl_m": final_geom["centroid_agl_m"],
            "lateral_span_m": final_geom["lateral_span_m"],
            "longitudinal_span_m": final_geom["longitudinal_span_m"],
            "min_lateral_gap_m": final_geom["min_lateral_gap_m"],
            "lateral_gap_spread_m": final_geom["lateral_gap_spread_m"],
            "centroid_fwd_speed_mps": final_geom["centroid_fwd_speed_mps"],
            "max_heading_error_deg": final_geom["max_heading_error_deg"],
        }

        checks = {
            "initial_column_formation": bool(self.start_summary and self.start_summary["pass"]),
            "column_maintained_through_passage": (
                self.passage_entered
                and self.passage_clearance_ok
                and self.column_maintained_until_passage_exit
                and "column_through_passage" in self.reached_phases
            ),
            "morph_forward_speed_maintained": (
                self.morph_frames > 0
                and self.morph_speed_ok
                and "post_passage_morph_started" in self.reached_phases
            ),
            "abreast_line_formed_downstream": "abreast_line_formed" in self.reached_phases,
            "continued_abreast_forward_cruise": (
                self.post_morph_cruise_frames > 0
                and self.post_morph_formation_ok
                and self.post_morph_speed_ok
                and self.post_morph_cruise_dist_m >= float(c["min_post_morph_cruise_dist_m"])
                and "continued_abreast_forward_cruise" in self.reached_phases
            ),
            "ordered_milestones_reached": self.phase_idx == len(PHASE_ORDER),
            "altitude_and_corridor_clearance": (
                self.passage_clearance_ok
                and float(c["min_agl_m"]) <= self.min_agl_overall <= self.max_agl_overall <= float(c["max_agl_m"])
            ),
            "continuous_synchronized_sampling": self.timestamps_ok,
            "separation_and_downwash": self.closest_3d >= float(c["min_separation_m"]) and self.downwash_ok,
            "collision_free": not self.airborne_collisions and not self.ground_contacts,
        }

        return {
            "success": all(checks.values()),
            "task_id": TASK_ID,
            "checks": checks,
            "frames": len(self.frames),
            "duration_s": (self.prev_ns - self.first_ns) / 1e9,
            "max_sample_gap_s": self.max_gap_s,
            "ref_heading_deg": self.ref_heading_deg,
            "passage": {
                "forward_range_m": self.site["passage"]["forward_range_m"],
                "frames_in_passage": self.passage_passage_frames,
                "clearance_ok": self.passage_clearance_ok,
                "first_clearance_violation": self.first_passage_violation,
                "column_ok_until_exit": self.column_maintained_until_passage_exit,
                "min_center_fwd_speed_mps": self.passage_passage_min_center_speed if self.passage_passage_frames else None,
                "min_agent_fwd_speed_mps": self.passage_passage_min_agent_speed if self.passage_passage_frames else None,
                "max_lateral_span_m": self.passage_passage_max_lat_span if self.passage_passage_frames else None,
            },
            "morph": {
                "frames": self.morph_frames,
                "min_center_fwd_speed_mps": self.morph_min_center_speed if self.morph_frames else None,
                "min_agent_fwd_speed_mps": self.morph_min_agent_speed if self.morph_frames else None,
                "min_separation_m": self.morph_min_sep if self.morph_frames else None,
            },
            "post_morph_cruise": {
                "frames": self.post_morph_cruise_frames,
                "distance_m": self.post_morph_cruise_dist_m,
                "min_center_fwd_speed_mps": self.post_morph_min_center_speed if self.post_morph_cruise_frames else None,
                "min_agent_fwd_speed_mps": self.post_morph_min_agent_speed if self.post_morph_cruise_frames else None,
                "min_lateral_span_m": self.post_morph_min_span if self.post_morph_cruise_frames else None,
                "max_longitudinal_span_m": self.post_morph_max_long_span if self.post_morph_cruise_frames else None,
            },
            "min_agl_m": self.min_agl_overall,
            "max_agl_m": self.max_agl_overall,
            "min_separation_m": self.closest_3d,
            "downwash_safe": self.downwash_ok,
            "collisions": sorted(self.airborne_collisions),
            "ground_contacts": sorted(self.ground_contacts),
            "path_length_m": self.path_length,
            "phases_reached": list(self.reached_phases),
            "phases": self.reached_phases,
            "start": self.start_summary,
            "final": final_summary,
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
    p_def.add_argument("--ground-z", type=float, default=None)
    p_score = sub.add_parser("score")
    p_score.add_argument("directory", type=Path)
    p_score.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task(ground_z_ned_m=args.ground_z))
    else:
        result = score_run(args.directory, spec_path=args.spec)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
