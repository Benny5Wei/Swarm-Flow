"""Role-agnostic, observation-driven evaluator for CoFly-S L1-5 S2 (AncientRuins Hilltop Stone Arch Morph)."""
import argparse
import copy
from itertools import permutations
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

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
TASK_ID = "L1-5"
DEFAULT_SPEC_PATH = BENCH_DIR / "task_spec.json"

PHASE_ORDER = (
    "initial_column_formation",
    "column_through_arch",
    "post_arch_morph_started",
    "abreast_line_formed",
    "continued_abreast_forward_cruise",
)


def load_task_spec(path=None):
    p = Path(path) if path is not None else DEFAULT_SPEC_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def make_task(ground_z_ned_m=None, split="dev"):
    spec = copy.deepcopy(load_task_spec())
    spec["split"] = split
    if ground_z_ned_m is not None:
        gz = float(ground_z_ned_m)
        spec["site"]["ground_z_ned_m"] = gz
        spec["parameters"]["nominal_agl_m"] = gz - float(spec["parameters"]["flight_z_ned_m"])
    return spec


def ue_cm_to_ned_m(pt_ue_cm):
    return [float(pt_ue_cm[0]) / 100.0, float(pt_ue_cm[1]) / 100.0, -float(pt_ue_cm[2]) / 100.0]


def ned_m_to_ue_cm(pt_ned_m):
    return [float(pt_ned_m[0]) * 100.0, float(pt_ned_m[1]) * 100.0, -float(pt_ned_m[2]) * 100.0]


def yaw_quat(yaw_deg, pitch_deg=0.0):
    hy = math.radians(float(yaw_deg)) / 2.0
    hp = math.radians(float(pitch_deg)) / 2.0
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def heading_axes(heading_deg):
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    right = (-math.sin(rad), math.cos(rad))
    left = (math.sin(rad), -math.cos(rad))
    return fwd, left, right


def body_slot_to_ned(center_ned, heading_deg, slot_body_m):
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def world_to_body_offset(origin_ned, heading_deg, point_ned):
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    dx = point_ned[0] - origin_ned[0]
    dy = point_ned[1] - origin_ned[1]
    return [
        dx * fwd_ax[0] + dy * fwd_ax[1],
        dx * right_ax[0] + dy * right_ax[1],
        origin_ned[2] - point_ned[2],
    ]


def forward_speed_mps(heading_deg, vel_ned):
    fwd_ax, _, _ = heading_axes(heading_deg)
    return float(vel_ned[0]) * fwd_ax[0] + float(vel_ned[1]) * fwd_ax[1]


def _circular_mean_deg(angles_deg):
    sx = sum(math.cos(math.radians(a)) for a in angles_deg)
    sy = sum(math.sin(math.radians(a)) for a in angles_deg)
    return math.degrees(math.atan2(sy, sx))


def _best_formation_slot_errors(positions, ref_center, heading_deg, slot_bodies):
    targets = [body_slot_to_ned(ref_center, heading_deg, sb) for sb in slot_bodies]
    best_max = math.inf
    best_errs = None
    for perm in permutations(targets):
        errs = {n: math.dist(positions[n], t) for n, t in zip(NAMES, perm)}
        mx = max(errs.values())
        if mx < best_max:
            best_max = mx
            best_errs = errs
    return best_errs


def _downwash_safe(positions, c):
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            pa, pb = positions[a], positions[b]
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < c["downwash_same_layer_dz_m"]:
                if dxy < c["min_separation_m"]:
                    return False
            elif dxy < c["downwash_r_dw_m"] and dz < c["downwash_h_dw_m"]:
                return False
    return True


def frame_geometry(task, agents, *, ref_heading_deg=None):
    """Compute permutation-invariant column/abreast geometry, forward speeds, and HilltopStoneArch clearance."""
    site = task["site"]
    c = task["criteria"]
    ground_z = float(site["ground_z_ned_m"])
    nominal_heading = float(site["heading_deg"])
    heading_deg = nominal_heading if ref_heading_deg is None else float(ref_heading_deg)
    target_z = float(task["parameters"]["flight_z_ned_m"])

    arch = site["arch"]
    arch_x_min, arch_x_max = (float(v) for v in arch["throat_x_range_ned_m"])
    arch_y_min, arch_y_max = (float(v) for v in arch["open_y_range_ned_m"])
    arch_ceil_z = float(arch["ceiling_z_ned_m"])
    pad = float(c["arch_zone_pad_m"])
    ceil_margin = float(c["arch_ceiling_margin_m"])

    positions = {n: [float(v) for v in agents[n]["position_world_ned_m"]] for n in NAMES}
    centroid = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    ref_center = [centroid[0], centroid[1], target_z]

    col_slots = [task["formations"]["column"]["slots_body_m"][n] for n in NAMES]
    abr_slots = [task["formations"]["abreast"]["slots_body_m"][n] for n in NAMES]
    col_errs = _best_formation_slot_errors(positions, ref_center, heading_deg, col_slots)
    abr_errs = _best_formation_slot_errors(positions, ref_center, heading_deg, abr_slots)

    body_coords = {}
    fwd_speeds = {}
    speeds = {}
    heading_errs = {}
    agls = {}
    in_arch_x = {}
    arch_clear_by_drone = {}

    for name in NAMES:
        pos = positions[name]
        vel = agents[name]["velocity_world_ned_mps"]
        yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
        body_coords[name] = world_to_body_offset(ref_center, heading_deg, pos)
        fwd_speeds[name] = forward_speed_mps(heading_deg, vel)
        speeds[name] = math.hypot(*vel)
        heading_errs[name] = abs(wrap(yaw - heading_deg))
        agls[name] = ground_z - pos[2]
        in_band = (arch_x_min - pad) <= pos[0] <= (arch_x_max + pad)
        in_arch_x[name] = in_band
        arch_clear_by_drone[name] = (
            (not in_band)
            or (arch_y_min <= pos[1] <= arch_y_max and pos[2] >= arch_ceil_z + ceil_margin)
        )

    fwd_vals = [body_coords[n][0] for n in NAMES]
    right_vals = [body_coords[n][1] for n in NAMES]
    z_vals = [positions[n][2] for n in NAMES]

    fwd_sorted = sorted(fwd_vals, reverse=True)
    order_gaps = [fwd_sorted[i] - fwd_sorted[i + 1] for i in range(len(fwd_sorted) - 1)]
    right_sorted = sorted(right_vals)
    lateral_gaps = [right_sorted[i + 1] - right_sorted[i] for i in range(len(right_sorted) - 1)]

    min_pair = math.inf
    pairwise = {}
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            d = math.dist(positions[a], positions[b])
            pairwise[f"{a}-{b}"] = d
            min_pair = min(min_pair, d)

    # Heading +X East: lead has largest X, trailing has smallest X.
    xs = [positions[n][0] for n in NAMES]
    lead_x = max(xs)
    trailing_x = min(xs)
    fwd_ax, _, _ = heading_axes(heading_deg)
    centroid_fwd_coord = centroid[0] * fwd_ax[0] + centroid[1] * fwd_ax[1]

    return {
        "centroid_ned_m": centroid,
        "centroid_fwd_coord_m": centroid_fwd_coord,
        "centroid_agl_m": ground_z - centroid[2],
        "centroid_fwd_speed_mps": sum(fwd_speeds.values()) / len(NAMES),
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
        "lead_x_ned_m": lead_x,
        "trailing_x_ned_m": trailing_x,
        "all_upstream_of_arch": lead_x < arch_x_min,
        "any_in_arch_x": any(in_arch_x.values()),
        "all_arch_clear": all(arch_clear_by_drone.values()),
        "all_past_arch_exit": trailing_x >= arch_x_max,
        "pairwise_m": pairwise,
        "min_pair_m": min_pair,
    }


def evaluate(task, frames):
    """Score synchronized 4-drone observed telemetry for CoFly-S L1-5 S2 (ridge_ruins)."""
    if isinstance(frames, dict):
        frames = frames["frames"]
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    score = _MorphScore(task, frames)
    for index, frame in enumerate(frames):
        score.observe(index, frame)
    return score.result()


class _MorphScore:
    def __init__(self, task, frames):
        self.task = task
        self.frames = frames
        c = self.task["criteria"]
        self.site = self.task["site"]
        nominal_heading = float(self.site["heading_deg"])
        self.nominal_agl = float(self.task["parameters"]["nominal_agl_m"])
        self.arch_x_min, self.arch_x_max = (float(v) for v in self.site["arch"]["throat_x_range_ned_m"])

        first_agents = self.frames[0]["agents"]
        if set(first_agents) != set(NAMES):
            raise ValueError(f"Frame 0: expected {NAMES}, got {sorted(first_agents)}")
        self.ref_heading_deg = _circular_mean_deg(
            [yaw_degrees(first_agents[n]["quaternion_xyzw"]) for n in NAMES]
        )
        self.heading_aligned = abs(wrap(self.ref_heading_deg - nominal_heading)) <= float(c["start_heading_error_deg"])

        self.first_ns = self.frames[0]["simulation_timestamp_ns"]
        self.prev_ns = self.first_ns
        self.timestamps_ok = True
        self.max_gap_s = 0.0
        self.closest_3d = math.inf
        self.downwash_ok = True
        self.airborne_collisions, self.ground_contacts = set(), set()
        self.path_length = dict.fromkeys(NAMES, 0.0)
        self.last_pos = {}

        self.min_agl_overall = math.inf
        self.max_agl_overall = -math.inf

        self.reached_phases = {}
        self.phase_idx = 0
        self.start_summary = None

        self.arch_entered = False
        self.arch_clearance_ok = True
        self.column_maintained_until_arch_exit = True
        self.cruising = False
        self.stalls = dict.fromkeys(NAMES, 0.0)
        self.arch_passage_min_center_speed = math.inf
        self.arch_passage_min_agent_speed = math.inf
        self.arch_passage_max_lat_span = 0.0
        self.arch_passage_frames = 0

        self.morph_frames = 0
        self.morph_min_center_speed = math.inf
        self.morph_min_agent_speed = math.inf
        self.morph_speed_ok = True
        self.morph_min_sep = math.inf

        self.post_morph_cruise_frames = 0
        self.post_morph_cruise_dist_m = 0.0
        self.post_morph_prev_fwd = None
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
        if set(agents) != set(NAMES):
            raise ValueError(f"Frame {index}: expected {NAMES}, got {sorted(agents)}")

        gap = (stamp - self.prev_ns) / 1e9
        if index > 0:
            self.max_gap_s = max(self.max_gap_s, gap)
        self.timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap <= float(c["max_sample_gap_s"]))
        self.prev_ns = stamp

        points = {}
        for name in NAMES:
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

        agl_ok = float(c["min_agl_m"]) <= geom["min_agl_m"] and geom["max_agl_m"] <= float(c["max_agl_m"])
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

        if not geom["all_arch_clear"]:
            self.arch_clearance_ok = False
        if geom["any_in_arch_x"]:
            self.arch_entered = True
            self.arch_passage_frames += 1
            self.arch_passage_min_center_speed = min(self.arch_passage_min_center_speed, geom["centroid_fwd_speed_mps"])
            self.arch_passage_min_agent_speed = min(self.arch_passage_min_agent_speed, geom["min_agent_fwd_speed_mps"])
            self.arch_passage_max_lat_span = max(self.arch_passage_max_lat_span, geom["lateral_span_m"])

        if index == 0:
            start_agl_err = max(abs(a - self.nominal_agl) for a in geom["agls_m"].values())
            start_ok = (
                self.heading_aligned
                and geom["all_upstream_of_arch"]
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
                "all_upstream_of_arch": geom["all_upstream_of_arch"],
                "pass": start_ok,
            }
            if start_ok and self.phase_idx == 0:
                self.reached_phases["initial_column_formation"] = {
                    "frame": index,
                    "t_s": t_s,
                    "centroid_x_ned_m": geom["centroid_ned_m"][0],
                    "lateral_span_m": geom["lateral_span_m"],
                }
                self.phase_idx = 1

        if self.phase_idx == 1:
            self.cruising |= self.arch_entered or geom["centroid_fwd_speed_mps"] >= c["min_cruise_center_speed_mps"]
            if self.cruising:
                for name, speed in geom["fwd_speeds_mps"].items():
                    prev = self.frames[index - 1]["agents"][name]["position_world_ned_m"]
                    progress = world_to_body_offset(prev, self.ref_heading_deg, points[name])[0]
                    moving = speed > c["stall_speed_mps"] and progress > c["stall_speed_mps"] * gap
                    self.stalls[name] = 0.0 if moving else self.stalls[name] + gap
                    if self.stalls[name] > c["max_stall_s"]:
                        self.column_maintained_until_arch_exit = False
                        self.morph_speed_ok = False

        if not geom["all_past_arch_exit"]:
            if not column_ok:
                self.column_maintained_until_arch_exit = False

        if (
            self.phase_idx == 1
            and self.arch_entered
            and self.arch_clearance_ok
            and self.column_maintained_until_arch_exit
            and geom["all_past_arch_exit"]
            and column_ok
            and geom["centroid_fwd_speed_mps"] >= float(c["min_morph_center_speed_mps"])
            and geom["min_agent_fwd_speed_mps"] >= float(c["min_morph_agent_speed_mps"])
        ):
            self.reached_phases["column_through_arch"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_x_ned_m": geom["centroid_ned_m"][0],
                "trailing_x_ned_m": geom["trailing_x_ned_m"],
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

        if (
            self.phase_idx == 2
            and geom["all_past_arch_exit"]
            and geom["lateral_span_m"] >= float(c["morph_trigger_lateral_span_m"])
            and self.morph_speed_ok
        ):
            self.reached_phases["post_arch_morph_started"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_x_ned_m": geom["centroid_ned_m"][0],
                "lateral_span_m": geom["lateral_span_m"],
                "centroid_fwd_speed_mps": geom["centroid_fwd_speed_mps"],
            }
            self.phase_idx = 3

        if (
            self.phase_idx == 3
            and geom["all_past_arch_exit"]
            and abreast_ok
            and geom["centroid_fwd_speed_mps"] >= float(c["min_morph_center_speed_mps"])
            and geom["min_agent_fwd_speed_mps"] >= float(c["min_morph_agent_speed_mps"])
        ):
            self.reached_phases["abreast_line_formed"] = {
                "frame": index,
                "t_s": t_s,
                "centroid_x_ned_m": geom["centroid_ned_m"][0],
                "lateral_span_m": geom["lateral_span_m"],
                "longitudinal_span_m": geom["longitudinal_span_m"],
                "min_lateral_gap_m": geom["min_lateral_gap_m"],
                "centroid_fwd_speed_mps": geom["centroid_fwd_speed_mps"],
            }
            self.post_morph_prev_fwd = geom["centroid_fwd_coord_m"]
            self.phase_idx = 4

        elif self.phase_idx >= 4:
            self.post_morph_cruise_frames += 1
            self.post_morph_min_center_speed = min(self.post_morph_min_center_speed, geom["centroid_fwd_speed_mps"])
            self.post_morph_min_agent_speed = min(self.post_morph_min_agent_speed, geom["min_agent_fwd_speed_mps"])
            self.post_morph_min_span = min(self.post_morph_min_span, geom["lateral_span_m"])
            self.post_morph_max_long_span = max(self.post_morph_max_long_span, geom["longitudinal_span_m"])

            if self.phase_idx == 4:
                if not abreast_ok:
                    self.post_morph_formation_ok = False
                if (
                    geom["centroid_fwd_speed_mps"] < float(c["min_cruise_center_speed_mps"])
                    or geom["min_agent_fwd_speed_mps"] < float(c["min_cruise_agent_speed_mps"])
                ):
                    self.post_morph_speed_ok = False
                cfwd = geom["centroid_fwd_coord_m"]
                if self.post_morph_prev_fwd is not None:
                    self.post_morph_cruise_dist_m += cfwd - self.post_morph_prev_fwd
                self.post_morph_prev_fwd = cfwd
                if (
                    self.post_morph_formation_ok
                    and self.post_morph_speed_ok
                    and self.post_morph_cruise_dist_m >= float(c["min_post_morph_cruise_dist_m"])
                ):
                    self.reached_phases["continued_abreast_forward_cruise"] = {
                        "frame": index,
                        "t_s": t_s,
                        "centroid_x_ned_m": geom["centroid_ned_m"][0],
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
            "column_maintained_through_arch": (
                self.arch_entered
                and self.arch_clearance_ok
                and self.column_maintained_until_arch_exit
                and "column_through_arch" in self.reached_phases
            ),
            "morph_forward_speed_maintained": (
                self.morph_frames > 0
                and self.morph_speed_ok
                and "post_arch_morph_started" in self.reached_phases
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
                float(c["min_agl_m"]) <= self.min_agl_overall and self.max_agl_overall <= float(c["max_agl_m"])
            ),
            "continuous_synchronized_sampling": self.timestamps_ok,
            "separation_and_downwash": self.closest_3d >= float(c["min_separation_m"]) and self.downwash_ok,
            "collision_free": not self.airborne_collisions and not self.ground_contacts,
        }

        return {
            "success": all(checks.values()),
            "task_id": self.task.get("task_id", TASK_ID),
            "parent_task_id": self.task.get("parent_task_id", TASK_ID),
            "variant_id": self.task.get("variant_id", "s2_ridge_ruins"),
            "scene_slot": self.task.get("scene_slot", "S2"),
            "scene_id": self.task.get("scene_id", "ridge_ruins"),
            "checks": checks,
            "frames": len(self.frames),
            "duration_s": (self.prev_ns - self.first_ns) / 1e9,
            "max_sample_gap_s": self.max_gap_s,
            "ref_heading_deg": self.ref_heading_deg,
            "arch": {
                "throat_x_range_ned_m": [self.arch_x_min, self.arch_x_max],
                "frames_in_arch": self.arch_passage_frames,
                "clearance_ok": self.arch_clearance_ok,
                "column_ok_until_exit": self.column_maintained_until_arch_exit,
                "min_center_fwd_speed_mps": self.arch_passage_min_center_speed if self.arch_passage_frames else None,
                "min_agent_fwd_speed_mps": self.arch_passage_min_agent_speed if self.arch_passage_frames else None,
                "max_lateral_span_m": self.arch_passage_max_lat_span if self.arch_passage_frames else None,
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
