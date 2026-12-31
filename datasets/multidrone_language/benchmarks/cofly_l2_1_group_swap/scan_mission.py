"""Reference flight and observed scan coverage for two-round inspections."""
from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys

import numpy as np

SERVICE = Path(__file__).resolve().parents[2] / "service"
sys.path.insert(0, str(SERVICE))
from landmark_framing import projection, wrap

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
GROUP_A, GROUP_B = NAMES[:2], NAMES[2:]
PAIR_SEPARATION_M = 6.0
CAPTURE_WINDOW_S = 1.35
JOINT_HOLD_S = 3.2
CRUISE_MPS = 4.4


def view_angles(position, target):
    dx, dy, dz = (b - a for a, b in zip(position, target))
    return math.degrees(math.atan2(dy, dx)), -math.degrees(math.atan2(dz, math.hypot(dx, dy)))


def build_plan(task):
    plans = {n: [(0.0, row["world_ned_m"], row["yaw_deg"], task["camera"]["mount_pitch_deg"])]
             for n, row in task["phases"]["staging"].items()}
    for round_index in range(2):
        for pair_index, pair in enumerate((GROUP_A, GROUP_B)):
            target = task["targets"][f"Target{1 + (pair_index + round_index) % 2}"]
            side = target["scan"]["pair_offset_axis_xy"]
            cruise_z = task["transit_z_ned_m"][pair_index]
            for direction, n in zip((-1, 1), pair):
                plan = plans[n]
                p_first = target["scan"]["positions_ned_m"][0]
                p_last = plan[-1][1]
                current_z = [p_last[0], p_last[1], cruise_z]
                offset = [direction * PAIR_SEPARATION_M * axis / 2 for axis in side]
                first_view = [p_first[0] + offset[0], p_first[1] + offset[1], cruise_z]
                append_waypoint(plan, current_z, plan[-1][2], plan[-1][3])
                yaw, pitch = view_angles(first_view, target["scan"]["aim_ned_m"][0])
                append_waypoint(plan, first_view, yaw, pitch)
                for p, point in zip(target["scan"]["positions_ned_m"], target["scan"]["aim_ned_m"]):
                    pose = [p[0] + offset[0], p[1] + offset[1], p[2]]
                    yaw, pitch = view_angles(pose, point)
                    append_waypoint(plan, pose, yaw, pitch)
                    plan.append((plan[-1][0] + CAPTURE_WINDOW_S, pose, yaw, pitch))
        end = max(plan[-1][0] for plan in plans.values()) + 0.5
        for plan in plans.values():
            plan.append((end, *plan[-1][1:]))
    for pair_index, pair in enumerate((GROUP_A, GROUP_B)):
        for n in pair:
            route = plans[n]
            rally = task["rally"]["poses"][n]
            p = route[-1][1]
            g = rally["world_ned_m"]
            z = task["transit_z_ned_m"][pair_index]
            for pt in ([p[0], p[1], z], [g[0], g[1], z], g):
                append_waypoint(route, pt, rally["yaw_deg"], task["camera"]["mount_pitch_deg"])
    end = max(plan[-1][0] for plan in plans.values()) + JOINT_HOLD_S
    for plan in plans.values():
        plan.append((end, *plan[-1][1:]))
    return plans, end


def append_waypoint(plan, pose, yaw, pitch):
    start, p0, y0, _ = plan[-1]
    dur = max(1.5, math.dist(p0, pose) / CRUISE_MPS + 1.0, abs(wrap(yaw - y0)) / 10.0)
    plan.append((start + dur, list(pose), yaw, pitch))


def reference_pose(plan, t_s):
    for a, b in zip(plan, plan[1:]):
        if t_s <= b[0]:
            u = max(0.0, (t_s - a[0]) / (b[0] - a[0]))
            blend = u ** 3 * (10 - 15 * u + 6 * u * u)
            p = np.array(a[1]) + blend * (np.array(b[1]) - a[1])
            yaw = wrap(a[2] + blend * wrap(b[2] - a[2]))
            return p, yaw, a[3] + blend * (b[3] - a[3])
    return np.array(plan[-1][1]), plan[-1][2], plan[-1][3]


def target_visible(cam, anchors, margin):
    for point in anchors:
        pix = projection(point, cam["position_world_ned_m"], cam["quaternion_xyzw"],
                         cam["hfov_deg"], cam["size_px"][0] / cam["size_px"][1])
        if not pix["in_frame"] or not all(margin <= pix[k] <= 1 - margin for k in ("u", "v")):
            return False
    return True


class ScanCoverage:
    """Observe ordered camera coverage for one role-agnostic pair assignment."""

    def __init__(self, pair, task):
        self.pairs = [pair, tuple(n for n in NAMES if n not in pair)]
        self.targets = list(task["targets"].values())
        self.round = 0
        self.counts = [0, 0]
        self.first_seen = [None, None]
        self.completed_frames = []
        self.premature_swap = False

    def observe(self, frame, t_s):
        if self.round == 2:
            return
        for i, pair in enumerate(self.pairs):
            target = self.targets[(i + self.round) % 2]["scan"]
            current = self.counts[i]
            if current >= len(target["aim_ned_m"]):
                continue
            if self.round == 0:
                other = self.targets[1 - i]["scan"]
                self.premature_swap |= self._bin_seen(frame["agents"], pair, other, 0)
            if not self._bin_seen(frame["agents"], pair, target, current):
                self.first_seen[i] = None
                continue
            if self.first_seen[i] is None:
                self.first_seen[i] = t_s
            if t_s - self.first_seen[i] >= 0.40:
                self.counts[i] += 1
                self.first_seen[i] = None
        if all(self.counts[i] == len(self.targets[(i + self.round) % 2]["scan"]["aim_ned_m"]) for i in range(2)):
            self.round += 1
            self.completed_frames.append({"frame": frame["frame"], "t_s": t_s})
            self.counts = [0, 0]

    @staticmethod
    def _bin_seen(agents, pair, section, i):
        centroid = [sum(agents[n]["position_world_ned_m"][k] for n in pair) / 2 for k in range(3)]
        if math.dist(centroid, section["positions_ned_m"][i]) > section["position_tolerance_m"]:
            return False
        return all(
            target_visible(agents[n]["camera"], section["required_anchors_ned_m"][i], 0.03)
            for n in pair
        )


def evaluate(task, frames):
    from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error
    reason = telemetry_error(frames, require_camera=True)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    if set(frames[0]["agents"]) != set(NAMES):
        raise ValueError(f"Expected synchronized telemetry for {NAMES}")
    tracks = [ScanCoverage(p, task) for p in itertools.combinations(NAMES, 2)]
    stamps = [frame["simulation_timestamp_ns"] for frame in frames]
    first = frames[0]["agents"]
    slots = [v["world_ned_m"] for v in task["phases"]["staging"].values()]
    start_error = min(
        max(math.dist(first[n]["position_world_ned_m"], p) for n, p in zip(NAMES, perm))
        for perm in itertools.permutations(slots)
    )
    initial = all(
        all(target_visible(first[n]["camera"], t["first_outline_ned_m"], 0.02) for t in task["targets"].values())
        and math.hypot(*first[n]["velocity_world_ned_mps"]) <= c["max_start_speed_mps"]
        for n in NAMES
    ) and start_error <= c["staging_slot_tolerance_m"]
    min_sep = math.inf
    min_agl = math.inf
    downwash_ok = True
    rally_start = None
    for frame in frames:
        agents = frame["agents"]
        t_s = (frame["simulation_timestamp_ns"] - stamps[0]) / 1e9
        points = [a["position_world_ned_m"] for a in agents.values()]
        min_agl = min(min_agl, min(task["ground_z_ned_m"] - p[2] for p in points))
        for a, b in itertools.combinations(points, 2):
            min_sep = min(min_sep, math.dist(a, b))
            dxy, dz = math.dist(a[:2], b[:2]), abs(a[2] - b[2])
            downwash_ok &= (dxy >= c["min_separation_m"] if dz < 0.8 else dxy >= 1.5 or dz >= 2.5)
        for track in tracks:
            if initial and not track.premature_swap:
                track.observe(frame, t_s)
        if any(track.round == 2 for track in tracks) and all(
            math.hypot(*a["velocity_world_ned_mps"]) <= c["max_rally_speed_mps"] for a in agents.values()
        ):
            slots = [p["world_ned_m"] for p in task["rally"]["poses"].values()]
            rally_error = min(max(math.dist(a, b) for a, b in zip(points, perm)) for perm in itertools.permutations(slots))
            if rally_error <= c["rally_slot_tolerance_m"]:
                rally_start = t_s if rally_start is None else rally_start
            else:
                rally_start = None
        else:
            rally_start = None
    best = max(tracks, key=lambda t: (not t.premature_swap, t.round, sum(t.counts)))
    duration = (stamps[-1] - stamps[0]) / 1e9
    hold = duration - rally_start if rally_start is not None else 0.0
    checks = {
        "initial_staging": initial, "round1_inspection_settled": best.round >= 1,
        "swap_crossover_deconflicted": best.round == 2 and not best.premature_swap,
        "round2_inspection_settled": best.round == 2,
        "rally_rejoin_hold": hold >= c["rally_hold_s"],
        "continuous_synchronized_sampling": stamps[0] > 0 and all(
            0 < b - a <= c["max_sample_gap_s"] * 1e9 for a, b in zip(stamps, stamps[1:])
        ),
        "separation_and_downwash": min_sep >= c["min_separation_m"] and downwash_ok,
        "min_agl_safety": min_agl >= c["min_agl_m"],
        "collision_free": True,
    }
    milestones = {"initial_staging": {"frame": 0, "t_s": 0.0}} if initial else {}
    if best.round >= 1:
        milestones["round1_inspection_settled"] = best.completed_frames[0]
    if best.round == 2:
        milestones["swap_crossover_deconflicted"] = best.completed_frames[1]
        milestones["round2_inspection_settled"] = best.completed_frames[1]
    if checks["rally_rejoin_hold"]:
        milestones["rally_rejoin_hold"] = {"frame": frames[-1]["frame"], "t_s": duration}
    return {
        "task_id": task["task_id"], "success": all(checks.values()), "checks": checks,
        "milestones": milestones, "milestones_reached": list(milestones),
        "frames": len(frames), "duration_s": duration, "rally_hold_s": hold,
        "min_separation_m": min_sep, "min_agl_m": min_agl,
        "rounds_completed": best.round, "partial_round_bin_counts": best.counts,
    }
