"""Local-coordinate planners and observed-state scoring for audited L2 corridors."""
from bisect import bisect_right
import itertools
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "service"))
from landmark_framing import projection

TRANSIT_RADIUS_M = 0.65
NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")


def smoothstep(value):
    u = min(1.0, max(0.0, value))
    return u * u * u * (10.0 + u * (6.0 * u - 15.0))


def cosine_step(value):
    bounded = min(1.0, max(0.0, value))
    return 0.5 * (1.0 - math.cos(math.pi * bounded))


def corridor_point(site, s, r, z=None):
    x, y, flight_z = site["origin_ned_m"]
    heading = math.radians(site["heading_deg"])
    c, d = math.cos(heading), math.sin(heading)
    height = flight_z + interpolate_offset(site.get("centerline_z_samples"), s) if z is None else z
    return [x + s * c - r * d, y + s * d + r * c, height]


def corridor_coordinates(site, world):
    x, y, _ = site["origin_ned_m"]
    heading = math.radians(site["heading_deg"])
    c, d = math.cos(heading), math.sin(heading)
    return (world[0] - x) * c + (world[1] - y) * d, (world[1] - y) * c - (world[0] - x) * d


def centerline_offset(site, along):
    return interpolate_offset(site.get("centerline_r_samples"), along)


def interpolate_offset(knots, along):
    if not knots:
        return 0.0
    if along <= knots[0][0]:
        return knots[0][1]
    for (s0, r0), (s1, r1) in itertools.pairwise(knots):
        if along <= s1:
            return r0 + (r1 - r0) * (along - s0) / (s1 - s0)
    return knots[-1][1]


class CorridorPlan:
    def __init__(self, task):
        self.site = task["site"]
        self.mode = task["maneuver"]
        self.names = tuple(task["agents"])
        self.end = self.site["length_m"]
        self.start = self.site.get("start_s_m", -24.0 if self.mode == "zipper" else -18.0)
        self.goal = self.site.get("goal_s_m", self.end + (22.0 if self.mode == "zipper" else 19.0))
        self.scout_followers = tuple(self.site.get("scout_followers", self.names[1:]))
        flight_control = task.get("flight_control", {})
        travel_speed = flight_control.get("translation_speed_mps", 2.6)
        self.moving_time_s = (self.goal - self.start) / travel_speed * 1.6
        self.morph_clock = []
        if self.mode == "morph" and "morph_path_speed_limit_mps" in flight_control:
            self.morph_clock = self._retime_morph(flight_control["morph_path_speed_limit_mps"])
            self.moving_time_s = self.morph_clock[-1][0]
        self.scout_start = self.start + self.site.get("scout_start_ahead_m", 4.5)
        scout_speed = flight_control.get("scout_speed_mps", 3.0)
        self.solo_time_s = max(8.0, (self.site.get("scout_peek_s_m", -1.0) - self.scout_start) / scout_speed)
        self.hold_s = max(3.0, task["criteria"]["joint_hold_s"] + 0.6)

    def nominal_release(self):
        return 1.0 + self.solo_time_s + 1.0 if self.mode == "scout" else 1.0 + self.moving_time_s * 0.78

    def duration(self, released_at=None):
        first_motion_done = 1.0 + self.moving_time_s
        if self.mode == "batch":
            return (released_at if released_at is not None else self.nominal_release()) + self.moving_time_s + self.hold_s
        if self.mode == "scout":
            return (released_at if released_at is not None else self.nominal_release()) + self.moving_time_s * 0.9 + self.hold_s
        return first_motion_done + self.hold_s

    def yaw(self, name, t, released_at=None):
        heading = self.site["heading_deg"]
        if self.mode == "scout":
            scout = name == self.names[0]
            if scout:
                offset = math.degrees(math.atan2(self.site.get("witness_r_m", self.site["blocked_lane_r_m"]),
                                                 self.site["witness_s_m"] - self.site["scout_peek_s_m"]))
                turn = smoothstep((t - self.solo_time_s + 2.0) / 3.0)
                if released_at is not None:
                    turn *= 1.0 - smoothstep((t - released_at) / 2.2)
                heading += turn * offset
        if name in self.site.get("staging_landmark_heading_deg", {}):
            staging_heading = self.site["staging_landmark_heading_deg"][name]
            departure = released_at if self.mode == "scout" and name != self.names[0] else 1.0
            blend = 0.0 if departure is None else smoothstep((t - departure) / 1.5)
            delta = (heading - staging_heading + 180.0) % 360.0 - 180.0
            return staging_heading + blend * delta
        return heading

    def _morph_targets(self, along):
        spacing = self.site.get("morph_column_gap_m", 3.5)
        merge_start, merge_end = self.site.get("morph_merge_s_m", [-15.0, -5.0])
        restore_start, restore_end = self.site.get("morph_restore_s_m", [
            self.end + max(5.0, spacing), self.end + max(5.0, spacing) + 10.0,
        ])
        ease = cosine_step if "morph_merge_s_m" in self.site else smoothstep
        morph = ease((along - merge_start) / (merge_end - merge_start)) * (
            1.0 - ease((along - restore_start) / (restore_end - restore_start)))
        center = centerline_offset(self.site, along)
        abreast_offsets = self.site.get("morph_abreast_gap_samples")
        abreast_gap = interpolate_offset(abreast_offsets, along) if abreast_offsets else 3.0
        positions = {}
        for index, name in enumerate(self.names):
            station = along + (1 - index) * spacing * morph
            offset = center + morph * (centerline_offset(self.site, station) - center)
            right = offset + (index - 1) * abreast_gap * (1.0 - morph)
            positions[name] = corridor_point(self.site, station, right)
        return positions

    def _retime_morph(self, speed_limit_mps):
        if not math.isfinite(speed_limit_mps) or speed_limit_mps <= 0.0:
            raise ValueError("Morph path speed limit must be finite and positive")
        local_speed_limits = self.site.get("morph_path_speed_samples", ())
        vehicle_speed_limits = self.site.get("morph_vehicle_speed_samples", ())
        if any(not math.isfinite(limit) or limit <= 0.0
               for _, limit in itertools.chain(local_speed_limits, vehicle_speed_limits)):
            raise ValueError("Morph local speed limits must be finite and positive")
        samples = math.ceil(self.moving_time_s * 400.0)
        timestep = self.moving_time_s / samples
        clock = [(0.0, 0.0)]
        previous = self._morph_targets(self.start)
        for step in range(1, samples + 1):
            phase = step / samples
            along = self.start + smoothstep(phase) * (self.goal - self.start)
            current = self._morph_targets(along)
            movement = max(math.dist(previous[name], current[name]) for name in self.names)
            # A sharp vertical transition can cover metres in one nominal clock step.
            subdivisions = max(1, math.ceil(movement / 0.035))
            for part in range(1, subdivisions + 1):
                fraction = (step - 1 + part / subdivisions) / samples
                if part == subdivisions:
                    targets, station = current, along
                else:
                    station = self.start + smoothstep(fraction) * (self.goal - self.start)
                    targets = self._morph_targets(station)
                limit = speed_limit_mps
                if local_speed_limits:
                    limit = min(limit, interpolate_offset(local_speed_limits, station))
                if vehicle_speed_limits:
                    travel_time = max(
                        math.dist(previous[name], point) / min(limit, interpolate_offset(
                            vehicle_speed_limits, corridor_coordinates(self.site, point)[0]))
                        for name, point in targets.items()
                    )
                else:
                    travel_time = max(math.dist(previous[name], targets[name]) for name in self.names) / limit
                clock.append((clock[-1][0] + max(timestep / subdivisions, travel_time), fraction))
                previous = targets
        return clock

    def targets(self, t, released_at=None):
        if self.mode == "morph":
            elapsed = t - 1.0
            phase = elapsed / self.moving_time_s
            if self.morph_clock and 0.0 < elapsed < self.moving_time_s:
                index = bisect_right(self.morph_clock, (elapsed, math.inf))
                phase = interpolate_offset(self.morph_clock[index - 1:index + 1], elapsed)
            along = self.start + smoothstep(phase) * (self.goal - self.start)
            return self._morph_targets(along)
        offsets = {}
        for i, name in enumerate(self.names):
            if self.mode == "zipper":
                along = self.start + smoothstep((t - 1.0) / self.moving_time_s) * (self.goal - self.start)
                merge_start = self.start + 5.5
                merge_end = self.site.get("zipper_merge_end_s_m", -6.5)
                morph = smoothstep((along - merge_start) / (merge_end - merge_start))
                gap = self.site.get("zipper_gap_m", 4.5)
                ahead = [gap, -gap, 0.0, -2.0 * gap][i]
                offsets[name] = (along + ahead, (-3.2 if i < 2 else 3.2) * (1.0 - morph))
            elif self.mode == "batch":
                group, slot = divmod(i, 2)
                delay = 1.0 if group == 0 else released_at
                p = 0.0 if delay is None else smoothstep((t - delay) / self.moving_time_s)
                along = self.start + (self.goal - self.start) * p
                merge_start = self.site.get("batch_merge_start_s_m", -16.0)
                restore_start, restore_end = self.site.get("batch_restore_s_m", [self.end + 4.0, self.end + 14.0])
                lining = smoothstep((along - merge_start) / (-4.0 - merge_start)) * (
                    1.0 - smoothstep((along - restore_start) / (restore_end - restore_start)))
                gap = self.site.get("batch_abreast_gap_m", 4.0)
                line_gap = self.site.get("batch_file_gap_m", 4.0)
                station = along + (0.5 - slot) * line_gap * lining
                lateral = ((i - 1.5) * gap) * (1.0 - lining)
                if "batch_restore_s_m" in self.site:
                    # Restore around the pair's common station as the file shortens.
                    lateral += (1.0 - lining) * (centerline_offset(self.site, along) - centerline_offset(self.site, station))
                offsets[name] = (station, lateral)
            elif i == 0:
                scout_end = self.site["scout_peek_s_m"]
                along = self.scout_start + smoothstep((t - 1.0) / self.solo_time_s) * (scout_end - self.scout_start)
                if released_at is not None and t >= released_at:
                    scout_goal = self.goal + self.site.get("scout_goal_ahead_m", 4.5)
                    along = scout_end + smoothstep((t - released_at) / (0.45 * self.moving_time_s)) * (scout_goal - scout_end)
                offsets[name] = (along, interpolate_offset(self.site.get("scout_bypass_offsets_m"), along))
            else:
                queue_slot = self.scout_followers.index(name) + 1
                p = 0.0 if released_at is None else smoothstep((t - released_at - 1.4 * (queue_slot - 1)) /
                                                             (0.66 * self.moving_time_s))
                along = self.start + p * (self.goal - self.start)
                spread_start, spread_end = self.site.get("scout_spread_after_exit_m", [4.0, 14.0])
                spread = smoothstep((along - self.end - spread_start) / (spread_end - spread_start))
                lining = smoothstep((along + 16.0) / 12.0) * (1.0 - spread)
                station = along + (2 - i) * 4.0 * lining
                lateral = (i - 2) * 3.2 * (1.0 - lining)
                if queue_slot != i or name in self.site.get("follower_stage_offsets_m", {}):
                    ds, dr = self.site.get("follower_stage_offsets_m", {}).get(name, (0.0, 0.0))
                    stage_ratio = 1.0 - smoothstep((along - self.start) / 8.0)
                    lateral += stage_ratio * dr + centerline_offset(self.site, station)
                    station += stage_ratio * ds + (1.0 - stage_ratio) * (i - queue_slot) * 4.0 * lining
                    lateral -= centerline_offset(self.site, station)
                offsets[name] = (station, lateral)
        return {name: corridor_point(self.site, along, right + centerline_offset(self.site, along))
                for name, (along, right) in offsets.items()}


def _crossing_times(rows, threshold):
    return [next((i for i, row in enumerate(rows) if row[k][0] >= threshold), None)
            for k in range(len(rows[0]))]


def _column(row, maximum_spread=1.6):
    return (max(p[1] for p in row) - min(p[1] for p in row) <= maximum_spread
            and max(p[0] for p in row) - min(p[0] for p in row) >= (len(row) - 1) * 2.0)


def _abreast(row):
    s = [p[0] for p in row]
    lateral = sorted(p[1] for p in row)
    gaps = [b - a for a, b in zip(lateral, lateral[1:])]
    return max(s) - min(s) <= 1.2 and min(gaps) >= 2.0 and max(gaps) <= 6.0


def safe_aircraft_separation(a, b, minimum):
    if math.dist(a, b) < minimum:
        return False
    vertical = abs(a[2] - b[2])
    if vertical < 0.8 and minimum >= 2.0:
        return math.dist(a[:2], b[:2]) >= 2.0
    return vertical >= 2.5 or math.dist(a[:2], b[:2]) >= 1.5


def scout_can_see(task, state):
    site = task["site"]
    along, side = corridor_coordinates(site, state["position_world_ned_m"])
    if abs(along - site["scout_peek_s_m"]) > 0.9 or abs(side) > 0.9:
        return False
    camera = state["camera"]
    station = site["witness_s_m"]
    witness = corridor_point(site, station, site.get("witness_r_m", site["blocked_lane_r_m"]) + centerline_offset(site, station))
    return projection(witness, camera["position_world_ned_m"], camera["quaternion_xyzw"],
                      camera["hfov_deg"])["in_frame"]


def _timing_checks(task, coords, velocities, stamps, enters, exits, scout_views):
    mode = task["maneuver"]
    first_entry, last_exit = min(enters), max(exits)
    if mode == "morph":
        entry_rows = coords[max(0, first_entry - 1):last_exit + 1]
        current = [i for i in range(first_entry) if _abreast(coords[i])]
        restored = next((i for i in range(last_exit + 1, len(coords)) if _abreast(coords[i])), None)
        starts_column = next((i for i in range(first_entry + 1) if _column(coords[i])), None)
        form_speed = ([v for i in range(max(current), starts_column + 1) for v in velocities[i]]
                      if current and starts_column is not None and max(current) <= starts_column else [])
        restore_speed = [v for i in range(last_exit, restored + 1) for v in velocities[i]] if restored is not None else []
        return {
            "start_abreast": _abreast(coords[0]),
            "column_before_entry_and_through_exit": starts_column is not None and all(_column(row) for row in entry_rows),
            "morph_and_restore_in_motion": bool(form_speed and restore_speed
                and min(form_speed) > 0.25 and min(restore_speed) > 0.25
                and sum(form_speed) / len(form_speed) >= 1.2 and sum(restore_speed) / len(restore_speed) >= 1.2),
            "restore_only_after_tail_exit": restored is not None,
        }
    if mode == "batch":
        lead, follow = sorted(range(4), key=enters.__getitem__)[:2], sorted(range(4), key=enters.__getitem__)[2:]
        last_lead = max(exits[k] for k in lead)
        pairs = (lead, follow)
        max_intra = max(math.dist(coords[i][pair[0]], coords[i][pair[1]])
                        for pair in pairs for i in range(min(enters[k] for k in pair), max(exits[k] for k in pair) + 1))
        return {
            "first_tail_out_before_second_enters": last_lead < min(enters[k] for k in follow)
                and all(coords[last_lead][k][0] <= -2.0 for k in follow),
            "both_complete_through_same_passage": max_intra <= 6.0
                and all(_column([coords[i][k] for k in pair], 1.6) for pair in pairs
                        for i in range(min(enters[k] for k in pair), max(exits[k] for k in pair))),
        }
    if mode == "zipper":
        sides = {k: -1 if p[1] < 0.0 else 1 for k, p in enumerate(coords[0])}
        actual = sorted(range(4), key=lambda k: -coords[first_entry][k][0])
        branch = {side: sorted([k for k in sides if sides[k] == side], key=lambda k: -coords[0][k][0]) for side in (-1, 1)}
        order_ok = all([k for k in actual if sides[k] == side] == branch[side] for side in branch)
        order_ok &= all(row[a][0] > row[b][0] for group in branch.values()
                        for a,b in zip(group, group[1:]) for row in coords[:last_exit + 1])
        alternate = all(sides[a] != sides[b] for a, b in zip(actual, actual[1:]))
        parallel = [i for i in range(first_entry) if all(abs(p[1]) >= 2.0 and p[0] - q[0] >= 5.0
                    for p, q in zip(coords[i], coords[0]))]
        formed = next((i for i in range(first_entry) if _column(coords[i], 1.2)), None)
        file_valid = True
        for row in coords[max(0, first_entry - 1):last_exit + 1]:
            gaps = [row[a][0] - row[b][0] for a, b in zip(actual, actual[1:])]
            file_valid &= max(abs(p[1]) for p in row) <= 0.75 and all(3.0 <= g <= 6.2 for g in gaps) and max(gaps) - min(gaps) <= 1.6
        flow = [sum(v) / len(v) for v in velocities[(formed if formed is not None else first_entry):last_exit + 1]]
        mean_flow = sum(flow) / len(flow)
        cv = math.sqrt(sum((v - mean_flow) ** 2 for v in flow) / len(flow)) / max(mean_flow, 0.01)
        gaps_s = [b-a for a,b in zip(stamps, stamps[1:])]
        route_velocities = velocities[(formed if formed is not None else first_entry):last_exit + 1]
        motion = all(min(v) > 0.10 for v in route_velocities) and cv <= 0.9 and all(
            abs(b-a) <= 5.0 * dt for a,b,dt in zip(flow,flow[1:],gaps_s[(formed if formed is not None else first_entry):last_exit] ))
        return {"parallel_advance": bool(parallel), "merge_before_entry": formed is not None, "alternating_order_preserved": alternate and order_ok and file_valid, "continuous_forward_transit": motion}
    scout_evidence = task["site"].get("scout_probe", [])
    discover = None
    at_peek = None
    for i, inside in enumerate(scout_views):
        at_peek = (i if at_peek is None else at_peek) if inside else None
        if at_peek is not None and stamps[i] - stamps[at_peek] >= 0.3:
            discover = i
            break
    scout = min(range(len(enters)), key=enters.__getitem__)
    followers = [k for k in range(len(enters)) if k != scout]
    waiting = discover is not None and all(
        math.dist(r[k], coords[0][k]) <= 0.65 for r in coords[:discover + 1] for k in followers
    )
    # The survey traced a blocked view from staging and an unobstructed view
    # to the same inspection point from the route's peek position.
    available_view = len(scout_evidence) == 2 and bool(scout_evidence[0]) and scout_evidence[1] is None
    return {"scout_reached_verified_view": discover is not None and available_view, "followers_wait_for_confirmation": waiting
            and discover < min(enters[k] for k in followers), "scout_is_first": enters[scout] < min(enters[k] for k in followers)}


def evaluate(task, frames):
    names = task["agents"]
    site, criteria = task["site"], task["criteria"]
    if len(frames) < 3:
        return {"success": False, "checks": {"sufficient_samples": False}}
    stamps = [(f["simulation_timestamp_ns"] - frames[0]["simulation_timestamp_ns"]) / 1e9 for f in frames]
    dt = [b - a for a, b in zip(stamps, stamps[1:])]
    if not all(0.0 < step <= criteria["max_sample_gap_s"] for step in dt):
        return {"success": False, "checks": {"synchronized_sampling": False}}
    coords, velocities = [], []
    safe = True
    collision_free = True
    floor_samples = site.get("floor_samples_ned_m", [])
    forward = math.radians(site["heading_deg"])
    speeds = []
    previous_positions = None
    for index, frame in enumerate(frames):
        if set(frame["agents"]) != set(names):
            raise ValueError("Every frame must contain the full fleet")
        members = [frame["agents"][n] for n in names]
        positions = [a["position_world_ned_m"] for a in members]
        measured_velocities = [a["velocity_world_ned_mps"] for a in members]
        if not all(math.isfinite(v) for row in positions + measured_velocities for v in row):
            raise ValueError("Invalid observed position or velocity")
        if previous_positions is not None and any(math.dist(a, b) > 10.0 * dt[index - 1] + 0.12
                                                  for a, b in zip(positions, previous_positions)):
            return {"success": False, "checks": {"physically_continuous_positions": False}}
        previous_positions = positions
        local = [corridor_coordinates(site, p) for p in positions]
        coords.append([(along, right - centerline_offset(site, along)) for along, right in local])
        velocities.append([v[0] * math.cos(forward) + v[1] * math.sin(forward) for v in measured_velocities])
        speeds.append(max(math.hypot(*v) for v in measured_velocities))
        for a, b in itertools.combinations(positions, 2):
            safe &= safe_aircraft_separation(a, b, criteria["min_separation_m"])
        collision_free &= all(a["collision"] is False for a in members)
        for p in positions:
            if floor_samples:
                nearby = [sample[2] for sample in floor_samples if math.dist(sample[:2], p[:2]) <= 1.0]
            else:
                nearby = [site["ground_z_ned_m"]]
            safe &= bool(nearby and abs(p[2] - site["origin_ned_m"][2]) <= criteria["max_altitude_error_m"]
                         and criteria["min_agl_m"] <= min(nearby) - p[2]
                         and max(nearby) - p[2] <= criteria.get("max_agl_m", math.inf))

    entered = _crossing_times(coords, 0.0)
    exited = _crossing_times(coords, site["length_m"])
    transited = all(a is not None and b is not None and 0 < a < b for a, b in zip(entered, exited))
    checks = {"all_transited": transited, "collision_free": collision_free, "separation_and_altitude": safe,
              "stable_start": speeds[0] <= criteria["max_hold_speed_mps"]}
    inside = [r for row in coords for s,r in row if 0.0 <= s <= site["length_m"]]
    left_clearance, right_clearance = site.get("wall_clearance_r_m", [criteria["wall_clearance_m"]] * 2)
    checks["within_surveyed_corridor"] = bool(inside) and all(
        site["bounds_r_m"][0] + left_clearance <= r <= site["bounds_r_m"][1] - right_clearance for r in inside)
    mode = task["maneuver"]
    def hold_qualified(i):
        row = coords[i]
        if speeds[i] > criteria["max_hold_speed_mps"] or min(p[0] for p in row) < site["length_m"]:
            return False
        if mode in ("batch", "morph"):
            return _abreast(row)
        if mode == "zipper":
            return _column(row, 1.2)
        return max(math.dist(a, b) for a, b in itertools.combinations(row, 2)) <= 8.5

    last = len(coords) - 1
    first_hold = last
    while first_hold > 0 and hold_qualified(first_hold - 1):
        first_hold -= 1
    checks["terminal_joint_hold"] = transited and hold_qualified(last) and (
        stamps[last] - stamps[max(first_hold, max(exited))] >= criteria["joint_hold_s"])
    if transited:
        views = []
        if mode == "scout":
            scout = tuple(names)[min(range(len(entered)), key=entered.__getitem__)]
            views = [scout_can_see(task, f["agents"][scout]) for f in frames]
        checks.update(_timing_checks(task, coords, velocities, stamps, entered, exited, views))
    return {"success": all(checks.values()), "checks": checks, "frames": len(frames),
            "entry_frames": dict(zip(names, entered)), "exit_frames": dict(zip(names, exited)),
            "duration_s": stamps[-1]}
