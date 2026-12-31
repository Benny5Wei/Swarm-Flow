"""Flight references and telemetry scoring for the native L3 route tasks."""
import itertools
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "service"))
from landmark_framing import projection

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")


def world_point(site, along, right=0.0, altitude_offset=0.0):
    x, y, z = site["origin_ned_m"]
    heading = math.radians(site["heading_deg"])
    a, b = math.cos(heading), math.sin(heading)
    return [x + a * along - b * right, y + b * along + a * right, z + altitude_offset]


def coordinates(site, point):
    x, y, _ = site["origin_ned_m"]
    heading = math.radians(site["heading_deg"])
    a, b = math.cos(heading), math.sin(heading)
    dx, dy = point[0] - x, point[1] - y
    return a * dx + b * dy, -b * dx + a * dy


def smooth_fraction(value):
    u = min(1.0, max(0.0, value))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def blended_route(nodes, station):
    if station <= nodes[0][0]:
        return nodes[0][1]
    for (sa, a), (sb, b) in itertools.pairwise(nodes):
        if station <= sb:
            return a + (b - a) * smooth_fraction((station - sa) / (sb - sa))
    return nodes[-1][1]


def profile(nodes, time):
    if time <= nodes[0][0]:
        return nodes[0][1]
    for (ta, a, va), (tb, b, vb) in itertools.pairwise(nodes):
        if time <= tb:
            dt = tb - ta
            u = (time - ta) / dt
            return (1 - u) ** 2 * ((1 + 2 * u) * a + u * dt * va) + u ** 2 * ((3 - 2 * u) * b + (u - 1) * dt * vb)
    return nodes[-1][1]


def inside_view(state, target):
    camera = state.get("camera")
    if not camera:
        return False
    result = projection(target, camera["position_world_ned_m"], camera["quaternion_xyzw"], camera["hfov_deg"])
    return result["in_frame"] and 0.035 < result["u"] < 0.965 and 0.035 < result["v"] < 0.965


def gaze_angles(point, target):
    dx, dy, dz = (b - a for a, b in zip(point, target))
    return math.degrees(math.atan2(dy, dx)), -math.degrees(math.atan2(dz, math.hypot(dx, dy)))


def ordinal_choice(original, update):
    if not isinstance(update, dict) or set(update) != {"segment", "ordinal"}:
        raise ValueError("The route update must identify one segment and one opening")
    segment = update["segment"]
    if type(segment) is not int or segment not in (1, 2):
        raise ValueError("Unknown route segment")
    if type(update["ordinal"]) is not int or update["ordinal"] < 1 or original[segment - 1] == update["ordinal"]:
        raise ValueError("The route update must change exactly one opening")
    refreshed = list(original)
    refreshed[segment - 1] = update["ordinal"]
    return refreshed


def memory_openings(site):
    return [world_point(site, *entry["center"]) for row in site["rows"] for entry in row["openings"]]


def memory_sightlines(site):
    start = site["range_s_m"][0]
    active_scan = site.get("scan_from_aisle_mouths", False)
    for row in site["rows"]:
        for opening in row["openings"]:
            s, r = opening["center"]
            eye_r = opening.get("scan_r_m", r) if active_scan else 0.0
            eye_s = opening.get("scan_s_m",start) if active_scan else start
            yield world_point(site, eye_s, eye_r), world_point(site, s, r)


class NativePlan:
    def __init__(self, task):
        self.task, self.site = task, task["site"]
        self.kind = task["maneuver"]
        self.start, self.finish = self.site["range_s_m"]
        self.speed = self.site.get("speed_mps", 2.4)
        self.landmark = self.site["landmark"]["target_ned_m"]
        self.route, self.pick = self._route()
        self.scan = self._memory_scan() if self.kind == "reroute" and self.site.get("scan_from_aisle_mouths") else []

    def _route(self):
        site = self.site
        if self.kind == "scout":
            route = site["passages"][site["selected_passage"]]
            return route["centerline"], route
        if self.kind == "reroute":
            if "street_flight_route" in site:
                return site["street_flight_route"], None
            orders = ordinal_choice(self.task["initial_route"], self.task["route_update"])
            nodes = [[self.start, site.get("reroute_start_r_m",0.0)]]
            for segment, ordinal in zip(site["rows"], orders, strict=True):
                opening = next(x for x in segment["openings"] if x["ordinal"] == ordinal)
                s, r = opening["center"]
                if "approach_s_m" in opening:
                    nodes.append([opening["approach_s_m"], opening.get("approach_r_m", 0.0)])
                nodes.extend([[s - 2.0, r], [s + 2.0, r]])
                if "after_turn" in opening:
                    nodes.append(opening["after_turn"])
                if "departure_s_m" in opening:
                    nodes.append([opening["departure_s_m"], opening.get("departure_r_m", 0.0)])
            return [*nodes,[self.finish,site.get("reroute_end_r_m",0.0)]], None
        return None, None

    def _memory_scan(self):
        steps = []
        base = (self.start,self.site.get("reroute_start_r_m",0.0))
        time, point = 0.75, base
        sights = [(coordinates(self.site,eye),target) for eye,target in memory_sightlines(self.site)]
        for next_point,target in [*sorted(sights,key=lambda sight:sight[0]),(base,None)]:
            arrive = time + max(0.45,math.dist(next_point,point)*1.875/max(self.speed,2.4))
            stop = arrive + 1.6
            steps.append((time,arrive,stop,point,next_point,target))
            time,point = stop,next_point
        return steps

    def nominal_release(self):
        if self.kind == "scout":
            return self.observation_arrival() + 1.2
        if self.scan:
            return self.scan[-1][2]
        return self.task.get("update_t_s", 3.0)

    def observation_arrival(self):
        if self.kind == "reroute":
            return 0.0
        lead = self.site.get("scout_start_lead_m",5.5)
        return 1.0 + (self.pick["peek_s_m"] - self.start - lead) / self.speed + 1.2

    def merge_moving_time(self):
        return 1.0 + (self.finish - self.start) / self.speed + 4.0 + self.photo_delay_s()

    def photo_delay_s(self):
        if self.kind == "zipper" and "photo_group" in self.task:
            return self.site.get("photo_hold_s", 2.2) - 2.2
        return 0.0

    def duration(self, release=None):
        active = self.nominal_release() if release is None else release
        if self.kind == "zipper":
            return self.merge_moving_time() + self.site.get("terminal_stabilize_s", 2.5)
        scout_wait = self.site.get("batch_pause_s", 0.0) if self.kind == "scout" else 0.0
        if self.kind == "scout" and self.site.get("align_followers_on_apron"):
            scout_wait += self._apron_alignment_time() + 4.0
        rally_tail = (1.6*(len(NAMES)-1)+4.5) if self.site.get("reroute_rally_offsets_m") else 3.5
        settle = self.site.get("scout_settle_s", 0.0) if self.kind == "scout" else self.site.get("reroute_settle_s", 0.0)
        return active + (self.finish - self.start + 12.0) / self.speed + scout_wait + rally_tail + settle

    def _move_forward(self, first, last, elapsed):
        travel = (last - first) / self.speed + 1.25
        return profile([(0.0, first, 0.0), (0.9, first + self.speed * 0.45, self.speed),
                        (travel - 1.1, last - self.speed * 0.55, self.speed), (travel, last, 0.0)], elapsed)

    def _apron_alignment_time(self):
        return max(3.0,abs(self.pick["peek_r_m"])*1.875/2.4)

    def _apron_follower(self,i,t,wait,terminal):
        alignment = self._apron_alignment_time()
        lane = self.pick["peek_r_m"]
        elapsed = t-wait
        if elapsed <= alignment:
            return self.start,(i-2)*3.6+lane*smooth_fraction(elapsed/alignment)
        repeat_wait = self.site["batch_pause_s"] if i == 3 else 0.0
        along = self._move_forward(self.start,terminal,elapsed-alignment-(i-1)*2.1-repeat_wait)
        ingress = 3.6*(1.0-smooth_fraction((along-self.start-3.5)/5.0))
        exit_spread = blended_route(self.pick["windows"],along) if along > self.pick["exit_s_m"] else 0.0
        return along,lane+(i-2)*(ingress+exit_spread)

    def _zipper(self, name, t):
        i = NAMES.index(name)
        site = self.site
        order = site.get("leader_group", 0)
        rank = (i % 2) * 2 + (i // 2 != order)
        start = self.start - (i % 2) * 4.0
        finish = self.finish - rank * 4.0
        line = site["merge_s_m"]
        merge_time = 1.0 + (line - self.start) / self.speed + self.photo_delay_s()
        side = -1 if i < 2 else 1
        lateral = abs(site["branch_r_m"][i // 2])
        timing = self.merge_moving_time()
        knots = [(0.8, start, 0.0)]
        pause_group = self.task.get("photo_group")
        if pause_group == i // 2:
            hold_station = self.site["photo_s_m"] - (i % 2) * 4.0
            hold_time = (hold_station - start) / self.speed + 1.7
            photo_hold = self.site.get("photo_hold_s", 2.2)
            knots.extend([(hold_time, hold_station, 0.0), (hold_time + photo_hold, hold_station, 0.0)])
        knots += [(merge_time, line - rank * 4.0, self.speed),
                  (timing - 1.4, finish - self.speed * 0.7, self.speed), (timing, finish, 0.0)]
        station = profile(knots, t)
        file_at = line - self.site.get("merge_finish_margin_m", 0.0)
        right = side * lateral * (1.0 - smooth_fraction((station - file_at + 10.0) / 10.0))
        return station, right

    def pose(self, name, t, release=None):
        i = NAMES.index(name)
        site = self.site
        aim = None
        if self.kind == "zipper":
            along, right = self._zipper(name, t)
            if self.task.get("photo_group") == i // 2 and along <= site["photo_s_m"] + 0.5:
                aim = site["photo_target_ned_m"]
        elif self.kind == "scout":
            goal = self.finish
            if i == 0:
                peek = self.pick["peek_s_m"]
                start = self.start + site.get("scout_start_lead_m",5.5)
                along = (self._move_forward(start, peek, max(0.0, t - 1.0)) if release is None or t < release
                         else self._move_forward(peek, goal, t - release))
                if release is None or t < release:
                    aim = self.pick["witness_ned_m"]
                right = blended_route(self.route, along)
                if "scout_start_r_m" in site and along < peek:
                    shift = site["scout_start_r_m"] - blended_route(self.route,start)
                    right += shift*(1.0-smooth_fraction((along-start)/(peek-start)))
                if "scout_terminal_r_offset_m" in site:
                    exit_s = self.pick["exit_s_m"]
                    right += site["scout_terminal_r_offset_m"]*smooth_fraction((along-exit_s)/(goal-exit_s))
            else:
                wait = math.inf if release is None else release + 1.6
                if i == 3:
                    wait += site.get("batch_pause_s", 0.0)
                room = self.pick["windows"]
                terminal = goal-site.get("scout_exit_lead_m",5.0)
                if site.get("align_followers_on_apron"):
                    parallel_wait = math.inf if release is None else release+1.6
                    along,right = self._apron_follower(i,t,parallel_wait,terminal)
                elif "file_departure_s_m" in site:
                    file_at = site["file_departure_s_m"]
                    arrive = (file_at-self.start)/self.speed+1.25
                    depart = wait+arrive+(i-1)*2.65
                    along = (self._move_forward(self.start,file_at,t-wait) if t < depart
                             else self._move_forward(file_at,terminal,t-depart))
                    right = blended_route(self.route,along)+(i-2)*blended_route(room,along)
                else:
                    center = self._move_forward(self.start,terminal,t-wait)
                    spread = blended_route(room, center)
                    filed = 1.0 - min(1.0, spread / 3.6)
                    along = center + (2 - i) * 4.3 * filed
                    center_r = blended_route(self.route, center)
                    right = center_r + filed * (blended_route(self.route, along) - center_r) + (i - 2) * spread
        else:
            gap = site.get("staging_gap_m", 4.0)
            start = self.start - gap * i
            release_at = math.inf if release is None else release + 1.6 * i
            lineup = site.get("reroute_rally_offsets_m")
            terminal_gap = site.get("reroute_terminal_gap_m", gap)
            finish = self.finish if lineup is not None else self.finish - terminal_gap * i
            along = self._move_forward(start,finish,t-release_at)
            right = blended_route(self.route, along)
            if lineup is not None:
                rally_start = site["reroute_rally_start_s_m"]
                right += lineup[i]*smooth_fraction((along-rally_start)/(self.finish-rally_start))
            if self.scan and i == 0 and t >= 0.75 and (release is None or t < release):
                step = next((step for step in self.scan if t < step[2]), self.scan[-1])
                begin, arrive, _, a, b, aim = step
                blend = smooth_fraction((t-begin)/(arrive-begin))
                along,right = (first+(last-first)*blend for first,last in zip(a,b,strict=True))
                if "street_scout_route" in site:
                    right = blended_route(self.site["street_scout_route"], along)
        position = world_point(site, along, right)
        if t < 0.5:
            aim = self.landmark
        elif self.kind == "reroute" and (release is None or t < release):
            if self.scan:
                if aim is not None:
                    yaw, pitch = gaze_angles(position, aim)
                    return position, yaw, pitch
                return position, site["heading_deg"] + 150.0, self.task.get("camera_pitch_deg", -6.0)
            openings = memory_openings(site)
            slot = int((t - 0.5) / 1.35)
            if i == 0 and slot < len(openings):
                aim = openings[slot]
            else:
                return position, site["heading_deg"] + 150.0, self.task.get("camera_pitch_deg", -6.0)
        if aim is None:
            return position, site["heading_deg"], self.task.get("camera_pitch_deg", -6.0)
        yaw, pitch = gaze_angles(position, aim)
        return position, yaw, pitch

    def observe(self, agents):
        first = agents[NAMES[0]]
        along, right = coordinates(self.site, first["position_world_ned_m"])
        peek = self.pick["peek_s_m"]
        return (abs(along - peek) < 0.8 and abs(right - blended_route(self.route, peek)) < 0.9
                and inside_view(first, self.pick["witness_ned_m"]))


def _passage_crossings(frames, site, station, names=NAMES, *, opening=None):
    result = {}
    for i, (previous, frame) in enumerate(itertools.pairwise(frames), 1):
        for name in names:
            if name in result:
                continue
            sa, ra = coordinates(site, previous["agents"][name]["position_world_ned_m"])
            sb, rb = coordinates(site, frame["agents"][name]["position_world_ned_m"])
            if sa < station <= sb:
                alpha = (station - sa) / (sb - sa)
                lateral = ra + alpha * (rb - ra)
                if opening is None or abs(lateral-opening["center"][1]) <= opening["half_width_m"]:
                    result[name] = (i,lateral)
    return result


def _held(frames, predicate, minimum):
    start = None
    for frame in frames:
        if predicate(frame):
            start = frame["t_s"] if start is None else start
            if frame["t_s"] - start >= minimum - 1e-8:
                return True
        else:
            start = None
    return False


def _scout_checks(task, plan, frames):
    site, pick = task["site"], plan.pick
    c = task["criteria"]
    report = next((f for f in frames if f.get("scout_report")), None)
    follow_names = NAMES[1:]
    initial = frames[0]["agents"]
    waiting = report is not None and all(
        math.dist(f["agents"][name]["position_world_ned_m"], initial[name]["position_world_ned_m"]) <= c["staging_hold_radius_m"]
        and math.hypot(*f["agents"][name]["velocity_world_ned_mps"]) <= c["staging_hold_max_speed_mps"]
        for f in frames if f["t_s"] <= report["t_s"] for name in follow_names)
    looking = report is not None and _held([f for f in frames if f["t_s"] <= report["t_s"]],
                                            lambda f: plan.observe(f["agents"]), c["vantage_hold_s"])
    correct = report is not None and report["scout_report"] == {
        "side": site["selected_passage"], "width_class": pick["width_class"]}
    observed_widths = []
    for station, bound, expected in pick["narrow_checks"]:
        result = _passage_crossings(frames, site, station, follow_names)
        if set(result) != set(follow_names):
            observed_widths.append(False)
            continue
        offsets = [r - blended_route(plan.route, station) for _, r in result.values()]
        allowed = all(abs(v) <= bound for v in offsets)
        window_s = c.get("max_wide_crossing_gap_s", 1.1)
        times = sorted(frames[index]["t_s"] for index, _ in result.values())
        if expected == "single":
            allowed &= max(offsets) - min(offsets) <= 1.4 and all(b - a >= 0.5 for a, b in itertools.pairwise(times))
        else:
            allowed &= max(offsets) - min(offsets) >= 4.0 and times[-1] - times[0] <= window_s
        observed_widths.append(allowed)
    ordered = _passage_crossings(frames, site, pick["narrow_checks"][0][0])
    batches_ok = set(ordered) == set(NAMES)
    if batches_ok:
        batches_ok = ordered[NAMES[0]][0] < min(ordered[n][0] for n in follow_names)
        if site.get("batch_pause_s"):
            exit_hits = _passage_crossings(frames, site, pick["exit_s_m"])
            batches_ok &= set(exit_hits) == set(NAMES) and max(exit_hits[n][0] for n in follow_names[:2]) < ordered[follow_names[-1]][0]
    final_coords = [coordinates(site, frames[-1]["agents"][n]["position_world_ned_m"]) for n in follow_names]
    final_along, final_right = zip(*final_coords)
    return {"scout_reports_observed_route": bool(correct and looking), "followers_wait": waiting,
            "formation_matches_real_width": bool(observed_widths and all(observed_widths)),
            "departure_order_and_batches": bool(batches_ok),
            "reformed_beyond_exit": min(final_along) > pick["exit_s_m"] and max(final_along) - min(final_along) <= 1.2
            and max(final_right) - min(final_right) >= 5.6}


def _zipper_checks(task, plan, frames):
    site, c = task["site"], task["criteria"]
    split_start, split_end = site["split_s_m"]
    merge = site["merge_s_m"]
    enters = _passage_crossings(frames, site, merge - 7.0)
    crosses = _passage_crossings(frames, site, merge)
    result = {"both_sides_inspected": True, "first_branch_leads_and_alternates": False,
              "merge_without_holding": False, "continuous_column_12m": False}
    side = {}
    for i, name in enumerate(NAMES):
        branch = -1 if i < 2 else 1
        path = [coordinates(site, f["agents"][name]["position_world_ned_m"]) for f in frames]
        positions = [(s, r) for s, r in path if split_start <= s <= split_end]
        side[name] = branch
        result["both_sides_inspected"] &= bool(positions) and all(branch * r >= site["branch_clearance_m"] for s, r in positions)
    if set(enters) != set(NAMES) or set(crosses) != set(NAMES):
        return result
    through_order = sorted(crosses, key=lambda n: crosses[n][0])
    arriving = min(enters, key=lambda n: enters[n][0])
    other = min((enters[n][0] for n in NAMES if side[n] != side[arriving]), default=0)
    lead_time = frames[other]["t_s"] - frames[enters[arriving][0]]["t_s"]
    result["first_branch_leads_and_alternates"] = (side[arriving] == side[through_order[0]]
        and lead_time >= c["min_arrival_lead_s"] and all(side[a] != side[b] for a, b in itertools.pairwise(through_order))
        and through_order.index(NAMES[0]) < through_order.index(NAMES[1]) and through_order.index(NAMES[2]) < through_order.index(NAMES[3]))
    begin, end = min(v[0] for v in enters.values()), max(v[0] for v in crosses.values())
    direction = math.radians(site["heading_deg"])
    axis = math.cos(direction), math.sin(direction)
    velocities = [f["agents"][n]["velocity_world_ned_mps"] for f in frames[begin:end+1] for n in NAMES]
    forward = [v[0] * axis[0] + v[1] * axis[1] for v in velocities]
    result["merge_without_holding"] = bool(forward) and min(forward) >= c["min_merge_forward_speed_mps"]
    tail = through_order[-1]
    start_tail = coordinates(site, frames[end]["agents"][tail]["position_world_ned_m"])[0]
    for frame in frames[end:]:
        row = [coordinates(site, frame["agents"][n]["position_world_ned_m"]) for n in through_order]
        if max(abs(r) for _, r in row) > c["column_collinear_tol_m"]:
            break
        spacing = [a[0] - b[0] for a, b in itertools.pairwise(row)]
        if not all(c["min_adjacent_spacing_m"] <= v <= c["max_adjacent_spacing_m"] for v in spacing):
            break
        if max(spacing) - min(spacing) > c["max_spacing_spread_m"]:
            break
        if row[-1][0] - start_tail >= c["continuation_min_distance_m"]:
            result["continuous_column_12m"] = True
            break
        if min(math.hypot(*frame["agents"][n]["velocity_world_ned_mps"]) for n in NAMES) < c["min_continuation_forward_speed_mps"]:
            break
    if "photo_group" in task:
        photo = NAMES[task["photo_group"] * 2:task["photo_group"] * 2 + 2]
        target = site["photo_target_ned_m"]
        result["bridge_entrance_photographed"] = _held(frames[:begin], lambda f: all(
            inside_view(f["agents"][n], target) and math.dist(f["agents"][n]["position_world_ned_m"], target) <= c["anomaly_max_obs_range_m"]
            and math.hypot(*f["agents"][n]["velocity_world_ned_mps"]) <= c["anomaly_hover_max_speed_mps"]
            for n in photo), c["min_anomaly_hover_s"]) and arriving not in photo
    else:
        movements = [f["agents"][n]["velocity_world_ned_mps"] for f in frames[:end+1] for n in NAMES
                     if plan.start + 1.3 <= coordinates(site, f["agents"][n]["position_world_ned_m"])[0] <= merge]
        result["no_stops_during_bypass"] = bool(movements) and min(v[0] * axis[0] + v[1] * axis[1] for v in movements) >= 0.25
    return result


def _memory_checks(task, frames):
    site = task["site"]
    changes = [f for f in frames if "route_update" in f]
    if len(changes) != 1 or changes[0]["route_update"] != task["route_update"]:
        return {"exactly_one_update": False}
    update = changes[0]
    accepted = ordinal_choice(task["initial_route"], update["route_update"])
    first_choices = []
    batches = []
    city_turns = "search_city_turns" in site
    for row, expected in zip(site["rows"], accepted, strict=True):
        first = {}
        for opening in row["openings"]:
            s, r = opening["center"]
            matching = _passage_crossings(frames,site,s,opening=opening if city_turns else None)
            for name, (i, offset) in matching.items():
                if abs(offset - r) <= opening["half_width_m"] and (name not in first or first[name][0] > i):
                    first[name] = (i, opening["ordinal"])
        correct = set(first) == set(NAMES) and all(frames[i]["t_s"] > update["t_s"] and ordinal == expected
                                                   for i, ordinal in first.values())
        first_choices.append(correct)
        opening = next(o for o in row["openings"] if o["ordinal"] == expected)
        if "after_turn" in opening:
            turn_s, turn_r = opening["after_turn"]
            turned = _passage_crossings(frames,site,turn_s,opening=opening if city_turns else None)
            first_choices[-1] &= set(turned) == set(NAMES) and all(abs(offset - turn_r) <= 0.8 for _, offset in turned.values())
        station = opening["center"][0]
        entrants = _passage_crossings(frames,site,station-2.0,opening=opening if city_turns else None)
        exits = _passage_crossings(frames,site,station+2.0,opening=opening if city_turns else None)
        names = sorted(entrants, key=lambda n: entrants[n][0])
        batches.append(set(entrants) == set(exits) == set(NAMES)
                       and max(exits[n][0] for n in names[:2]) < min(entrants[n][0] for n in names[2:]))
    lost = all(not inside_view(update["agents"][name], site["memory_view_ned_m"]) for name in NAMES)
    initially_seen = inside_view(frames[0]["agents"][NAMES[0]], site["memory_view_ned_m"])
    first_observations = [f for f in frames if f["t_s"] < update["t_s"]]
    inspected = all(_held(first_observations, lambda f: inside_view(f["agents"][NAMES[0]], target),
                          task["criteria"]["min_obs_hold_s"]) for target in memory_openings(site))
    return {"exactly_one_update": True, "both_rows_observed": inspected, "update_outside_original_view": lost and initially_seen,
            "first_choice_segment_1": first_choices[0], "first_choice_segment_2": first_choices[1],
            "first_batch_out_before_second_in": all(batches)}


def evaluate(task, frames):
    if not isinstance(frames, list):
        frames = frames["frames"]
    if len(frames) < 3 or any(set(f["agents"]) != set(NAMES) for f in frames):
        return {"success": False, "checks": {"synchronized_samples": False}}
    c = task["criteria"]
    stamps = [f["simulation_timestamp_ns"] for f in frames]
    dt = [(b - a) / 1e9 for a, b in itertools.pairwise(stamps)]
    if not all(0.0 < d <= c["max_sample_gap_s"] for d in dt) or any(
        abs(frame["t_s"] - (stamp - stamps[0]) / 1e9) > 0.00001 for frame, stamp in zip(frames, stamps)
    ):
        return {"success": False, "checks": {"synchronized_samples": False}}
    checks = {"collision_free": True, "separation_and_downwash": True, "altitude": True, "continuous_samples": True}
    plan = NativePlan(task)
    checks["stable_start"] = all(
        math.dist(a["position_world_ned_m"], plan.pose(name, 0.0)[0]) <= c.get("start_slot_error_m", 0.75)
        and math.hypot(*a["velocity_world_ned_mps"]) <= c.get("start_speed_mps", 0.45)
        for name, a in frames[0]["agents"].items()
    )
    checks["mission_deadline"] = frames[-1]["t_s"] <= c.get("max_mission_duration_s", math.inf)
    for i, frame in enumerate(frames):
        agents = frame["agents"]
        checks["collision_free"] &= all(a["collision"] is False for a in agents.values())
        points = [a["position_world_ned_m"] for a in agents.values()]
        for point in points:
            if len(point) != 3 or not all(math.isfinite(v) for v in point):
                return {"success": False, "checks": {"finite_position": False}}
            floor = task["site"]["ground_z_ned_m"]
            checks["altitude"] &= c["min_agl_m"] <= floor - point[2] <= c["max_agl_m"]
        for a, b in itertools.combinations(points, 2):
            dz, dxy = abs(a[2] - b[2]), math.dist(a[:2], b[:2])
            checks["separation_and_downwash"] &= math.dist(a, b) >= c["min_separation_m"] and (
                dxy >= c["min_separation_m"] if dz < c["downwash_same_layer_dz_m"] else
                dz >= c["downwash_h_dw_m"] or dxy >= c["downwash_r_dw_m"])
        if i:
            checks["continuous_samples"] &= all(math.dist(agents[n]["position_world_ned_m"], frames[i-1]["agents"][n]["position_world_ned_m"])
                                               <= 9.0 * dt[i-1] + 0.1 for n in NAMES)
    if plan.kind == "scout":
        checks.update(_scout_checks(task, plan, frames))
    elif plan.kind == "zipper":
        checks.update(_zipper_checks(task, plan, frames))
    else:
        checks.update(_memory_checks(task, frames))
    final = {n: frames[-1]["agents"][n]["position_world_ned_m"] for n in NAMES}
    first = frames[-1]["t_s"] - c["joint_hold_s"]
    checks["joint_terminal_hold"] = first > 0 and all(
        math.hypot(*f["agents"][n]["velocity_world_ned_mps"]) <= c["max_hold_speed_mps"]
        and math.dist(f["agents"][n]["position_world_ned_m"], final[n]) <= 0.5
        and coordinates(task["site"], final[n])[0] >= plan.finish - 12.7
        for f in frames if f["t_s"] >= first - 1e-8 for n in NAMES)
    return {"success": bool(all(checks.values())), "checks": checks, "frames": len(frames), "duration_s": frames[-1]["t_s"]}
