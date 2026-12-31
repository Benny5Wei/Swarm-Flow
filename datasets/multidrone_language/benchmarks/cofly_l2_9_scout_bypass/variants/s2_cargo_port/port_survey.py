"""Read native port lane geometry and RGB from the running UnrealZoo map."""

import io
import math

import cv2
import numpy as np

from controller import T_INIT_HOLD, T_PEEK_1_ARRIVE, reference_pose, step_wait
from evaluator import FOLLOWERS, NAMES, SCOUT, body_slot_to_ned, make_task, ned_m_to_ue_cm, rotate_yard_point, rotate_yard_yaw
from unrealzoo_bypass_survey import actor_colors, object_mask, route_ground


def translate_task(task, dx, dy, ground, *, flight_height=None):
    site = task["site"]
    dz = ground - site["ground_z_ned_m"]
    height = task["parameters"]["nominal_agl_m"] if flight_height is None else flight_height
    dz_flight = ground - height - task["parameters"]["flight_z_ned_m"]
    delta = (dx, dy, dz_flight)

    def shift(point):
        return [a + b for a, b in zip(point, delta[:len(point)], strict=True)]

    for key in ("scout_start_ned_m", "scout_left_peek_ned_m", "scout_right_peek_ned_m",
                "follower_staging_center_ned_m", "scout_goal_ned_m", "follower_goal_center_ned_m"):
        site[key] = shift(site[key])
    site["scout_start_ned_m"][1] += 0.2
    site["follower_staging_center_ned_m"][1] += 0.35
    for key in ("left_channel_x_ned_m", "right_channel_x_ned_m"):
        site[key] += dx
    for key in ("downstream_min_y_ned_m", "downstream_max_y_ned_m"):
        site[key] += dy
    pier = site["pier"]
    pier["center_ned_m"] = shift(pier["center_ned_m"])
    pier["bounds_x_ned_m"] = [a + dx for a in pier["bounds_x_ned_m"]]
    pier["bounds_y_ned_m"] = [a + dy for a in pier["bounds_y_ned_m"]]
    pier["left_edge_x_ned_m"] += dx
    pier["right_edge_x_ned_m"] += dx
    barrier = site["barrier"]
    for axis, offset in zip("xyz", (dx, dy, dz), strict=True):
        key = f"bounds_{axis}_ned_m"
        barrier[key] = [value + offset for value in barrier[key]]
    barrier["center_ned_m"] = shift(barrier["center_ned_m"])
    barrier["inspection_target_ned_m"] = shift(barrier["inspection_target_ned_m"])
    for stage in task["milestones"].values():
        for row in stage.values():
            row["world_ned_m"] = shift(row["world_ned_m"])
    task["milestones"]["initial_staging"][SCOUT]["world_ned_m"] = site["scout_start_ned_m"].copy()
    for name in FOLLOWERS:
        task["milestones"]["initial_staging"][name]["world_ned_m"][1] += 0.35
    site["ground_z_ned_m"] = ground
    task["parameters"]["flight_z_ned_m"] += dz_flight
    task["parameters"]["nominal_agl_m"] = height
    overview = task["overview_camera"]
    overview["eye_ned_m"] = shift(overview["eye_ned_m"])
    overview["ue_cm"] = ned_m_to_ue_cm(overview["eye_ned_m"])
    return task


def _camera(client, task, pose, pitch, yaw, fov=70.0):
    x, y, z = ned_m_to_ue_cm(rotate_yard_point(task, pose))
    yaw = rotate_yard_yaw(task, yaw)
    client.request(f"vset /camera/0/location {x:.3f} {y:.3f} {z:.3f}")
    client.request(f"vset /camera/0/rotation {pitch:.3f} {yaw:.3f} 0")
    client.request(f"vset /camera/0/fov {fov}")
    step_wait(client, 2)


def _depth_at_view(client, task, pose, pitch, yaw):
    _camera(client, task, pose, pitch, yaw)
    raw = client.request("vget /camera/0/depth npy", timeout=30)
    image = np.load(io.BytesIO(raw)).squeeze()
    iy, ix = image.shape[0] // 2, image.shape[1] // 2
    value = float(np.median(image[iy - 1:iy + 2, ix - 1:ix + 2])) / 100.0
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid native depth {value} at {pose}")
    return value


def _sightline_distance(client, task, start, target):
    dx, dy, dz = [b - a for a, b in zip(start, target, strict=True)]
    bearing = math.degrees(math.atan2(dy, dx))
    pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return _depth_at_view(client, task, start, pitch, bearing), math.dist(start, target)


def _surface_occluded(client, task, start, target):
    observed, distance = _sightline_distance(client, task, start, target)
    return observed < distance - 1.0


def _red_stack_in_view(camera, mask, raw):
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    red_camera = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(red_camera)
    red = ((hue <= 12) | (hue >= 165)) & (sat >= 73) & (val >= 40)
    present = int(np.count_nonzero(red & mask))
    competing = int(np.count_nonzero(red & ~mask))
    if present / mask.size < 0.002 or present < 0.45 * competing:
        raise ValueError(f"Red container stack is not distinctive in camera {camera}: {present} target, {competing} other red pixels")
    return present


def staging_stack_frame(client, name, colors, preview, *, camera=0):
    previous = None
    settled = False
    for _ in range(3):
        raw = client.request(f"vget /camera/{camera}/lit png", timeout=30)
        mask = object_mask(client, camera, colors)
        if previous is not None and np.count_nonzero(previous != mask) <= 0.005 * mask.size:
            settled = True
            break
        previous = mask
        step_wait(client, 2)
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        preview.write_bytes(raw)
        cv2.imwrite(str(preview.with_stem(preview.stem + "-mask")), mask.astype(np.uint8) * 255)
    if not settled:
        raise ValueError(f"{name} staging RGB and native mask did not settle")
    rows, columns = mask.nonzero()
    height, width = mask.shape
    area = len(rows) / mask.size
    bounds = [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())] if len(rows) else []
    if (area < 0.003 or min(rows.min(), columns.min()) < 0.04 * min(height, width)
            or rows.max() > 0.96 * height or columns.max() > 0.96 * width):
        raise ValueError(f"{name} initial landmark fails framing: area={area:.4f}, bounds={bounds}, image={width}x{height}")
    return {"mask_area_fraction": area, "mask_bounds_xyxy_px": bounds,
            "red_native_pixels": _red_stack_in_view(camera, mask, raw)}


def choose_staging_camera(client, task, target_colors, evidence, preview_dir=None):
    trials = evidence.setdefault("staging_camera_trials", [])
    for pitch, fov in ((-21.0, 102.0), (-25.0, 108.0), (-29.0, 116.0), (-33.0, 122.0)):
        index = len(trials)
        trial = {"pitch_deg": pitch, "hfov_deg": fov}
        trials.append(trial)
        views = {}
        for name in NAMES:
            spawn, yaw = reference_pose(task, name, 0.0)
            _camera(client, task, spawn.tolist(), pitch, yaw, fov)
            try:
                preview = preview_dir / f"view-{index}-{name}.png" if preview_dir is not None else None
                views[name] = staging_stack_frame(client, name, target_colors, preview)
            except ValueError as error:
                trial.update(rejected_for=name, rejection=str(error))
                break
        if len(views) == len(NAMES):
            task["camera"].update(mount_pitch_deg=pitch, hfov_deg=fov)
            task["camera_mount"].update(pitch_deg=pitch, hfov_deg=fov)
            trial["validated"] = list(views)
            return views
    raise ValueError("No shared camera setting frames the complete native red stack from these four positions")


def layout_candidates(settings):
    for x, y, rotation, open_side, heights, offsets in settings.get("focused_pier_lot_survey", []):
        for height in heights:
            for offset in offsets:
                yield x, y, open_side, rotation, height, offset
    for x, y, rotation, open_side, heights in settings["pier_lot_survey"]:
        for height in heights:
            yield x, y, open_side, rotation, height, 0.0
    for x, y, headings in settings["native_stack_survey"]:
        for heading in headings:
            for side in ("left", "right"):
                yield x, y, side, heading, 7.0, 0.0


def clear_staging_poses(task, poses, staging_hit):
    safe_distance = task["criteria"]["min_separation_m"] + 0.2
    adjusted = {name: point.copy() for name, point in poses.items()}
    shifts = ((0.0, 0.0), (0.0, 0.9), (0.0, 1.4), (-0.85, 0.8), (0.85, 0.8), (-1.05, 1.4), (1.05, 1.4))
    for name in NAMES:
        x, y, z = poses[name]
        for lateral, back in shifts:
            eye = [x + lateral, y + back, z]
            if (all(math.dist(eye, other) >= safe_distance for key, other in adjusted.items() if key != name)
                    and not staging_hit(rotate_yard_point(task, eye))):
                adjusted[name] = eye
                break
        else:
            return None
    return adjusted


def place_hidden_staging(client, task, target_row, blocked_side, tall_rays, ray_y, evidence,
                         *, validate_view=None, staging_hit=None, staging_nudge=None):
    site = task["site"]
    pier = site["pier"]
    previous_front = pier["bounds_y_ned_m"][1]
    measured_front = max(p[1] for p in target_row) + 1.25
    delta = measured_front - previous_front
    pier["bounds_y_ned_m"][1] = measured_front
    for side in ("left", "right"):
        site[f"scout_{side}_peek_ned_m"][1] += delta - 1.2
    key_scout = "scout_start_ned_m"
    key_team = "follower_staging_center_ned_m"
    starts = {key: site[key].copy() for key in (key_scout, key_team)}
    sign = 1.0 if blocked_side == "right" else -1.0
    trials = evidence.setdefault("staging_trials", [])
    peek_trials = evidence.setdefault("scout_view_trials", [])
    peek_key = f"scout_{blocked_side}_peek_ned_m"
    base_peek = site[peek_key]
    # Keep the closed-side braking point outside the scored pier zone.
    peek_y = max(base_peek[1], measured_front + task["criteria"]["pier_zone_pad_m"] + 1.0)
    thick_faces = sorted(tall_rays, key=lambda ray: -sign * ray["survey_ned_m"][0])
    for ray in thick_faces:
        x, _, z = ray["survey_ned_m"]
        target = [x, ray_y - ray["forward_depth_m"] + 0.2, z]
        if target[1] > measured_front - 2.0:
            continue
        for lift in (0.0, 1.25, 1.75, 2.25):
            peek = [base_peek[0], peek_y, base_peek[2] - lift]
            observed, distance = _sightline_distance(client, task, peek, target)
            peek_trials.append({"peek_world_ned_m": rotate_yard_point(task, peek),
                                "target_world_ned_m": rotate_yard_point(task, target),
                                "observed_range_m": observed, "target_range_m": distance})
            if observed >= distance - 1.0:
                site[peek_key] = peek
                break
        else:
            continue
        shifts = (15.0, 13.0, 11.0, 9.0, 7.0) if staging_hit else (7.0, 9.0, 11.0, 13.0, 15.0)
        for lateral in shifts:
            point = starts[key_scout]
            site[key_scout] = [point[0] + sign * (lateral + 6.4), measured_front + 3.25, point[2]]
            point = starts[key_team]
            center = [point[0] + sign * lateral, measured_front + 3.9, point[2]]
            site[key_team] = center
            site["follower_starts_ned_m"] = {name: [center[0] + offset, *center[1:]]
                                            for name, offset in zip(FOLLOWERS, (0.0, -3.2, 3.2), strict=True)}
            poses = {name: reference_pose(task, name, 0.0)[0].tolist() for name in NAMES}
            if staging_nudge:
                name, lateral_m, back_m = staging_nudge
                poses[name][0] += sign * lateral_m
                poses[name][1] += back_m
            if staging_hit is not None:
                adjusted = clear_staging_poses(task, poses, staging_hit)
                if adjusted is None:
                    trials.append({"lateral_shift_m": sign * lateral, "staging_rejection": "collision footprint"})
                    continue
                site[key_scout] = adjusted[SCOUT]
                site["follower_starts_ned_m"] = {name: adjusted[name] for name in FOLLOWERS}
                poses = adjusted
            hidden = [name for name, eye in poses.items() if _surface_occluded(client, task, eye, target)]
            trial = {"target_world_ned_m": rotate_yard_point(task, target), "lateral_shift_m": sign * lateral,
                     "hidden_for": hidden, "measured_stack_front_ned_m": measured_front,
                     "positions_world_ned_m": {name: rotate_yard_point(task, eye) for name, eye in poses.items()}}
            trials.append(trial)
            if len(hidden) != len(NAMES):
                continue
            left, right = min(p[0] for p in target_row) - 6.1, max(p[0] for p in target_row) + 6.1
            back, front = min(p[1] for p in target_row) - 1.25, measured_front
            site["start_yaws_deg"] = {}
            for name, eye in poses.items():
                angles = [math.degrees(math.atan2(y - eye[1], x - eye[0])) for x in (left, right) for y in (back, front)]
                site["start_yaws_deg"][name] = (min(angles) + max(angles)) / 2.0
            if validate_view is not None:
                try:
                    evidence["staging_visibility"] = validate_view()
                except ValueError as error:
                    trial["view_rejection"] = str(error)
                    continue
            distance = math.dist(poses[SCOUT], site[f"scout_{blocked_side}_peek_ned_m"])
            site["reconnaissance_extra_s"] = max(0.0, 1.875 * distance / 6.0 - (T_PEEK_1_ARRIVE - T_INIT_HOLD))
            for name, eye in poses.items():
                task["milestones"]["initial_staging"][name].update(world_ned_m=eye, yaw_deg=site["start_yaws_deg"][name])
            for name, offset in (("Drone3", -2.5), ("Drone4", 2.5)):
                slot = task["formation"]["follower_slots_body_m"][name]
                slot[1] = offset
                goal = body_slot_to_ned(site["follower_goal_center_ned_m"], site["heading_deg"], slot)
                task["milestones"]["downstream_rejoin_hold"][name].update(world_ned_m=goal, body_m=slot)
            return target
    raise ValueError("No native staging pose meets the scout reveal and complete red-stack view requirements")


def route_beyond_native_row(task, aligned_actors):
    site = task["site"]
    side = task["parameters"]["open_side"]
    toward_stack = -1.0 if side == "left" else 1.0
    open_x = site[f"{side}_channel_x_ned_m"]
    center_x, _, z = site["follower_goal_center_ned_m"]
    slot_gap = 3.7
    scout_x = center_x + toward_stack * 2.0 * slot_gap
    lateral_min, lateral_max = sorted((scout_x, open_x))
    row = {
        name: pos for name, pos in aligned_actors.items()
        if (lateral_min - 6.1 <= pos[0] <= lateral_max + 6.1
            and site["downstream_min_y_ned_m"] <= pos[1] <= site["pier"]["bounds_y_ned_m"][0]
            and pos[2] - 2.5 <= z + 0.5 and pos[2] >= z - 0.5)
    }
    if not row:
        return None

    outer_face = min(pos[1] - 1.25 for pos in row.values())
    turn_y = outer_face - 1.6
    if turn_y < site["downstream_min_y_ned_m"] + 0.3:
        raise ValueError(f"Native row leaves too little space for the downstream turn: face_y={outer_face}")
    site["native_rejoin_turn_y_ned_m"] = turn_y
    site["follower_goal_center_ned_m"] = [center_x, turn_y, z]
    site["scout_goal_ned_m"] = [scout_x, turn_y, z]
    order = sorted(FOLLOWERS, key=lambda name: abs(site["follower_starts_ned_m"][name][0] - open_x))
    hold = task["milestones"]["downstream_rejoin_hold"]
    hold[SCOUT]["world_ned_m"] = site["scout_goal_ned_m"]
    for name, offset in zip(order, (-slot_gap, 0.0, slot_gap), strict=True):
        slot = [0.0, toward_stack * offset, 0.0]
        task["formation"]["follower_slots_body_m"][name] = slot
        hold[name].update(body_m=slot, world_ned_m=body_slot_to_ned(
            site["follower_goal_center_ned_m"], site["heading_deg"], slot))
    return {"outer_face_y_ned_m": outer_face, "turn_y_ned_m": turn_y, "actors": list(row)}


def measure_port_candidate(client, x, y, side, rotation, flight_height, actors, evidence,
                           *, lane_shift=0.0, open_half_width=3.5, preview_dir=None,
                           staging_hit=None, staging_nudge=None):
    canonical = make_task(open_side=side)
    if rotation:
        canonical["scoring_frame"] = {"origin_world_ned_m": [x, y], "yaw_deg": rotation}
    aligned = {name: rotate_yard_point(canonical, pos, inverse=True) for name, pos in actors.items()}
    names = [name for name, (px, py, _) in aligned.items() if abs(px - x) <= 7.5 and abs(py - y) <= 6.1]
    if len(names) < 9:
        raise ValueError("no multi-tier native container row")
    if lane_shift:
        canonical["site"][f"{side}_channel_x_ned_m"] += lane_shift
        canonical["site"][f"scout_{side}_peek_ned_m"][0] += lane_shift
        canonical["site"]["scout_exit_turn_lateral_m"] = 0.0
    open_channel_offset = canonical["site"][f"{side}_channel_x_ned_m"] - 6.6
    floor_points = [[x + open_channel_offset, y + dy, -25.0] for dy in (10.0, 7.5, 4.0)]
    floors = route_ground(client, [rotate_yard_point(canonical, pos) for pos in floor_points], step_wait)
    ground = float(np.median(floors))
    evidence["entrance_floor_z_ned_m"] = floors
    task = translate_task(canonical, x - 6.6, y + 0.5, ground, flight_height=flight_height)
    site = task["site"]
    barrier = site["barrier"]
    z = task["parameters"]["flight_z_ned_m"]
    closed_side = task["parameters"]["blocked_side"]
    open_x, closed_x = site[f"{side}_channel_x_ned_m"], site[f"{closed_side}_channel_x_ned_m"]
    ray_y = y + 7.5
    depths = {}
    for direction, lane in (("closed", closed_x), ("open", open_x)):
        readings = []
        depths[direction] = readings
        half_width = 3.5 if direction == "closed" else open_half_width
        for dx in (-half_width, -half_width / 2.0, 0.0, half_width / 2.0, half_width):
            for vertical in (-0.5, 0.5):
                pose = [lane + dx, ray_y, z + vertical]
                value = _depth_at_view(client, task, pose, 0.0, -90.0)
                readings.append(value)
                evidence["depth_rays"].append({"lane": direction, "survey_ned_m": pose,
                                               "camera_ned_m": rotate_yard_point(task, pose), "forward_depth_m": value})
        if (direction == "closed" and max(readings) > 13.5) or (direction == "open" and min(readings) < 16.0):
            raise ValueError(f"{direction} lane depth fails existing clearance")
    evidence["open_side_clearances_m"] = []
    for station in (5.5, 9.0, 12.5):
        pose = [open_x, y - station, z]
        clearance = [_depth_at_view(client, task, pose, 0.0, yaw) for yaw in (0.0, 180.0)]
        evidence["open_side_clearances_m"].append({"world_ned_m": rotate_yard_point(task, pose), "ranges_m": clearance})
        if min(clearance) < task["criteria"][f"min_{side}_channel_clearance_m"]:
            raise ValueError(f"physical clearance beside the native stacks is too small at {pose}: {clearance}")
    ends = [ray_y - value for value in depths["closed"]]
    if max(ends) >= site["pier"]["bounds_y_ned_m"][1] - 2.0 or max(ends) - site["pier"]["bounds_y_ned_m"][0] < 2.0:
        raise ValueError("native obstruction does not sit behind the row's near shoulder")
    flank_span = [closed_x - 4.0, site["pier"]["right_edge_x_ned_m"]] if closed_side == "right" else [
        site["pier"]["left_edge_x_ned_m"], closed_x + 4.0]
    existing = {name: pos for name, pos in aligned.items() if flank_span[0] - 1.25 <= pos[0] <= flank_span[1] + 1.25
                and min(ends) - 12.0 <= pos[1] <= max(ends) and pos[2] - 2.5 <= z + 0.5 and pos[2] >= z - 0.5}
    if not existing:
        raise ValueError("no native containers identified behind the blocking surface")
    closed_colors = actor_colors(client, existing)
    roof_members = {name: pos for name, pos in aligned.items()
                    if any(math.dist(pos[:2], base[:2]) <= 0.35 for base in existing.values())}
    roof_colors = actor_colors(client, roof_members)
    roof_levels = []
    for ray in evidence["depth_rays"]:
        if ray["lane"] != "closed":
            continue
        _camera(client, task, ray["survey_ned_m"], 0.0, -90.0)
        mask = object_mask(client, 0, closed_colors)
        iy, ix = mask.shape[0] // 2, mask.shape[1] // 2
        if not mask[iy - 1:iy + 2, ix - 1:ix + 2].any():
            raise ValueError("closed-flank depth does not match the original containers")
    for dx, surface_y in zip((-3.5, -1.75, 0.0, 1.75, 3.5), ends[::2], strict=True):
        roof_pose = [closed_x + dx, surface_y - 0.8, ground - 30.0]
        roof_depth = _depth_at_view(client, task, roof_pose, -90.0, -90.0)
        mask = object_mask(client, 0, roof_colors)
        iy, ix = mask.shape[0] // 2, mask.shape[1] // 2
        if not mask[iy - 1:iy + 2, ix - 1:ix + 2].any():
            raise ValueError("blocked-flank roof does not belong to the same native stack")
        roof_levels.append(roof_pose[2] + roof_depth)
    roof_z = max(roof_levels)
    if ground - roof_z < 9.0 or roof_z > z - 2.5:
        raise ValueError(f"original closed flank is too low: roof_z={roof_levels}, flight_z={z}, ground={ground}")
    tall_rays = [ray for ray in evidence["depth_rays"] if ray["lane"] == "closed" and ray["survey_ned_m"][2] < z]
    target_colors = actor_colors(client, names)
    target = place_hidden_staging(client, task, [aligned[name] for name in names], closed_side, tall_rays, ray_y, evidence,
                                  validate_view=lambda: choose_staging_camera(client, task, target_colors, evidence, preview_dir),
                                  staging_hit=staging_hit, staging_nudge=staging_nudge)
    evidence["downstream_turn"] = route_beyond_native_row(task, aligned)
    tall_near_face = max(ray_y - ray["forward_depth_m"] for ray in tall_rays)
    evidence.update(target_actors=names, target_colors_bgr=target_colors, blocked_actors=list(existing),
                    blocked_roof_z_ned_m=roof_levels,
                    closed_lane_ranges_m=depths["closed"], open_lane_ranges_m=depths["open"])
    barrier.update(actor_names=list(existing), present=True, blocked_side=closed_side, open_side=side,
                   closed_channel_blocked=True, open_channel_clear=True, occluded_from_staging=True,
                   center_ned_m=[closed_x, tall_near_face - 1.0, z],
                   bounds_x_ned_m=flank_span, bounds_y_ned_m=[site["pier"]["bounds_y_ned_m"][0], tall_near_face],
                   bounds_z_ned_m=[roof_z, ground],
                   inspection_target_ned_m=target, live_depth_evidence=evidence)
    return task
