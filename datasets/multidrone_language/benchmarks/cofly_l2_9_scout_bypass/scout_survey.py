"""Survey routes against original city facades and existing flank obstructions."""

from itertools import product
import math

from review_corridor import corridor_coordinates


def _candidate(origin, heading, length, blocked_side, reference, peek, witness):
    site = {
        "origin_ned_m": origin, "heading_deg": heading, "length_m": length, "side_trace_extent_m": 12.0,
        "blocked_lane_r_m": blocked_side, "scout_peek_s_m": peek, "witness_s_m": witness,
        "reference_center_ned_m": reference, "verify_scout_route": True,
    }
    along, lateral = corridor_coordinates(site, reference)
    site["reference_anchor_local"] = [along, lateral, reference[2]]
    return site


def _street_candidates(settings):
    reference = settings["reference_ned_m"]
    if "measured_approaches" in settings:
        for approach in settings["measured_approaches"]:
            site = _candidate(approach["origin_ned_m"], approach["heading_deg"], settings["length_m"],
                              approach["blocked_lane_r_m"], reference, approach["scout_peek_s_m"], approach["witness_s_m"])
            site.update(start_s_m=approach["start_s_m"], scout_start_ahead_m=approach["scout_start_ahead_m"],
                        centerline_r_samples=approach["centerline_r_samples"], centerline_z_samples=settings["altitude_offsets_m"],
                        goal_s_m=site["length_m"] + settings["goal_beyond_exit_m"])
            for offset in settings["follower_staging_adjustments_m"]:
                start = site["start_s_m"]
                bypass = [[start - 2.8, 0.0], [start - 1.35, -2.45], [start + 0.8, -2.65], [start + 4.0, 0.0]]
                yield dict(site, follower_stage_offsets_m={"Drone2": offset}, scout_bypass_offsets_m=bypass,
                           scout_followers=["Drone3", "Drone4", "Drone2"])
        return
    poses = product(settings["starts_xy_ned_m"], settings["flight_z_ned_m"], settings["headings_deg"],
                    settings["blocked_offsets_m"], settings["peek_stations_m"], settings["witness_stations_m"])
    for (x, y), z, heading, offset, peek, witness in poses:
        site = _candidate([x, y, z], heading, settings["length_m"], offset, reference, peek, witness)
        if "departure_s_m" not in settings:
            yield site
            continue
        starts = settings["departure_s_m"]
        starts = starts if isinstance(starts, list) else [starts]
        site["centerline_z_samples"] = settings["altitude_offsets_m"]
        site["goal_s_m"] = site["length_m"] + settings["goal_beyond_exit_m"]
        layouts = product(starts, settings.get("scout_start_ahead_m", [4.5]),
                          settings["approach_offsets_m"], settings["exit_offsets_m"])
        for start, ahead, approach, departure in layouts:
            yield dict(site, start_s_m=start, scout_start_ahead_m=ahead, centerline_r_samples=[
                [start + max(0.0, ahead), approach], [-1.0, 0.0],
                [site["length_m"], 0.0], [site["length_m"] + 9.0, departure],
            ])


def _facade_candidates(settings):
    x, y = settings["center_xy_ned_m"]
    half_x, half_y = settings["extent_xy_m"]
    z = settings["flight_z_ned_m"]
    for heading, side, margin in product(settings["headings_deg"], (-1.0, 1.0), settings["flank_margins_m"]):
        theta = math.radians(heading)
        c, s = math.cos(theta), math.sin(theta)
        half_along = half_x * abs(c) + half_y * abs(s)
        half_lateral = half_x * abs(s) + half_y * abs(c)
        width = half_lateral + margin
        origin = [x - c * half_along - side * s * width, y - s * half_along + side * c * width, z]
        ref = settings.get("reference_ned_m", [x - c * (half_along - 3.0), y - s * (half_along - 3.0), z])
        length = 2.0 * half_along
        for further in settings["peek_beyond_end_m"]:
            yield _candidate(origin, heading, length, -2.0 * side * width, ref, length + further, length + 2.0)


def _field_proven_layouts(settings):
    ref = settings["reference_ned_m"]
    for layout in settings.get("observed_layouts", []):
        origin, heading, length, flank = (layout[key] for key in ("origin_ned_m", "heading_deg", "length_m", "blocked_lane_r_m"))
        detours = layout.get("detours", [[]])
        visible_surfaces = layout.get("visible_surfaces_ned_m", [ref])
        starts = layout.get("start_stations_m", [-18.0])
        for peek, inset, detour, surface, start in product((3.0, 7.0), layout["witness_inset_m"], detours,
                                                         visible_surfaces, starts):
            site = _candidate(origin, heading, length, flank, surface, length + peek, length + 2.0)
            site["witness_r_m"] = flank - math.copysign(inset, flank)
            site["start_s_m"] = start
            if "reference_max_error_m" in layout:
                site["reference_max_error_m"] = layout["reference_max_error_m"]
            if layout.get("precise_scout_paths"):
                site["precise_scout_paths"] = True
            if "goal_after_exit_m" in layout:
                site["goal_s_m"] = length + layout["goal_after_exit_m"]
                site["scout_spread_after_exit_m"] = layout["scout_spread_after_exit_m"]
                site["scout_goal_ahead_m"] = layout["scout_goal_ahead_m"]
                if site["goal_s_m"] + site["scout_goal_ahead_m"] <= site["scout_peek_s_m"]:
                    continue
            if detour:
                site["centerline_r_samples"] = detour
            yield site


def prepare_task(task):
    survey = task["native_scout_survey"]
    mode = survey["kind"]
    if mode == "street":
        task["candidate_sites"] = list(_street_candidates(survey))
    elif mode == "facade":
        task["candidate_sites"] = list(_field_proven_layouts(survey)) + list(_facade_candidates(survey))
    else:
        raise ValueError(f"Unknown native scout survey: {mode}")
    # The audited output is filled with measurements from the current session.
    task.pop("site", None)
    task.pop("survey_provenance", None)
