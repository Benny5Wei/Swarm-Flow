"""Fit a balanced fleet to either surveyed split-and-merge corridor."""
from itertools import combinations
import math


FLEET_COUNTS = range(2, 7)


def configure_fleet(task, count, local_to_ned, ned_to_ue=None):
    if count not in FLEET_COUNTS:
        raise ValueError(f"The surveyed corridors support {FLEET_COUNTS.start}–{FLEET_COUNTS.stop - 1} aircraft")

    stages = task["formations"]
    params = task["parameters"]
    site = task["site"]
    corridor = task["track_corridor"]
    names = [f"Drone{i}" for i in range(1, count + 1)]
    split = (count + 1) // 2
    roster = {"GroupA": names[:split], "GroupB": names[split:]}
    spacing = min(3.0, 2.0 * (corridor["rally_zone_half_width_m"] - .5) / (count - 1))
    altitude = params["cruise_altitude_agl_m"]
    formations = {}
    for stage, old in stages.items():
        # Reuse the measured lateral lane centers and the original stagger envelope.
        if stage in ("split_flank_entry", "split_flank_cruise_end"):
            forward = sum(pose["local_m"][0] for pose in old.values()) / len(old)
            points = []
            for members, side in zip(roster.values(), ("left", "right"), strict=True):
                center = corridor[f"{side}_corridor_right_m"]
                for index in range(len(members)):
                    fraction = index / (len(members) - 1) if len(members) > 1 else .5
                    points.append([forward + 2.0 - 4.0 * fraction,
                                   center + 2.5 * (fraction - .5), altitude])
        else:
            forward = next(iter(old.values()))["local_m"][0]
            points = [[forward, (index - (count - 1) / 2.0) * spacing, altitude] for index in range(count)]

        formations[stage] = {}
        for name, point in zip(names, points, strict=True):
            world = local_to_ned(site, point)
            pose = {"local_m": point, "world_ned_m": world, "yaw_deg": site["heading_deg"]}
            if ned_to_ue is not None:
                pose["ue_world_cm"] = ned_to_ue(world)
            formations[stage][name] = pose

    task["roster"] = roster
    task["formations"] = formations
    task["agents"] = {
        name: {"group": group, "side": side, "slot_index": names.index(name),
               "start": formations["initial_united_formation"][name]}
        for (group, members), side in zip(roster.items(), ("left", "right"), strict=True) for name in members
    }
    params.update(drone_count=count, united_wingspan_m=(count - 1) * spacing, united_spacing_m=spacing)
    return task


def observed_groups(task, positions, lateral):
    groups = tuple(tuple(sorted(members)) for members in task["roster"].values())
    left, right = sorted(groups, key=lambda members: sum(lateral[name] for name in members) / len(members))
    diameter = [max((math.dist(positions[a], positions[b]) for a, b in combinations(members, 2)), default=0.0)
                for members in (left, right)]
    return left, right, *diameter
