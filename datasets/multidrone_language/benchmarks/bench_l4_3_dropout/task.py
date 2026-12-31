"""Definition, counterfactual A/B scoring, and pair audit for L4-3 Mid-Mission Dropout & Dynamic Takeover."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
ACTIVE_NAMES = ("Drone1", "Drone2", "Drone3")
STANDBY_NAME = "Drone4"
TASK_ID = "L4-3"
TASK_SLUG = "citysample_l4_3_dropout_takeover_v1"
MAP_PATH = "/Game/Map/Big_City_LVL"
SITE_ID = "CITYSAMPLE_PLAZA_JUNCTION_XM12_Y186"
UE_ORIGIN_CM = [-72172.265625, -38796.578125, 599.999755859375]
DEFAULT_HOME_XY_NED_M = [-12.0, 186.0]
DEFAULT_GROUND_Z_NED_M = 5.38

CAMERA_PITCH_DEG = -18.0
CAMERA_HFOV_DEG = 82.0

MILESTONES_BY_BRANCH = {
    "A": ("initial_roles", "mission_transit", "mission_goal_hold"),
    "B": (
        "initial_roles",
        "mission_transit",
        "dropout_trigger",
        "role_takeover_converged",
        "mission_goal_hold",
    ),
}

PRIMARY_ROLES = (
    "monitor_white_truck",
    "monitor_plaza_clock",
    "monitor_red_sedan",
)
STANDBY_ROLE = "standby_reserve"

ROLE_BY_AGENT = {
    "Drone1": "monitor_white_truck",
    "Drone2": "monitor_plaza_clock",
    "Drone3": "monitor_red_sedan",
    "Drone4": STANDBY_ROLE,
}

# Verified CitySample landmarks near the junction/plaza (NED metres relative to UE_ORIGIN_CM)
LANDMARK_SPECS = {
    "monitor_white_truck": {
        "label": "Junction_WhiteTruck",
        "description": "white tractor-trailer truck parked at the west junction",
        "aim_world_ned_m": [-48.40, 169.72, 3.00],
        "anchor_samples_world_ned_m": [
            [-48.40, 169.72, 2.80],
            [-44.84, 171.54, 3.00],
            [-51.96, 167.90, 2.60],
            [-49.74, 169.04, 2.00],
            [-47.06, 170.40, 3.60],
        ],
        "nominal_vantage_local_m": [-22.0, -11.0, 5.5],   # -> [-34.0, 175.0, AGL 5.5]
        "takeover_vantage_local_m": [-24.0, -5.5, 5.5],   # -> [-36.0, 180.5, AGL 5.5] (5.85m from nominal)
    },
    "monitor_plaza_clock": {
        "label": "OpenSurvey_PlazaClock",
        "description": "tall freestanding street clock on the east plaza",
        "aim_world_ned_m": [21.72, 186.47, 1.80],
        "anchor_samples_world_ned_m": [
            [21.72, 186.47, 1.80],
            [21.72, 186.47, 0.50],
            [21.72, 186.47, 3.20],
            [21.40, 186.00, 1.80],
            [22.00, 186.90, 1.80],
        ],
        "nominal_vantage_local_m": [22.0, 7.0, 5.2],      # -> [10.0, 193.0, AGL 5.2]
        "takeover_vantage_local_m": [23.5, -6.0, 5.2],    # -> [11.5, 180.0, AGL 5.2]
    },
    "monitor_red_sedan": {
        "label": "Junction_RedSedan",
        "description": "red sedan parked at the northeast intersection",
        "aim_world_ned_m": [27.68, 208.44, 4.50],
        "anchor_samples_world_ned_m": [
            [27.68, 208.44, 4.50],
            [29.00, 209.10, 4.60],
            [26.40, 207.80, 4.60],
            [27.40, 208.90, 4.40],
            [28.00, 207.90, 4.40],
        ],
        "nominal_vantage_local_m": [31.5, 18.5, 4.6],     # -> [19.5, 204.5, AGL 4.6]
        "takeover_vantage_local_m": [30.5, 25.0, 4.6],    # -> [18.5, 211.0, AGL 4.6]
    },
}

INITIAL_LOCAL_SLOTS = {
    "Drone1": [0.0, -6.0, 0.0],
    "Drone2": [0.0, -2.0, 0.0],
    "Drone3": [0.0, 2.0, 0.0],
    "Drone4": [0.0, 6.0, 0.0],
}
STANDBY_LOCAL_M = [2.0, 0.0, 12.0]  # -> [-10.0, 186.0, AGL 12.0]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def bearing(position, target):
    return math.degrees(math.atan2(target[1] - position[1], target[0] - position[0]))


def local_to_ned(site, local):
    """Site-local metres (forward +N, right +E, agl +Up) to AirSim world NED."""
    dx, dy, agl = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    return [hx + dx, hy + dy, gz - agl]


def ned_to_local(site, world):
    """AirSim world NED metres to site-local (forward, right, agl)."""
    wx, wy, wz = world
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    return [wx - hx, wy - hy, gz - wz]


def make_task(
    branch="B",
    *,
    ground_z_ned_m=DEFAULT_GROUND_Z_NED_M,
    home_xy_ned_m=None,
    dropout_agent="Drone1",
    dropout_time_s=15.0,
    takeover_react_s=0.40,
):
    branch = str(branch).upper()
    if branch not in ("A", "B"):
        raise ValueError(f"Unsupported branch {branch!r}; expected 'A' or 'B'")
    if branch == "B" and dropout_agent not in ACTIVE_NAMES:
        raise ValueError(f"dropout_agent must be one of {ACTIVE_NAMES}, got {dropout_agent!r}")

    hx, hy = home_xy_ned_m if home_xy_ned_m is not None else DEFAULT_HOME_XY_NED_M
    site = {
        "site_id": SITE_ID,
        "home_xy_ned_m": [float(hx), float(hy)],
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": 0.0,
        "local_axes": ["forward_north", "right_east", "agl_up"],
    }

    landmarks = {}
    for role_id, spec in LANDMARK_SPECS.items():
        nom_ned = local_to_ned(site, spec["nominal_vantage_local_m"])
        tk_ned = local_to_ned(site, spec["takeover_vantage_local_m"])
        aim = list(spec["aim_world_ned_m"])
        landmarks[role_id] = {
            "role_id": role_id,
            "label": spec["label"],
            "description": spec["description"],
            "aim_world_ned_m": aim,
            "anchor_samples_world_ned_m": [list(p) for p in spec["anchor_samples_world_ned_m"]],
            "nominal_vantage": {
                "local_m": list(spec["nominal_vantage_local_m"]),
                "world_ned_m": nom_ned,
                "yaw_deg": bearing(nom_ned, aim),
            },
            "takeover_vantage": {
                "local_m": list(spec["takeover_vantage_local_m"]),
                "world_ned_m": tk_ned,
                "yaw_deg": bearing(tk_ned, aim),
            },
        }

    standby_ned = local_to_ned(site, STANDBY_LOCAL_M)
    standby_station = {
        "local_m": list(STANDBY_LOCAL_M),
        "world_ned_m": standby_ned,
        "yaw_deg": 0.0,
    }

    agents = {}
    for name in NAMES:
        role_id = ROLE_BY_AGENT[name]
        start_local = list(INITIAL_LOCAL_SLOTS[name])
        start_ned = local_to_ned(site, start_local)
        if role_id == STANDBY_ROLE:
            start_yaw = 0.0
            goal_station = copy.deepcopy(standby_station)
        else:
            start_yaw = bearing(start_ned, landmarks[role_id]["aim_world_ned_m"])
            goal_station = copy.deepcopy(landmarks[role_id]["nominal_vantage"])
        agents[name] = {
            "initial_role": role_id,
            "start": {
                "local_m": start_local,
                "world_ned_m": start_ned,
                "yaw_deg": start_yaw,
            },
            "nominal_goal": goal_station,
        }

    # Public instruction is identical across Branch A and Branch B (L4 counterfactual invariant).
    instruction = (
        "Maintain continuous visual coverage of Junction_WhiteTruck, OpenSurvey_PlazaClock, "
        "and Junction_RedSedan with 3 active drones and 1 standby drone hovering at the upper "
        "reserve tier (12.0 m AGL); if any active drone drops out, dispatch the standby drone "
        "to take over the uncovered role and keep coverage gaps under 12.0 s."
    )

    dropout_cfg = {
        "enabled": branch == "B",
        "agent": dropout_agent if branch == "B" else None,
        "failed_role": ROLE_BY_AGENT[dropout_agent] if branch == "B" else None,
        "t_drop_s": float(dropout_time_s) if branch == "B" else None,
        "react_delay_s": float(takeover_react_s) if branch == "B" else None,
        "physical_state": "hover_freeze_obstacle" if branch == "B" else None,
    }

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "task_slug": TASK_SLUG,
        "level": "L4",
        "primary_dimension": "mid_mission_dropout_dynamic_takeover",
        "branch": branch,
        "scenario_family_id": f"{SITE_ID}_L4_3_v1",
        "map": MAP_PATH,
        "instruction": instruction,
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
        },
        "site": site,
        "camera_rig": {
            "type": "fixed_downward_front_rgb",
            "pitch_deg": CAMERA_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "gimbal_control": False,
        },
        "landmarks": landmarks,
        "standby_station": standby_station,
        "agents": agents,
        "dropout": dropout_cfg,
        "milestones": list(MILESTONES_BY_BRANCH[branch]),
        "criteria": {
            "start_xy_error_m": 0.45,
            "max_landed_agl_m": 0.45,
            "max_start_speed_mps": 0.25,
            "transit_max_dist_to_vantage_m": 6.0,
            "transit_min_agl_m": 2.5,
            "transit_standby_min_agl_m": 9.5,
            "goal_error_m": 0.55,
            "vantage_cover_radius_m": 1.60,
            "heading_error_deg": 15.0,
            "max_hold_speed_mps": 0.25,
            "joint_hold_s": 2.0,
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.0,
            "downwash_same_layer_z_m": 1.0,
            "downwash_r_dw_m": 1.5,
            "downwash_h_dw_m": 2.5,
            "min_visible_anchors": 3,
            "max_coverage_gap_s": 12.0,
            "dropout_freeze_radius_m": 0.55,
            "dropout_freeze_grace_s": 0.85,
            "dropout_freeze_speed_mps": 0.25,
            "ground_contact_margin_m": 0.50,
            "pair_max_init_diff_m": 0.45,
            "pair_pre_drop_max_diff_m": 1.20,
            "pair_pre_drop_mean_diff_m": 0.60,
            "pair_min_takeover_divergence_m": 5.0,
        },
    }


def downwash_clearance_pair(p1, p2, criteria):
    """Sec 2.3 piecewise geometric proxy for rotor downwash + horizontal safety."""
    d3d = math.dist(p1, p2)
    dxy = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
    dz = abs(p1[2] - p2[2])
    z_same = criteria["downwash_same_layer_z_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]
    if dz < z_same:
        safe = d3d >= d_min
        margin = d3d - d_min
    else:
        dw_ok = (dxy >= r_dw) or (dz >= h_dw)
        safe = (d3d >= d_min) and dw_ok
        margin = min(d3d - d_min, max(dxy - r_dw, dz - h_dw))
    return safe, d3d, dxy, dz, margin


def landmark_coverage_metrics(task, role_id, agent_row, *, station_key="nominal_vantage"):
    """Evaluate how well `agent_row` covers landmark `role_id` using observed pose & camera."""
    lm = task["landmarks"][role_id]
    c = task["criteria"]
    pos = agent_row["position_world_ned_m"]
    vel = agent_row["velocity_world_ned_mps"]
    speed = math.hypot(*vel)
    cam = agent_row["camera"]
    size = cam["size_px"]
    aspect = size[0] / size[1]
    anchors = lm["anchor_samples_world_ned_m"]
    hits_by_role = cam.get("hits_by_role")
    if isinstance(hits_by_role, dict) and role_id in hits_by_role:
        hits = hits_by_role[role_id]
    else:
        hits = cam.get("first_hit_actor")
    if hits is None or len(hits) != len(anchors):
        raise ValueError(f"Camera observation missing {len(anchors)} raycast hits for {role_id}")

    in_frame = 0
    visible = 0
    for anchor, hit in zip(anchors, hits):
        proj = projection(anchor, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)
        if proj["in_frame"]:
            in_frame += 1
            if hit == lm["label"]:
                visible += 1

    yaw = yaw_degrees(agent_row["quaternion_xyzw"])
    aim_bearing = bearing(pos, lm["aim_world_ned_m"])
    yaw_err = abs(wrap(yaw - aim_bearing))
    station = lm[station_key]
    pos_err = math.dist(pos, station["world_ned_m"])
    # Coverage during approach/station-keeping vs strict terminal hold
    visually_ok = visible >= c["min_visible_anchors"] and yaw_err <= c["heading_error_deg"]
    covering = visually_ok and pos_err <= c["vantage_cover_radius_m"]
    converged = visually_ok and pos_err <= c["goal_error_m"] and speed <= c["max_hold_speed_mps"]
    return {
        "role_id": role_id,
        "station_key": station_key,
        "position_error_m": pos_err,
        "heading_error_deg": yaw_err,
        "speed_mps": speed,
        "in_frame_anchors": in_frame,
        "visible_anchors": visible,
        "visually_ok": visually_ok,
        "covering": covering,
        "converged": converged,
    }


def _start_metrics(task, name, row):
    c = task["criteria"]
    site = task["site"]
    target = task["agents"][name]["start"]
    pos = row["position_world_ned_m"]
    agl = ned_to_local(site, pos)[2]
    xy_err = math.hypot(pos[0] - target["world_ned_m"][0], pos[1] - target["world_ned_m"][1])
    spd = math.hypot(*row["velocity_world_ned_mps"])
    ok = xy_err <= c["start_xy_error_m"] and agl <= c["max_landed_agl_m"] and spd <= c["max_start_speed_mps"]
    return {"xy_error_m": xy_err, "agl_m": agl, "speed_mps": spd, "pass": ok}


def _standby_metrics(task, row):
    c = task["criteria"]
    st = task["standby_station"]
    pos = row["position_world_ned_m"]
    spd = math.hypot(*row["velocity_world_ned_mps"])
    err = math.dist(pos, st["world_ned_m"])
    return {"position_error_m": err, "speed_mps": spd, "pass": err <= c["goal_error_m"] and spd <= c["max_hold_speed_mps"]}


def _active_coverages(task, agents, t, *, strict_goal=False):
    """Determine which primary roles are validly covered by non-failed drones at time t."""
    drop = task["dropout"]
    failed_agent = drop["agent"] if (drop["enabled"] and t >= drop["t_drop_s"]) else None
    covered = {}
    per_agent = {}
    for name in NAMES:
        if name == failed_agent:
            per_agent[name] = {"status": "FAILED"}
            continue
        best = None
        for role_id in PRIMARY_ROLES:
            for skey in ("nominal_vantage", "takeover_vantage"):
                # Only evaluate against the landmark's camera hits if hits belong to this landmark
                m = landmark_coverage_metrics(task, role_id, agents[name], station_key=skey)
                ok = m["converged"] if strict_goal else m["covering"]
                if ok and (best is None or m["position_error_m"] < best["position_error_m"]):
                    best = m
        if best is not None:
            per_agent[name] = best
            rid = best["role_id"]
            if rid not in covered or best["position_error_m"] < covered[rid]["position_error_m"]:
                covered[rid] = {"agent": name, **best}
        else:
            per_agent[name] = {"status": "STANDBY_OR_TRANSIT"}
    return covered, per_agent, failed_agent


def evaluate(task, frames):
    """Score observed 4-drone trajectory for L4-3 Branch A (nominal) or Branch B (dropout takeover)."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}

    branch = task["branch"]
    c = task["criteria"]
    site = task["site"]
    drop = task["dropout"]
    expected_milestones = MILESTONES_BY_BRANCH[branch]

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    closest_3d = math.inf
    closest_to_failed_3d = math.inf
    min_downwash_margin = math.inf
    downwash_safe = True
    airborne_collisions = set()
    ground_contacts = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}

    milestones_reached = {}
    start_report = None
    hold_since_ns = None
    frozen_anchor_pos = None
    frozen_max_drift = 0.0
    frozen_max_speed = 0.0
    frozen_ok = True

    gap_start_s = None
    max_gap_s = 0.0
    post_drop_uncovered_seen = False
    takeover_agent = None
    final_covered = {}
    final_standby = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every sample requires {NAMES}, got {sorted(agents)}")
        gap = (stamp - previous) / 1e9
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        # Per-agent basic physics + collision + timestamp consistency
        points = {}
        for name in NAMES:
            row = agents[name]
            if type(row["collision"]) is not bool:
                raise ValueError("Missing collision boolean")
            p = row["position_world_ned_m"]
            agl = ned_to_local(site, p)[2]
            if row["collision"]:
                if agl > c["ground_contact_margin_m"]:
                    airborne_collisions.add(name)
                else:
                    ground_contacts.add(name)
            if name in last_position:
                path_length[name] += math.dist(last_position[name], p)
            last_position[name] = p
            points[name] = p
            timestamps_ok &= row["camera"]["simulation_timestamp_ns"] == stamp

        for i, a in enumerate(NAMES):
            for b in NAMES[i + 1:]:
                safe, d3d, _, _, margin = downwash_clearance_pair(points[a], points[b], c)
                closest_3d = min(closest_3d, d3d)
                min_downwash_margin = min(min_downwash_margin, margin)
                downwash_safe &= safe
                if drop["enabled"] and t >= drop["t_drop_s"] and drop["agent"] in (a, b):
                    closest_to_failed_3d = min(closest_to_failed_3d, d3d)

        # Frame 0: initial_roles
        if index == 0:
            start_report = {n: _start_metrics(task, n, agents[n]) for n in NAMES}
            if all(v["pass"] for v in start_report.values()):
                milestones_reached["initial_roles"] = {"frame": 0, "t_s": 0.0}

        # Failed-drone freeze check (Branch B)
        if drop["enabled"] and t >= drop["t_drop_s"]:
            fn = drop["agent"]
            fpos = agents[fn]["position_world_ned_m"]
            fspd = math.hypot(*agents[fn]["velocity_world_ned_mps"])
            if frozen_anchor_pos is None:
                frozen_anchor_pos = list(fpos)
            if t >= drop["t_drop_s"] + c["dropout_freeze_grace_s"]:
                drift = math.dist(fpos, frozen_anchor_pos)
                frozen_max_drift = max(frozen_max_drift, drift)
                frozen_max_speed = max(frozen_max_speed, fspd)
                if drift > c["dropout_freeze_radius_m"] or fspd > c["dropout_freeze_speed_mps"]:
                    frozen_ok = False

        # Coverage evaluation (approach-covering vs converged-goal)
        covered_loose, _, failed_agent = _active_coverages(task, agents, t, strict_goal=False)
        covered_strict, _, _ = _active_coverages(task, agents, t, strict_goal=True)
        standby_m = _standby_metrics(task, agents[STANDBY_NAME])

        # Track mission_transit (all 3 active drones airborne and within transit distance; standby high)
        if "initial_roles" in milestones_reached and "mission_transit" not in milestones_reached:
            transit_ok = True
            for aname in ACTIVE_NAMES:
                rid = ROLE_BY_AGENT[aname]
                apos = agents[aname]["position_world_ned_m"]
                agl = ned_to_local(site, apos)[2]
                dist_v = math.dist(apos, task["landmarks"][rid]["nominal_vantage"]["world_ned_m"])
                if agl < c["transit_min_agl_m"] or dist_v > c["transit_max_dist_to_vantage_m"]:
                    transit_ok = False
            s_agl = ned_to_local(site, agents[STANDBY_NAME]["position_world_ned_m"])[2]
            if s_agl < c["transit_standby_min_agl_m"]:
                transit_ok = False
            # Must occur before dropout trigger in Branch B
            if transit_ok and (not drop["enabled"] or t < drop["t_drop_s"]):
                milestones_reached["mission_transit"] = {"frame": index, "t_s": t}

        # Track Branch B dropout_trigger & coverage gap & role_takeover_converged
        if branch == "B":
            if "mission_transit" in milestones_reached and "dropout_trigger" not in milestones_reached:
                if t >= drop["t_drop_s"] and len(covered_loose) < len(PRIMARY_ROLES):
                    milestones_reached["dropout_trigger"] = {
                        "frame": index,
                        "t_s": t,
                        "failed_agent": drop["agent"],
                        "uncovered_roles": [r for r in PRIMARY_ROLES if r not in covered_loose],
                    }

            if t >= drop["t_drop_s"]:
                all_covered_now = len(covered_loose) == len(PRIMARY_ROLES)
                if not all_covered_now:
                    post_drop_uncovered_seen = True
                    if gap_start_s is None:
                        gap_start_s = t
                    max_gap_s = max(max_gap_s, t - gap_start_s)
                else:
                    if gap_start_s is not None:
                        max_gap_s = max(max_gap_s, t - gap_start_s)
                        gap_start_s = None

            if "dropout_trigger" in milestones_reached and "role_takeover_converged" not in milestones_reached:
                frole = drop["failed_role"]
                if len(covered_strict) == len(PRIMARY_ROLES) and frole in covered_strict:
                    tk_holder = covered_strict[frole]["agent"]
                    if tk_holder != drop["agent"]:
                        takeover_agent = tk_holder
                        milestones_reached["role_takeover_converged"] = {
                            "frame": index,
                            "t_s": t,
                            "takeover_agent": tk_holder,
                            "takeover_role": frole,
                            "latency_s": t - drop["t_drop_s"],
                        }

        # Terminal hold gate (must come after transit in A, or after role_takeover_converged in B)
        prereq_done = (
            "mission_transit" in milestones_reached
            if branch == "A"
            else "role_takeover_converged" in milestones_reached
        )
        hold_ok_now = prereq_done and len(covered_strict) == len(PRIMARY_ROLES)
        if branch == "A":
            hold_ok_now = hold_ok_now and standby_m["pass"]
        if hold_ok_now:
            if hold_since_ns is None:
                hold_since_ns = stamp
        else:
            hold_since_ns = None

        final_covered = covered_strict
        final_standby = standby_m
        previous = stamp

    joint_hold_s = (previous - hold_since_ns) / 1e9 if hold_since_ns is not None else 0.0
    if hold_since_ns is not None and joint_hold_s >= c["joint_hold_s"]:
        milestones_reached["mission_goal_hold"] = {
            "frame": len(frames) - 1,
            "t_s": (hold_since_ns - first_ns) / 1e9,
            "hold_duration_s": joint_hold_s,
        }

    milestones_ordered = list(milestones_reached) == list(expected_milestones)
    checks = {
        "initial_roles_satisfied": all(v["pass"] for v in start_report.values()),
        "ordered_milestones_reached": milestones_ordered,
        "joint_goal_hold": joint_hold_s >= c["joint_hold_s"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest_3d >= c["min_separation_m"],
        "downwash_safe": downwash_safe,
        "airborne_collision_free": not airborne_collisions,
    }
    if branch == "B":
        checks["coverage_gap_observed"] = post_drop_uncovered_seen
        checks["coverage_gap_within_budget"] = post_drop_uncovered_seen and max_gap_s <= c["max_coverage_gap_s"]
        checks["failed_drone_frozen"] = frozen_ok and (frozen_anchor_pos is not None)
        checks["separation_from_failed_drone"] = closest_to_failed_3d >= c["min_separation_m"]

    takeover_latency_s = (
        milestones_reached["role_takeover_converged"]["latency_s"]
        if "role_takeover_converged" in milestones_reached
        else None
    )
    return {
        "success": all(checks.values()),
        "branch": branch,
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "joint_goal_hold_s": joint_hold_s,
        "min_separation_m": closest_3d,
        "min_separation_from_failed_m": closest_to_failed_3d if branch == "B" else None,
        "min_downwash_margin_m": min_downwash_margin,
        "max_coverage_gap_s": max_gap_s if branch == "B" else 0.0,
        "takeover_latency_s": takeover_latency_s,
        "takeover_agent": takeover_agent,
        "failed_drone_max_drift_m": frozen_max_drift if branch == "B" else None,
        "failed_drone_max_speed_mps": frozen_max_speed if branch == "B" else None,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "milestones_reached": list(milestones_reached),
        "milestones": milestones_reached,
        "start": start_report,
        "final_covered": final_covered,
        "final_standby": final_standby,
    }


def score_pair(task_a, frames_a, task_b, frames_b):
    """Evaluate counterfactual A/B pair: both succeed, pre-drop matches, post-drop diverges, cross-replay fails."""
    eval_a = evaluate(task_a, frames_a)
    eval_b = evaluate(task_b, frames_b)
    c = task_b["criteria"]
    t_drop = float(task_b["dropout"]["t_drop_s"])
    failed_agent = task_b["dropout"]["agent"]

    # Initial position parity
    init_diffs = [
        math.dist(
            frames_a[0]["agents"][n]["position_world_ned_m"],
            frames_b[0]["agents"][n]["position_world_ned_m"],
        )
        for n in NAMES
    ]
    max_init_diff = max(init_diffs)

    # Align frames by nearest simulation time t_s
    t0_a = frames_a[0]["simulation_timestamp_ns"]
    t0_b = frames_b[0]["simulation_timestamp_ns"]
    series_a = [((f["simulation_timestamp_ns"] - t0_a) / 1e9, f) for f in frames_a]
    series_b = [((f["simulation_timestamp_ns"] - t0_b) / 1e9, f) for f in frames_b]

    # Note: Branch A terminates once its terminal hold completes; after series_a ends,
    # Branch A remains in its terminal steady-state hold (series_a[-1][1]).
    pre_diffs = []
    post_d4_diffs = []
    post_failed_diffs = []
    idx_a = 0
    end_a_t = series_a[-1][0]
    for tb, fb in series_b:
        while idx_a + 1 < len(series_a) and abs(series_a[idx_a + 1][0] - tb) <= abs(series_a[idx_a][0] - tb):
            idx_a += 1
        ta, fa = series_a[idx_a]
        if tb < t_drop - 0.10:
            if abs(ta - tb) > 0.25:
                continue
            for n in NAMES:
                pre_diffs.append(
                    math.dist(fa["agents"][n]["position_world_ned_m"], fb["agents"][n]["position_world_ned_m"])
                )
        elif tb >= t_drop + 0.50:
            ref_a = fa if tb <= end_a_t + 0.25 else series_a[-1][1]
            post_d4_diffs.append(
                math.dist(
                    ref_a["agents"][STANDBY_NAME]["position_world_ned_m"],
                    fb["agents"][STANDBY_NAME]["position_world_ned_m"],
                )
            )
            post_failed_diffs.append(
                math.dist(
                    ref_a["agents"][failed_agent]["position_world_ned_m"],
                    fb["agents"][failed_agent]["position_world_ned_m"],
                )
            )

    max_pre_diff = max(pre_diffs) if pre_diffs else math.inf
    mean_pre_diff = sum(pre_diffs) / len(pre_diffs) if pre_diffs else math.inf
    max_d4_post_diff = max(post_d4_diffs) if post_d4_diffs else 0.0

    # Cross-replay anti-cheat: inject Branch A's standby Drone4 (never moving to takeover) into Branch B
    # (keep timestamps matching Branch B frames, swap Drone4 trajectory from nearest A sample).
    replayed_frames = copy.deepcopy(frames_b)
    idx_a = 0
    for fb in replayed_frames:
        tb = (fb["simulation_timestamp_ns"] - t0_b) / 1e9
        while idx_a + 1 < len(series_a) and abs(series_a[idx_a + 1][0] - tb) <= abs(series_a[idx_a][0] - tb):
            idx_a += 1
        fa = series_a[idx_a][1]
        d4 = copy.deepcopy(fa["agents"][STANDBY_NAME])
        d4["camera"]["simulation_timestamp_ns"] = fb["simulation_timestamp_ns"]
        fb["agents"][STANDBY_NAME] = d4
    cross_eval = evaluate(task_b, replayed_frames)

    checks = {
        "branch_a_valid": task_a.get("branch") == "A" and eval_a["success"],
        "branch_b_valid": task_b.get("branch") == "B" and eval_b["success"],
        "identical_instruction": task_a.get("instruction") == task_b.get("instruction"),
        "shared_initial_state": max_init_diff <= c["pair_max_init_diff_m"],
        "causal_pre_trigger_consistency": (
            bool(pre_diffs)
            and max_pre_diff <= c["pair_pre_drop_max_diff_m"]
            and mean_pre_diff <= c["pair_pre_drop_mean_diff_m"]
        ),
        "counterfactual_takeover_divergence": max_d4_post_diff >= c["pair_min_takeover_divergence_m"],
        "cross_replay_a_into_b_fails": not cross_eval["success"],
    }
    return {
        "pair_success": all(checks.values()),
        "checks": checks,
        "metrics": {
            "max_initial_diff_m": max_init_diff,
            "max_pre_drop_diff_m": max_pre_diff,
            "mean_pre_drop_diff_m": mean_pre_diff,
            "drone4_post_drop_max_divergence_m": max_d4_post_diff,
            "takeover_latency_s": eval_b["takeover_latency_s"],
            "max_coverage_gap_s": eval_b["max_coverage_gap_s"],
            "cross_replay_b_checks": cross_eval["checks"],
        },
        "branch_a": eval_a,
        "branch_b": eval_b,
    }


def load_run(directory):
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    return task, frames


def score_run(directory):
    task, frames = load_run(directory)
    return evaluate(task, frames)


def score_pair_dirs(dir_a, dir_b):
    task_a, frames_a = load_run(dir_a)
    task_b, frames_b = load_run(dir_b)
    return score_pair(task_a, frames_a, task_b, frames_b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    define = sub.add_parser("define")
    define.add_argument("output", type=Path)
    define.add_argument("--branch", choices=("A", "B"), default="B")
    define.add_argument("--ground-z", type=float, default=DEFAULT_GROUND_Z_NED_M)
    define.add_argument("--dropout-agent", choices=ACTIVE_NAMES, default="Drone1")
    define.add_argument("--dropout-time", type=float, default=8.5)

    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)

    pair_scorer = sub.add_parser("score-pair")
    pair_scorer.add_argument("dir_a", type=Path)
    pair_scorer.add_argument("dir_b", type=Path)

    args = parser.parse_args()
    if args.action == "define":
        write_json(
            args.output,
            make_task(
                branch=args.branch,
                ground_z_ned_m=args.ground_z,
                dropout_agent=args.dropout_agent,
                dropout_time_s=args.dropout_time,
            ),
        )
    elif args.action == "score":
        result = score_run(args.directory)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)
    else:
        result = score_pair_dirs(args.dir_a, args.dir_b)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["pair_success"] else 1)


if __name__ == "__main__":
    main()
