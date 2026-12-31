"""Definition and strict observed-state evaluator for CoFly-S L1-8a (Under-Allocation Wind-Farm Inspection)."""
import argparse
import copy
import itertools
import json
import math
import os
from pathlib import Path
import sys

_HERE = Path(__file__).resolve()
DATA = Path(os.environ["SWARM_FLOW_DATA_DIR"]) if os.environ.get("SWARM_FLOW_DATA_DIR") else _HERE.parents[2]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import projection, wrap, yaw_degrees  # noqa: E402

NAMES = ("Drone1", "Drone2")
STATION_IDS = ("T1", "T2", "T3", "T4")
ALL_TURBINE_IDS = ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12")
REQUIRED_STATION_COUNT = 4
TASK_ID = "L1-8a"
TASK_SLUG = "cofly_l1_8a_underalloc"
LEVEL = "L1"
PRIMARY_DIMENSION = "under_allocation_scheduling"
MILESTONE_ORDER = (
    "initial_ready",
    "batch1_dispatched_and_inspected",
    "batch2_reassigned_and_inspected",
    "all_stations_verified_within_deadline",
)

PROMPT_ZH = "两机75秒内分两轮巡检任意四座风机，每轮各选不同新站独占悬停2.5秒。"

MILESTONES_ZH = [
    "1. 两架无人机在风电场起始位置稳定就位，所有风机均处于未巡检状态。",
    "2. 两架无人机分赴两座不同风机完成首轮连续悬停观测，单座风机同时仅限一机作业。",
    "3. 完成首轮观测后无人机安全转场至另外两座未检风机并完成第二轮连续悬停观测。",
    "4. 累计完成任意四座不同风机的规定时长连续悬停观测，全程机间与风机安全净空均达标。",
]

MAP_PATH = "/Game/SwarmFlow/Field/Coast"
SITE_ID = "COAST_WINDFARM_UNDERALLOC_2V4"
UE_ORIGIN_CM = [0.0, 0.0, 100.0]
DEFAULT_HOME_XY_NED_M = [0.0, 0.0]
DEFAULT_GROUND_Z_NED_M = 0.8063383221626281

CAMERA_MOUNT_PITCH_DEG = 0.0
CAMERA_HFOV_DEG = 82.0
CAMERA_SIZE_PX = [1280, 720]

VANTAGE_STANDOFF_M = 28.0
MIN_STANDOFF_M = 18.0
MAX_STANDOFF_M = 35.0
VANTAGE_BELOW_HUB_M = 5.0
DEFAULT_HOLD_DURATION_S = 2.5
DEFAULT_DEADLINE_S = 75.0

# Verified Coast.umap wind turbines (all 12 turbines; UE meters, +Z up; Mast height = 34.0 m, RotorHub at x-3.2, blade R=21 m).
_RAW_TURBINES = (
    ("T1", 47.0, 34.0, -0.33867, 33.66133),
    ("T2", 88.0, 14.0, -1.70008, 32.29992),
    ("T3", 85.0, 73.0, 4.09945, 38.09945),
    ("T4", 139.0, 42.0, 6.34157, 40.34157),
)
_ALL_RAW_TURBINES = (
    *_RAW_TURBINES,
    ("T5", 147.0, 104.0, 18.50560, 52.50560),
    ("T6", 198.0, 14.0, 1.79611, 35.79611),
    ("T7", 210.0, 64.0, 17.91749, 51.91749),
    ("T8", 236.0, -24.0, -4.99958, 29.00042),
    ("T9", -42.0, 44.0, 7.71546, 41.71546),
    ("T10", -114.0, 26.0, 3.63182, 37.63182),
    ("T11", -68.0, 103.0, 21.25118, 55.25118),
    ("T12", 18.0, 114.0, 15.80984, 49.80984),
)

INITIAL_LOCAL_SLOTS = {
    "Drone1": [0.0, -2.5, 0.0],
    "Drone2": [0.0, 2.5, 0.0],
}

BATCH_ASSIGNMENTS = {
    "batch1": {"Drone1": "T1", "Drone2": "T2"},
    "batch2": {"Drone1": "T3", "Drone2": "T4"},
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def ue_m_to_ned(ue_xyz_m):
    x, y, z = ue_xyz_m
    return [float(x), float(y), UE_ORIGIN_CM[2] / 100.0 - float(z)]


def ned_to_ue_cm(ned_xyz_m):
    x, y, z = ned_xyz_m
    return [
        UE_ORIGIN_CM[0] + float(x) * 100.0,
        UE_ORIGIN_CM[1] + float(y) * 100.0,
        UE_ORIGIN_CM[2] - float(z) * 100.0,
    ]


def local_to_ned(site, local):
    """Site-local metres (forward +N, right +E, agl +Up) to AirSim world NED."""
    fwd, right, agl = local
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    return [hx + float(fwd), hy + float(right), gz - float(agl)]


def ned_to_local(site, world):
    """AirSim world NED metres to site-local (forward +N, right +E, agl +Up)."""
    wx, wy, wz = world
    hx, hy = site["home_xy_ned_m"]
    gz = site["ground_z_ned_m"]
    return [float(wx) - hx, float(wy) - hy, gz - float(wz)]


def bearing(position, target):
    return math.degrees(math.atan2(target[1] - position[1], target[0] - position[0]))


def _point_segment_dist(p, a, b):
    ab = [b[k] - a[k] for k in range(3)]
    ap = [p[k] - a[k] for k in range(3)]
    denom = sum(v * v for v in ab)
    if denom <= 1e-12:
        return math.dist(p, a)
    t = max(0.0, min(1.0, sum(ap[k] * ab[k] for k in range(3)) / denom))
    proj = [a[k] + t * ab[k] for k in range(3)]
    return math.dist(p, proj)


def _build_stations(raw_turbines=_RAW_TURBINES):
    stations = {}
    for tid, mx, my, base_z_ue, hub_z_ue in raw_turbines:
        hub_ue = [mx - 3.2, my, hub_z_ue]
        hub_ned = ue_m_to_ned(hub_ue)
        mast_base_ned = ue_m_to_ned([mx, my, base_z_ue])
        mast_top_ned = ue_m_to_ned([mx, my, hub_z_ue])
        vantage_ue = [mx - VANTAGE_STANDOFF_M, my, hub_z_ue - VANTAGE_BELOW_HUB_M]
        vantage_ned = ue_m_to_ned(vantage_ue)
        anchors_ned = [
            hub_ned,
            mast_top_ned,
            ue_m_to_ned([mx, my, hub_z_ue - 5.0]),
            ue_m_to_ned([mx, my, hub_z_ue - 10.0]),
            ue_m_to_ned([mx, my, hub_z_ue - 15.0]),
        ]
        stations[tid] = {
            "station_id": tid,
            "mast_xy_m": [mx, my],
            "mast_base_world_ned_m": mast_base_ned,
            "mast_top_world_ned_m": mast_top_ned,
            "hub_world_ned_m": hub_ned,
            "mast_height_m": 34.0,
            "rotor_radius_m": 21.0,
            "vantage_world_ned_m": vantage_ned,
            "vantage_yaw_deg": bearing(vantage_ned, mast_top_ned),
            "anchor_samples_world_ned_m": anchors_ned,
            "required_hold_s": DEFAULT_HOLD_DURATION_S,
            "concurrency_cap": 1,
        }
    return stations


def make_task(
    ground_z_ned_m=DEFAULT_GROUND_Z_NED_M,
    *,
    home_xy_ned_m=None,
    hold_duration_s=DEFAULT_HOLD_DURATION_S,
    deadline_s=DEFAULT_DEADLINE_S,
):
    hx, hy = home_xy_ned_m if home_xy_ned_m is not None else DEFAULT_HOME_XY_NED_M
    site = {
        "site_id": SITE_ID,
        "home_xy_ned_m": [float(hx), float(hy)],
        "ground_z_ned_m": float(ground_z_ned_m),
        "heading_deg": 0.0,
        "local_axes": ["forward_north", "right_east", "agl_up"],
    }
    stations = _build_stations()
    for s in stations.values():
        s["required_hold_s"] = float(hold_duration_s)

    agents = {}
    for name in NAMES:
        start_local = list(INITIAL_LOCAL_SLOTS[name])
        start_ned = local_to_ned(site, start_local)
        b1 = BATCH_ASSIGNMENTS["batch1"][name]
        b2 = BATCH_ASSIGNMENTS["batch2"][name]
        agents[name] = {
            "start": {
                "local_m": start_local,
                "world_ned_m": start_ned,
                "yaw_deg": 0.0,
            },
            "batch_plan": [b1, b2],
        }

    instruction = (
        f"Inspect any {REQUIRED_STATION_COUNT} distinct wind turbines ahead in batches using 2 drones, "
        f"hovering steadily for observation with at most 1 drone at any turbine at a time."
    )

    return {
        "id": TASK_ID,
        "task_id": TASK_ID,
        "task_slug": TASK_SLUG,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "protocol_version": "swarm-flow-bench-v1",
        "title": "L1-8a 欠分配调度：风电场多处巡检点位分配（机少分批到访）",
        "map": MAP_PATH,
        "instruction": instruction,
        "prompt_zh": PROMPT_ZH,
        "public_rubric_zh": [
            f"限时{deadline_s:g}秒，每轮两机各检一处不同目标，首轮均完成后再计第二轮，两轮共四处。每站连续悬停≥{hold_duration_s:g}秒，同轮无需同步，单站同时最多一机。",
            "起始离地≤0.6米，速度≤0.25米/秒，未占站。全程距塔筒≥12米、距轮毂≥22米。",
            "距塔轴18–35米，高度在塔顶下22米至上10米，朝向误差≤18°，至少3个锚点可见，速度≤0.35米/秒。",
            "距塔轴≤18米，或处于合格观测距离和高度且朝向误差≤35°，均计占站。",
            "同步采样间隔≤0.1秒，机距≥2米，空中无碰撞。高差不足1米时水平间距≥2米，高差在1米至不足2.5米时水平间距≥1.5米。",
        ],
        "milestones_zh": list(MILESTONES_ZH),
        "frame": {
            "world_axes": ["north", "east", "down"],
            "ue_origin_cm": list(UE_ORIGIN_CM),
            "world_unit": "m",
            "yaw": "degrees from +north toward +east",
            "semantic_height": "h = -z_ned (agl_up = ground_z_ned_m - z_ned)",
        },
        "site": site,
        "camera": {
            "type": "fixed_forward_rgb",
            "mount_pitch_deg": CAMERA_MOUNT_PITCH_DEG,
            "hfov_deg": CAMERA_HFOV_DEG,
            "size_px": list(CAMERA_SIZE_PX),
            "gimbal_pitch_enabled": False,
            "gt_auto_aim_enabled": False,
        },
        "stations": stations,
        "batch_assignments": copy.deepcopy(BATCH_ASSIGNMENTS),
        "agents": agents,
        "milestone_order": list(MILESTONE_ORDER),
        "parameters": {
            "drone_count": len(NAMES),
            "station_count": len(STATION_IDS),
            "vantage_standoff_m": VANTAGE_STANDOFF_M,
            "vantage_below_hub_m": VANTAGE_BELOW_HUB_M,
            "required_hold_s": float(hold_duration_s),
            "deadline_s": float(deadline_s),
        },
        "criteria": {
            "start_xy_error_m": 1.00,
            "max_landed_agl_m": 0.60,
            "max_start_speed_mps": 0.25,
            "required_station_count": REQUIRED_STATION_COUNT,
            "min_standoff_m": MIN_STANDOFF_M,
            "max_standoff_m": MAX_STANDOFF_M,
            "station_visit_radius_m": 1.20,
            "station_zone_radius_m": 4.00,
            "station_mast_zone_xy_m": 18.0,
            "heading_error_deg": 18.0,
            "occupancy_yaw_tol_deg": 35.0,
            "max_hold_speed_mps": 0.35,
            "required_hold_s": float(hold_duration_s),
            "max_concurrency_per_site": 1,
            "deadline_s": float(deadline_s),
            "min_visible_anchors": 3,
            "max_sample_gap_s": 0.10,
            "min_separation_m": 2.0,
            "downwash_z_same_layer_m": 1.0,
            "downwash_r_dw_m": 1.5,
            "downwash_h_dw_m": 2.5,
            "min_mast_clearance_m": 12.0,
            "min_rotor_clearance_m": 22.0,
            "ground_contact_margin_m": 0.50,
        },
    }


def _downwash_metrics(positions, criteria):
    """Evaluate Sec 2.3 piecewise Z-axis downwash safety envelope across all pairs."""
    z_same = criteria["downwash_z_same_layer_m"]
    r_dw = criteria["downwash_r_dw_m"]
    h_dw = criteria["downwash_h_dw_m"]
    d_min = criteria["min_separation_m"]

    min_pair_3d = math.inf
    min_clearance = math.inf
    violations = 0
    for i in range(len(NAMES)):
        pa = positions[NAMES[i]]
        for j in range(i + 1, len(NAMES)):
            pb = positions[NAMES[j]]
            d3 = math.dist(pa, pb)
            min_pair_3d = min(min_pair_3d, d3)
            dxy = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            dz = abs(pa[2] - pb[2])
            if dz < z_same:
                clearance = dxy - d_min
                if dxy < d_min:
                    violations += 1
            else:
                clearance = max(dxy - r_dw, dz - h_dw)
                if dxy < r_dw and dz < h_dw:
                    violations += 1
            min_clearance = min(min_clearance, clearance)
    return min_pair_3d, min_clearance, violations


def _station_visibility(station, agent_row):
    cam = agent_row["camera"]
    size = cam["size_px"]
    aspect = size[0] / size[1]
    anchors = station["anchor_samples_world_ned_m"]
    hits_map = cam.get("hits_by_turbine")
    has_hits = False
    hits = None
    if isinstance(hits_map, dict) and station["station_id"] in hits_map:
        hits = hits_map[station["station_id"]]
        has_hits = True
    elif cam.get("first_hit_actor") is not None:
        hits = cam.get("first_hit_actor")
        has_hits = True
    if has_hits and len(hits) != len(anchors):
        raise ValueError(f"Camera observation missing {len(anchors)} raycast hits for {station['station_id']}")
    in_frame = 0
    visible = 0
    for idx, anchor in enumerate(anchors):
        proj = projection(anchor, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], aspect)
        if proj["in_frame"]:
            in_frame += 1
            if not has_hits or hits[idx] is True or hits[idx] == station["station_id"]:
                visible += 1
    return in_frame, visible


def _active_station_catalog(task):
    """Merge full Coast 12-turbine catalog with any task-specified stations."""
    catalog = _build_stations(_ALL_RAW_TURBINES)
    for tid, st in task.get("stations", {}).items():
        catalog[tid] = st
    return catalog


def frame_metrics(task, agents, *, station_catalog=None):
    """Compute per-drone, per-station occupancy, concurrency, visibility, and omnidirectional standoff metrics."""
    c = task["criteria"]
    site = task["site"]
    stations = _active_station_catalog(task) if station_catalog is None else station_catalog
    station_ids = tuple(stations)

    min_standoff = float(c.get("min_standoff_m", MIN_STANDOFF_M))
    max_standoff = float(c.get("max_standoff_m", MAX_STANDOFF_M))
    occ_yaw_tol = float(c.get("occupancy_yaw_tol_deg", 35.0))

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    per_agent = {}
    min_mast_clear = math.inf
    min_rotor_clear = math.inf

    occupancy = {tid: [] for tid in station_ids}
    inspecting = {}

    for name in NAMES:
        row = agents[name]
        pos = positions[name]
        loc = ned_to_local(site, pos)
        vel = row["velocity_world_ned_mps"]
        speed = math.hypot(*vel)
        yaw = yaw_degrees(row["quaternion_xyzw"])
        start_pos = task["agents"][name]["start"]["world_ned_m"]
        start_xy_err = math.hypot(pos[0] - start_pos[0], pos[1] - start_pos[1])

        nearest_tid = None
        nearest_vdist = math.inf
        vis_by_tid = {}
        in_zones = []
        active_inspect = None

        for tid in station_ids:
            st = stations[tid]
            mast_d = _point_segment_dist(pos, st["mast_base_world_ned_m"], st["mast_top_world_ned_m"])
            hub_d = math.dist(pos, st["hub_world_ned_m"])
            min_mast_clear = min(min_mast_clear, mast_d)
            min_rotor_clear = min(min_rotor_clear, hub_d)

            vdist = math.dist(pos, st["vantage_world_ned_m"])
            mast_xy = math.hypot(pos[0] - st["mast_xy_m"][0], pos[1] - st["mast_xy_m"][1])
            if mast_xy < nearest_vdist:
                nearest_vdist = mast_xy
                nearest_tid = tid

            top_z_ned = st["mast_top_world_ned_m"][2]
            z_in_shell = (top_z_ned - 10.0) <= pos[2] <= (top_z_ned + 22.0)
            yaw_to_mast = bearing(pos, st["mast_top_world_ned_m"])
            yaw_err = abs(wrap(yaw - yaw_to_mast))

            in_shell = (
                min_standoff <= mast_xy <= max_standoff
                and mast_d >= c["min_mast_clearance_m"]
                and hub_d >= c["min_rotor_clearance_m"]
                and z_in_shell
            )
            if mast_xy <= c["station_mast_zone_xy_m"] or (in_shell and yaw_err <= occ_yaw_tol):
                occupancy[tid].append(name)
                in_zones.append(tid)

            in_frame, visible = _station_visibility(st, row)
            vis_by_tid[tid] = {
                "in_frame": in_frame,
                "visible": visible,
                "mast_xy_m": mast_xy,
                "vdist": vdist,
                "yaw_err": yaw_err,
            }

            if (
                in_shell
                and yaw_err <= c["heading_error_deg"]
                and speed <= c["max_hold_speed_mps"]
                and visible >= c["min_visible_anchors"]
            ):
                active_inspect = tid

        inspecting[name] = active_inspect
        per_agent[name] = {
            "local_pos_m": loc,
            "agl_m": loc[2],
            "speed_mps": speed,
            "yaw_deg": yaw,
            "start_xy_error_m": start_xy_err,
            "start_yaw_error_deg": abs(wrap(yaw - task["agents"][name]["start"]["yaw_deg"])),
            "nearest_station": nearest_tid,
            "nearest_mast_xy_m": nearest_vdist,
            "in_station_zones": in_zones,
            "inspecting_station": active_inspect,
            "visibility_by_station": vis_by_tid,
        }

    concurrency_by_station = {tid: len(drones) for tid, drones in occupancy.items()}
    max_concurrency = max(concurrency_by_station.values())
    min_pair_3d, min_dw_clearance, dw_violations = _downwash_metrics(positions, c)

    return {
        "agents": per_agent,
        "occupancy_by_station": occupancy,
        "concurrency_by_station": concurrency_by_station,
        "max_concurrency": max_concurrency,
        "inspecting_by_agent": inspecting,
        "min_pair_m": min_pair_3d,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations,
        "min_mast_clearance_m": min_mast_clear,
        "min_rotor_clearance_m": min_rotor_clear,
    }


def _match_rounds(inspections, frames, criteria, milestones):
    """Keep the earliest feasible first round for each station pair, including revisits."""
    if "initial_ready" not in milestones:
        return {}
    first_visits = {}
    rounds = {}
    for tid, name, index, t_s, duration in inspections:
        visit = {"frame": index, "t_s": t_s, "agent": name, "hold_s": duration}
        first_visits.setdefault((tid, name), visit)
        for (other, agent), earlier in first_visits.items():
            if other != tid and agent != name:
                pair = tuple(sorted((other, tid)))
                rounds.setdefault(pair, ({other: earlier, tid: visit}, index, {}))

        for first, end, second_visits in rounds.values():
            if tid in first or index <= end:
                continue
            # Count only samples strictly after both first-round inspections.
            elapsed = (frames[index]["simulation_timestamp_ns"] - frames[end + 1]["simulation_timestamp_ns"]) / 1e9
            if elapsed < criteria["required_hold_s"]:
                continue
            second = dict(visit, hold_s=min(duration, elapsed))
            for (other, agent), earlier in second_visits.items():
                if other != tid and agent != name:
                    return _record_rounds(milestones, [first, {other: earlier, tid: second}])
            second_visits.setdefault((tid, name), second)
    if rounds:
        return _record_rounds(milestones, [next(iter(rounds.values()))[0]])
    return {}


def _record_rounds(milestones, rounds):
    verified = {}
    for key, visits in zip(("batch1_dispatched_and_inspected", "batch2_reassigned_and_inspected"), rounds):
        last = max(visits.values(), key=lambda visit: visit["frame"])
        milestones[key] = {
            "frame": last["frame"],
            "t_s": last["t_s"],
            "stations": sorted(visits),
            "assignments": {tid: visit["agent"] for tid, visit in visits.items()},
        }
        verified.update(visits)
    return verified


def _start_report(fm, c):
    init_ok = (
        fm["min_pair_m"] >= c["min_separation_m"]
        and all(
            m["agl_m"] <= c["max_landed_agl_m"]
            and m["speed_mps"] <= c["max_start_speed_mps"]
            and not m["in_station_zones"]
            for m in fm["agents"].values()
        )
    )
    return {
        "pass": init_ok,
        "min_pair_m": fm["min_pair_m"],
        "max_agl_m": max(m["agl_m"] for m in fm["agents"].values()),
        "max_speed_mps": max(m["speed_mps"] for m in fm["agents"].values()),
    }


def evaluate(task, frames):
    """Score observed 2-drone trajectory against L1-8a under-allocation rules (any 4 distinct Coast turbines)."""
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    site = task["site"]
    stations = _active_station_catalog(task)
    station_ids = tuple(stations)
    req_count = int(c.get("required_station_count", REQUIRED_STATION_COUNT))

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True

    closest = math.inf
    min_dw_clearance = math.inf
    dw_violations_total = 0
    min_mast_clear = math.inf
    min_rotor_clear = math.inf
    max_concurrency_observed = 0
    concurrency_violations = 0
    airborne_collisions = set()
    ground_contacts = set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}

    milestones_reached = {}
    start_report = None

    # Continuous hold tracking per (agent, station) so interrupted windows never sum.
    active_hold_start_ns = {n: {tid: None for tid in station_ids} for n in NAMES}
    best_hold_s = {tid: 0.0 for tid in station_ids}
    inspections = []
    final_fm = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        t_s = (stamp - first_ns) / 1e9
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}, got {sorted(agents)}")
        gap = (stamp - previous) / 1e9
        timestamps_ok &= stamp > 0 and (index == 0 or 0 < gap <= c["max_sample_gap_s"])

        for name in NAMES:
            row = agents[name]
            if type(row["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision observation for {name}")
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
            timestamps_ok &= row["camera"]["simulation_timestamp_ns"] == stamp

        fm = frame_metrics(task, agents, station_catalog=stations)
        closest = min(closest, fm["min_pair_m"])
        min_dw_clearance = min(min_dw_clearance, fm["min_downwash_clearance_m"])
        dw_violations_total += fm["downwash_violations"]
        min_mast_clear = min(min_mast_clear, fm["min_mast_clearance_m"])
        min_rotor_clear = min(min_rotor_clear, fm["min_rotor_clearance_m"])
        max_concurrency_observed = max(max_concurrency_observed, fm["max_concurrency"])
        if fm["max_concurrency"] > c["max_concurrency_per_site"]:
            concurrency_violations += 1

        if index == 0:
            start_report = _start_report(fm, c)
            if start_report["pass"]:
                milestones_reached["initial_ready"] = {"frame": 0, "t_s": t_s}

        for name, inspecting in fm["inspecting_by_agent"].items():
            for tid in station_ids:
                if inspecting != tid:
                    active_hold_start_ns[name][tid] = None
                    continue
                if active_hold_start_ns[name][tid] is None:
                    active_hold_start_ns[name][tid] = stamp
                duration = (stamp - active_hold_start_ns[name][tid]) / 1e9
                best_hold_s[tid] = max(best_hold_s[tid], duration)
                if duration >= c["required_hold_s"]:
                    inspections.append((tid, name, index, t_s, duration))

        final_fm = fm
        previous = stamp

    station_verified_at = _match_rounds(inspections, frames, c, milestones_reached)
    completion_t_s = None
    if len(station_verified_at) == req_count:
        last = milestones_reached["batch2_reassigned_and_inspected"]
        completion_t_s = last["t_s"]
        if completion_t_s <= c["deadline_s"]:
            milestones_reached["all_stations_verified_within_deadline"] = {
                "frame": last["frame"], "t_s": completion_t_s, "deadline_s": c["deadline_s"],
            }
    ordered_ok = list(milestones_reached) == list(MILESTONE_ORDER)
    checks = {
        "initial_ready": bool(start_report and start_report["pass"]),
        "ordered_milestones_reached": ordered_ok,
        "all_stations_inspected": len(station_verified_at) >= req_count,
        "within_deadline": completion_t_s is not None and completion_t_s <= c["deadline_s"],
        "per_site_concurrency_cap": (
            concurrency_violations == 0 and max_concurrency_observed <= c["max_concurrency_per_site"]
        ),
        "continuous_synchronized_sampling": timestamps_ok,
        "separation": closest >= c["min_separation_m"],
        "downwash_safety": dw_violations_total == 0,
        "turbine_clearance": (
            min_mast_clear >= c["min_mast_clearance_m"] and min_rotor_clear >= c["min_rotor_clearance_m"]
        ),
        "airborne_collision_free": not airborne_collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": TASK_ID,
        "level": LEVEL,
        "primary_dimension": PRIMARY_DIMENSION,
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "completion_t_s": completion_t_s,
        "deadline_s": c["deadline_s"],
        "max_concurrency_observed": max_concurrency_observed,
        "concurrency_violations": concurrency_violations,
        "station_verified": station_verified_at,
        "best_continuous_hold_s": {tid: v for tid, v in best_hold_s.items() if v > 0.0 or tid in STATION_IDS},
        "min_separation_m": closest,
        "min_downwash_clearance_m": min_dw_clearance,
        "downwash_violations": dw_violations_total,
        "min_mast_clearance_m": min_mast_clear,
        "min_rotor_clearance_m": min_rotor_clear,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "milestones_reached": list(milestones_reached),
        "milestones": milestones_reached,
        "start": start_report,
        "final": final_fm,
    }


def score_run(directory):
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    frames = [
        json.loads(line)
        for line in (directory / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return evaluate(task, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    define = sub.add_parser("define")
    define.add_argument("output", type=Path)
    define.add_argument("--ground-z", type=float, default=DEFAULT_GROUND_Z_NED_M)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "define":
        write_json(args.output, make_task(ground_z_ned_m=args.ground_z))
    else:
        result = score_run(args.directory)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
