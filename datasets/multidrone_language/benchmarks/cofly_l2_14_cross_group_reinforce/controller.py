"""Role-agnostic cross-team reinforcement planner, SimpleFlight controller, and 1080p HUD for CoFly-S L2-14."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np

try:
    import cosysairsim as air
except ImportError:  # pragma: no cover - offline unit tests without AirSim client
    air = None

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
if (DATA / "service").is_dir():
    sys.path.insert(0, str(DATA / "service"))
    from image_capture import ImageCapture  # noqa: E402
    from landmark_framing import quaternion, xyz  # noqa: E402
    from runtime import CameraRig, apply_collection_lighting  # noqa: E402
else:  # pragma: no cover - offline unit tests without AirSim service tree
    ImageCapture = None
    CameraRig = None
    apply_collection_lighting = None
    quaternion = xyz = None

from evaluator import (  # noqa: E402
    _discover_teams_at_t0,
    _semantic_target_sets,
    frame_metrics,
    inward_yaw_deg,
    wrap_deg,
    yaw_quat,
)

HZ = 15
STEP = 1.0 / HZ
MAX_SPEED_MPS = 10.0

T_INIT_HOLD = 0.50
T_TOWER_HOLD = 1.50
T_RALLY_HOLD = 1.90

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),   # Cyan-Blue
    "Drone2": (52, 211, 153),   # Emerald
    "Drone3": (255, 209, 102),  # Amber
    "Drone4": (244, 114, 182),  # Pink
}

# Safe intermediate via-points keeping >= 15 m tower clearance, staying below rotor discs, and clearing the T6 ridge
CORRIDOR_VIAS: dict[tuple[str, str], list[list[float]]] = {
    ("T1", "T2"): [[50.0, -24.0, -8.5], [64.0, -20.0, -8.5]],
    ("T1", "T5"): [[50.0, -24.0, -8.5], [88.0, -14.0, -10.5], [116.0, 12.0, -13.0]],
    ("T2", "T5"): [[88.0, 32.0, -8.5]],
    ("T2", "T4"): [[62.0, 44.0, -9.5]],
    ("T4", "T6"): [[88.0, 88.0, -25.5]],
    ("T6", "T5"): [[116.0, 72.0, -28.0]],
    ("T5", "T6"): [[116.0, 72.0, -28.0]],
}


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _polyline_length(pts: list[list[float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def _sample_polyline(pts: list[list[float]], s_frac: float) -> np.ndarray:
    """Sample a 3D polyline by normalized arc-length fraction s_frac in [0, 1]."""
    s_frac = min(1.0, max(0.0, float(s_frac)))
    if len(pts) == 1:
        return np.array(pts[0], dtype=float)
    lens = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(lens)
    if total <= 1e-9:
        return np.array(pts[-1], dtype=float)
    target_d = s_frac * total
    acc = 0.0
    for idx, seg_len in enumerate(lens):
        if acc + seg_len >= target_d or idx == len(lens) - 1:
            local_u = (target_d - acc) / max(1e-9, seg_len)
            p0 = np.array(pts[idx], dtype=float)
            p1 = np.array(pts[idx + 1], dtype=float)
            return p0 + min(1.0, max(0.0, local_u)) * (p1 - p0)
        acc += seg_len
    return np.array(pts[-1], dtype=float)


def _transit_duration(dist_m: float, speed_mps: float) -> float:
    return max(2.2, round(dist_m / max(0.5, speed_mps) + 0.85, 2))


def _pair_slot_map(members: tuple[str, str], cur_pos: dict[str, list[float]], slots: list[list[float]]) -> dict[str, list[float]]:
    d_direct = max(math.dist(cur_pos[members[0]], slots[0]), math.dist(cur_pos[members[1]], slots[1]))
    d_flipped = max(math.dist(cur_pos[members[0]], slots[1]), math.dist(cur_pos[members[1]], slots[0]))
    if d_direct <= d_flipped:
        return {members[0]: list(slots[0]), members[1]: list(slots[1])}
    return {members[0]: list(slots[1]), members[1]: list(slots[0])}


def _append_team_visit(
    segs_by_drone: dict[str, list[dict]],
    members: tuple[str, str],
    t_cur: float,
    cur_pos: dict[str, list[float]],
    cur_yaw: dict[str, float],
    tspec: dict,
    *,
    prev_tid: str | None,
    speed_mps: float,
    hold_s: float,
) -> tuple[float, dict[str, list[float]], dict[str, float], float, float]:
    """Append synchronized transit + steady inspection hold for a 2-drone team at `tspec`."""
    tid = tspec["target_id"]
    t2d = tspec["center_2d_ned_m"]
    slots = _pair_slot_map(members, cur_pos, tspec["standoff_slots_ned_m"])
    vias = CORRIDOR_VIAS.get((prev_tid, tid), []) if prev_tid else []

    max_len = 0.0
    paths: dict[str, list[list[float]]] = {}
    goal_yaws: dict[str, float] = {}
    for m in members:
        dy_off = slots[m][1] - tspec["vantage_center_ned_m"][1]
        m_vias = [[v[0], v[1] + dy_off, v[2]] for v in vias]
        pts = [list(cur_pos[m]), *m_vias, list(slots[m])]
        paths[m] = pts
        max_len = max(max_len, _polyline_length(pts))
        goal_yaws[m] = inward_yaw_deg(t2d, slots[m][:2])

    t_trans = _transit_duration(max_len, speed_mps)
    t_arrive = t_cur + t_trans
    t_done = t_arrive + hold_s

    for m in members:
        segs_by_drone[m].append({
            "kind": "transit",
            "t0": t_cur,
            "t1": t_arrive,
            "waypoints": paths[m],
            "yaw0": cur_yaw[m],
            "yaw1": goal_yaws[m],
            "target_id": tid,
            "label": f"TRANSIT -> {tid}",
        })
        segs_by_drone[m].append({
            "kind": "hold",
            "t0": t_arrive,
            "t1": t_done,
            "p0": list(slots[m]),
            "p1": list(slots[m]),
            "yaw0": goal_yaws[m],
            "yaw1": goal_yaws[m],
            "target_id": tid,
            "label": f"INSPECT {tid}",
        })

    return t_done, slots, goal_yaws, t_arrive, t_done


def _return_to_rally_waypoints(cur: list[float], dst: list[float], dy_pair_off: float = 0.0) -> list[list[float]]:
    """Build safe terrain- and tower-clear return corridor with preserved pair lateral separation."""
    x, y, z = cur
    slot_y = dst[1]
    # Descending from T6 ridge (high NE hill)
    if y > 85.0 and z < -22.0:
        return [list(cur), [108.0, 76.0 + dy_pair_off, -27.5], [64.0, 18.0 + dy_pair_off, -15.0], list(dst)]
    # Returning from T5 (x ~ 113, y ~ 42)
    if x > 100.0 and 30.0 <= y <= 55.0:
        if slot_y <= -7.0:
            return [list(cur), [92.0, -10.0 + dy_pair_off, -12.5], [54.0, -27.0 + dy_pair_off, -11.5], list(dst)]
        return [list(cur), [86.0, 26.0 + dy_pair_off, -14.5], [54.0, 15.0 + dy_pair_off, -12.5], list(dst)]
    # Returning from T2 (x ~ 62, y ~ 14) on south side
    if 52.0 <= x <= 74.0 and 4.0 <= y <= 24.0 and slot_y <= -7.0:
        return [list(cur), [54.0, -27.0 + dy_pair_off, -11.5], list(dst)]
    return [list(cur), list(dst)]


def build_reinforcement_schedule(
    spec: dict,
    *,
    fast_speed_mps: float = 3.65,
    slow_speed_mps: float = 3.40,
    rally_speed_mps: float = 4.2,
    reinforce_count: int = 2,
    taken_targets: list[str] | None = None,
) -> dict:
    """Build role-agnostic Lighthouse-vs-Turbines reinforcement schedule and Lighthouse-front rally."""
    names = list(spec["names"])
    targets = spec["targets"]
    lh_id, turbine_set = _semantic_target_sets(spec)

    agents_t0 = {
        n: {
            "position_world_ned_m": list(spec["agents"][n]["start"]["world_ned_m"]),
            "yaw_deg": float(spec["agents"][n]["start"]["yaw_deg"]),
        }
        for n in names
    }
    teams = _discover_teams_at_t0(spec, agents_t0)

    # Whichever pair starts closer to the Red-White Lighthouse owns the Lighthouse first
    lh_vantage = targets[lh_id]["vantage_center_ned_m"]
    dist_by_team = {
        tid_team: sum(math.dist(agents_t0[m]["position_world_ned_m"], lh_vantage) for m in pair) / 2.0
        for tid_team, pair in teams.items()
    }
    lh_team = min(dist_by_team, key=lambda k: dist_by_team[k])
    wt_team = "Team_1" if lh_team == "Team_0" else "Team_0"

    # Order the 5 wind turbines starting from the nearest turbine to wt_team (T3 -> T4 -> T6 -> T2 -> T5)
    wt_center = [
        sum(agents_t0[m]["position_world_ned_m"][k] for m in teams[wt_team]) / 2.0
        for k in range(3)
    ]
    preferred_wt_order = ["T3", "T4", "T6", "T2", "T5"]
    wt_seq = [t for t in preferred_wt_order if t in turbine_set]
    for t in sorted(turbine_set):
        if t not in wt_seq:
            wt_seq.append(t)
    first_wt = min(wt_seq, key=lambda t: math.dist(wt_center, targets[t]["vantage_center_ned_m"]))
    if wt_seq[0] != first_wt:
        wt_seq.remove(first_wt)
        wt_seq.insert(0, first_wt)

    segs_by_drone: dict[str, list[dict]] = {}
    cur_pos: dict[str, list[float]] = {}
    cur_yaw: dict[str, float] = {}
    for n in names:
        p0 = list(agents_t0[n]["position_world_ned_m"])
        y0 = float(agents_t0[n]["yaw_deg"])
        cur_pos[n] = p0
        cur_yaw[n] = y0
        segs_by_drone[n] = [{
            "kind": "hold",
            "t0": 0.0,
            "t1": T_INIT_HOLD,
            "p0": p0,
            "p1": p0,
            "yaw0": y0,
            "yaw1": y0,
            "target_id": None,
            "label": "STAGING HOLD",
        }]

    # 1. Lighthouse pair inspects the Red-White Lighthouse (T1)
    lh_members = teams[lh_team]
    t_lh, new_pos, new_yaw, _, _ = _append_team_visit(
        segs_by_drone, lh_members, T_INIT_HOLD,
        {m: cur_pos[m] for m in lh_members},
        {m: cur_yaw[m] for m in lh_members},
        targets[lh_id],
        prev_tid=None,
        speed_mps=fast_speed_mps,
        hold_s=T_TOWER_HOLD,
    )
    cur_pos.update(new_pos)
    cur_yaw.update(new_yaw)
    lh_done_t = t_lh

    # 2. Turbine pair inspects its initial wind turbines up through what is started by lh_done_t
    wt_members = teams[wt_team]
    t_wt = T_INIT_HOLD
    prev_wt: str | None = None
    dispatched_wt: list[str] = []
    for tid in wt_seq:
        t_next, new_pos, new_yaw, t_arr, _ = _append_team_visit(
            segs_by_drone, wt_members, t_wt,
            {m: cur_pos[m] for m in wt_members},
            {m: cur_yaw[m] for m in wt_members},
            targets[tid],
            prev_tid=prev_wt,
            speed_mps=slow_speed_mps,
            hold_s=T_TOWER_HOLD,
        )
        dispatched_wt.append(tid)
        cur_pos.update(new_pos)
        cur_yaw.update(new_yaw)
        t_wt = t_next
        prev_wt = tid
        if t_arr >= lh_done_t + 0.5:
            break

    unstarted_wt = [w for w in wt_seq if w not in dispatched_wt]
    if taken_targets is not None:
        chosen_takeovers = [w for w in taken_targets if w in unstarted_wt]
    else:
        k = max(1, min(int(reinforce_count), len(unstarted_wt)))
        south_priority = [w for w in ("T2", "T5", "T4", "T6", "T3") if w in unstarted_wt]
        chosen_takeovers = south_priority[:k]
    if not chosen_takeovers:
        raise ValueError(f"No unstarted turbines available to reinforce: unstarted={unstarted_wt}")

    remaining_wt = [w for w in unstarted_wt if w not in chosen_takeovers]

    # 3. Lighthouse pair reinforces `chosen_takeovers`, turbine pair completes `remaining_wt`
    prev_lh = lh_id
    for tid in chosen_takeovers:
        t_next, new_pos, new_yaw, _, _ = _append_team_visit(
            segs_by_drone, lh_members, t_lh,
            {m: cur_pos[m] for m in lh_members},
            {m: cur_yaw[m] for m in lh_members},
            targets[tid],
            prev_tid=prev_lh,
            speed_mps=fast_speed_mps,
            hold_s=T_TOWER_HOLD,
        )
        cur_pos.update(new_pos)
        cur_yaw.update(new_yaw)
        t_lh = t_next
        prev_lh = tid

    for tid in remaining_wt:
        t_next, new_pos, new_yaw, _, _ = _append_team_visit(
            segs_by_drone, wt_members, t_wt,
            {m: cur_pos[m] for m in wt_members},
            {m: cur_yaw[m] for m in wt_members},
            targets[tid],
            prev_tid=prev_wt,
            speed_mps=slow_speed_mps,
            hold_s=T_TOWER_HOLD,
        )
        cur_pos.update(new_pos)
        cur_yaw.update(new_yaw)
        t_wt = t_next
        prev_wt = tid

    all_done_t = max(t_lh, t_wt)
    for m in lh_members:
        if t_lh < all_done_t:
            segs_by_drone[m].append({
                "kind": "hold",
                "t0": t_lh,
                "t1": all_done_t,
                "p0": list(cur_pos[m]),
                "p1": list(cur_pos[m]),
                "yaw0": cur_yaw[m],
                "yaw1": cur_yaw[m],
                "target_id": None,
                "label": "WAIT PEER TEAM",
            })
    for m in wt_members:
        if t_wt < all_done_t:
            segs_by_drone[m].append({
                "kind": "hold",
                "t0": t_wt,
                "t1": all_done_t,
                "p0": list(cur_pos[m]),
                "p1": list(cur_pos[m]),
                "yaw0": cur_yaw[m],
                "yaw1": cur_yaw[m],
                "target_id": None,
                "label": "WAIT PEER TEAM",
            })

    # 4. Converge all 4 drones in front of the Red-White Lighthouse (4-drone line-abreast sorted by Y)
    rz = spec["rally_zone"]
    rally_slots = sorted(rz["default_slots_ned_m"], key=lambda p: p[1])
    rally_yaw = float(rz["default_yaw_deg"])
    drones_by_y = sorted(names, key=lambda n: cur_pos[n][1])
    rally_assign = {drones_by_y[i]: list(rally_slots[i]) for i in range(len(names))}

    # Preserve +/- 1.8 m lateral offset between pairmates along intermediate return corridors
    pair_dy_off = {
        drones_by_y[0]: -1.8,
        drones_by_y[1]: 1.8,
        drones_by_y[2]: -1.8,
        drones_by_y[3]: 1.8,
    }
    rally_paths = {n: _return_to_rally_waypoints(cur_pos[n], rally_assign[n], pair_dy_off[n]) for n in names}
    max_rally_dist = max(_polyline_length(rally_paths[n]) for n in names)
    t_rally_trans = _transit_duration(max_rally_dist, rally_speed_mps)
    t_rally_arrive = all_done_t + t_rally_trans
    t_end = t_rally_arrive + T_RALLY_HOLD

    for n in names:
        segs_by_drone[n].append({
            "kind": "transit",
            "t0": all_done_t,
            "t1": t_rally_arrive,
            "waypoints": rally_paths[n],
            "yaw0": cur_yaw[n],
            "yaw1": rally_yaw,
            "target_id": None,
            "label": "TRANSIT -> LIGHTHOUSE RALLY",
        })
        segs_by_drone[n].append({
            "kind": "hold",
            "t0": t_rally_arrive,
            "t1": t_end,
            "p0": list(rally_assign[n]),
            "p1": list(rally_assign[n]),
            "yaw0": rally_yaw,
            "yaw1": rally_yaw,
            "target_id": None,
            "label": "LIGHTHOUSE RALLY HOLD",
        })

    assignments = {
        lh_team: [lh_id] + chosen_takeovers,
        wt_team: dispatched_wt + remaining_wt,
    }
    return {
        "teams": teams,
        "fast_team": lh_team,
        "slow_team": wt_team,
        "lighthouse_team": lh_team,
        "turbine_team": wt_team,
        "reinforced_targets": chosen_takeovers,
        "assignments": assignments,
        "segments": segs_by_drone,
        "lighthouse_done_t_s": lh_done_t,
        "all_towers_done_t_s": all_done_t,
        "rally_arrive_t_s": t_rally_arrive,
        "total_duration_s": t_end,
    }


def reference_pose(plan: dict, name: str, t_s: float) -> tuple[np.ndarray, float, dict]:
    """Sample reference 3D NED position and yaw at time `t_s` for drone `name`."""
    segs = plan["segments"][name]
    seg = segs[-1]
    for s in segs:
        if t_s <= s["t1"] + 1e-9:
            seg = s
            break
    t0, t1 = float(seg["t0"]), float(seg["t1"])
    u = 1.0 if t1 <= t0 + 1e-9 else min(1.0, max(0.0, (t_s - t0) / (t1 - t0)))
    su = _min_jerk(u)

    if seg["kind"] == "hold":
        p0 = np.array(seg["p0"], dtype=float)
        p1 = np.array(seg["p1"], dtype=float)
        pos = p0 + su * (p1 - p0)
    else:
        pos = _sample_polyline(seg["waypoints"], su)

    dy = wrap_deg(float(seg["yaw1"]) - float(seg["yaw0"]))
    yaw = wrap_deg(float(seg["yaw0"]) + su * dy)
    return pos, yaw, seg


def overview_camera_spec(spec: dict) -> dict:
    """Return world NED camera pose dict for the Coast overview camera."""
    ov = spec["overview_camera"]
    eye = list(ov["eye_ned_m"])
    look = list(ov["look_ned_m"])
    dx, dy, dz = (b - a for a, b in zip(eye, look))
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": yaw_quat(yaw, pitch),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def simulate_reference_trajectory(
    spec: dict,
    plan: dict | None = None,
    *,
    dt_s: float = STEP,
) -> list[dict]:
    """Sample a synchronized closed-form reference trajectory for offline tests."""
    plan = plan or build_reinforcement_schedule(spec)
    names = list(spec["names"])
    cam_cfg = spec["camera_mount"]

    zero_ns = 1_000_000_000
    step_ns = round(dt_s * 1e9)
    n_steps = int(round(plan["total_duration_s"] / dt_s)) + 1

    frames: list[dict] = []
    for i in range(n_steps):
        t = i * dt_s
        stamp = zero_ns + i * step_ns
        agents = {}
        for n in names:
            pos, yaw, _ = reference_pose(plan, n, t)
            if i == 0 or t >= plan["rally_arrive_t_s"] + 0.05:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _, _ = reference_pose(plan, n, t + dt_s)
                vel = ((nxt - pos) / dt_s).tolist()
            p_list = pos.tolist()
            agents[n] = {
                "position_world_ned_m": p_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": False,
                "camera": {
                    "position_world_ned_m": p_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return frames


def setup_cameras(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[ImageCapture, dict]:
    """Configure fixed onboard FPV cameras and static Coast overview camera."""
    cam_cfg = spec["camera_mount"]
    ov_cfg = spec["overview_camera"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in spec["names"]:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye, look = ov_cfg["eye_ned_m"], ov_cfg["look_ned_m"]
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov_cfg["size_px"]),
    }
    return ImageCapture(client, tuple(spec["names"]), mode="batch"), overview


def read_observations(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[int, dict]:
    """Read synchronized kinematics and collision state across all paused drones."""
    agents = {}
    stamps = []
    for name in spec["names"]:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        st = client.getMultirotorState(vehicle_name=name)
        home = spawn_origins[name]
        col = client.simGetCollisionInfo(vehicle_name=name)
        agents[name] = {
            "position_world_ned_m": [h + p for h, p in zip(home, xyz(k.position))],
            "velocity_world_ned_mps": xyz(k.linear_velocity),
            "quaternion_xyzw": quaternion(k.orientation),
            "landed_state": int(st.landed_state),
            "collision": bool(col.has_collided),
            "collision_object": col.object_name,
        }
        stamps.append(int(st.timestamp))
    if len(set(stamps)) != 1 or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized drone state: {stamps}")
    return stamps[0], agents


def read_images(capture: ImageCapture, spec: dict, spawn_origins: dict, agents: dict, stamp: int) -> dict:
    """Read synchronized RGB camera frames for Drone1..4 and overview."""
    _, channels, responses, _, _ = next(capture.groups())
    hfov = float(spec["camera_mount"]["hfov_deg"])
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        images[name] = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def command_fleet(client: air.MultirotorClient, spec: dict, plan: dict, agents: dict, t: float) -> None:
    """Send closed-loop feedforward + PD velocity commands with smooth target-facing yaw."""
    eps = 0.005
    t_query = t + 0.5 * STEP
    for name, state in agents.items():
        target, yaw, seg = reference_pose(plan, name, t_query)
        nxt, _, _ = reference_pose(plan, name, t_query + eps)
        prv, _, _ = reference_pose(plan, name, max(0.0, t_query - eps))
        denom = (t_query + eps) - max(0.0, t_query - eps)
        feedforward = (nxt - prv) / denom if denom > 0 else np.zeros(3, dtype=float)
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = feedforward + 3.20 * (target - pos) - 0.45 * (vel - feedforward)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw
        state["active_target"] = seg.get("target_id")


def _draw_minimap(canvas, spec, agents, wp_status, wp_owner, trails_xy, x0, y0, w, h):
    """Draw top-down XY coastal 6-tower inspection & lighthouse rally map (+N up, +E right)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY COASTAL 6-TOWER MAP (+N UP, +E RIGHT)", (x0 + 10, y0 + 19),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 26, 12
    scale = min((w - pad_l - pad_r) / 145.0, (h - pad_t - pad_b) / 172.0)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        return int(round(cx + (wy - 50.0) * scale)), int(round(cy - (wx - 78.0) * scale))

    rz = spec["rally_zone"]
    rc = rz["default_center_ned_m"]
    r_px = to_px(rc[0], rc[1])
    cv2.circle(canvas, r_px, max(5, int(round(7.0 * scale))), (52, 211, 153), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RALLY", (r_px[0] - 18, r_px[1] - 9), font, 0.30, (52, 211, 153), 1, cv2.LINE_AA)

    for tid, tspec in spec["targets"].items():
        tx, ty = tspec["center_2d_ned_m"]
        st = wp_status.get(tid, "unstarted")
        v_col = (52, 211, 153) if st == "completed" else ((255, 209, 102) if st == "in_progress" else (82, 96, 118))
        t_px = to_px(tx, ty)
        cv2.circle(canvas, t_px, max(8, int(round(20.0 * scale))), v_col, 1, cv2.LINE_AA)
        t_col = (239, 68, 68) if tspec.get("kind") == "lighthouse" else (148, 163, 184)
        cv2.circle(canvas, t_px, 4, t_col, -1, cv2.LINE_AA)
        lbl = f"{tid}(LH)" if tspec.get("kind") == "lighthouse" else tid
        cv2.putText(canvas, lbl, (t_px[0] + 5, t_px[1] + 4), font, 0.33, (226, 232, 240), 1, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        col = DRONE_COLORS_RGB.get(n, (226, 232, 240))
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 4, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{n[-1]}", (pt[0] + 5, pt[1] + 9), font, 0.33, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images: dict,
    spec: dict,
    plan: dict,
    agents: dict,
    elapsed: float,
    milestones: dict,
    *,
    fm: dict,
    wp_status: dict,
    wp_owner: dict,
    rally_hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    """Compose crisp 1920x1080 multi-view RGB HUD: overview + 4x FPV + live reinforcement telemetry."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = spec["criteria"]
    done_cnt = sum(1 for s in wp_status.values() if s == "completed")
    all_done = done_cnt == len(spec["targets"])

    if all_done and rally_hold_s > 0.0:
        status_text = f"5. LIGHTHOUSE RALLY HOLD {rally_hold_s:04.2f}s / {c['rally_hold_s']:.1f}s"
        status_color = (52, 211, 153)
    elif all_done:
        status_text = "4. ALL 6 TOWERS DONE | RALLYING AT LIGHTHOUSE"
        status_color = (52, 211, 153)
    elif "reinforce_unstarted_turbine" in milestones:
        taken = milestones["reinforce_unstarted_turbine"].get("taken_target", "-")
        status_text = f"3. REINFORCING UNSTARTED {taken} | {done_cnt}/6 DONE"
        status_color = (87, 222, 255)
    elif "lighthouse_complete" in milestones:
        status_text = f"2. LIGHTHOUSE DONE | PICKING TURBINE ({done_cnt}/6)"
        status_color = (255, 209, 102)
    else:
        status_text = f"1. LIGHTHOUSE VS 5 TURBINES ({done_cnt}/6)"
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L2-14 LIGHTHOUSE VS 5 TURBINES REINFORCEMENT & RALLY", (20, 30),
                font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1055, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.65, (226, 232, 240), 2, cv2.LINE_AA)

    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (760, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  RED-WHITE LIGHTHOUSE + 5 WIND TURBINES + LIGHTHOUSE RALLY", (24, 79),
                font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    lh_members = set(plan["teams"][plan["lighthouse_team"]])
    for idx, name in enumerate(spec["names"]):
        y0 = 44 + idx * 220
        accent = DRONE_COLORS_RGB.get(name, (226, 232, 240))
        _, _, seg = reference_pose(plan, name, elapsed)
        role_tag = "LIGHTHOUSE" if name in lh_members else "TURBINES"
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name} [{role_tag}]  |  {seg['label']}", (1294, y0 + 16), font, 0.40, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1286:1638] = fpv
        cv2.rectangle(canvas, (1644, y0 + 22), (1914, y0 + 220), (22, 27, 35), -1)

        spd = fm["agents"][name]["speed_mps"]
        agl = fm["agents"][name]["agl_m"]
        col_flag = agents[name]["collision"]
        team_id = fm["agents"][name]["team"]
        plan_str = ",".join(plan["assignments"][team_id])
        strip = [
            (f"Team:  {team_id}", accent),
            (f"Plan:  {plan_str}", (226, 232, 240)),
            (f"Spd:   {spd:4.2f} m/s", (203, 213, 225)),
            (f"AGL:   {agl:4.1f} m", (52, 211, 153) if agl >= c["min_agl_m"] else (248, 113, 113)),
            (f"Col:   {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1652, y0 + 52 + r_idx * 34), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_staging", "1. 2v2 STAGING"),
        ("lighthouse_complete", "2. LIGHTHOUSE DONE"),
        ("reinforce_unstarted_turbine", "3. REINFORCE TURBINE"),
        ("all_towers_inspected", "4. 6/6 TOWERS DONE"),
        ("lighthouse_rally_hold", "5. LIGHTHOUSE RALLY"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_specs):
        px = 16 + idx * (pill_w + 12)
        py = 774
        done = key in milestones
        bg = (24, 62, 50) if done else (26, 32, 42)
        border = (52, 211, 153) if done else (56, 66, 82)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key].get('t_s', 0.0):.1f}s" if done else "PENDING"
        cv2.putText(canvas, title, (px + 8, py + 20), font, 0.39, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 39), font, 0.36, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, wp_status, wp_owner, trails_xy, 16, 832, 460, 236)

    cv2.rectangle(canvas, (492, 832), (1264, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (492, 832), (1264, 836), (87, 222, 255), -1)
    t_lines = [
        f"{tid}:{wp_owner.get(tid) or '-'}({wp_status.get(tid, 'unstarted')[:3].upper()})"
        for tid in spec["targets"]
    ]
    reinf_txt = (
        f"REINFORCE: LIGHTHOUSE TEAM -> {plan['reinforced_targets']} (UNSTARTED)"
        if "reinforce_unstarted_turbine" in milestones
        else "REINFORCE: MONITORING UNSTARTED TURBINES..."
    )
    air_col = any(agents[n]["collision"] for n in spec["names"])
    info_lines = [
        ("OBSERVED TRAJECTORY + FOV REINFORCEMENT TELEMETRY", (87, 222, 255), 0.50, 2),
        ("  ".join(t_lines[:3]) + "  |  " + "  ".join(t_lines[3:]), (226, 232, 240), 0.37, 1),
        (reinf_txt, (52, 211, 153) if "reinforce_unstarted_turbine" in milestones else (255, 209, 102), 0.39, 1),
        (f"Completed: {done_cnt}/6 | Max Team Conc: {fm['max_concurrency_observed']} (<=1) | Min Sep: {fm['min_pair_m']:4.2f}m",
         (203, 213, 225), 0.40, 1),
        (f"LH Rally Hold: {rally_hold_s:4.2f}s / {c['rally_hold_s']:.1f}s | DW Viol: {fm['downwash_violations']} | Min AGL: {fm['min_agl_m']:4.1f}m | Col: {'YES' if air_col else '0'}",
         (52, 211, 153) if not air_col else (248, 113, 113), 0.38, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (506, 868 + idx * 42), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 934), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 934), (1904, 938), (52, 211, 153), -1)
    summary = [
        (f"TASK: L2-14 ({len(milestones)}/5 MILESTONES)", (52, 211, 153), 0.50, 2),
        ("Scene: Coast.umap (UE 5.8.3) | 1 Lighthouse + 5 Wind Turbines", (203, 213, 225), 0.39, 1),
        ("Trajectory+FOV Scoring | Zero Dup/Conc | Lighthouse Abreast Rally", status_color, 0.39, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 968 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def prepare_lighting(client: air.MultirotorClient) -> None:
    """Configure deterministic Coast daylight and disable motion blur/DOF."""
    apply_collection_lighting(client, {"scene_id": "coast", "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)
