"""Role-agnostic observed-state evaluator for CoFly-S L2-9 S2 (ContainerYard_Night 3D Barricade Scout & Causal Bypass)."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

_BENCHMARKS = str(Path(__file__).resolve().parents[3])
if _BENCHMARKS not in sys.path:
    sys.path.insert(0, _BENCHMARKS)
from cofly_l2_shared.telemetry import invalid_telemetry, telemetry_error

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC_PATH = HERE / "task_spec.json"

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
SCOUT = "Drone1"
FOLLOWERS = ("Drone2", "Drone3", "Drone4")
PHASE_ORDER = (
    "initial_staging",
    "scout_los_vantage",
    "causal_departure",
    "open_side_bypass",
    "downstream_rejoin_hold",
)
BARRIER_ACTOR_NAMES = (
    "L2_9_S2_Barricade_Cont_0",
    "L2_9_S2_Barricade_Cont_1",
    "L2_9_S2_Barricade_Cont_2",
    "L2_9_S2_Barricade_Truck",
    "L2_9_S2_Barricade_Cone_0",
    "L2_9_S2_Barricade_Cone_1",
    "L2_9_S2_Barricade_Cone_2",
    "L2_9_S2_Barricade_Cone_3",
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def load_task_spec(path=DEFAULT_SPEC_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ned_m_to_ue_cm(p_ned):
    return [float(p_ned[0]) * 100.0, float(p_ned[1]) * 100.0, -float(p_ned[2]) * 100.0]


def ue_cm_to_ned_m(p_ue):
    return [float(p_ue[0]) / 100.0, float(p_ue[1]) / 100.0, -float(p_ue[2]) / 100.0]


def wrap(deg):
    return (float(deg) + 180.0) % 360.0 - 180.0


def rotate_vec(q, v, inverse=False):
    x, y, z, w = [float(a) for a in q]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        raise ValueError("Invalid zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = [float(a) for a in v]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    ]


def yaw_degrees(q):
    fwd = rotate_vec(q, [1.0, 0.0, 0.0])
    return math.degrees(math.atan2(fwd[1], fwd[0]))


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    hr = math.radians(float(roll_deg)) / 2.0
    hp = math.radians(float(pitch_deg)) / 2.0
    hy = math.radians(float(yaw_deg)) / 2.0
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def yaw_quat(yaw_deg, pitch_deg=0.0):
    return euler_zyx_to_quat(0.0, pitch_deg, yaw_deg)


def _yard_angle(task, inverse):
    angle = task.get("scoring_frame", {}).get("yaw_deg", 0.0)
    return -angle if inverse else angle


def _rotate_yard_xy(pos, angle):
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    return [c * pos[0] - s * pos[1], s * pos[0] + c * pos[1], pos[2]]


def rotate_yard_point(task, pos, *, inverse=False):
    if not task.get("scoring_frame"):
        return list(pos)
    x, y = task["scoring_frame"]["origin_world_ned_m"]
    dx, dy, z = _rotate_yard_xy([pos[0] - x, pos[1] - y, pos[2]], _yard_angle(task, inverse))
    return [x + dx, y + dy, z]


def rotate_yard_yaw(task, degrees, *, inverse=False):
    return wrap(degrees + _yard_angle(task, inverse))


def scoring_agents(task, agents, *, inverse=True):
    if not task.get("scoring_frame"):
        return agents
    angle = _yard_angle(task, inverse)
    half = math.radians(angle) / 2.0
    s, c = math.sin(half), math.cos(half)

    def orientation(values):
        x, y, z, w = values
        return [c * x - s * y, s * x + c * y, c * z + s * w, c * w - s * z]

    result = {}
    for name, agent in agents.items():
        pos = rotate_yard_point(task, agent["position_world_ned_m"], inverse=inverse)
        row = dict(agent, position_world_ned_m=pos)
        velocity = agent["velocity_world_ned_mps"]
        row["velocity_world_ned_mps"] = _rotate_yard_xy(velocity, angle)
        row["quaternion_xyzw"] = orientation(agent["quaternion_xyzw"])
        if "position_ue_cm" in agent:
            row["position_ue_cm"] = ned_m_to_ue_cm(pos)
        if "yaw_deg" in agent:
            row["yaw_deg"] = rotate_yard_yaw(task, agent["yaw_deg"], inverse=inverse)
        if agent.get("camera"):
            camera = agent["camera"]
            row["camera"] = dict(camera, position_world_ned_m=rotate_yard_point(task, camera["position_world_ned_m"], inverse=inverse),
                                 quaternion_xyzw=orientation(camera["quaternion_xyzw"]))
        result[name] = row
    return result


def projection(target_ned_m, camera_pos_ned_m, camera_q_xyzw, hfov_degrees, aspect=16.0 / 9.0):
    delta = [a - b for a, b in zip(target_ned_m, camera_pos_ned_m)]
    forward, right, down = rotate_vec(camera_q_xyzw, delta, inverse=True)
    if forward <= 1e-6:
        return {"in_front": False, "in_frame": False, "u": None, "v": None}
    tan_half = math.tan(math.radians(hfov_degrees) / 2.0)
    u = 0.5 + right / (2.0 * forward * tan_half)
    v = 0.5 + down * aspect / (2.0 * forward * tan_half)
    return {"in_front": True, "in_frame": 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, "u": u, "v": v}


def heading_axes(heading_deg):
    """Return horizontal unit vectors (forward_xy, left_xy, right_xy) in UnrealZoo (+X East=0, +Y North=90)."""
    rad = math.radians(float(heading_deg))
    fwd = (math.cos(rad), math.sin(rad))
    left = (-math.sin(rad), math.cos(rad))
    right = (math.sin(rad), -math.cos(rad))
    return fwd, left, right


def body_slot_to_ned(center_ned, heading_deg, slot_body_m):
    """Map rigid formation slot (forward, right, up) into working [X_east, Y_north, Down]."""
    fwd_ax, _, right_ax = heading_axes(heading_deg)
    fwd, right, up = slot_body_m
    return [
        center_ned[0] + fwd * fwd_ax[0] + right * right_ax[0],
        center_ned[1] + fwd * fwd_ax[1] + right * right_ax[1],
        center_ned[2] - up,
    ]


def barrier_spec_for_side(blocked_side, ground_z_ned_m=0.0, flight_z_ned_m=-7.0):
    """Build 3D barricade wall sealing one lateral channel behind Bay-2's north shoulder."""
    if blocked_side not in ("left", "right"):
        raise ValueError(f"Unsupported blocked_side: {blocked_side}")
    gz = float(ground_z_ned_m)
    z_top = gz - 10.0
    z_bot = gz
    z_center = 0.5 * (z_top + z_bot)
    by = [-5.2, -2.5]
    if blocked_side == "right":
        bx = [-10.5, -0.9]
        insp = [-6.0, -2.5, float(flight_z_ned_m)]
        open_side = "left"
    else:
        bx = [14.1, 23.7]
        insp = [19.5, -2.5, float(flight_z_ned_m)]
        open_side = "right"
    return {
        "present": True,
        "blocked_side": blocked_side,
        "open_side": open_side,
        "asset_type": "ContainerStack_Truck_Cone_Barricade",
        "actor_names": list(BARRIER_ACTOR_NAMES),
        "center_ned_m": [0.5 * (bx[0] + bx[1]), 0.5 * (by[0] + by[1]), z_center],
        "bounds_x_ned_m": bx,
        "bounds_y_ned_m": by,
        "bounds_z_ned_m": [z_top, z_bot],
        "inspection_target_ned_m": insp,
        "occluded_from_staging": True,
        "closed_channel_blocked": True,
        "open_channel_clear": True,
    }


def make_task(ground_z_ned_m=None, open_side=None, split="dev", barrier_override=None):
    spec = copy.deepcopy(load_task_spec())
    spec["split"] = split
    if ground_z_ned_m is not None:
        gz = float(ground_z_ned_m)
        spec["site"]["ground_z_ned_m"] = gz
        spec["parameters"]["nominal_agl_m"] = gz - float(spec["parameters"]["flight_z_ned_m"])
    gz = float(spec["site"]["ground_z_ned_m"])
    fz = float(spec["parameters"]["flight_z_ned_m"])

    if open_side is not None:
        if open_side not in ("left", "right"):
            raise ValueError(f"Unsupported open_side: {open_side}")
        blocked_side = "right" if open_side == "left" else "left"
        spec["parameters"]["open_side"] = open_side
        spec["parameters"]["blocked_side"] = blocked_side
        spec["semantic_plan"]["reported_open_side"] = open_side
        spec["semantic_plan"]["blocked_side"] = blocked_side
        spec["site"]["scout_goal_ned_m"] = [11.0, -13.8, fz] if open_side == "left" else [2.2, -13.8, fz]
        spec["site"]["follower_goal_center_ned_m"] = [5.2, -11.5, fz] if open_side == "left" else [8.0, -11.5, fz]

    side = spec["parameters"]["open_side"]
    blocked = "right" if side == "left" else "left"
    spec["parameters"]["blocked_side"] = blocked
    spec["semantic_plan"]["blocked_side"] = blocked
    if not spec["parameters"].get("native_barrier_required") or barrier_override is not None:
        spec["site"]["barrier"] = barrier_spec_for_side(blocked, gz, fz)
    if barrier_override is not None:
        spec["site"]["barrier"].update(barrier_override)

    heading = float(spec["site"]["heading_deg"])
    slots = spec["formation"]["follower_slots_body_m"]
    s = spec["site"]
    staging = {SCOUT: {"world_ned_m": list(s["scout_start_ned_m"]), "yaw_deg": heading}}
    goals = {SCOUT: {"world_ned_m": list(s["scout_goal_ned_m"]), "yaw_deg": heading}}
    for n in FOLLOWERS:
        staging[n] = {
            "body_m": list(slots[n]),
            "world_ned_m": body_slot_to_ned(s["follower_staging_center_ned_m"], heading, slots[n]),
            "yaw_deg": heading,
        }
        goals[n] = {
            "body_m": list(slots[n]),
            "world_ned_m": body_slot_to_ned(s["follower_goal_center_ned_m"], heading, slots[n]),
            "yaw_deg": heading,
        }
    spec["milestones"] = {"initial_staging": staging, "downstream_rejoin_hold": goals}
    spec["agents"] = {
        n: {"role": "scout" if n == SCOUT else "follower", "start": staging[n], "goal": goals[n]}
        for n in NAMES
    }
    return spec


def pier_side_clearances(site, point_xy):
    """Return (left_offset_from_center, left_clearance_m, right_clearance_m) for south (-Y) flight past Bay-2."""
    px, _ = site["pier"]["center_ned_m"]
    left_offset = float(point_xy[0]) - float(px)
    left_clr = float(point_xy[0]) - float(site["pier"]["left_edge_x_ned_m"])
    right_clr = float(site["pier"]["right_edge_x_ned_m"]) - float(point_xy[0])
    return left_offset, left_clr, right_clr


def segment_intersects_aabb_2d(p0, p1, x_bounds, y_bounds):
    x0, y0 = float(p0[0]), float(p0[1])
    dx, dy = float(p1[0]) - x0, float(p1[1]) - y0
    xmin, xmax = float(x_bounds[0]), float(x_bounds[1])
    ymin, ymax = float(y_bounds[0]), float(y_bounds[1])
    t_min, t_max = 0.0, 1.0
    for origin, delta, lo, hi in ((x0, dx, xmin, xmax), (y0, dy, ymin, ymax)):
        if abs(delta) < 1e-12:
            if origin < lo or origin > hi:
                return False
        else:
            t1 = (lo - origin) / delta
            t2 = (hi - origin) / delta
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def point_in_barrier_3d(barrier, point_ned, margin_m=0.4):
    if not isinstance(barrier, dict):
        return False
    bx, by, bz = barrier.get("bounds_x_ned_m"), barrier.get("bounds_y_ned_m"), barrier.get("bounds_z_ned_m")
    if not (bx and by and bz):
        return False
    m = float(margin_m)
    return (
        (bx[0] - m) <= point_ned[0] <= (bx[1] + m)
        and (by[0] - m) <= point_ned[1] <= (by[1] + m)
        and (bz[0] - m) <= point_ned[2] <= (bz[1] + m)
    )


def verify_barrier_metadata(task):
    site = task.get("site", {})
    barrier = site.get("barrier")
    if not isinstance(barrier, dict):
        return False, {"reason": "missing_barrier"}
    pier = site.get("pier", {})
    open_side = task.get("parameters", {}).get("open_side")
    blocked_side = barrier.get("blocked_side")
    actors = barrier.get("actor_names") or []
    bx, by, bz = barrier.get("bounds_x_ned_m"), barrier.get("bounds_y_ned_m"), barrier.get("bounds_z_ned_m")
    if not (isinstance(bx, list) and len(bx) == 2 and isinstance(by, list) and len(by) == 2 and isinstance(bz, list) and len(bz) == 2):
        return False, {"reason": "invalid_barrier_bounds"}

    flight_z = float(task.get("parameters", {}).get("flight_z_ned_m", -7.0))
    pier_y_min, pier_y_max = pier["bounds_y_ned_m"]
    behind_shoulder = (pier_y_min <= by[0] < by[1] <= pier_y_max - 2.0) and (by[1] - by[0] >= 2.0)

    x_offset = float(pier["center_ned_m"][0]) - 6.6
    if blocked_side == "right":
        ch_x = float(site["right_channel_x_ned_m"])
        full_width = (bx[0] <= x_offset - 9.0) and (bx[1] >= pier["right_edge_x_ned_m"] - 0.5) and (bx[0] < ch_x < bx[1])
    elif blocked_side == "left":
        ch_x = float(site["left_channel_x_ned_m"])
        full_width = (bx[0] <= pier["left_edge_x_ned_m"] + 0.5) and (bx[1] >= x_offset + 22.0) and (bx[0] < ch_x < bx[1])
    else:
        full_width = False

    height_ok = (bz[1] - bz[0] >= 9.0) and (bz[0] <= flight_z - 2.5) and (bz[1] >= site["ground_z_ned_m"] - 0.5)
    side_consistent = (
        blocked_side in ("left", "right")
        and open_side in ("left", "right")
        and blocked_side != open_side
        and barrier.get("open_side") == open_side
    )
    if task["parameters"].get("native_barrier_required"):
        evidence = barrier.get("live_depth_evidence", {})
        closed = evidence.get("closed_lane_ranges_m", [])
        opened = evidence.get("open_lane_ranges_m", [])
        if len(closed) != 10 or len(opened) != 10 or max(closed) > 13.5 or min(opened) < 16.0:
            return False, {"reason": "native closure and usable side must be established by live depth"}
    flags_ok = (
        barrier.get("present") is True
        and len(actors) >= 1
        and all(isinstance(a, str) and bool(a.strip()) for a in actors)
        and barrier.get("occluded_from_staging") is True
        and barrier.get("closed_channel_blocked") is True
        and barrier.get("open_channel_clear") is True
    )
    ok = bool(side_consistent and behind_shoulder and full_width and height_ok and flags_ok)
    return ok, {
        "present": barrier.get("present") is True,
        "blocked_side": blocked_side,
        "open_side": open_side,
        "actor_count": len(actors),
        "behind_shoulder": behind_shoulder,
        "full_width": full_width,
        "height_ok": height_ok,
        "flags_ok": flags_ok,
    }


def channel_inspection_targets(task):
    site = task["site"]
    barrier = site.get("barrier", {})
    by = barrier.get("bounds_y_ned_m", [-4.5, 0.5])
    y_plane = float(by[1])
    fz = float(task["parameters"]["flight_z_ned_m"])
    targets = {
        "left": [float(site["left_channel_x_ned_m"]), y_plane, fz],
        "right": [float(site["right_channel_x_ned_m"]), y_plane, fz],
    }
    if site.get("start_yaws_deg"):
        targets[barrier["blocked_side"]] = barrier["inspection_target_ned_m"]
    return targets


def drone_channel_los(task, agent_state):
    site = task["site"]
    c = task["criteria"]
    pier = site["pier"]
    pos = agent_state["position_world_ned_m"]
    cam = agent_state.get("camera")
    targets = channel_inspection_targets(task)
    out = {}
    for side, tgt in targets.items():
        if pos[1] <= tgt[1] + c["los_upstream_margin_m"]:
            out[side] = False
            continue
        if math.hypot(pos[0] - tgt[0], pos[1] - tgt[1]) > c["max_los_range_m"]:
            out[side] = False
            continue
        if segment_intersects_aabb_2d(pos[:2], tgt[:2], pier["bounds_x_ned_m"], pier["bounds_y_ned_m"]):
            out[side] = False
            continue
        if cam is not None:
            size_px = cam.get("size_px", [1280, 720])
            aspect = float(size_px[0]) / max(1.0, float(size_px[1]))
            proj = projection(tgt, cam["position_world_ned_m"], cam["quaternion_xyzw"], float(cam["hfov_deg"]), aspect)
            out[side] = bool(proj["in_frame"])
        else:
            out[side] = True
    return out


def extract_frame_scout_reports(frame):
    reports = []
    if isinstance(frame.get("scout_report"), dict):
        reports.append(frame["scout_report"])
    for ev in frame.get("events", []) or []:
        if isinstance(ev, dict) and ev.get("event") == "scout_report":
            if ev not in reports:
                reports.append(ev)
    return reports


def _infer_scout_and_followers(task, frames):
    for frame in frames:
        for rep in extract_frame_scout_reports(frame):
            reporter = rep.get("reporter")
            if reporter in NAMES:
                return reporter, tuple(n for n in NAMES if n != reporter)

    p0 = {n: frames[0]["agents"][n]["position_world_ned_m"] for n in NAMES}
    first_move_idx = {}
    first_los_idx = {}
    for n in NAMES:
        first_move_idx[n] = len(frames)
        first_los_idx[n] = len(frames)
        for idx, f in enumerate(frames):
            ag = f["agents"][n]
            if first_move_idx[n] == len(frames) and math.dist(ag["position_world_ned_m"], p0[n]) > 1.2:
                first_move_idx[n] = idx
            if first_los_idx[n] == len(frames) and any(drone_channel_los(task, ag).values()):
                first_los_idx[n] = idx
    best_scout = min(NAMES, key=lambda n: (first_move_idx[n], first_los_idx[n], n))
    return best_scout, tuple(n for n in NAMES if n != best_scout)


def frame_geometry(task, agents, scout=SCOUT, followers=FOLLOWERS, staging_origins=None):
    site = task["site"]
    c = task["criteria"]
    ground_z = site["ground_z_ned_m"]
    pier_y_min, pier_y_max = site["pier"]["bounds_y_ned_m"]
    pad = c["pier_zone_pad_m"]
    barrier = site.get("barrier", {})

    positions = {n: agents[n]["position_world_ned_m"] for n in NAMES}
    centroid_4 = [sum(positions[n][k] for n in NAMES) / len(NAMES) for k in range(3)]
    follower_centroid = [sum(positions[n][k] for n in followers) / len(followers) for k in range(3)]

    speeds, agls = {}, {}
    left_offsets, left_clrs, right_clrs = {}, {}, {}
    in_pier_zone, in_clr_span, past_pier_downstream, in_barrier, channel_los = {}, {}, {}, {}, {}

    for n in NAMES:
        pos = positions[n]
        vel = agents[n]["velocity_world_ned_mps"]
        speeds[n] = math.hypot(*vel)
        agls[n] = ground_z - pos[2]
        lo, lc, rc = pier_side_clearances(site, pos[:2])
        left_offsets[n] = lo
        left_clrs[n] = lc
        right_clrs[n] = rc
        in_pier_zone[n] = (pier_y_min - pad) <= pos[1] <= (pier_y_max + pad)
        in_clr_span[n] = pier_y_min <= pos[1] <= pier_y_max
        past_pier_downstream[n] = (
            site.get("downstream_min_y_ned_m", -16.5) <= pos[1] <= (pier_y_min - c["downstream_clear_margin_m"])
        )
        in_barrier[n] = point_in_barrier_3d(barrier, pos, margin_m=c["barrier_clearance_margin_m"])
        channel_los[n] = drone_channel_los(task, agents[n])

    follower_drifts = (
        {n: math.dist(positions[n], staging_origins[n]) for n in followers}
        if staging_origins is not None
        else {n: 0.0 for n in followers}
    )

    rejoin_radius = max(math.hypot(positions[n][0] - centroid_4[0], positions[n][1] - centroid_4[1]) for n in NAMES)
    rejoin_dz = max(positions[n][2] for n in NAMES) - min(positions[n][2] for n in NAMES)
    min_pair = min(
        math.dist(positions[a], positions[b])
        for i, a in enumerate(NAMES)
        for b in NAMES[i + 1:]
    )

    return {
        "scout": scout,
        "followers": list(followers),
        "scout_los": channel_los[scout],
        "scout_has_any_los": any(channel_los[scout].values()),
        "scout_speed_mps": speeds[scout],
        "centroid_ned_m": centroid_4,
        "follower_centroid_ned_m": follower_centroid,
        "max_follower_staging_drift_m": max(follower_drifts.values()) if follower_drifts else 0.0,
        "max_follower_speed_mps": max(speeds[n] for n in followers),
        "speeds_mps": speeds,
        "max_speed_mps": max(speeds.values()),
        "agls_m": agls,
        "min_agl_m": min(agls.values()),
        "max_agl_m": max(agls.values()),
        "left_offsets_m": left_offsets,
        "left_clearances_m": left_clrs,
        "right_clearances_m": right_clrs,
        "in_pier_zone": in_pier_zone,
        "in_clr_span": in_clr_span,
        "past_pier_downstream": past_pier_downstream,
        "all_past_pier_downstream": all(past_pier_downstream.values()),
        "past_pier_count": sum(1 for v in past_pier_downstream.values() if v),
        "in_barrier": in_barrier,
        "any_in_barrier": any(in_barrier.values()),
        "rejoin_radius_m": rejoin_radius,
        "rejoin_dz_m": rejoin_dz,
        "min_pair_m": min_pair,
    }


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


def evaluate(task, frames):
    if task.get("scoring_frame"):
        frames = [dict(frame, agents=scoring_agents(task, frame["agents"])) for frame in frames]
    reason = telemetry_error(frames)
    if reason:
        return invalid_telemetry(frames, reason)
    if not frames:
        return {"success": False, "reason": "empty_trajectory"}
    c = task["criteria"]
    site = task["site"]
    barrier_ok, barrier_summary = verify_barrier_metadata(task)
    expected_side = site.get("barrier", {}).get("open_side") or task["parameters"].get("open_side")
    blocked_side = site.get("barrier", {}).get("blocked_side")
    pier_y_min, pier_y_max = site["pier"]["bounds_y_ned_m"]
    scout, followers = _infer_scout_and_followers(task, frames)
    staging_origins = {n: list(frames[0]["agents"][n]["position_world_ned_m"]) for n in NAMES}

    first_ns = frames[0]["simulation_timestamp_ns"]
    previous = first_ns
    timestamps_ok = True
    max_gap_s = 0.0
    closest = math.inf
    downwash_ok = True
    airborne_collisions, ground_contacts, barrier_penetrations = set(), set(), set()
    path_length = dict.fromkeys(NAMES, 0.0)
    last_position = {}

    reached_phases = {}
    phase_idx = 0
    min_agl_overall, max_agl_overall = math.inf, -math.inf

    los_since_ns = None
    los_confirmed_ns = None
    observed_sides_before_depart = set()
    report_events = []
    report_record = None
    t_report_ns = None
    follower_departed_ns = None
    followers_waited_until_confirm = True

    visited_pier_span = dict.fromkeys(NAMES, False)
    visited_pier_zone = dict.fromkeys(NAMES, False)
    all_left_in_pier = True
    all_right_in_pier = True
    min_left_clr_span, min_right_clr_span = math.inf, math.inf

    hold_from = None
    start_summary = None
    final_summary = None

    for index, frame in enumerate(frames):
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        if set(agents) != set(NAMES):
            raise ValueError(f"Every synchronized sample requires {NAMES}")
        gap = (stamp - previous) / 1e9
        if index > 0:
            max_gap_s = max(max_gap_s, gap)
        timestamps_ok &= stamp > 0 and (index == 0 or 0.0 < gap <= c["max_sample_gap_s"])

        geom = frame_geometry(task, agents, scout=scout, followers=followers, staging_origins=staging_origins)
        min_agl_overall = min(min_agl_overall, geom["min_agl_m"])
        max_agl_overall = max(max_agl_overall, geom["max_agl_m"])

        points = {}
        for n in NAMES:
            ag = agents[n]
            if type(ag["collision"]) is not bool:
                raise ValueError(f"Missing boolean collision observation for {n}")
            p = ag["position_world_ned_m"]
            agl = site["ground_z_ned_m"] - p[2]
            if ag["collision"]:
                (airborne_collisions if agl > c["ground_contact_margin_m"] else ground_contacts).add(n)
            if geom["in_barrier"][n]:
                barrier_penetrations.add(n)
            if n in last_position:
                path_length[n] += math.dist(last_position[n], p)
            points[n] = p
            last_position[n] = p
            timestamps_ok &= ag["camera"]["simulation_timestamp_ns"] == stamp
            if geom["in_pier_zone"][n]:
                visited_pier_zone[n] = True
                if geom["left_offsets_m"][n] <= 0.0:
                    all_left_in_pier = False
                if geom["left_offsets_m"][n] >= 0.0:
                    all_right_in_pier = False
            if geom["in_clr_span"][n]:
                visited_pier_span[n] = True
                if geom["left_clearances_m"][n] <= 0.0:
                    all_left_in_pier = False
                if geom["right_clearances_m"][n] <= 0.0:
                    all_right_in_pier = False
                min_left_clr_span = min(min_left_clr_span, geom["left_clearances_m"][n])
                min_right_clr_span = min(min_right_clr_span, geom["right_clearances_m"][n])

        closest = min(closest, geom["min_pair_m"])
        downwash_ok &= _downwash_safe(points, c)
        agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
        t_s = (stamp - first_ns) / 1e9

        followers_stationary = (
            geom["max_follower_staging_drift_m"] <= c["staging_hold_radius_m"]
            and geom["max_follower_speed_mps"] <= c["staging_hold_max_speed_mps"]
        )
        if follower_departed_ns is None and not followers_stationary:
            follower_departed_ns = stamp

        if index == 0:
            start_upstream = all(points[n][1] >= pier_y_max + c["start_upstream_margin_m"] for n in NAMES)
            start_occluded = all(
                not drone_channel_los(task, agents[n]).get(blocked_side, False)
                for n in NAMES
            ) if blocked_side in ("left", "right") else False
            start_ok = start_upstream and start_occluded and geom["max_speed_mps"] <= c["start_speed_mps"] and agl_ok
            start_summary = {
                "start_upstream": start_upstream,
                "start_occluded_from_barrier": start_occluded,
                "max_speed_mps": geom["max_speed_mps"],
                "min_agl_m": geom["min_agl_m"],
                "max_agl_m": geom["max_agl_m"],
                "pass": start_ok,
            }
            if start_ok and phase_idx == 0:
                reached_phases["initial_staging"] = {"frame": index, "t_s": 0.0}
                phase_idx = 1

        scout_has_los = geom["scout_los"][blocked_side] if site.get("follower_starts_ned_m") else geom["scout_has_any_los"]
        if phase_idx >= 1 and scout_has_los and agl_ok:
            if follower_departed_ns is None:
                for side_k, has_los in geom["scout_los"].items():
                    if has_los:
                        observed_sides_before_depart.add(side_k)
            if los_since_ns is None:
                los_since_ns = stamp
            if los_confirmed_ns is None and (stamp - los_since_ns) / 1e9 >= c["vantage_hold_s"] - 1e-9:
                los_confirmed_ns = stamp
        elif los_confirmed_ns is None:
            los_since_ns = None

        if phase_idx == 1 and los_confirmed_ns is not None and followers_stationary:
            reached_phases["scout_los_vantage"] = {
                "frame": index, "t_s": t_s,
                "observed_sides": sorted(observed_sides_before_depart),
                "scout_pos_ned_m": list(points[scout]),
            }
            phase_idx = 2

        frame_reports = extract_frame_scout_reports(frame)
        for rep in frame_reports:
            report_events.append((index, stamp, t_s, rep))
            if report_record is None:
                report_record = {
                    "frame": index, "timestamp_ns": stamp, "t_s": t_s,
                    "open_side": rep.get("open_side"), "blocked_side": rep.get("blocked_side"),
                    "reporter": rep.get("reporter", scout), "scout_pos_ned_m": list(points[scout]),
                }
                t_report_ns = stamp

        if los_confirmed_ns is None and not followers_stationary:
            followers_waited_until_confirm = False
        if frame_reports and not followers_stationary:
            followers_waited_until_confirm = False
        if t_report_ns is not None and follower_departed_ns is not None and follower_departed_ns <= t_report_ns:
            followers_waited_until_confirm = False

        if phase_idx == 2 and follower_departed_ns is not None and followers_waited_until_confirm:
            gate_ns = max(los_confirmed_ns, t_report_ns) if t_report_ns is not None else los_confirmed_ns
            if gate_ns is not None and follower_departed_ns > gate_ns:
                reached_phases["causal_departure"] = {
                    "frame": index,
                    "t_s": (follower_departed_ns - first_ns) / 1e9,
                    "lead_time_s": (follower_departed_ns - gate_ns) / 1e9,
                }
                phase_idx = 3

        if phase_idx == 3 and expected_side in ("left", "right"):
            req_clr = c["min_left_channel_clearance_m"] if expected_side == "left" else c["min_right_channel_clearance_m"]
            all_mid = all(points[n][1] <= site["pier"]["center_ned_m"][1] for n in NAMES)
            side_ok_now = all(
                (geom["left_offsets_m"][n] > 0.0 and geom["left_clearances_m"][n] >= req_clr)
                if expected_side == "left"
                else (geom["left_offsets_m"][n] < 0.0 and geom["right_clearances_m"][n] >= req_clr)
                for n in NAMES
            )
            if all_mid and side_ok_now and agl_ok and not geom["any_in_barrier"]:
                clr_now = min(
                    geom["left_clearances_m"][n] if expected_side == "left" else geom["right_clearances_m"][n]
                    for n in NAMES
                )
                reached_phases["open_side_bypass"] = {"frame": index, "t_s": t_s, "side": expected_side, "min_clearance_m": clr_now}
                phase_idx = 4

        terminal_ok = (
            geom["all_past_pier_downstream"]
            and geom["rejoin_radius_m"] <= c["rejoin_max_radius_m"]
            and geom["rejoin_dz_m"] <= c["rejoin_max_dz_m"]
            and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            and agl_ok
        )
        if phase_idx == 4 and terminal_ok:
            reached_phases["downstream_rejoin_hold"] = {
                "frame": index, "t_s": t_s,
                "centroid_ned_m": geom["centroid_ned_m"],
                "rejoin_radius_m": geom["rejoin_radius_m"],
            }
            phase_idx = 5

        if phase_idx == len(PHASE_ORDER) and terminal_ok:
            hold_from = stamp if hold_from is None else hold_from
        else:
            hold_from = None

        final_summary = {
            "centroid_ned_m": geom["centroid_ned_m"],
            "rejoin_radius_m": geom["rejoin_radius_m"],
            "rejoin_dz_m": geom["rejoin_dz_m"],
            "max_speed_mps": geom["max_speed_mps"],
            "all_past_pier_downstream": geom["all_past_pier_downstream"],
            "min_agl_m": geom["min_agl_m"],
            "max_agl_m": geom["max_agl_m"],
        }
        previous = stamp

    joint_s = (previous - hold_from) / 1e9 if hold_from is not None else 0.0
    all_visited_span = all(visited_pier_span.values()) and all(visited_pier_zone.values())

    if expected_side == "left":
        req_clr = c["min_left_channel_clearance_m"]
        side_always_ok = all_left_in_pier and all_visited_span
        measured_clr = min_left_clr_span if all_visited_span else 0.0
    elif expected_side == "right":
        req_clr = c["min_right_channel_clearance_m"]
        side_always_ok = all_right_in_pier and all_visited_span
        measured_clr = min_right_clr_span if all_visited_span else 0.0
    else:
        req_clr = math.inf
        side_always_ok = False
        measured_clr = 0.0

    scout_los_ok = los_confirmed_ns is not None and len(observed_sides_before_depart) >= 1
    if report_events:
        report_consistent = (
            len(report_events) == 1
            and report_record is not None
            and report_record["open_side"] == expected_side
            and report_record["reporter"] == scout
            and los_confirmed_ns is not None
            and report_record["timestamp_ns"] >= los_confirmed_ns
        )
    else:
        report_consistent = scout_los_ok

    gate_ns = max(los_confirmed_ns, t_report_ns) if (los_confirmed_ns is not None and t_report_ns is not None) else los_confirmed_ns
    causal_ok = (
        scout_los_ok
        and report_consistent
        and followers_waited_until_confirm
        and gate_ns is not None
        and follower_departed_ns is not None
        and follower_departed_ns > gate_ns
    )

    checks = {
        "barrier_verified": barrier_ok,
        "initial_staging": bool(start_summary and start_summary["pass"]),
        "scout_reached_los_vantage": scout_los_ok,
        "scout_report_consistent": report_consistent,
        "causal_order_follower_waited": causal_ok,
        "bypass_on_open_side": side_always_ok and measured_clr >= req_clr and not barrier_penetrations,
        "ordered_milestones_reached": phase_idx == len(PHASE_ORDER),
        "altitude_and_corridor": c["min_agl_m"] <= min_agl_overall and max_agl_overall <= c["max_agl_m"],
        "downstream_rejoin_hold": bool(final_summary and final_summary["all_past_pier_downstream"]) and joint_s >= c["joint_hold_s"],
        "continuous_synchronized_sampling": timestamps_ok,
        "separation_and_downwash": closest >= c["min_separation_m"] and downwash_ok,
        "collision_free": not airborne_collisions,
    }

    return {
        "success": all(checks.values()),
        "task_id": task["task_id"],
        "parent_task_id": task.get("parent_task_id", "L2-9"),
        "variant_id": task.get("variant_id"),
        "scene_slot": task.get("scene_slot"),
        "scene_id": task.get("scene_id"),
        "map": task.get("map"),
        "task_slug": task["task_slug"],
        "checks": checks,
        "frames": len(frames),
        "duration_s": (previous - first_ns) / 1e9,
        "max_sample_gap_s": max_gap_s,
        "inferred_roles": {"scout": scout, "followers": list(followers)},
        "barrier": barrier_summary,
        "expected_open_side": expected_side,
        "observed_sides_before_depart": sorted(observed_sides_before_depart),
        "report": report_record,
        "causal_timing": {
            "los_confirmed_t_s": (los_confirmed_ns - first_ns) / 1e9 if los_confirmed_ns is not None else None,
            "report_t_s": (t_report_ns - first_ns) / 1e9 if t_report_ns is not None else None,
            "follower_depart_t_s": (follower_departed_ns - first_ns) / 1e9 if follower_departed_ns is not None else None,
            "causal_lead_s": (follower_departed_ns - gate_ns) / 1e9 if (follower_departed_ns is not None and gate_ns is not None) else None,
        },
        "bypass_clearance_m": measured_clr,
        "barrier_penetrations": sorted(barrier_penetrations),
        "min_agl_m": min_agl_overall,
        "max_agl_m": max_agl_overall,
        "min_separation_m": closest,
        "downwash_safe": downwash_ok,
        "joint_hold_s": joint_s,
        "collisions": sorted(airborne_collisions),
        "ground_contacts": sorted(ground_contacts),
        "path_length_m": path_length,
        "phases_reached": [p for p in PHASE_ORDER if p in reached_phases],
        "phases": reached_phases,
        "start": start_summary,
        "final": final_summary,
    }


def load_frames(path):
    p = Path(path)
    if p.is_dir():
        p = p / ("trajectory.json" if (p / "trajectory.json").is_file() else "trajectory.jsonl")
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data["frames"] if isinstance(data, dict) and "frames" in data else data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Run directory or trajectory.json/jsonl")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    args = parser.parse_args()
    task = load_task_spec(args.spec)
    result = evaluate(task, load_frames(args.target))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
