"""Positive, role-permuted, multi-azimuth, and adversarial negative unit tests for CoFly-S L3-3."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import (  # noqa: E402
    HZ,
    MAX_SPEED_MPS,
    STEP,
    T_SWEEP_START,
    cv2,
    overview_camera_spec,
    reference_pose,
    render_demo_frame,
)
from evaluator import (  # noqa: E402
    NAMES,
    add_arc_interval,
    build_task_manifest,
    compute_seam_overlaps,
    derive_verify_station,
    evaluate,
    frame_geometry,
    interval_covers_arc,
    inward_yaw_deg,
    load_spec,
    marker_visibility,
    merge_circle_intervals,
    polar_from_target,
    projection,
    ring_point_ned,
    wrap_360,
    wrap_deg,
    yaw_quat,
)


def build_reference_trajectory(
    task: dict,
    *,
    pose_override_fn=None,
    collision_override_fn=None,
    spawn_marker: bool = True,
    total_s: float = 46.5,
) -> dict:
    """Build a synchronized 20 Hz trajectory purely from kinematics + real FOV marker gating (zero JSON events)."""
    c = task["criteria"]
    mg = task["marker_geometry"]
    t2d = task["target"]["target_2d_ned_m"]
    dp_cfg = task["nominal_dropout"]
    dropout_agent = dp_cfg["agent"]
    verifier_agent = dp_cfg["verifier_agent"]
    orbit_drones = [n for n in task["names"] if n != verifier_agent]
    active_orbiters = [n for n in orbit_drones if n != dropout_agent]
    marker_az = wrap_360(mg["azimuth_deg"])
    nominal_verify = derive_verify_station(task, mg)
    uv_margin = float(c["scout_marker_uv_margin"])
    r_min, r_max = float(c["orbit_r_min_m"]), float(c["orbit_r_max_m"])
    alt_min, alt_max = float(c["alt_min_ned_m"]), float(c["alt_max_ned_m"])

    n_steps = int(round(total_s / STEP)) + 1
    zero_ns = 1_000_000_000
    step_ns = round(STEP * 1e9)
    cam_cfg = task["camera_mount"]

    frames = []
    t_sweep_start_actual = None
    entry_hold_since = None
    obs_since_ns = None
    obs_streak = 0
    obs_cand = None
    observed_frame = None
    t_drop_actual = None
    dropout_az_actual = None
    dropout_exited = False
    t_cleared_actual = None
    prev_az = dict.fromkeys(orbit_drones, None)
    swept_intervals = []

    for i in range(n_steps):
        t = i * STEP
        stamp = zero_ns + i * step_ns
        agents = {}
        kw = dict(
            marker_info=mg,
            t_sweep_start_actual=t_sweep_start_actual,
            dropout_az_deg=dropout_az_actual,
            t_drop_actual=t_drop_actual,
            t_cleared_actual=t_cleared_actual,
        )

        for n in task["names"]:
            pos, yaw = reference_pose(task, n, t, **kw)
            pos_list = pos.tolist()
            if pose_override_fn is not None:
                pos_list, yaw = pose_override_fn(i, t, n, pos_list, yaw)

            if i == 0 or t >= total_s - 1.5:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _ = reference_pose(task, n, t + STEP, **kw)
                nxt_list = nxt.tolist()
                if pose_override_fn is not None:
                    nxt_list, _ = pose_override_fn(i + 1, t + STEP, n, nxt_list, yaw)
                vel = [(nxt_list[k] - pos_list[k]) / STEP for k in range(3)]

            col = bool(collision_override_fn(i, t, n)) if collision_override_fn is not None else False
            agents[n] = {
                "position_world_ned_m": pos_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": col,
                "camera": {
                    "position_world_ned_m": pos_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }

        geom = frame_geometry(task, agents, marker_info=mg)

        if t_sweep_start_actual is None and t >= 4.5:
            entry_ok = all(
                abs(geom["radii_m"][n] - float(task["parameters"]["orbit_radius_m"])) <= 0.5
                and abs(wrap_deg(geom["azimuths_deg"][n] - float(task["agents"][n]["start_az_deg"]))) <= 4.5
                and geom["speeds_mps"][n] <= 0.25
                for n in orbit_drones
            )
            if entry_ok:
                entry_hold_since = t if entry_hold_since is None else entry_hold_since
                if (t - entry_hold_since) >= 0.50:
                    t_sweep_start_actual = t
                    for n in orbit_drones:
                        prev_az[n] = geom["azimuths_deg"][n]
            else:
                entry_hold_since = None

        if t_sweep_start_actual is not None:
            for n in orbit_drones:
                if n == dropout_agent and t_drop_actual is not None:
                    continue
                on_orbit = r_min <= geom["radii_m"][n] <= r_max and alt_min <= geom["positions"][n][2] <= alt_max
                if on_orbit:
                    if prev_az[n] is not None:
                        d_az = wrap_deg(geom["azimuths_deg"][n] - prev_az[n])
                        if d_az > 0.0 and abs(d_az) <= c["max_step_az_deg"] and geom["target_in_frame"][n]:
                            add_arc_interval(swept_intervals, prev_az[n], d_az)
                    prev_az[n] = geom["azimuths_deg"][n]
                else:
                    prev_az[n] = None

        if t_sweep_start_actual is not None and observed_frame is None:
            best_obs = None
            for n in orbit_drones:
                vis = geom["marker_visibility"][n]
                if (
                    vis is not None
                    and vis["in_frame"]
                    and uv_margin <= vis["u"] <= (1.0 - uv_margin)
                    and uv_margin <= vis["v"] <= (1.0 - uv_margin)
                    and vis["front_cos"] >= c["scout_marker_min_front_cos"]
                    and vis["dist_m"] <= c["scout_marker_max_dist_m"]
                ):
                    if best_obs is None or vis["front_cos"] > best_obs[1]["front_cos"]:
                        best_obs = (n, vis)
            if best_obs is not None:
                n_obs, _ = best_obs
                if obs_cand == n_obs and obs_since_ns is not None:
                    obs_streak += 1
                else:
                    obs_cand = n_obs
                    obs_since_ns = stamp
                    obs_streak = 1
                if (stamp - obs_since_ns) / 1e9 >= c["scout_marker_min_obs_s"] - 1e-6 or obs_streak >= 3:
                    observed_frame = i
            else:
                obs_cand = None
                obs_since_ns = None
                obs_streak = 0

        if observed_frame is not None and t_drop_actual is None:
            if wrap_deg(geom["azimuths_deg"][dropout_agent] - float(dp_cfg["dropout_az_deg"])) >= -0.5:
                t_drop_actual = t
                dropout_az_actual = geom["azimuths_deg"][dropout_agent]

        if t_drop_actual is not None and not dropout_exited:
            if geom["radii_m"][dropout_agent] >= max(r_max, float(task["parameters"]["orbit_radius_m"]) + 4.0):
                dropout_exited = True

        merged_now, _, _, _ = merge_circle_intervals(swept_intervals)
        if observed_frame is not None and dropout_exited and t_cleared_actual is None:
            dp_clear = (
                math.dist(geom["positions"][dropout_agent], nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                and math.dist(geom["positions"][dropout_agent], mg["center_world_ned_m"]) >= c["vacate_radius_m"]
            )
            peers_clear = all(
                math.dist(geom["positions"][n], nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                and math.dist(geom["positions"][n], mg["center_world_ned_m"]) >= c["vacate_radius_m"]
                and abs(wrap_deg(geom["azimuths_deg"][n] - marker_az)) >= c["vacate_sector_deg"]
                for n in active_orbiters
            )
            if dp_clear and peers_clear and interval_covers_arc(merged_now, marker_az, c["vacate_sector_deg"]):
                t_cleared_actual = t

        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})

    scene_objects = {"red_anomaly_marker": copy.deepcopy(mg)} if spawn_marker else {}
    return {"schema": "cofly-trajectory-v2", "task_id": task["task_id"], "scene_objects": scene_objects, "frames": frames}


def build_autonomous_fixture(
    *,
    marker_azimuth_deg: float = 285.0,
    orbit_direction: str = "clockwise",
    orbit_radius_m: float = 16.0,
    orbit_z_ned_m: float = -9.2,
    verify_radius_m: float = 7.0,
    verify_z_ned_m: float = -7.84,
    park_radius_m: float = 27.5,
    sector_starts_deg: tuple[float, float, float] = (0.0, 120.0, 240.0),
    seam_overlap_deg: float = 8.0,
    resume_end_offset_deg: float = 2.0,
    dropout_after_marker_deg: float = 10.0,
    spawn_marker: bool = True,
    orbit_look_outward: bool = False,
    verifier_early_before_obs: bool = False,
    verifier_early_before_clear: bool = False,
    verifier_az_offset_deg: float = 0.0,
    verifier_yaw_offset_deg: float = 0.0,
    verifier_dist_offset_m: float = 0.0,
    verify_hold_frames: int = 20,
    joint_hold_frames: int = 20,
    extra_redundant_overlap_deg: float = 0.0,
    collision_at_frame: int | None = None,
    low_agl: bool = False,
) -> tuple[dict, dict]:
    """Fast 10 Hz autonomous trajectory fixture testing arbitrary radii, start azimuths, CW/CCW, and negatives."""
    task = build_task_manifest(load_spec(), marker_azimuth_deg=marker_azimuth_deg)
    t2d = task["target"]["target_2d_ned_m"]
    mg = task["marker_geometry"]
    c = task["criteria"]
    marker_az = wrap_360(mg["azimuth_deg"])
    odir = 1.0 if orbit_direction == "clockwise" else -1.0
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz
    cam_cfg = task["camera_mount"]
    uv_margin = float(c["scout_marker_uv_margin"])

    z_flight = -1.2 if low_agl else orbit_z_ned_m
    z_ver_flight = -1.2 if low_agl else verify_z_ned_m

    # Order the 3 sectors sequentially around the circle in `odir`, with D3 covering `marker_az`
    s0, s1, s2 = sector_starts_deg
    # Pick which sector covers marker_az along odir
    def fwd_dist(a, b):
        return ((b - a) % 360.0) if odir > 0 else ((a - b) % 360.0)

    ordered = sorted((s0, s1, s2), key=lambda s: fwd_dist(s, marker_az))
    # ordered[0] is the sector just before marker_az in odir -> assign to D3 (dropout)
    # ordered[1] is the sector preceding ordered[0] -> assign to D2 (resume)
    # ordered[2] is the remaining sector -> assign to D1
    s_d3 = ordered[0]
    s_d2 = ordered[1]
    s_d1 = ordered[2]
    arc_d1 = fwd_dist(s_d1, s_d2) + 2.0
    arc_d2_leg1 = fwd_dist(s_d2, s_d3) + 2.0
    arc_d3_target = fwd_dist(s_d3, marker_az) + dropout_after_marker_deg
    dropout_az = wrap_360(s_d3 + odir * arc_d3_target)

    standby_az = wrap_360(marker_az - odir * 30.0)
    standby_pos = ring_point_ned(t2d, 23.5, standby_az, z_flight)
    nominal_ver = derive_verify_station(task, mg)

    if verifier_az_offset_deg == 0.0 and verifier_dist_offset_m == 0.0:
        r_ver_tgt = verify_radius_m
        az_ver_tgt = marker_az
    else:
        r_ver_tgt = verify_radius_m + verifier_dist_offset_m
        az_ver_tgt = wrap_360(marker_az + verifier_az_offset_deg)
    verify_target = ring_point_ned(t2d, r_ver_tgt, az_ver_tgt, z_ver_flight)

    frames = []

    def append_frame(positions, *, speeds=None, yaw_offs=None, aim_marker_d4=False, col_fn=None):
        idx = len(frames)
        stamp = zero + idx * step_ns
        agents = {}
        for n in NAMES:
            pos = list(positions[n])
            spd = speeds.get(n, 0.0) if speeds else 0.0
            yoff = yaw_offs.get(n, 0.0) if yaw_offs else 0.0
            aim = mg["center_world_ned_m"][:2] if (n == "Drone4" and aim_marker_d4) else t2d
            yaw = wrap_deg(inward_yaw_deg(aim, pos[:2]) + yoff)
            agents[n] = {
                "position_world_ned_m": pos,
                "velocity_world_ned_mps": [spd, 0.0, 0.0],
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": bool(col_fn(idx, n)) if col_fn else False,
                "camera": {
                    "position_world_ned_m": pos,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": idx, "simulation_timestamp_ns": stamp, "t_s": idx * 0.1, "agents": agents})
        return frames[-1]

    col_hook = (lambda idx, n: idx == collision_at_frame and n == "Drone1") if collision_at_frame is not None else None
    yaw123_off = 180.0 if orbit_look_outward else 0.0
    yoffs = {"Drone1": yaw123_off, "Drone2": yaw123_off, "Drone3": yaw123_off, "Drone4": 0.0}

    # Staging at R=22m -> deploy to orbit_radius_m
    p1_stg = ring_point_ned(t2d, 22.0, s_d1, z_flight)
    p2_stg = ring_point_ned(t2d, 22.0, s_d2, z_flight)
    p3_stg = ring_point_ned(t2d, 22.0, s_d3, z_flight)
    append_frame({"Drone1": p1_stg, "Drone2": p2_stg, "Drone3": p3_stg, "Drone4": standby_pos}, yaw_offs=yoffs)

    for frac in (0.5, 1.0):
        r_now = 22.0 + frac * (orbit_radius_m - 22.0)
        p4_dep = verify_target if (verifier_early_before_obs and frac == 1.0) else standby_pos
        append_frame(
            {
                "Drone1": ring_point_ned(t2d, r_now, s_d1, z_flight),
                "Drone2": ring_point_ned(t2d, r_now, s_d2, z_flight),
                "Drone3": ring_point_ned(t2d, r_now, s_d3, z_flight),
                "Drone4": p4_dep,
            },
            speeds={"Drone1": 1.2 if frac < 1 else 0.0, "Drone2": 1.2 if frac < 1 else 0.0, "Drone3": 1.2 if frac < 1 else 0.0},
            yaw_offs=yoffs,
            col_fn=col_hook,
        )

    # Sweep Phase 1: all 3 orbiters sweep simultaneously up to max_deg; D3 stops at arc_d3_target & exits
    step_deg = 6.0
    n_sw1 = int(math.ceil(max(arc_d1, arc_d2_leg1, arc_d3_target) / step_deg))
    obs_streak = 0
    obs_idx = None
    d3_exited = False
    d3_r_now = orbit_radius_m
    swept = []

    for k in range(1, n_sw1 + 1):
        p_d1_prev = wrap_360(s_d1 + odir * min(arc_d1, (k - 1) * step_deg))
        p_d1_cur = wrap_360(s_d1 + odir * min(arc_d1, k * step_deg))
        p_d2_prev = wrap_360(s_d2 + odir * min(arc_d2_leg1, (k - 1) * step_deg))
        p_d2_cur = wrap_360(s_d2 + odir * min(arc_d2_leg1, k * step_deg))
        p_d3_prev = wrap_360(s_d3 + odir * min(arc_d3_target, (k - 1) * step_deg))
        p_d3_cur = wrap_360(s_d3 + odir * min(arc_d3_target, k * step_deg))

        if (k - 1) * step_deg >= arc_d3_target:
            d3_exited = True
            d3_r_now = min(park_radius_m, d3_r_now + 2.5)
        p4_now = standby_pos

        f = append_frame(
            {
                "Drone1": ring_point_ned(t2d, orbit_radius_m, p_d1_cur, z_flight),
                "Drone2": ring_point_ned(t2d, orbit_radius_m, p_d2_cur, z_flight),
                "Drone3": ring_point_ned(t2d, d3_r_now, p_d3_cur, z_flight),
                "Drone4": p4_now,
            },
            speeds={"Drone1": 1.2, "Drone2": 1.2, "Drone3": 1.2 if d3_r_now < park_radius_m else 0.0},
            yaw_offs=yoffs,
            col_fn=col_hook,
        )
        if not orbit_look_outward:
            add_arc_interval(swept, p_d1_prev, wrap_deg(p_d1_cur - p_d1_prev))
            add_arc_interval(swept, p_d2_prev, wrap_deg(p_d2_cur - p_d2_prev))
            if not d3_exited:
                add_arc_interval(swept, p_d3_prev, wrap_deg(p_d3_cur - p_d3_prev))

        if obs_idx is None:
            vis = marker_visibility(f["agents"]["Drone3"]["camera"], mg)
            if (
                vis["in_frame"]
                and uv_margin <= vis["u"] <= (1.0 - uv_margin)
                and uv_margin <= vis["v"] <= (1.0 - uv_margin)
                and vis["front_cos"] >= c["scout_marker_min_front_cos"]
                and vis["dist_m"] <= c["scout_marker_max_dist_m"]
            ):
                obs_streak += 1
                if obs_streak >= 2:
                    obs_idx = len(frames) - 1
            else:
                obs_streak = 0

    # Ensure D3 reaches park_radius_m
    p1_hold = ring_point_ned(t2d, orbit_radius_m, wrap_360(s_d1 + odir * arc_d1), z_flight)
    d2_end_leg1 = wrap_360(s_d2 + odir * arc_d2_leg1)
    while d3_r_now < park_radius_m - 1e-6:
        d3_r_now = min(park_radius_m, d3_r_now + 2.5)
        append_frame(
            {
                "Drone1": p1_hold,
                "Drone2": ring_point_ned(t2d, orbit_radius_m, d2_end_leg1, z_flight),
                "Drone3": ring_point_ned(t2d, d3_r_now, dropout_az, z_flight),
                "Drone4": standby_pos,
            },
            speeds={"Drone3": 1.2 if d3_r_now < park_radius_m else 0.0},
            yaw_offs=yoffs,
            col_fn=col_hook,
        )

    p3_park = ring_point_ned(t2d, park_radius_m, dropout_az, z_flight)

    # D2 elevated transit to breakpoint (or on-ring redundant refly if extra_redundant_overlap_deg > 0)
    bp_entry = wrap_360(dropout_az - odir * (seam_overlap_deg + extra_redundant_overlap_deg))
    if extra_redundant_overlap_deg > 0.0:
        # Stays on ring and re-flies D3's sector
        transit_arc = fwd_dist(d2_end_leg1, bp_entry)
        n_tr = max(2, int(math.ceil(transit_arc / step_deg)))
        for k in range(1, n_tr + 1):
            az_tr = wrap_360(d2_end_leg1 + odir * min(transit_arc, k * step_deg))
            append_frame(
                {
                    "Drone1": p1_hold,
                    "Drone2": ring_point_ned(t2d, orbit_radius_m, az_tr, z_flight),
                    "Drone3": p3_park,
                    "Drone4": standby_pos,
                },
                speeds={"Drone2": 1.5},
                yaw_offs=yoffs,
                col_fn=col_hook,
            )
    else:
        for k in range(1, 5):
            u = k / 4.0
            r_tr = orbit_radius_m + math.sin(math.pi * u) * 3.0
            z_tr = z_flight - math.sin(math.pi * u) * 2.0
            az_tr = wrap_360(d2_end_leg1 + odir * u * fwd_dist(d2_end_leg1, bp_entry))
            append_frame(
                {
                    "Drone1": p1_hold,
                    "Drone2": ring_point_ned(t2d, r_tr, az_tr, z_tr),
                    "Drone3": p3_park,
                    "Drone4": standby_pos,
                },
                speeds={"Drone2": 2.0},
                yaw_offs=yoffs,
                col_fn=col_hook,
            )

    # D2 resumes from bp_entry to s_d1 + odir * resume_end_offset_deg
    resume_arc = fwd_dist(bp_entry, s_d1) + resume_end_offset_deg
    n_res = max(2, int(math.ceil(resume_arc / step_deg)))
    cleared = False
    ver_prog = 0.0
    for k in range(1, n_res + 1):
        az_prev = wrap_360(bp_entry + odir * min(resume_arc, (k - 1) * step_deg))
        az_now = wrap_360(bp_entry + odir * min(resume_arc, k * step_deg))
        if not orbit_look_outward:
            add_arc_interval(swept, az_prev, wrap_deg(az_now - az_prev))
        m_sw, _, _, _ = merge_circle_intervals(swept)

        peers_ok = (
            abs(wrap_deg(az_now - marker_az)) >= c["vacate_sector_deg"]
            and math.dist(ring_point_ned(t2d, orbit_radius_m, az_now, z_flight), nominal_ver["world_ned_m"]) >= c["vacate_radius_m"]
        )
        if verifier_early_before_clear and not cleared:
            ver_prog = min(1.0, ver_prog + 0.4)
            p4_now = [standby_pos[j] + ver_prog * (verify_target[j] - standby_pos[j]) for j in range(3)]
            spd4 = 1.5
        elif cleared:
            ver_prog = min(1.0, ver_prog + 0.25)
            p4_now = [standby_pos[j] + ver_prog * (verify_target[j] - standby_pos[j]) for j in range(3)]
            spd4 = 1.2 if ver_prog < 1.0 else 0.0
        else:
            p4_now = standby_pos
            spd4 = 0.0

        append_frame(
            {
                "Drone1": p1_hold,
                "Drone2": ring_point_ned(t2d, orbit_radius_m, az_now, z_flight),
                "Drone3": p3_park,
                "Drone4": p4_now,
            },
            speeds={"Drone2": 1.2, "Drone4": spd4},
            yaw_offs={**yoffs, "Drone4": verifier_yaw_offset_deg if ver_prog > 0.9 else 0.0},
            aim_marker_d4=ver_prog > 0.0 and verifier_az_offset_deg == 0.0,
            col_fn=col_hook,
        )

        # Update cleared AFTER Drone4 holds at standby on the clearance frame
        if not cleared and interval_covers_arc(m_sw, marker_az, odir * c["vacate_sector_deg"]) and peers_ok:
            cleared = True

    p2_hold = ring_point_ned(t2d, orbit_radius_m, wrap_360(bp_entry + odir * resume_arc), z_flight)
    while ver_prog < 1.0:
        ver_prog = min(1.0, ver_prog + 0.25)
        p4_now = [standby_pos[j] + ver_prog * (verify_target[j] - standby_pos[j]) for j in range(3)]
        append_frame(
            {"Drone1": p1_hold, "Drone2": p2_hold, "Drone3": p3_park, "Drone4": p4_now},
            speeds={"Drone4": 1.2 if ver_prog < 1.0 else 0.0},
            yaw_offs={**yoffs, "Drone4": verifier_yaw_offset_deg if ver_prog > 0.9 else 0.0},
            aim_marker_d4=verifier_az_offset_deg == 0.0,
            col_fn=col_hook,
        )

    n_hold = max(verify_hold_frames, joint_hold_frames)
    for _ in range(n_hold):
        append_frame(
            {"Drone1": p1_hold, "Drone2": p2_hold, "Drone3": p3_park, "Drone4": verify_target},
            speeds={},
            yaw_offs={**yoffs, "Drone4": verifier_yaw_offset_deg},
            aim_marker_d4=verifier_az_offset_deg == 0.0,
            col_fn=col_hook,
        )

    scene_objects = {"red_anomaly_marker": copy.deepcopy(mg)} if spawn_marker else {}
    return task, {"schema": "cofly-trajectory-v2", "scene_objects": scene_objects, "frames": frames}


class L33VisualRebuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_spec()
        self.task = build_task_manifest(self.spec)

    def test_prompt_and_milestones_short_and_clean(self):
        prompt = self.spec["prompt_zh"]
        self.assertLessEqual(len(prompt), 58, f"prompt_zh too long: {len(prompt)} chars")
        for m in self.spec["milestones_zh"]:
            self.assertNotIn("`", m)
            self.assertNotIn("Drone", m)
            for forbidden in ("285", "295", "16", "12", "27.5", "120", "240"):
                self.assertNotIn(forbidden, m)

    def test_nominal_reference_observation_driven_passes_without_json_events(self):
        payload = build_reference_trajectory(self.task)
        self.assertNotIn("events", payload)
        res = evaluate(self.task, payload)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], self.task["phase_order"])
        self.assertGreaterEqual(res["covered_union_deg"], 359.5)
        self.assertLessEqual(res["uncovered_gap_deg"], 0.5)
        self.assertGreaterEqual(res["best_verify_hold_s"], 1.5)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 4.0)
        self.assertTrue(res["downwash_safe"])
        self.assertGreaterEqual(res["min_agl_m"], 2.0)

        # Verify continuity and overview framing across all frames
        frames = payload["frames"]
        for i in range(len(frames) - 1):
            for n in NAMES:
                v = math.dist(
                    frames[i]["agents"][n]["position_world_ned_m"],
                    frames[i + 1]["agents"][n]["position_world_ned_m"],
                ) / STEP
                self.assertLess(v, MAX_SPEED_MPS)

        ov = overview_camera_spec(self.task)
        mk_proj = projection(
            self.task["marker_geometry"]["center_world_ned_m"],
            ov["position_world_ned_m"],
            ov["quaternion_xyzw"],
            ov["hfov_deg"],
            16.0 / 9.0,
        )
        self.assertTrue(mk_proj["in_frame"])
        for f in frames:
            for n in NAMES:
                pr = projection(
                    f["agents"][n]["position_world_ned_m"],
                    ov["position_world_ned_m"],
                    ov["quaternion_xyzw"],
                    ov["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(pr["in_frame"], f"{n} left overview at t={f['t_s']:.2f}s")

        if cv2 is not None:
            f0 = frames[0]
            imgs = {k: np.zeros((720, 1280, 3), dtype=np.uint8) for k in (*NAMES, "overview")}
            hud = render_demo_frame(
                imgs,
                self.task,
                f0["agents"],
                0.0,
                {},
                geom=frame_geometry(self.task, f0["agents"], marker_info=self.task["marker_geometry"]),
                marker_info=self.task["marker_geometry"],
                arrived=False,
                covered_deg=0.0,
                uncovered_gap_deg=360.0,
                seam_stats=compute_seam_overlaps({"Drone1": [], "Drone2": [], "Drone3": []}),
                per_drone_intervals={"Drone1": [], "Drone2": [], "Drone3": []},
                observed_info=None,
                dropout_info=None,
                cleared_info=None,
                verify_hold_s=0.0,
                joint_hold_s=0.0,
                trails_xy={n: [] for n in NAMES},
            )
            self.assertEqual(hud.shape, (1080, 1920, 3))

    def test_permuted_drone_roles_and_swapped_resume_peer_pass(self):
        base = build_reference_trajectory(self.task)

        # Case A: Full 4-drone ID permutation
        mapping = {"Drone1": "Drone4", "Drone2": "Drone1", "Drone3": "Drone2", "Drone4": "Drone3"}
        perm = copy.deepcopy(base)
        for fr in perm["frames"]:
            fr["agents"] = {mapping[k]: v for k, v in fr["agents"].items()}
        res_a = evaluate(self.task, perm)
        self.assertTrue(res_a["success"], res_a)
        self.assertEqual(res_a["inferred_roles"]["dropout_agent"], "Drone2")
        self.assertEqual(res_a["inferred_roles"]["resume_agent"], "Drone1")
        self.assertEqual(res_a["inferred_roles"]["verifier_agent"], "Drone3")

        # Case B: Swap Drone1 and Drone2 so Drone1 resumes instead of Drone2
        swap12 = {"Drone1": "Drone2", "Drone2": "Drone1", "Drone3": "Drone3", "Drone4": "Drone4"}
        swapped = copy.deepcopy(base)
        for fr in swapped["frames"]:
            fr["agents"] = {swap12[k]: v for k, v in fr["agents"].items()}
        res_b = evaluate(self.task, swapped)
        self.assertTrue(res_b["success"], res_b)
        self.assertEqual(res_b["inferred_roles"]["dropout_agent"], "Drone3")
        self.assertEqual(res_b["inferred_roles"]["resume_agent"], "Drone1")
        self.assertEqual(res_b["inferred_roles"]["verifier_agent"], "Drone4")

    def test_different_marker_azimuths_pass(self):
        for az in (0.0, 90.0, 180.0, 285.0):
            with self.subTest(marker_azimuth_deg=az):
                task_az = build_task_manifest(self.spec, marker_azimuth_deg=az)
                payload = build_reference_trajectory(task_az)
                res = evaluate(task_az, payload)
                self.assertTrue(res["success"], f"az={az} failed: {res}")
                self.assertAlmostEqual(res["marker"]["azimuth_deg"], az, places=2)

    def test_relaxed_radii_ccw_and_asymmetric_sectors_and_wide_seam_pass(self):
        """Verify rigid 16/12/27.5m radii, 120d starts, and <=15d seam cap are truly relaxed."""
        task, traj = build_autonomous_fixture(
            marker_azimuth_deg=90.0,
            orbit_direction="counterclockwise",
            orbit_radius_m=13.5,
            orbit_z_ned_m=-8.5,
            verify_radius_m=8.5,
            verify_z_ned_m=-7.9,
            park_radius_m=24.0,
            sector_starts_deg=(15.0, 145.0, 250.0),
            seam_overlap_deg=22.0,
        )
        res = evaluate(task, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["orbit_direction_observed"], "counterclockwise")
        self.assertGreater(res["seam_overlaps"]["max_single_seam_overlap_deg"], 15.0)

    def test_negative_missing_3d_marker_fails(self):
        payload = build_reference_trajectory(self.task, spawn_marker=False)
        res = evaluate(self.task, payload)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["marker_3d_grounded"])

    def test_negative_orbiter_never_observes_marker_in_fov_fails(self):
        task, traj = build_autonomous_fixture(orbit_look_outward=True)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["orbiter_observed_red_marker"])

    def test_negative_uncovered_arc_gap_after_dropout_fails(self):
        task, traj = build_autonomous_fixture(resume_end_offset_deg=-25.0)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["full_coverage_zero_gap"])
        self.assertGreater(res["uncovered_gap_deg"], 15.0)

    def test_negative_premature_verify_before_observed_and_before_clear_fail(self):
        task_obs, traj_obs = build_autonomous_fixture(verifier_early_before_obs=True)
        res_obs = evaluate(task_obs, traj_obs)
        self.assertFalse(res_obs["success"])
        self.assertFalse(res_obs["checks"]["verifier_waited_until_observed"])
        self.assertFalse(res_obs["checks"]["verifier_waited_until_cleared"])

        task_clr, traj_clr = build_autonomous_fixture(verifier_early_before_clear=True)
        res_clr = evaluate(task_clr, traj_clr)
        self.assertFalse(res_clr["success"])
        self.assertTrue(res_clr["checks"]["verifier_waited_until_observed"])
        self.assertFalse(res_clr["checks"]["verifier_waited_until_cleared"])

    def test_negative_off_center_wrong_az_and_too_far_verify_fail(self):
        t1, tr1 = build_autonomous_fixture(verifier_yaw_offset_deg=45.0)
        r1 = evaluate(t1, tr1)
        self.assertFalse(r1["success"])
        self.assertFalse(r1["checks"]["verifier_closeup_centered_hold"])

        t2, tr2 = build_autonomous_fixture(verifier_az_offset_deg=50.0)
        r2 = evaluate(t2, tr2)
        self.assertFalse(r2["success"])
        self.assertFalse(r2["checks"]["verifier_closeup_centered_hold"])

        t3, tr3 = build_autonomous_fixture(verifier_dist_offset_m=7.5)
        r3 = evaluate(t3, tr3)
        self.assertFalse(r3["success"])
        self.assertFalse(r3["checks"]["verifier_closeup_centered_hold"])

    def test_negative_insufficient_dropout_exit_and_redundant_refly_fail(self):
        t_park, tr_park = build_autonomous_fixture(park_radius_m=19.5)
        r_park = evaluate(t_park, tr_park)
        self.assertFalse(r_park["success"])
        self.assertFalse(r_park["checks"]["dropout_safe_exit"])

        t_refly, tr_refly = build_autonomous_fixture(extra_redundant_overlap_deg=45.0)
        r_refly = evaluate(t_refly, tr_refly)
        self.assertTrue(r_refly["success"], r_refly)  # No rigid seam cap!
        self.assertGreater(r_refly["seam_overlaps"]["max_single_seam_overlap_deg"], 40.0)

    def test_negative_collision_separation_and_low_agl_fail(self):
        t_col, tr_col = build_autonomous_fixture(collision_at_frame=10)
        r_col = evaluate(t_col, tr_col)
        self.assertFalse(r_col["success"])
        self.assertFalse(r_col["checks"]["safe_agl_and_collision_free"])

        t_agl, tr_agl = build_autonomous_fixture(low_agl=True)
        r_agl = evaluate(t_agl, tr_agl)
        self.assertFalse(r_agl["success"])
        self.assertFalse(r_agl["checks"]["safe_agl_and_collision_free"])

        t2d = self.task["target"]["target_2d_ned_m"]
        p_crowd = ring_point_ned(t2d, 22.0, 240.0, -9.2)

        def crowd_d4(idx, t, name, pos, yaw):
            if name == "Drone4" and abs(t - 1.0) <= 0.2:
                return p_crowd, wrap_deg(inward_yaw_deg(t2d, p_crowd[:2]))
            return pos, yaw

        r_sep = evaluate(self.task, build_reference_trajectory(self.task, pose_override_fn=crowd_d4))
        self.assertFalse(r_sep["success"])
        self.assertFalse(r_sep["checks"]["separation_and_downwash"])


if __name__ == "__main__":
    unittest.main()
