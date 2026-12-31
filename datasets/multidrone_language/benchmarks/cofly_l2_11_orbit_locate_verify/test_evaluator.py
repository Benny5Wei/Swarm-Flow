"""Positive, role-permuted, multi-azimuth, and adversarial negative unit tests for L2-11."""
import copy
import math
import unittest

from controller import (
    HZ,
    MAX_SPEED_MPS,
    ORBIT_START_S,
    STEP,
    TOTAL_MOTION_S,
    overview_camera_spec,
    reference_pose,
)
from evaluator import (
    NAMES,
    SCOUT_NAME,
    VERIFIER_NAME,
    build_task_manifest,
    derive_verify_station,
    evaluate,
    inward_yaw_deg,
    load_spec,
    marker_visibility,
    polar_from_target,
    projection,
    ring_point_ned,
    wrap_deg,
    wrap_360,
    yaw_quat,
)


def make_frame(task, index, stamp, poses, *, speed=0.0, collision=False):
    agents = {}
    pitch = task["camera_mount"]["pitch_deg"]
    hfov = task["camera_mount"]["hfov_deg"]
    for name in NAMES:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, pitch),
                "hfov_deg": hfov,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def build_reference_trajectory(task):
    """Simulate full 20 Hz trajectory using real FOV marker observation & clearance gating."""
    c = task["criteria"]
    mg = task["marker_geometry"]
    marker_az = wrap_360(mg["azimuth_deg"])
    nominal_verify = derive_verify_station(task, mg)
    uv_margin = float(c["scout_marker_uv_margin"])

    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    max_steps = int((TOTAL_MOTION_S + 14.0) * HZ)

    frames = []
    obs_since_ns = None
    obs_streak = 0
    observed_frame = None
    prev_orbit_az = None
    post_obs_arc_deg = 0.0
    t_cleared_s = None
    joint_hold_since = None

    for i in range(max_steps):
        t = i * STEP
        stamp = zero + i * step_ns
        p1, y1 = reference_pose(task, SCOUT_NAME, t)
        p2, y2 = reference_pose(task, VERIFIER_NAME, t, marker_info=mg, t_cleared_s=t_cleared_s)
        poses = {SCOUT_NAME: (p1.tolist(), y1), VERIFIER_NAME: (p2.tolist(), y2)}
        f = make_frame(task, i, stamp, poses, speed=0.0)
        if i > 0 and t < TOTAL_MOTION_S - 1.5:
            p1n, _ = reference_pose(task, SCOUT_NAME, t + STEP)
            p2n, _ = reference_pose(task, VERIFIER_NAME, t + STEP, marker_info=mg, t_cleared_s=t_cleared_s)
            f["agents"][SCOUT_NAME]["velocity_world_ned_mps"] = [
                (p1n[j] - p1[j]) / STEP for j in range(3)
            ]
            f["agents"][VERIFIER_NAME]["velocity_world_ned_mps"] = [
                (p2n[j] - p2[j]) / STEP for j in range(3)
            ]
        frames.append(f)

        r1, az1 = polar_from_target(task["target"]["target_2d_ned_m"], p1[:2])
        in_orbit = c["orbit_r_min_m"] <= r1 <= c["orbit_r_max_m"]
        step_d_az = 0.0
        if in_orbit:
            if prev_orbit_az is not None:
                step_d_az = wrap_deg(az1 - prev_orbit_az)
            prev_orbit_az = az1
        else:
            prev_orbit_az = None

        s_vis = marker_visibility(f["agents"][SCOUT_NAME]["camera"], mg)
        if observed_frame is None and t >= ORBIT_START_S:
            sees = (
                in_orbit
                and s_vis["in_frame"]
                and uv_margin <= s_vis["u"] <= (1.0 - uv_margin)
                and uv_margin <= s_vis["v"] <= (1.0 - uv_margin)
                and s_vis["front_cos"] >= c["scout_marker_min_front_cos"]
                and s_vis["dist_m"] <= c["scout_marker_max_dist_m"]
            )
            if sees:
                obs_since_ns = stamp if obs_since_ns is None else obs_since_ns
                obs_streak += 1
                if (stamp - obs_since_ns) / 1e9 >= c["scout_marker_min_obs_s"] - 1e-6 or obs_streak >= 3:
                    observed_frame = i
            else:
                obs_since_ns = None
                obs_streak = 0
        elif observed_frame is not None and t_cleared_s is None and i > observed_frame:
            post_obs_arc_deg += step_d_az
            orbit_dir = 1.0 if post_obs_arc_deg >= 0.0 else -1.0
            signed_past = orbit_dir * wrap_deg(az1 - marker_az)
            dist_v = math.dist(p1.tolist(), nominal_verify["world_ned_m"])
            if (
                abs(post_obs_arc_deg) >= 15.0
                and signed_past >= c["vacate_sector_deg"]
                and dist_v >= c["vacate_radius_m"]
            ):
                t_cleared_s = t

        if t_cleared_s is not None and t >= TOTAL_MOTION_S:
            v_vis = marker_visibility(f["agents"][VERIFIER_NAME]["camera"], mg)
            if v_vis["dist_m"] <= c["verify_max_dist_m"] and abs(v_vis["u"] - 0.5) <= c["verify_fov_center_u_tol"]:
                joint_hold_since = stamp if joint_hold_since is None else joint_hold_since
                if (stamp - joint_hold_since) / 1e9 >= c["joint_hold_s"] + 0.25:
                    break
            else:
                joint_hold_since = None

    return {
        "schema": "cofly-trajectory-v2",
        "scene_objects": {"red_anomaly_marker": copy.deepcopy(mg)},
        "frames": frames,
    }


def compact_fixture(
    *,
    marker_azimuth_deg=270.0,
    orbit_direction="clockwise",
    orbit_start_az_deg=175.0,
    orbit_radius_m=8.0,
    orbit_z_ned_m=-11.8,
    orbit_sweep_deg=360.0,
    verifier_move_before_obs=False,
    verifier_enter_before_clear=False,
    verifier_target_az_offset_deg=0.0,
    verifier_yaw_offset_deg=0.0,
    verifier_dist_offset_m=0.0,
    scout_look_outward=False,
    verify_hold_frames=18,
    joint_hold_frames=18,
    verify_arrival_at_end=False,
    spawn_marker=True,
):
    """Fast 10 Hz fixture covering staging -> FOV marker observation -> sector clear -> verify + orbit."""
    task = build_task_manifest(load_spec(), marker_azimuth_deg=marker_azimuth_deg)
    t2d = task["target"]["target_2d_ned_m"]
    mg = task["marker_geometry"]
    marker_az = wrap_360(mg["azimuth_deg"])
    c = task["criteria"]
    standby_pos = task["agents"][VERIFIER_NAME]["standby"]["world_ned_m"]
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz
    orbit_sign = 1.0 if orbit_direction == "clockwise" else -1.0
    uv_margin = float(c["scout_marker_uv_margin"])

    frames = []

    def append_frame(p1, p2, *, spd1=0.0, spd2=0.0, yaw1_off=0.0, yaw2_off=0.0, y2_aim_marker=False, collision=False):
        idx = len(frames)
        stamp = zero + idx * step_ns
        y1 = wrap_deg(inward_yaw_deg(t2d, p1[:2]) + yaw1_off)
        aim_xy = mg["center_world_ned_m"][:2] if y2_aim_marker else t2d
        y2 = wrap_deg(inward_yaw_deg(aim_xy, p2[:2]) + yaw2_off)
        f = make_frame(
            task,
            idx,
            stamp,
            {SCOUT_NAME: (p1, y1), VERIFIER_NAME: (p2, y2)},
            speed=max(spd1, spd2),
            collision=collision,
        )
        f["agents"][SCOUT_NAME]["velocity_world_ned_mps"] = [spd1, 0.0, 0.0]
        f["agents"][VERIFIER_NAME]["velocity_world_ned_mps"] = [spd2, 0.0, 0.0]
        frames.append(f)
        return f, idx, stamp

    # Frame 0: initial staging
    p1_stg = ring_point_ned(t2d, 11.5, orbit_start_az_deg, orbit_z_ned_m)
    append_frame(p1_stg, standby_pos, yaw1_off=180.0 if scout_look_outward else 0.0)

    # Deploy Drone1 to orbit ring
    for frac in (0.5, 1.0):
        r = 11.5 + frac * (orbit_radius_m - 11.5)
        append_frame(
            ring_point_ned(t2d, r, orbit_start_az_deg, orbit_z_ned_m),
            standby_pos,
            spd1=1.0 if frac < 1.0 else 0.0,
            yaw1_off=180.0 if scout_look_outward else 0.0,
        )

    step_deg = 10.0
    n_arc = int(round(orbit_sweep_deg / step_deg))
    obs_streak = 0
    obs_idx = None
    post_obs_arc = 0.0
    cleared_idx = None

    # Compute desired verify target (with optional offsets for adversarial negatives)
    nominal_ver = derive_verify_station(task, mg)
    if verifier_target_az_offset_deg == 0.0 and verifier_dist_offset_m == 0.0:
        verify_target = list(nominal_ver["world_ned_m"])
    else:
        r_ver = nominal_ver["radius_m"] + verifier_dist_offset_m
        az_ver = nominal_ver["azimuth_deg"] + verifier_target_az_offset_deg
        verify_target = ring_point_ned(t2d, r_ver, az_ver, orbit_z_ned_m)

    ver_progress = 0.0
    prev_az1 = orbit_start_az_deg

    for k in range(1, n_arc + 1):
        az1 = wrap_360(orbit_start_az_deg + orbit_sign * k * step_deg)
        p1 = ring_point_ned(t2d, orbit_radius_m, az1, orbit_z_ned_m)
        d_az = wrap_deg(az1 - prev_az1)
        prev_az1 = az1

        if verifier_move_before_obs and obs_idx is None and k >= 3:
            p2 = [standby_pos[j] + 0.35 * (verify_target[j] - standby_pos[j]) for j in range(3)]
            spd2 = 1.2
        elif verifier_enter_before_clear and obs_idx is not None and cleared_idx is None:
            ver_progress = min(1.0, ver_progress + 0.45)
            p2 = [standby_pos[j] + ver_progress * (verify_target[j] - standby_pos[j]) for j in range(3)]
            spd2 = 1.5
        elif cleared_idx is not None:
            step_v = 0.03 if verify_arrival_at_end else 0.25
            ver_progress = min(1.0, ver_progress + step_v)
            p2 = [standby_pos[j] + ver_progress * (verify_target[j] - standby_pos[j]) for j in range(3)]
            spd2 = 1.2 if ver_progress < 1.0 else 0.0
        else:
            p2 = standby_pos
            spd2 = 0.0

        f, idx, _ = append_frame(
            p1,
            p2,
            spd1=1.2,
            spd2=spd2,
            yaw1_off=180.0 if scout_look_outward else 0.0,
            yaw2_off=verifier_yaw_offset_deg if ver_progress > 0.9 else 0.0,
            y2_aim_marker=ver_progress > 0.0 and verifier_target_az_offset_deg == 0.0,
        )

        s_vis = marker_visibility(f["agents"][SCOUT_NAME]["camera"], mg)
        if obs_idx is None:
            sees = (
                s_vis["in_frame"]
                and uv_margin <= s_vis["u"] <= (1.0 - uv_margin)
                and uv_margin <= s_vis["v"] <= (1.0 - uv_margin)
                and s_vis["front_cos"] >= c["scout_marker_min_front_cos"]
                and s_vis["dist_m"] <= c["scout_marker_max_dist_m"]
            )
            if sees:
                obs_streak += 1
                if obs_streak >= 2:
                    obs_idx = idx
            else:
                obs_streak = 0
        elif cleared_idx is None and idx > obs_idx:
            post_obs_arc += d_az
            odir = 1.0 if post_obs_arc >= 0.0 else -1.0
            signed_past = odir * wrap_deg(az1 - marker_az)
            dist_v = math.dist(p1, nominal_ver["world_ned_m"])
            if abs(post_obs_arc) >= 15.0 and signed_past >= c["vacate_sector_deg"] and dist_v >= c["vacate_radius_m"]:
                cleared_idx = idx

    p1_end = ring_point_ned(t2d, orbit_radius_m, orbit_start_az_deg + orbit_sign * orbit_sweep_deg, orbit_z_ned_m)
    while ver_progress < 1.0 and cleared_idx is not None:
        ver_progress = min(1.0, ver_progress + 0.35)
        p2 = [standby_pos[j] + ver_progress * (verify_target[j] - standby_pos[j]) for j in range(3)]
        append_frame(
            p1_end,
            p2,
            spd1=0.0,
            spd2=1.0 if ver_progress < 1.0 else 0.0,
            yaw1_off=180.0 if scout_look_outward else 0.0,
            yaw2_off=verifier_yaw_offset_deg if ver_progress > 0.9 else 0.0,
            y2_aim_marker=verifier_target_az_offset_deg == 0.0,
        )

    n_hold = max(verify_hold_frames, joint_hold_frames)
    for _ in range(n_hold):
        p2_final = verify_target if (cleared_idx is not None or verifier_enter_before_clear) else standby_pos
        append_frame(
            p1_end,
            p2_final,
            spd1=0.0,
            spd2=0.0,
            yaw1_off=180.0 if scout_look_outward else 0.0,
            yaw2_off=verifier_yaw_offset_deg,
            y2_aim_marker=(cleared_idx is not None or verifier_enter_before_clear) and verifier_target_az_offset_deg == 0.0,
        )

    scene_objects = {"red_anomaly_marker": copy.deepcopy(mg)} if spawn_marker else {}
    return task, {"schema": "cofly-trajectory-v2", "scene_objects": scene_objects, "frames": frames}


class L211VisualRebuildTests(unittest.TestCase):
    def test_prompt_and_milestones_short_and_clean(self):
        spec = load_spec()
        prompt = spec["prompt_zh"]
        self.assertLessEqual(len(prompt), 55, f"prompt_zh too long: {len(prompt)} chars")
        for m in spec["milestones_zh"]:
            self.assertNotIn("`", m)
            self.assertNotIn("Drone", m)
            self.assertNotIn("240", m)
            self.assertNotIn("180", m)

    def test_nominal_observation_driven_passes(self):
        task, traj = compact_fixture()
        res = evaluate(task, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], task["phase_order"])
        self.assertEqual(res["inferred_roles"], {"scout": "Drone1", "verifier": "Drone2"})
        self.assertGreaterEqual(res["scout_orbit_arc_deg"], 350.0)
        self.assertGreaterEqual(res["best_verify_hold_s"], 1.5)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.5)

    def test_swapped_roles_drone2_scout_drone1_verifier_passes(self):
        task, base = compact_fixture()
        swapped = {
            **base,
            "frames": [
                {
                    **f,
                    "agents": {
                        SCOUT_NAME: copy.deepcopy(f["agents"][VERIFIER_NAME]),
                        VERIFIER_NAME: copy.deepcopy(f["agents"][SCOUT_NAME]),
                    },
                }
                for f in base["frames"]
            ],
        }
        res = evaluate(task, swapped)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"], {"scout": "Drone2", "verifier": "Drone1"})
        self.assertEqual(res["phases_reached"], task["phase_order"])

    def test_different_marker_azimuths_all_walls_pass(self):
        for az in (0.0, 90.0, 180.0, 220.0, 270.0):
            with self.subTest(marker_azimuth_deg=az):
                task, traj = compact_fixture(
                    marker_azimuth_deg=az,
                    orbit_start_az_deg=wrap_360(az - 120.0),
                )
                res = evaluate(task, traj)
                self.assertTrue(res["success"], f"az={az} failed: {res}")
                self.assertEqual(res["phases_reached"], task["phase_order"])

    def test_ccw_orbit_and_autonomous_entry_radius_altitude_pass(self):
        task, traj = compact_fixture(
            marker_azimuth_deg=90.0,
            orbit_direction="counterclockwise",
            orbit_start_az_deg=315.0,
            orbit_radius_m=7.2,
            orbit_z_ned_m=-11.4,
        )
        res = evaluate(task, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["orbit_direction_observed"], "counterclockwise")
        self.assertGreaterEqual(res["scout_orbit_arc_deg"], 350.0)

    def test_reference_trajectory_continuity_separation_and_overview(self):
        task = build_task_manifest(load_spec())
        traj = build_reference_trajectory(task)
        res = evaluate(task, traj)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["min_separation_m"], 5.0)
        self.assertAlmostEqual(res["covered_union_deg"], 360.0, places=1)

        frames = traj["frames"]
        for i in range(len(frames) - 1):
            for n in NAMES:
                v = math.dist(
                    frames[i]["agents"][n]["position_world_ned_m"],
                    frames[i + 1]["agents"][n]["position_world_ned_m"],
                ) / STEP
                self.assertLess(v, MAX_SPEED_MPS)

        cam = overview_camera_spec(task)
        for f in frames:
            for n in NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    1280.0 / 720.0,
                )
                self.assertTrue(p["in_frame"], f"{n} out of overview at t={f['t_s']}")

    def test_missing_3d_marker_fails(self):
        task, traj = compact_fixture(spawn_marker=False)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["marker_3d_grounded"])

    def test_scout_never_observes_marker_in_fov_fails(self):
        task, traj = compact_fixture(scout_look_outward=True)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["scout_observed_red_marker"])

    def test_verifier_moves_before_marker_observed_fails(self):
        task, traj = compact_fixture(verifier_move_before_obs=True)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["verifier_waited_until_observed"])
        self.assertFalse(res["checks"]["verifier_waited_until_cleared"])

    def test_verifier_enters_before_sector_cleared_fails(self):
        task, traj = compact_fixture(verifier_enter_before_clear=True)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertTrue(res["checks"]["verifier_waited_until_observed"])
        self.assertFalse(res["checks"]["verifier_waited_until_cleared"])

    def test_wrong_verifier_azimuth_fails(self):
        task, traj = compact_fixture(verifier_target_az_offset_deg=45.0)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["verifier_closeup_centered_hold"])

    def test_verifier_off_center_fov_fails(self):
        task, traj = compact_fixture(verifier_yaw_offset_deg=30.0)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["verifier_closeup_centered_hold"])

    def test_verifier_too_far_fails(self):
        task, traj = compact_fixture(verifier_dist_offset_m=3.0)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["verifier_closeup_centered_hold"])

    def test_incomplete_orbit_fails(self):
        task, traj = compact_fixture(orbit_sweep_deg=220.0)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["scout_orbit_completed"])

    def test_insufficient_verify_hold_fails(self):
        task, traj = compact_fixture(verify_hold_frames=8, joint_hold_frames=8, verify_arrival_at_end=True)
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["verifier_closeup_centered_hold"])
        self.assertFalse(res["checks"]["joint_terminal_hold"])

    def test_collision_fails(self):
        task, traj = compact_fixture()
        traj["frames"][20]["agents"][VERIFIER_NAME]["collision"] = True
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["airborne_collision_free"])
        self.assertIn(VERIFIER_NAME, res["collisions"])

    def test_spacing_breach_fails(self):
        task, traj = compact_fixture()
        p1 = copy.deepcopy(traj["frames"][20]["agents"][SCOUT_NAME]["position_world_ned_m"])
        traj["frames"][20]["agents"][VERIFIER_NAME]["position_world_ned_m"] = [p1[0] + 1.0, p1[1], p1[2]]
        res = evaluate(task, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["separation_and_downwash"])
        self.assertLess(res["min_separation_m"], 2.5)


if __name__ == "__main__":
    unittest.main()
