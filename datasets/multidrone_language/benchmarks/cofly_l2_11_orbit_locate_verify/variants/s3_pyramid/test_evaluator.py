"""Unit tests for CoFly-S L2-11 S3 (Pyramid West Obelisk): role permutation, multi-wall, negatives, and video."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from controller import (
    HZ,
    MAX_SPEED_MPS,
    ORBIT_START_S,
    STEP,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    demo_view,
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
    frame_geometry,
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
    pitch = task["camera"]["mount_pitch_deg"]
    hfov = task["camera"]["hfov_deg"]
    for name in NAMES:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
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
    c = task["criteria"]
    mg = task["marker_geometry"]
    marker_az = wrap_360(mg["azimuth_deg"])
    nominal_verify = derive_verify_station(task, mg)
    uv_margin = float(c["scout_marker_uv_margin"])

    zero = 1_000_000_000_000
    step_ns = round(1e9 / HZ)
    max_steps = int((TOTAL_MOTION_S + 8.0) * HZ)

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
        f = make_frame(task, i, stamp, {SCOUT_NAME: (p1.tolist(), y1), VERIFIER_NAME: (p2.tolist(), y2)}, speed=0.0)
        if i > 0 and t < TOTAL_MOTION_S - 1.5:
            p1n, _ = reference_pose(task, SCOUT_NAME, t + STEP)
            p2n, _ = reference_pose(task, VERIFIER_NAME, t + STEP, marker_info=mg, t_cleared_s=t_cleared_s)
            f["agents"][SCOUT_NAME]["velocity_world_ned_mps"] = [(p1n[j] - p1[j]) / STEP for j in range(3)]
            f["agents"][VERIFIER_NAME]["velocity_world_ned_mps"] = [(p2n[j] - p2[j]) / STEP for j in range(3)]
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
                if (stamp - obs_since_ns) / 1e9 >= c["scout_marker_min_obs_s"] - 1e-6 or obs_streak >= 2:
                    observed_frame = i
            else:
                obs_since_ns = None
                obs_streak = 0
        elif observed_frame is not None and t_cleared_s is None and i > observed_frame:
            post_obs_arc_deg += step_d_az
            orbit_dir = 1.0 if post_obs_arc_deg >= 0.0 else -1.0
            signed_past = orbit_dir * wrap_deg(az1 - marker_az)
            dist_v = math.dist(p1.tolist(), nominal_verify["world_ned_m"])
            if abs(post_obs_arc_deg) >= 15.0 and signed_past >= c["vacate_sector_deg"] and dist_v >= c["vacate_radius_m"]:
                t_cleared_s = t

        if t_cleared_s is not None and t >= TOTAL_MOTION_S:
            v_vis = marker_visibility(f["agents"][VERIFIER_NAME]["camera"], mg)
            if v_vis["dist_m"] <= c["verify_max_dist_m"] and abs(v_vis["u"] - 0.5) <= c["verify_fov_center_u_tol"]:
                joint_hold_since = stamp if joint_hold_since is None else joint_hold_since
                if (stamp - joint_hold_since) / 1e9 >= c["joint_hold_s"] + 0.3:
                    break
            else:
                joint_hold_since = None

    return {
        "schema": "cofly-trajectory-v2",
        "scene_objects": {"red_anomaly_marker": copy.deepcopy(mg)},
        "frames": frames,
    }


class L211S3Tests(unittest.TestCase):
    def test_prompt_and_schema(self):
        spec = load_spec()
        self.assertEqual(spec["parent_task_id"], "L2-11")
        self.assertEqual(spec["variant_id"], "s3_pyramid")
        self.assertEqual(spec["scene_slot"], "S3")
        self.assertEqual(spec["scene_id"], "pyramid")
        self.assertLessEqual(len(spec["prompt_zh"]), 55)
        self.assertIn("方尖碑", spec["prompt_zh"])
        for f in ("`", "Drone", "Group"):
            self.assertNotIn(f, spec["prompt_zh"])

    def test_reference_trajectory_and_role_swap(self):
        task = build_task_manifest(load_spec())
        traj = build_reference_trajectory(task)
        res = evaluate(task, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], task["phase_order"])
        self.assertGreaterEqual(res["min_separation_m"], 2.5)

        swapped = {
            **traj,
            "frames": [
                {**f, "agents": {SCOUT_NAME: copy.deepcopy(f["agents"][VERIFIER_NAME]), VERIFIER_NAME: copy.deepcopy(f["agents"][SCOUT_NAME])}}
                for f in traj["frames"]
            ],
        }
        res_sw = evaluate(task, swapped)
        self.assertTrue(res_sw["success"], res_sw)
        self.assertEqual(res_sw["inferred_roles"], {"scout": "Drone2", "verifier": "Drone1"})

    def test_missing_marker_and_premature_verifier_fail(self):
        task = build_task_manifest(load_spec())
        traj = build_reference_trajectory(task)
        no_mk = copy.deepcopy(traj)
        no_mk["scene_objects"] = {}
        self.assertFalse(evaluate(task, no_mk)["checks"]["marker_3d_grounded"])

        premature = copy.deepcopy(traj)
        for idx in range(10, 30):
            premature["frames"][idx]["agents"][VERIFIER_NAME]["position_world_ned_m"] = [37.1, -1.9, -12.0]
        res_pre = evaluate(task, premature)
        self.assertFalse(res_pre["success"])
        self.assertFalse(res_pre["checks"]["verifier_waited_until_observed"])

    def test_overview_and_video_roundtrip(self):
        task = build_task_manifest(load_spec())
        traj = build_reference_trajectory(task)
        ov = overview_camera_spec(task)
        for f in traj["frames"]:
            for n in NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    ov["position_world_ned_m"],
                    ov["quaternion_xyzw"],
                    ov["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(p["in_frame"], f"{n} out of overview at t={f['t_s']}")

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {k: np.full((720, 1280, 3), [30, 50, 70], np.uint8) for k in ("overview", *NAMES)}
            zero = traj["frames"][0]["simulation_timestamp_ns"]
            mg = task["marker_geometry"]
            for f in traj["frames"][:5]:
                geom = frame_geometry(task, f["agents"], marker_info=mg)
                bgr = demo_view(
                    imgs, task, f["agents"], f["t_s"], {}, geom=geom, marker_info=mg,
                    cum_orbit_deg=0.0, swept_intervals=[], covered_deg=0.0,
                    observed_info=None, cleared_info=None, dist_scout_to_verify=10.0,
                    verify_hold_s=0.0, joint_hold_s=0.0, trails_xy={n: [] for n in NAMES},
                )
                writer.add_bgr(bgr, f["simulation_timestamp_ns"], zero)
            writer.close()
            raw = mp4.read_bytes()
            self.assertLess(raw.find(b"moov"), raw.find(b"mdat"))
            with av.open(str(mp4)) as container:
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), 5)
                self.assertEqual((decoded[0].width, decoded[0].height), (1920, 1080))


if __name__ == "__main__":
    unittest.main()
