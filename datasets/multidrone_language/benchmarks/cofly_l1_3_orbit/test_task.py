"""Discriminating tests for CoFly-S L1-3 circular ring orbit scoring, planner safety, and media verification."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flight import (
    DEPLOY_END_S,
    HZ,
    MAX_SPEED_MPS,
    STEP,
    STREAM_SIZES,
    TOTAL_MOTION_S,
    demo_view,
    overview_camera_spec,
    reference_pose,
    trajectory_state_at,
)
from runtime import VideoSink
from task import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    NAMES,
    ORBIT_RADIUS_M,
    ORBIT_Z_NED_M,
    PHASE_ORDER,
    RING_START_AZ_DEG,
    evaluate,
    inward_yaw_deg,
    make_task,
    projection,
    ring_point_ned,
    write_json,
    yaw_quat,
)
from verify import verify_recording


def make_frame_from_poses(task, index, stamp, poses, *, speed=0.0, collision=False):
    agents = {}
    for name in NAMES:
        pos, yaw_deg = poses[name]
        q_body = yaw_quat(yaw_deg, 0.0)
        q_cam = yaw_quat(yaw_deg, CAMERA_PITCH_DEG)
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": q_body,
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": q_cam,
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def build_reference_trajectory(task):
    steps = int((TOTAL_MOTION_S + 0.5) * HZ) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        if i == 0 or t >= TOTAL_MOTION_S - 1.5:
            spd = 0.0
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            spd = max(math.dist(poses[n][0], nxt[n]) / STEP for n in NAMES)
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return frames


def compact_ring_orbit_fixture():
    """Fast 10 Hz fixture covering staging -> ring deployment -> 360-deg CCW ring orbit -> 1.6s hold."""
    task = make_task()
    target_2d = task["target"]["target_2d_ned_m"]
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz

    frames = []
    # Frame 0: initial staging
    poses0 = {
        n: (task["milestones"]["initial_staging"][n]["world_ned_m"],
            task["milestones"]["initial_staging"][n]["yaw_deg"])
        for n in NAMES
    }
    frames.append(make_frame_from_poses(task, 0, zero, poses0, speed=0.0))

    # Frames 1..4: smooth deployment onto R=8.0m ring
    for idx, frac in enumerate((0.4, 0.8, 1.0), start=1):
        poses = {}
        for n in NAMES:
            p_start = np.array(task["milestones"]["initial_staging"][n]["world_ned_m"])
            p_ring = np.array(task["milestones"]["ring_deployment"][n]["world_ned_m"])
            p = ((1.0 - frac) * p_start + frac * p_ring).tolist()
            if frac < 1.0 and n == "Drone3":
                # Keep Drone3 outside tower core during deployment
                p = ring_point_ned(target_2d, 8.0, -158.0 + frac * 158.0, ORBIT_Z_NED_M)
            yaw = inward_yaw_deg(target_2d, p[:2])
            poses[n] = (p, yaw)
        frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, poses, speed=1.2 if frac < 1.0 else 0.0))

    # Orbit 15 deg .. 360 deg CCW + 17 hold frames (1.6 s)
    orbit_steps = [(float(deg), 1.0) for deg in range(15, 361, 15)] + [(360.0, 0.0)] * 17
    for k, (ang, spd) in enumerate(orbit_steps, start=len(frames)):
        poses = {}
        for n in NAMES:
            az = RING_START_AZ_DEG[n] - ang
            p = ring_point_ned(target_2d, ORBIT_RADIUS_M, az, ORBIT_Z_NED_M)
            yaw = inward_yaw_deg(target_2d, p[:2])
            poses[n] = (p, yaw)
        frames.append(make_frame_from_poses(task, k, zero + k * step_ns, poses, speed=spd))
    return task, frames


class L13OrbitTests(unittest.TestCase):
    def test_prompt_length_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        self.assertLessEqual(len(prompt), 50)
        self.assertLessEqual(len(prompt), 45)
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3", "Drone4"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_radius_altitude_and_flying_ring_entry_pass(self):
        """Autonomous ring radius (9.8m), altitude (-11.8m), flying entry (1.5 m/s, no dead stop), 375 deg CCW passes."""
        task = make_task()
        target_2d = task["target"]["target_2d_ned_m"]
        zero, step_ns = 1_000_000_000, 100_000_000
        alt_r = 9.8
        alt_z = -11.8
        frames = []
        # Frame 0: clustered staging on east side at alt_z
        staging_az = {"Drone1": 10.0, "Drone2": -10.0, "Drone3": 30.0, "Drone4": -30.0}
        poses0 = {
            n: (ring_point_ned(target_2d, 13.0, az, alt_z), inward_yaw_deg(target_2d, ring_point_ned(target_2d, 13.0, az, alt_z)[:2]))
            for n, az in staging_az.items()
        }
        frames.append(make_frame_from_poses(task, 0, zero, poses0, speed=0.0))
        # Flying entry straight into 9.8m ring at 1.5 m/s with 6 deg spacing offset (no full stop!)
        entry_az = {"Drone1": 180.0, "Drone2": 94.0, "Drone3": 0.0, "Drone4": -88.0}
        orbit_steps = [(float(deg), 1.5) for deg in range(0, 376, 15)] + [(375.0, 0.0)] * 17
        for k, (ang, spd) in enumerate(orbit_steps, start=1):
            poses = {}
            for n in NAMES:
                p = ring_point_ned(target_2d, alt_r, entry_az[n] - ang, alt_z)
                poses[n] = (p, inward_yaw_deg(target_2d, p[:2]))
            frames.append(make_frame_from_poses(task, k, zero + k * step_ns, poses, speed=spd))
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_nominal_full_ring_orbit_passes(self):
        task, frames = compact_ring_orbit_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertAlmostEqual(res["min_orbit_angle_deg"], 360.0, places=3)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertLessEqual(res["max_orbit_radius_error_m"], 1e-6)
        self.assertLessEqual(res["max_angular_spacing_error_deg"], 1e-6)
        self.assertGreaterEqual(res["target_in_frame_fraction"], 0.99)

    def test_permuted_drone_roles_pass(self):
        task, base = compact_ring_orbit_fixture()
        perm_map = {"Drone1": "Drone3", "Drone2": "Drone4", "Drone3": "Drone2", "Drone4": "Drone1"}
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_reference_trajectory_continuity_separation_and_overview_bounds(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["min_separation_m"], 3.5)
        self.assertEqual(res["collisions"], [])
        self.assertLessEqual(res["max_orbit_radius_error_m"], 1e-6)
        self.assertLessEqual(res["max_angular_spacing_error_deg"], 1.0)

        # Verify planned velocities stay safely below controller cap
        for i in range(len(frames) - 1):
            for n in NAMES:
                v = math.dist(
                    frames[i]["agents"][n]["position_world_ned_m"],
                    frames[i + 1]["agents"][n]["position_world_ned_m"],
                ) / STEP
                self.assertLess(v, MAX_SPEED_MPS)

        # Verify all 4 drone trajectories stay completely inside overview camera frame
        cam = overview_camera_spec()
        for f in frames:
            for n in NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    1280 / 720,
                )
                self.assertTrue(p["in_frame"], f"{n} left overview frame at t={f['t_s']}")

    def test_missing_staging_fails(self):
        task, frames = compact_ring_orbit_fixture()
        res = evaluate(task, frames[3:])
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["initial_staging"])

    def test_uneven_angular_spacing_fails(self):
        task, frames = compact_ring_orbit_fixture()
        target_2d = task["target"]["target_2d_ned_m"]
        # Bunch Drone2 25 deg closer to Drone1 during orbit -> spacing violates 90 +/- 10 deg
        for f in frames[5:]:
            p_bad = ring_point_ned(target_2d, ORBIT_RADIUS_M, RING_START_AZ_DEG["Drone2"] + 25.0, ORBIT_Z_NED_M)
            f["agents"]["Drone2"]["position_world_ned_m"] = p_bad
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["ring_angular_spacing_maintained"])

    def test_wrong_clockwise_direction_fails(self):
        task = make_task()
        target_2d = task["target"]["target_2d_ned_m"]
        zero = 1_000_000_000
        step_ns = 100_000_000
        frames = []
        poses0 = {
            n: (task["milestones"]["initial_staging"][n]["world_ned_m"],
                task["milestones"]["initial_staging"][n]["yaw_deg"])
            for n in NAMES
        }
        frames.append(make_frame_from_poses(task, 0, zero, poses0, speed=0.0))
        for k, ang in enumerate([0.0] + [float(-deg) for deg in range(15, 361, 15)] + [-360.0] * 17, start=1):
            poses = {
                n: (ring_point_ned(target_2d, ORBIT_RADIUS_M, RING_START_AZ_DEG[n] - ang, ORBIT_Z_NED_M),
                    inward_yaw_deg(target_2d, ring_point_ned(target_2d, ORBIT_RADIUS_M, RING_START_AZ_DEG[n] - ang, ORBIT_Z_NED_M)[:2]))
                for n in NAMES
            }
            frames.append(make_frame_from_poses(task, k, zero + k * step_ns, poses, speed=0.0 if k == 1 or ang == -360.0 else 1.0))
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertLess(res["min_orbit_angle_deg"], -350.0)
        self.assertFalse(res["checks"]["orbit_angle_completed"])

    def test_incomplete_orbit_fails(self):
        task, frames = compact_ring_orbit_fixture()
        res = evaluate(task, frames[:22])
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["orbit_angle_completed"])

    def test_radius_error_collision_separation_and_view_failures(self):
        task, base = compact_ring_orbit_fixture()

        # Radius out of tolerance (> 1.0 m radial error)
        bad_r = copy.deepcopy(base)
        target_2d = task["target"]["target_2d_ned_m"]
        p1 = bad_r[12]["agents"]["Drone1"]["position_world_ned_m"]
        dx, dy = p1[0] - target_2d[0], p1[1] - target_2d[1]
        norm = math.hypot(dx, dy)
        bad_r[12]["agents"]["Drone1"]["position_world_ned_m"] = [
            p1[0] + 1.5 * dx / norm,
            p1[1] + 1.5 * dy / norm,
            p1[2],
        ]
        res_r = evaluate(task, bad_r)
        self.assertFalse(res_r["success"])
        self.assertFalse(res_r["checks"]["orbit_radius_maintained"])

        # Airborne collision
        bad_col = copy.deepcopy(base)
        bad_col[12]["agents"]["Drone4"]["collision"] = True
        res_col = evaluate(task, bad_col)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["airborne_collision_free"])

        # Downwash / separation failure
        bad_sep = copy.deepcopy(base)
        bad_sep[12]["agents"]["Drone2"]["position_world_ned_m"] = list(bad_sep[12]["agents"]["Drone1"]["position_world_ned_m"])
        res_sep = evaluate(task, bad_sep)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation_and_downwash"])

        # Outward facing (tower out of frame)
        bad_fov = copy.deepcopy(base)
        for f in bad_fov[5:]:
            for n in NAMES:
                f["agents"][n]["camera"]["quaternion_xyzw"] = yaw_quat(0.0, CAMERA_PITCH_DEG)
                f["agents"][n]["quaternion_xyzw"] = yaw_quat(
                    inward_yaw_deg(task["target"]["target_2d_ned_m"], f["agents"][n]["position_world_ned_m"][:2]) + 180.0
                )
        res_fov = evaluate(task, bad_fov)
        self.assertFalse(res_fov["success"])
        self.assertFalse(res_fov["checks"]["target_in_frame"])

    def test_demo_view_and_video_verification(self):
        task, frames = compact_ring_orbit_fixture()
        frames = frames[:6]
        # Force pass success.json for synthetic short clip verification
        synthetic_score = evaluate(task, compact_ring_orbit_fixture()[1])
        cam = overview_camera_spec()
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", cam)
            write_json(ep / "success.json", synthetic_score)
            # Only test demo_view rendering & VideoSink round-trip on full fixture
            full_task, full_frames = compact_ring_orbit_fixture()
            write_json(ep / "task.json", full_task)
            zero = full_frames[0]["simulation_timestamp_ns"]
            sinks = {n: VideoSink(ep / "video" / n, *sz, nominal_hz=10) for n, sz in STREAM_SIZES.items()}
            trails = {n: [] for n in NAMES}
            try:
                with (ep / "trajectory.jsonl").open("w", encoding="utf-8") as tf:
                    for f in full_frames:
                        tf.write(json.dumps(f) + "\n")
                        for n in NAMES:
                            trails[n].append(f["agents"][n]["position_world_ned_m"][:2])
                        imgs = {
                            "Drone1": np.full((720, 1280, 3), 60, np.uint8),
                            "Drone2": np.full((720, 1280, 3), 80, np.uint8),
                            "Drone3": np.full((720, 1280, 3), 100, np.uint8),
                            "Drone4": np.full((720, 1280, 3), 120, np.uint8),
                            "overview": np.full((720, 1280, 3), 90, np.uint8),
                        }
                        imgs["demo"] = demo_view(
                            imgs, full_task, f["agents"], f["t_s"], synthetic_score["phases"],
                            mean_orbit_deg=180.0, min_orbit_deg=180.0, hold_s=0.0, trails_xy=trails,
                        )
                        self.assertEqual(imgs["demo"].shape, (1080, 1920, 3))
                        for k, arr in imgs.items():
                            sinks[k].add(arr.tobytes(), f["simulation_timestamp_ns"], zero, raw_rgb=True)
            finally:
                for s in sinks.values():
                    s.close()
            report = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(report["success"])
            self.assertTrue((ep / "trajectory.jpg").is_file())
            self.assertTrue((ep / "start_finish.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
