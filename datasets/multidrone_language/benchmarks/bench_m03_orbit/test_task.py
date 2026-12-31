"""Discriminating tests for M03 scoring, rigid formation orbit, trajectory safety, and media verification."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from flight import (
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
    DATA,
    NAMES,
    ORBIT_ALTITUDE_AGL_M,
    ORBIT_RADIUS_M,
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    make_task,
    orbit_center_ned,
    projection,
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


def compact_orbit_fixture():
    """Fast 10 Hz fixture covering initial -> entry -> 360 deg CCW orbit -> 1.2s terminal hold."""
    task = make_task()
    target_2d = task["target"]["target_2d_ned_m"]
    gz = task["site"]["ground_z_ned_m"]
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz

    waypoints = [(15.0, 0.0, 0.0), (11.0, 0.0, 1.0), (7.5, 0.0, 0.5)]
    for deg in range(15, 361, 15):
        waypoints.append((7.5, float(deg), 1.0))
    for _ in range(12):
        waypoints.append((7.5, 360.0, 0.0))

    frames = []
    for i, (r, ang, spd) in enumerate(waypoints):
        center = orbit_center_ned(target_2d, gz, r, ang)
        yaw_deg = 180.0 - ang + 180.0
        poses = {
            n: (body_slot_to_ned(center, yaw_deg, task["formation"]["slots_body_m"][n]), yaw_deg)
            for n in NAMES
        }
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return task, frames


class M03OrbitTests(unittest.TestCase):
    def test_nominal_full_orbit_passes_all_checks(self):
        task, frames = compact_orbit_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertAlmostEqual(res["cumulative_orbit_angle_deg"], 360.0, places=3)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.49)
        self.assertLessEqual(res["max_slot_error_m"], 1e-6)
        self.assertGreaterEqual(res["target_in_frame_fraction"], 0.99)

    def test_start_inside_orbit_zone_fails_initial_formation(self):
        task, frames = compact_orbit_fixture()
        frames = frames[2:]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["initial_formation"])

    def test_break_formation_into_e04_ring_fails(self):
        task, frames = compact_orbit_fixture()
        target_2d = task["target"]["target_2d_ned_m"]
        gz = task["site"]["ground_z_ned_m"]
        # Rearrange drones into an evenly spaced 120-deg ring (E04 style) during orbit -> must FAIL M03!
        for i in range(4, len(frames)):
            ang = 15.0 * (i - 2)
            for k, name in enumerate(NAMES):
                c = orbit_center_ned(target_2d, gz, ORBIT_RADIUS_M, ang + k * 120.0)
                frames[i]["agents"][name]["position_world_ned_m"] = c
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["formation_rigidity_maintained"])

    def test_slot_swap_fails(self):
        task, frames = compact_orbit_fixture()
        for f in frames[3:]:
            a = f["agents"]
            a["Drone1"], a["Drone3"] = a["Drone3"], a["Drone1"]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["formation_rigidity_maintained"])

    def test_spin_around_own_centroid_without_orbiting_target_fails(self):
        task, frames = compact_orbit_fixture()
        # Keep centroid fixed at orbit entry while spinning formation in place around own centroid.
        entry_center = task["site"]["orbit_entry_center_world_ned_m"]
        for i in range(3, len(frames)):
            yaw_deg = 15.0 * (i - 2)
            for name in NAMES:
                frames[i]["agents"][name]["position_world_ned_m"] = body_slot_to_ned(
                    entry_center, yaw_deg, task["formation"]["slots_body_m"][name]
                )
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["orbit_angle_completed"])
        self.assertLess(abs(res["cumulative_orbit_angle_deg"]), 5.0)

    def test_wrong_direction_clockwise_orbit_fails(self):
        task = make_task()
        target_2d = task["target"]["target_2d_ned_m"]
        gz = task["site"]["ground_z_ned_m"]
        zero = 1_000_000_000
        step_ns = 100_000_000
        waypoints = [(15.0, 0.0, 0.0), (11.0, 0.0, 1.0), (7.5, 0.0, 0.5)]
        for deg in range(-15, -361, -15):
            waypoints.append((7.5, float(deg), 1.0))
        for _ in range(12):
            waypoints.append((7.5, -360.0, 0.0))
        frames = []
        for i, (r, ang, spd) in enumerate(waypoints):
            center = orbit_center_ned(target_2d, gz, r, ang)
            yaw_deg = 180.0 - ang + 180.0
            poses = {
                n: (body_slot_to_ned(center, yaw_deg, task["formation"]["slots_body_m"][n]), yaw_deg)
                for n in NAMES
            }
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertLess(res["cumulative_orbit_angle_deg"], -350.0)
        self.assertFalse(res["checks"]["orbit_angle_completed"])

    def test_incomplete_orbit_270_fails(self):
        task, frames = compact_orbit_fixture()
        # Truncate before 360 deg.
        res = evaluate(task, frames[:21])
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["orbit_angle_completed"])
        self.assertFalse(res["checks"]["ordered_milestones_reached"])

    def test_radius_separation_collision_speed_and_timestamp_failures(self):
        task, base = compact_orbit_fixture()

        # Radius deviation > 0.75 m during orbit (shift radially outward by 2.0 m)
        f_rad = copy.deepcopy(base)
        t2d = task["target"]["target_2d_ned_m"]
        c_xy = [sum(f_rad[10]["agents"][n]["position_world_ned_m"][k] for n in NAMES) / 3.0 for k in (0, 1)]
        r_cur = math.hypot(c_xy[0] - t2d[0], c_xy[1] - t2d[1])
        for name in NAMES:
            f_rad[10]["agents"][name]["position_world_ned_m"][0] += 2.0 * (c_xy[0] - t2d[0]) / r_cur
            f_rad[10]["agents"][name]["position_world_ned_m"][1] += 2.0 * (c_xy[1] - t2d[1]) / r_cur
        self.assertFalse(evaluate(task, f_rad)["checks"]["orbit_radius_maintained"])

        # Separation violation
        f_sep = copy.deepcopy(base)
        f_sep[10]["agents"]["Drone1"]["position_world_ned_m"] = list(
            f_sep[10]["agents"]["Drone2"]["position_world_ned_m"]
        )
        self.assertFalse(evaluate(task, f_sep)["checks"]["separation_and_downwash"])

        # Airborne collision
        f_col = copy.deepcopy(base)
        f_col[10]["agents"]["Drone2"]["collision"] = True
        self.assertFalse(evaluate(task, f_col)["checks"]["airborne_collision_free"])

        # Excessive speed at terminal hold
        f_spd = copy.deepcopy(base)
        f_spd[-1]["agents"]["Drone3"]["velocity_world_ned_mps"] = [0.5, 0.0, 0.0]
        self.assertFalse(evaluate(task, f_spd)["checks"]["joint_terminal_hold"])

        # Timestamp gap > 0.10 s
        f_gap = copy.deepcopy(base)
        del f_gap[8]
        self.assertFalse(evaluate(task, f_gap)["checks"]["continuous_synchronized_sampling"])

        # Camera timestamp mismatch
        f_cam = copy.deepcopy(base)
        f_cam[6]["agents"]["Drone1"]["camera"]["simulation_timestamp_ns"] = 1
        self.assertFalse(evaluate(task, f_cam)["checks"]["continuous_synchronized_sampling"])

    def test_privileged_reference_trajectory_safety_and_overview_framing(self):
        task = make_task()
        cam = overview_camera_spec(task)
        frames = build_reference_trajectory(task)
        min_sep = math.inf
        max_spd = 0.0
        min_u, max_u = 1.0, 0.0
        min_v, max_v = 1.0, 0.0

        for i, frame in enumerate(frames):
            t = i * STEP
            pos = {n: frame["agents"][n]["position_world_ned_m"] for n in NAMES}
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            for a_i, a in enumerate(NAMES):
                max_spd = max(max_spd, math.dist(pos[a], nxt[a]) / STEP)
                p = projection(pos[a], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16 / 9)
                self.assertTrue(p["in_frame"], f"{a} out of overview at t={t:.2f}s: {p}")
                min_u, max_u = min(min_u, p["u"]), max(max_u, p["u"])
                min_v, max_v = min(min_v, p["v"]), max(max_v, p["v"])
                for b in NAMES[a_i + 1:]:
                    min_sep = min(min_sep, math.dist(pos[a], pos[b]))

        self.assertGreaterEqual(min_sep, 2.49)
        self.assertLessEqual(max_spd, MAX_SPEED_MPS)
        self.assertGreaterEqual(min_u, 0.10)
        self.assertLessEqual(max_u, 0.90)
        self.assertGreaterEqual(min_v, 0.10)
        self.assertLessEqual(max_v, 0.90)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertGreaterEqual(res["cumulative_orbit_angle_deg"], 360.0)
        self.assertLessEqual(res["cumulative_orbit_angle_deg"], 362.5)

    def test_offline_demo_video_and_verify_pipeline(self):
        task, frames = compact_orbit_fixture()
        cam = overview_camera_spec(task)
        zero = frames[0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory(prefix="m03-test-") as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", cam)
            sinks = {name: VideoSink(ep / "video" / name, *size, nominal_hz=10)
                     for name, size in STREAM_SIZES.items()}
            try:
                reached = {}
                trail = []
                for i, frame in enumerate(frames):
                    stamp = frame["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    agents = frame["agents"]
                    trail.append([sum(agents[n]["position_world_ned_m"][k] for n in NAMES) / 3.0 for k in (0, 1)])
                    ang = max(0.0, (i - 2) * 15.0) if i >= 2 else 0.0
                    ang = min(360.0, ang)
                    if i == 0:
                        reached["initial_formation"] = {"t_s": t}
                    if i == 2:
                        reached["approach_orbit_entry"] = {"t_s": t}
                    if i == 8:
                        reached["orbit_90deg"] = {"t_s": t}
                    if i == 14:
                        reached["orbit_180deg"] = {"t_s": t}
                    if i == 20:
                        reached["orbit_270deg"] = {"t_s": t}
                    if i >= 26 and "orbit_360deg_hold" not in reached:
                        reached["orbit_360deg_hold"] = {"t_s": t}
                    hold_s = max(0.0, t - reached["orbit_360deg_hold"]["t_s"]) if "orbit_360deg_hold" in reached else 0.0
                    imgs = {
                        "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                        "Drone2": np.full((720, 1280, 3), [35, 90, 65], np.uint8),
                        "Drone3": np.full((720, 1280, 3), [95, 70, 35], np.uint8),
                        "overview": np.full((720, 1280, 3), [45, 55, 65], np.uint8),
                    }
                    imgs["demo"] = demo_view(
                        imgs, task, agents, t, reached,
                        cum_orbit_deg=ang, hold_s=hold_s, trail_xy=trail,
                    )
                    for name, img in imgs.items():
                        sinks[name].add(img.tobytes(), stamp, zero, raw_rgb=True)
            finally:
                for sink in sinks.values():
                    sink.close()
            (ep / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(f, allow_nan=False, separators=(",", ":")) for f in frames) + "\n",
                encoding="utf-8",
            )
            result = evaluate(task, frames)
            write_json(ep / "success.json", result)
            self.assertTrue(result["success"], result)
            report = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(report["success"])
            self.assertEqual(report["decoded_streams"], 5)
            self.assertTrue((ep / "start_finish.jpg").is_file())
            self.assertTrue((ep / "trajectory.jpg").is_file())
            scripts_dir = str(DATA / "skills/multidrone-benchmark/scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from verify_media import verify_media
            media = verify_media(ep, ["overview", "demo"])
            self.assertTrue(media["media_verified"])
            self.assertEqual(media["observations"], len(frames))


if __name__ == "__main__":
    unittest.main()
