"""Comprehensive offline unit, kinematics, failure-mode, and synthetic media tests for CoFly-S L1-7."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flight import (
    HZ,
    STEP,
    STREAM_SIZES,
    VideoSink,
    demo_view,
    overview_camera_spec,
    reference_local,
    total_motion_s,
)
from task import (
    CAMERA_HFOV_DEG,
    CAMERA_MOUNT_PITCH_DEG,
    DROPOUT_AGENT,
    MILESTONE_ORDER,
    NAMES,
    downwash_clearance_pair,
    euler_zyx_to_quat,
    evaluate,
    local_to_ned,
    make_task,
    ned_to_local,
    projection,
    write_json,
)
from verify import verify_recording


def build_synthetic_episode(task=None, *, hz=HZ):
    task = task or make_task()
    dur = total_motion_s(task)
    steps = int(round(dur * hz))
    step_s = 1.0 / hz
    zero = 1_000_000_000
    step_ns = round(1e9 / hz)
    frames = []
    yaw = float(task["site"]["heading_deg"])
    body_q = euler_zyx_to_quat(0.0, 0.0, yaw)
    cam_q = euler_zyx_to_quat(0.0, CAMERA_MOUNT_PITCH_DEG, yaw)

    for i in range(steps):
        stamp = zero + i * step_ns
        t = i * step_s
        agents = {}
        for name in NAMES:
            loc = reference_local(task, name, t).tolist()
            nxt = reference_local(task, name, t + step_s).tolist()
            pos = local_to_ned(task["site"], loc)
            pos_nxt = local_to_ned(task["site"], nxt)
            vel = [0.0, 0.0, 0.0] if i == 0 else [(b - a) / step_s for a, b in zip(pos, pos_nxt)]
            agents[name] = {
                "position_world_ned_m": pos,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": body_q,
                "collision": False,
                "camera": {
                    "position_world_ned_m": pos,
                    "quaternion_xyzw": cam_q,
                    "hfov_deg": CAMERA_HFOV_DEG,
                    "size_px": [1280, 720],
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return task, frames


class L17Tests(unittest.TestCase):
    def test_prompt_length_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        self.assertLessEqual(len(prompt), 50)
        self.assertLessEqual(len(prompt), 45)
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3", "Drone4"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_altitude_scale_and_centroid_relative_triangle_pass(self):
        """Autonomous initial altitude (24m), diamond radius (5m), pre-fault advance (2.5m), and shifted centroid-relative symmetric triangle pass."""
        task = make_task()
        zero, step_ns = 1_000_000_000, 100_000_000
        yaw = float(task["site"]["heading_deg"])
        body_q = euler_zyx_to_quat(0.0, 0.0, yaw)
        cam_q = euler_zyx_to_quat(0.0, CAMERA_MOUNT_PITCH_DEG, yaw)
        alt_agl = 24.0
        diamond0 = {
            "Drone1": [0.0, 5.0, alt_agl],
            "Drone2": [5.0, 0.0, alt_agl],
            "Drone3": [0.0, -5.0, alt_agl],
            "Drone4": [-5.0, 0.0, alt_agl],
        }
        tri_end = {
            "Drone4": [7.5, 0.0, alt_agl],
            "Drone1": [3.0, 3.0, alt_agl],
            "Drone3": [3.0, -3.0, alt_agl],
        }
        frames = []
        # 0..4.9s: advance +2.5m
        for i in range(50):
            t = i * 0.1
            frac = min(1.0, t / 4.0)
            spd = 0.0 if (i == 0 or t >= 4.0) else 0.7
            agents = {}
            for n in NAMES:
                loc = [diamond0[n][0] + 2.5 * frac, diamond0[n][1], alt_agl]
                pos = local_to_ned(task["site"], loc)
                agents[n] = {
                    "position_world_ned_m": pos,
                    "velocity_world_ned_mps": [spd, 0.0, 0.0],
                    "quaternion_xyzw": body_q,
                    "collision": False,
                    "camera": {"position_world_ned_m": pos, "quaternion_xyzw": cam_q, "hfov_deg": CAMERA_HFOV_DEG, "size_px": [1280, 720], "simulation_timestamp_ns": zero + i * step_ns},
                }
            frames.append({"frame": i, "simulation_timestamp_ns": zero + i * step_ns, "t_s": t, "agents": agents})
        # 5.0..15.0s: Drone2 exits vertically to alt_agl-5.0m; active 3 drones form custom symmetric triangle and hold 5s
        for i in range(50, 151):
            t = i * 0.1
            frac = min(1.0, (t - 5.0) / 3.0)
            agents = {}
            for n in NAMES:
                if n == DROPOUT_AGENT:
                    loc = [diamond0[n][0] + 2.5, diamond0[n][1], alt_agl - 5.0 * frac]
                    spd = 1.5 if frac < 1.0 else 0.0
                else:
                    s_loc = [diamond0[n][0] + 2.5, diamond0[n][1], alt_agl]
                    e_loc = tri_end[n]
                    loc = [(1.0 - frac) * s_loc[k] + frac * e_loc[k] for k in range(3)]
                    spd = 1.0 if frac < 1.0 else 0.0
                pos = local_to_ned(task["site"], loc)
                agents[n] = {
                    "position_world_ned_m": pos,
                    "velocity_world_ned_mps": [spd, 0.0, 0.0],
                    "quaternion_xyzw": body_q,
                    "collision": False,
                    "camera": {"position_world_ned_m": pos, "quaternion_xyzw": cam_q, "hfov_deg": CAMERA_HFOV_DEG, "size_px": [1280, 720], "simulation_timestamp_ns": zero + i * step_ns},
                }
            frames.append({"frame": i, "simulation_timestamp_ns": zero + i * step_ns, "t_s": t, "agents": agents})
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))

    def test_coordinate_roundtrip_and_task_schema(self):
        task = make_task()
        self.assertEqual(task["id"], "L1-7")
        self.assertEqual(task["map"], "Pyramid")
        self.assertEqual(task["milestones"], list(MILESTONE_ORDER))
        for pt in ([0.0, 4.0, 28.5], [4.0, 0.0, 22.5], [6.8, 0.0, 28.5], [1.8, -3.2, 28.5]):
            rt = ned_to_local(task["site"], local_to_ned(task["site"], pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)

    def test_synthetic_episode_passes_all_checks(self):
        task, frames = build_synthetic_episode()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))
        self.assertLessEqual(res["reconfig_latency_s"], task["criteria"]["reconfig_deadline_s"])
        self.assertGreaterEqual(res["joint_hold_s"], task["criteria"]["joint_hold_s"])
        self.assertGreaterEqual(res["min_separation_m"], 3.0)
        self.assertGreaterEqual(res["min_separation_from_failed_m"], 3.0)
        self.assertGreaterEqual(res["min_downwash_margin_m"], 0.0)
        self.assertEqual(res["collisions"], [])

    def test_fault_identity_and_premature_descent(self):
        task, frames = build_synthetic_episode()
        event = {"type": "fault", "agent": DROPOUT_AGENT, "t_s": 5.0}
        episode = {"events": [event], "frames": frames}
        self.assertTrue(evaluate(task, episode)["success"])
        self.assertFalse(evaluate(task, frames)["event_grounded"])
        event["agent"] = "Drone1"
        wrong = evaluate(task, episode)
        self.assertTrue(wrong["event_grounded"])
        self.assertFalse(wrong["success"])

        event["agent"] = DROPOUT_AGENT
        for frame in frames:
            position = frame["agents"][DROPOUT_AGENT]["position_world_ned_m"]
            position[2] += 3.0 * min(1.0, max(0.0, (frame["t_s"] - 2.4) / 2.5))
        result = evaluate(task, episode)
        self.assertFalse(result["checks"]["pre_fault_diamond_maintained"])
        self.assertFalse(result["success"])

    def test_permuted_active_triangle_and_diamond_roles_pass(self):
        task, base = build_synthetic_episode()
        # 1. Permute active drones (Drone1, Drone3, Drone4) and test diamond + triangle slot swaps
        perm_active = {"Drone1": "Drone3", "Drone2": "Drone2", "Drone3": "Drone4", "Drone4": "Drone1"}
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_active[k]: v for k, v in f["agents"].items()}
        res1 = evaluate(task, permuted)
        self.assertTrue(res1["success"], res1)

        # 2. Designate a different dropout drone (Drone3) with full ID permutation
        perm_all = {"Drone1": "Drone4", "Drone2": "Drone3", "Drone3": "Drone1", "Drone4": "Drone2"}
        alt_task = copy.deepcopy(task)
        alt_task["dropout"]["agent"] = "Drone3"
        alt_frames = copy.deepcopy(base)
        for f in alt_frames:
            f["agents"] = {perm_all[k]: v for k, v in f["agents"].items()}
        res2 = evaluate(alt_task, alt_frames)
        self.assertTrue(res2["success"], res2)

    def test_kinematics_and_overview_framing(self):
        task = make_task()
        cam = overview_camera_spec()
        dur = total_motion_s(task)
        steps = int(round(dur * HZ))
        for i in range(steps):
            t = i * STEP
            pts = {}
            for n in NAMES:
                loc = reference_local(task, n, t).tolist()
                pos = local_to_ned(task["site"], loc)
                pts[n] = pos
                proj = projection(pos, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(proj["in_frame"], f"{n} out of overview frame at t={t:.2f}s: {proj}")
            for a_idx, a in enumerate(NAMES):
                for b in NAMES[a_idx + 1:]:
                    safe, d3d, _, _, _ = downwash_clearance_pair(pts[a], pts[b], task["criteria"])
                    self.assertTrue(safe, f"Downwash/sep violation {a}-{b} at t={t:.2f}s: d3d={d3d}")

    def test_failure_modes_rejected(self):
        task, base = build_synthetic_episode()

        # 1. Failed drone fails to exit active plane -> must FAIL
        f_no_exit = copy.deepcopy(base)
        for f in f_no_exit:
            if f["t_s"] >= task["dropout"]["t_drop_s"]:
                f["agents"][DROPOUT_AGENT]["position_world_ned_m"][2] = -28.5
        res1 = evaluate(task, f_no_exit)
        self.assertFalse(res1["success"])
        self.assertFalse(res1["checks"]["dropout_exited_active_plane"])

        # 2. Reconfiguration exceeds deadline -> must FAIL
        f_slow = copy.deepcopy(base)
        # Keep active drones frozen until t_drop + deadline + 1s
        t_late = task["dropout"]["t_drop_s"] + task["criteria"]["reconfig_deadline_s"] + 1.0
        for f in f_slow:
            if f["t_s"] >= task["dropout"]["t_drop_s"] and f["t_s"] < t_late:
                for n in ("Drone1", "Drone3", "Drone4"):
                    f["agents"][n]["position_world_ned_m"] = copy.deepcopy(
                        base[int(task["dropout"]["t_drop_s"] * HZ)]["agents"][n]["position_world_ned_m"]
                    )
        res2 = evaluate(task, f_slow)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["reconfig_within_deadline"])

        # 3. Inter-drone separation violation -> must FAIL
        f_sep = copy.deepcopy(base)
        f_sep[len(f_sep) // 2]["agents"]["Drone1"]["position_world_ned_m"] = list(
            f_sep[len(f_sep) // 2]["agents"]["Drone4"]["position_world_ned_m"]
        )
        res3 = evaluate(task, f_sep)
        self.assertFalse(res3["success"])
        self.assertFalse(res3["checks"]["min_separation_ok"])

        # 4. Collision -> must FAIL
        f_col = copy.deepcopy(base)
        f_col[10]["agents"]["Drone3"]["collision"] = True
        res4 = evaluate(task, f_col)
        self.assertFalse(res4["success"])
        self.assertFalse(res4["checks"]["zero_collisions"])

        # 5. Timestamp gap > max_sample_gap_s -> must FAIL
        f_gap = copy.deepcopy(base)
        del f_gap[20:23]
        res5 = evaluate(task, f_gap)
        self.assertFalse(res5["success"])
        self.assertFalse(res5["checks"]["timestamps_ok"])

        # 6. Degenerate collinear 3-drone formation instead of symmetric triangle -> must FAIL
        f_line = copy.deepcopy(base)
        for f in f_line[100:]:
            for n, fwd in (("Drone1", 0.0), ("Drone4", 4.0), ("Drone3", 8.0)):
                f["agents"][n]["position_world_ned_m"] = local_to_ned(task["site"], [fwd, 0.0, 28.5])
        res6 = evaluate(task, f_line)
        self.assertFalse(res6["success"])
        self.assertFalse(res6["checks"]["final_triangle_pass"])

    def test_offline_demo_video_and_verify_pipeline(self):
        task, frames = build_synthetic_episode()
        cam = overview_camera_spec()
        zero = frames[0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory(prefix="l1-7-test-") as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", cam)
            sinks = {
                name: VideoSink(ep / "video" / name, *size, nominal_hz=HZ)
                for name, size in STREAM_SIZES.items()
            }
            try:
                base_imgs = {
                    "Drone1": np.full((720, 1280, 3), [55, 85, 125], np.uint8),
                    "Drone2": np.full((720, 1280, 3), [125, 55, 55], np.uint8),
                    "Drone3": np.full((720, 1280, 3), [55, 115, 75], np.uint8),
                    "Drone4": np.full((720, 1280, 3), [125, 105, 45], np.uint8),
                    "overview": np.full((720, 1280, 3), [80, 75, 65], np.uint8),
                }
                reached = {}
                for f in frames:
                    stamp = f["simulation_timestamp_ns"]
                    t = f["t_s"]
                    reached["initial_diamond_formation"] = {"t_s": 0.0}
                    if t >= 4.2:
                        reached["pre_fault_diamond_cruise"] = {"t_s": 4.2}
                    if t >= 5.0:
                        reached["dropout_triggered"] = {"t_s": 5.0}
                    if t >= 10.8:
                        reached["triangle_reconfig_converged"] = {"t_s": 10.8, "reconfig_latency_s": 5.8}
                    hold_s = max(0.0, t - 10.8) if t >= 10.8 else 0.0
                    if hold_s >= 3.0:
                        reached["triangle_steady_hold"] = {"t_s": 10.8}
                    imgs = dict(base_imgs)
                    imgs["demo"] = demo_view(imgs, task, f["agents"], t, reached, hold_s=hold_s)
                    for name, img in imgs.items():
                        sinks[name].add(img.tobytes(), stamp, zero)
            finally:
                for s in sinks.values():
                    s.close()

            with (ep / "trajectory.jsonl").open("w", encoding="utf-8") as out:
                for f in frames:
                    out.write(__import__("json").dumps(f) + "\n")
            write_json(ep / "success.json", evaluate(task, frames))
            ver = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(ver["success"])
            self.assertEqual(ver["decoded_streams"], 6)
            self.assertTrue((ep / "trajectory.jpg").is_file())
            self.assertTrue((ep / "start_finish.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
