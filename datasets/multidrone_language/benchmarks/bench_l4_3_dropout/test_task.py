"""Comprehensive offline unit, counterfactual A/B pair, downwash, and synthetic media tests for L4-3."""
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
    agent_status,
    demo_view,
    desired_yaw_deg,
    overview_camera_spec,
    reference,
    total_motion_s,
)
from runtime import VideoSink
from task import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    DATA,
    MILESTONES_BY_BRANCH,
    NAMES,
    PRIMARY_ROLES,
    downwash_clearance_pair,
    evaluate,
    local_to_ned,
    make_task,
    ned_to_local,
    projection,
    score_pair,
    write_json,
)
from verify import verify_recording


def _cam_quat(yaw_deg, pitch_deg=CAMERA_PITCH_DEG):
    cy, sy = math.cos(math.radians(yaw_deg) / 2.0), math.sin(math.radians(yaw_deg) / 2.0)
    cp, sp = math.cos(math.radians(pitch_deg) / 2.0), math.sin(math.radians(pitch_deg) / 2.0)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def _body_quat(yaw_deg):
    cy, sy = math.cos(math.radians(yaw_deg) / 2.0), math.sin(math.radians(yaw_deg) / 2.0)
    return [0.0, 0.0, sy, cy]


def build_synthetic_episode(branch="B", *, dropout_agent="Drone1", dropout_time_s=15.0, hz=HZ):
    """Synthesize a clean observed-state trajectory following flight.reference()."""
    task = make_task(branch=branch, dropout_agent=dropout_agent, dropout_time_s=dropout_time_s)
    dur = total_motion_s(task)
    steps = int(round((dur + 0.2) * hz))
    step_s = 1.0 / hz
    zero = 1_000_000_000
    step_ns = round(1e9 / hz)
    frames = []
    frozen_pos = None
    frozen_yaw = None

    for i in range(steps):
        stamp = zero + i * step_ns
        t = (stamp - zero) / 1e9
        drop = task["dropout"]
        if drop["enabled"] and t >= drop["t_drop_s"] and frozen_pos is None:
            frozen_pos = reference(task, drop["agent"], drop["t_drop_s"]).tolist()
            frozen_yaw = desired_yaw_deg(task, drop["agent"], frozen_pos, drop["t_drop_s"] - 1e-6)

        agents = {}
        for name in NAMES:
            f_anchor = frozen_pos if name == drop.get("agent") else None
            f_yaw = frozen_yaw if name == drop.get("agent") else None
            pos = reference(task, name, t, frozen_anchor=f_anchor).tolist()
            nxt = reference(task, name, t + step_s, frozen_anchor=f_anchor).tolist()
            vel = [0.0, 0.0, 0.0] if i == 0 else [(b - a) / step_s for a, b in zip(pos, nxt)]
            yaw = desired_yaw_deg(task, name, pos, t, frozen_yaw=f_yaw)
            status, role = agent_status(task, name, t)
            hits_by_role = {
                rid: [lm["label"]] * len(lm["anchor_samples_world_ned_m"])
                for rid, lm in task["landmarks"].items()
            }
            agents[name] = {
                "position_world_ned_m": pos,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": _body_quat(yaw),
                "landed_state": 0 if i == 0 else 1,
                "collision": False,
                "status": status,
                "assigned_role": role,
                "camera": {
                    "position_world_ned_m": pos,
                    "quaternion_xyzw": _cam_quat(yaw),
                    "hfov_deg": CAMERA_HFOV_DEG,
                    "size_px": [1280, 720],
                    "hits_by_role": hits_by_role,
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return task, frames


class L43Tests(unittest.TestCase):
    def test_coordinate_roundtrip_and_counterfactual_invariant(self):
        task_a = make_task(branch="A")
        task_b = make_task(branch="B")
        self.assertEqual(task_a["instruction"], task_b["instruction"])
        self.assertEqual(task_a["agents"], task_b["agents"])
        for pt in ([0.0, -6.0, 0.0], [2.0, 0.0, 12.0], [-22.0, -11.0, 5.5], [31.5, 18.5, 4.6]):
            rt = ned_to_local(task_a["site"], local_to_ned(task_a["site"], pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)

    def test_synthetic_branch_a_and_b_and_pair_success(self):
        task_a, frames_a = build_synthetic_episode("A")
        task_b, frames_b = build_synthetic_episode("B")

        res_a = evaluate(task_a, frames_a)
        res_b = evaluate(task_b, frames_b)
        self.assertTrue(res_a["success"], res_a)
        self.assertTrue(res_b["success"], res_b)
        self.assertEqual(res_a["milestones_reached"], list(MILESTONES_BY_BRANCH["A"]))
        self.assertEqual(res_b["milestones_reached"], list(MILESTONES_BY_BRANCH["B"]))
        self.assertGreaterEqual(res_a["min_separation_m"], 2.0)
        self.assertGreaterEqual(res_b["min_separation_m"], 2.0)
        self.assertGreaterEqual(res_b["min_separation_from_failed_m"], 2.0)
        self.assertGreater(res_b["max_coverage_gap_s"], 0.0)
        self.assertLessEqual(res_b["max_coverage_gap_s"], 12.0)
        self.assertEqual(res_b["takeover_agent"], "Drone4")

        pair = score_pair(task_a, frames_a, task_b, frames_b)
        self.assertTrue(pair["pair_success"], pair)
        self.assertTrue(pair["checks"]["cross_replay_a_into_b_fails"])
        self.assertGreater(pair["metrics"]["drone4_post_drop_max_divergence_m"], 20.0)
        self.assertLess(pair["metrics"]["max_pre_drop_diff_m"], 0.01)

    def test_reference_kinematics_overview_and_camera_framing(self):
        for branch in ("A", "B"):
            task = make_task(branch=branch)
            cam = overview_camera_spec(task)
            dur = total_motion_s(task)
            steps = int(dur * HZ)
            max_spd = 0.0
            for i in range(steps):
                t = i * STEP
                for n in NAMES:
                    p = reference(task, n, t).tolist()
                    nxt = reference(task, n, t + STEP).tolist()
                    spd = math.dist(p, nxt) / STEP
                    max_spd = max(max_spd, spd)
                    proj = projection(p, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16 / 9)
                    self.assertTrue(proj["in_frame"], f"Branch {branch} {n} out of overview at t={t:.2f}s: {proj}")
            self.assertLessEqual(max_spd, MAX_SPEED_MPS + 0.5)

    def test_downwash_piecewise_proxy_and_separation(self):
        c = make_task("B")["criteria"]
        # Vertically stacked within r_dw=1.5m and h_dw=2.5m (dz=1.6m, dxy=0.5m) -> UNSAFE
        safe, d3d, dxy, dz, _ = downwash_clearance_pair([0.0, 0.0, 0.0], [0.5, 0.0, 1.6], c)
        self.assertFalse(safe)
        # Same vertical gap dz=1.6m, horizontal offset dxy=2.0m >= r_dw=1.5m -> SAFE
        safe2, _, _, _, _ = downwash_clearance_pair([0.0, 0.0, 0.0], [2.0, 0.0, 1.6], c)
        self.assertTrue(safe2)
        # Vertically stacked with dz=3.0m >= h_dw=2.5m -> SAFE
        safe3, _, _, _, _ = downwash_clearance_pair([0.0, 0.0, 0.0], [0.0, 0.0, 3.0], c)
        self.assertTrue(safe3)

    def test_failure_modes_detected(self):
        task_b, base = build_synthetic_episode("B")

        # 1. Failed drone secretly resumes moving after dropout -> must FAIL
        f_cheat = copy.deepcopy(base)
        t0 = f_cheat[0]["simulation_timestamp_ns"]
        for f in f_cheat:
            if (f["simulation_timestamp_ns"] - t0) / 1e9 > 15.0:
                f["agents"]["Drone1"]["position_world_ned_m"][0] += 3.0
                f["agents"]["Drone1"]["velocity_world_ned_mps"] = [1.0, 0.0, 0.0]
        res = evaluate(task_b, f_cheat)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["failed_drone_frozen"])

        # 2. Occluded raycast on takeover drone -> must FAIL
        f_occ = copy.deepcopy(base)
        for f in f_occ[-15:]:
            f["agents"]["Drone4"]["camera"]["hits_by_role"]["monitor_white_truck"] = ["Building"] * 5
        self.assertFalse(evaluate(task_b, f_occ)["success"])

        # 3. Airborne collision -> must FAIL; ground contact at frame 0 -> ALLOWED
        f_gnd = copy.deepcopy(base)
        f_gnd[0]["agents"]["Drone1"]["collision"] = True
        self.assertTrue(evaluate(task_b, f_gnd)["success"])
        f_air = copy.deepcopy(base)
        f_air[len(f_air) // 2]["agents"]["Drone2"]["collision"] = True
        self.assertFalse(evaluate(task_b, f_air)["success"])

        # 4. Premature pre-drop divergence (future leakage) -> pair_success must FAIL
        task_a, frames_a = build_synthetic_episode("A")
        f_leak = copy.deepcopy(base)
        for f in f_leak:
            t = (f["simulation_timestamp_ns"] - t0) / 1e9
            if 5.0 <= t < 13.0:
                f["agents"]["Drone4"]["position_world_ned_m"][0] -= 3.0
        pair = score_pair(task_a, frames_a, task_b, f_leak)
        self.assertFalse(pair["pair_success"])
        self.assertFalse(pair["checks"]["causal_pre_trigger_consistency"])

        # 5. Timestamp gap > 0.10 s -> must FAIL
        f_gap = copy.deepcopy(base)
        del f_gap[50:53]
        self.assertFalse(evaluate(task_b, f_gap)["success"])

    def test_offline_demo_video_and_verify_pipeline(self):
        # Test full 6-stream MP4 encode + decode + verify_recording + verify_media for Branch B
        task_b, frames_b = build_synthetic_episode("B")
        # Subsample every 6th frame? No, gap must be <= 0.15s; keep short valid slice:
        # Actually encoding 290 frames of 720p/1080p synthetic arrays takes ~2s! Let's run full episode or 10Hz!
        cam = overview_camera_spec(task_b)
        zero = frames_b[0]["simulation_timestamp_ns"]
        # Use every frame in a quick 40-frame? Wait: total_motion is 24.9s; encoding 300 frames is fast (~2-3s),
        # let's test the full Branch B synthetic episode end-to-end!
        with tempfile.TemporaryDirectory(prefix="l4-3-test-") as tmp:
            ep = Path(tmp) / "episode_b"
            ep.mkdir()
            write_json(ep / "task.json", task_b)
            write_json(ep / "overview-camera.json", cam)
            sinks = {
                name: VideoSink(ep / "video" / name, *size, nominal_hz=HZ)
                for name, size in STREAM_SIZES.items()
            }
            try:
                base_imgs = {
                    "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                    "Drone2": np.full((720, 1280, 3), [35, 90, 65], np.uint8),
                    "Drone3": np.full((720, 1280, 3), [95, 70, 35], np.uint8),
                    "Drone4": np.full((720, 1280, 3), [70, 45, 95], np.uint8),
                    "overview": np.full((720, 1280, 3), [45, 55, 65], np.uint8),
                }
                for i, f in enumerate(frames_b):
                    stamp = f["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    reached = {"initial_roles": {"t_s": 0.0}}
                    if t >= 12.5:
                        reached["mission_transit"] = {"t_s": 12.5}
                    if t >= 15.0:
                        reached["dropout_trigger"] = {"t_s": 15.0}
                    if t >= 23.4:
                        reached["role_takeover_converged"] = {"t_s": 23.4, "latency_s": 8.4}
                    hold_s = max(0.0, t - 23.4) if t >= 23.4 else 0.0
                    if hold_s >= 2.0:
                        reached["mission_goal_hold"] = {"t_s": 22.0}
                    imgs = dict(base_imgs)
                    imgs["demo"] = demo_view(imgs, task_b, f["agents"], t, reached, hold_s=hold_s)
                    for name, img in imgs.items():
                        sinks[name].add(img.tobytes(), stamp, zero, raw_rgb=True)
            finally:
                for s in sinks.values():
                    s.close()
            (ep / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(f, allow_nan=False, separators=(",", ":")) for f in frames_b) + "\n",
                encoding="utf-8",
            )
            res = evaluate(task_b, frames_b)
            write_json(ep / "success.json", res)
            self.assertTrue(res["success"])
            report = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(report["success"])
            self.assertEqual(report["decoded_streams"], 6)
            self.assertTrue((ep / "start_finish.jpg").is_file())
            self.assertTrue((ep / "trajectory.jpg").is_file())

            scripts_dir = str(DATA / "skills/multidrone-benchmark/scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from verify_media import verify_media
            media = verify_media(ep, ["overview", "demo"])
            self.assertTrue(media["media_verified"])
            self.assertEqual(media["observations"], len(frames_b))


if __name__ == "__main__":
    unittest.main()
