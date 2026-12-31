"""Discriminating tests for CoFly-S L1-2 radial formation retreat scoring and media verification."""
import copy
import json
import math
from pathlib import Path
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
    CRUISE_AGL_M,
    INITIAL_RADIAL_DIST_M,
    MILESTONE_ORDER,
    NAMES,
    RETREAT_INCREMENT_M,
    body_slot_to_ned,
    evaluate,
    local_to_ned,
    make_task,
    ned_to_local,
    projection,
    radial_center_ned,
    write_json,
)
from verify import verify_recording


def _camera_quat(yaw_deg, pitch_deg=CAMERA_PITCH_DEG):
    cy, sy = math.cos(math.radians(yaw_deg) / 2.0), math.sin(math.radians(yaw_deg) / 2.0)
    cp, sp = math.cos(math.radians(pitch_deg) / 2.0), math.sin(math.radians(pitch_deg) / 2.0)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def make_frame(task, index, stamp, center_or_positions, *, yaw_deg=None, speed=0.0, collision=False):
    if yaw_deg is None:
        yaw_deg = task["site"]["heading_deg"]
    body_q = [0.0, 0.0, math.sin(math.radians(yaw_deg) / 2.0), math.cos(math.radians(yaw_deg) / 2.0)]
    cam_q = _camera_quat(yaw_deg, CAMERA_PITCH_DEG)
    agents = {}
    for name in NAMES:
        if isinstance(center_or_positions, dict):
            pos = list(center_or_positions[name])
        else:
            pos = body_slot_to_ned(center_or_positions, yaw_deg, task["formation"]["slots_body_m"][name])
        agents[name] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": body_q,
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": cam_q,
                "mount_pitch_deg": CAMERA_PITCH_DEG,
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def nominal_fixture():
    task = make_task()
    t2d = task["target"]["target_2d_ned_m"]
    u_ret = task["site"]["retreat_unit_xy"]
    gz = task["site"]["ground_z_ned_m"]

    zero = 1_000_000_000
    step_ns = 50_000_000
    frames = []
    # 0..10m initial, 17.5m halfway, 25.0m terminal + 45 hold frames (2.20s continuous)
    dists = [INITIAL_RADIAL_DIST_M, 14.0, 18.0, 22.0] + [INITIAL_RADIAL_DIST_M + RETREAT_INCREMENT_M] * 45
    for i, d in enumerate(dists):
        c = radial_center_ned(t2d, u_ret, gz, d, agl_m=CRUISE_AGL_M)
        frames.append(make_frame(task, i, zero + i * step_ns, c, speed=0.0))
    return task, frames


class CoflyL12RetreatTests(unittest.TestCase):
    def test_prompt_length_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        self.assertLessEqual(len(prompt), 50)
        self.assertLessEqual(len(prompt), 45)
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_initial_spacing_altitude_and_retreat_tolerance_pass(self):
        """Autonomous t=0 spacing (2.8m), AGL (4.8m), initial dist (12m), retreat 14.0m with 0.65m cross-track passes."""
        task = make_task()
        t2d = task["target"]["target_2d_ned_m"]
        u_ret = task["site"]["retreat_unit_xy"]
        gz = task["site"]["ground_z_ned_m"]
        yaw = task["site"]["heading_deg"]
        zero, step_ns = 1_000_000_000, 50_000_000
        custom_slots = {"Drone1": [0.0, -2.8, 0.0], "Drone2": [0.0, 0.0, 0.0], "Drone3": [0.0, 2.8, 0.0]}
        dists = [12.0, 16.0, 20.0, 24.0] + [26.0] * 45  # +14.0m retreat (within 15 +/- 2m)
        frames = []
        for i, d in enumerate(dists):
            c = radial_center_ned(t2d, u_ret, gz, d, agl_m=4.8)
            if i == 2:
                # 0.65 m lateral drift (< 1.0 m relaxed cross-track limit)
                c[0] += 0.65 * (-u_ret[1])
                c[1] += 0.65 * u_ret[0]
            pos = {n: body_slot_to_ned(c, yaw, custom_slots[n]) for n in NAMES}
            frames.append(make_frame(task, i, zero + i * step_ns, pos, speed=0.0))
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))

    def test_coordinate_roundtrips_and_nominal_pass(self):
        task, frames = nominal_fixture()
        for pt in ([0.0, 0.0, 0.0], [13.03, 13.72, 3.5], [-1.97, 15.92, 3.5]):
            rt = ned_to_local(task["site"], local_to_ned(task["site"], pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))
        self.assertAlmostEqual(res["final_retreat_increment_m"], 15.0, places=4)
        self.assertLess(res["max_cross_track_error_m"], 1e-6)
        self.assertGreaterEqual(res["max_continuous_hold_s"], 2.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.199)
        self.assertEqual(res["downwash_violations"], 0)

    def test_insufficient_or_excessive_retreat_distance_fails(self):
        task = make_task()
        t2d = task["target"]["target_2d_ned_m"]
        u_ret = task["site"]["retreat_unit_xy"]
        gz = task["site"]["ground_z_ned_m"]
        zero, step_ns = 1_000_000_000, 50_000_000

        # Retreat only +10m (to 20m instead of 25m) -> MUST fail
        short_dists = [10.0, 14.0, 18.0] + [20.0] * 45
        short_frames = [
            make_frame(task, i, zero + i * step_ns, radial_center_ned(t2d, u_ret, gz, d))
            for i, d in enumerate(short_dists)
        ]
        res_short = evaluate(task, short_frames)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["retreat_distance_increment"])

        # Overshoot +18m (to 28m instead of 25m) -> MUST fail
        long_dists = [10.0, 18.0, 25.0] + [28.0] * 45
        long_frames = [
            make_frame(task, i, zero + i * step_ns, radial_center_ned(t2d, u_ret, gz, d))
            for i, d in enumerate(long_dists)
        ]
        res_long = evaluate(task, long_frames)
        self.assertFalse(res_long["success"])
        self.assertFalse(res_long["checks"]["retreat_distance_increment"])

    def test_cross_track_deviation_off_radial_axis_fails(self):
        task, frames = nominal_fixture()
        # Shift frame 2 laterally off the radial axis by 1.2 m (> 0.45 m limit)
        bad = copy.deepcopy(frames)
        for n in NAMES:
            loc = ned_to_local(task["site"], bad[2]["agents"][n]["position_world_ned_m"])
            loc[1] += 1.2
            bad[2]["agents"][n]["position_world_ned_m"] = local_to_ned(task["site"], loc)
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["cross_track_axis_deviation"])
        self.assertGreater(res["max_cross_track_error_m"], 1.1)

    def test_inward_reversal_fails(self):
        task = make_task()
        t2d = task["target"]["target_2d_ned_m"]
        u_ret = task["site"]["retreat_unit_xy"]
        gz = task["site"]["ground_z_ned_m"]
        zero, step_ns = 1_000_000_000, 50_000_000
        # Move out to 20m, reverse back toward pier to 16m, then out to 25m -> MUST fail monotonicity
        dists = [10.0, 20.0, 16.0, 21.0] + [25.0] * 45
        frames = [
            make_frame(task, i, zero + i * step_ns, radial_center_ned(t2d, u_ret, gz, d))
            for i, d in enumerate(dists)
        ]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["monotonic_outward_retreat"])

    def test_permuted_drone_roles_pass(self):
        task, base = nominal_fixture()
        # 1. Swap wing drones Drone1 <-> Drone3 across flight
        f_swap = copy.deepcopy(base)
        for f in f_swap:
            f["agents"]["Drone1"], f["agents"]["Drone3"] = f["agents"]["Drone3"], f["agents"]["Drone1"]
        self.assertTrue(evaluate(task, f_swap)["success"])

        # 2. Cyclic permutation Drone1->Drone2->Drone3->Drone1
        perm_map = {"Drone1": "Drone2", "Drone2": "Drone3", "Drone3": "Drone1"}
        f_perm = copy.deepcopy(base)
        for f in f_perm:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        self.assertTrue(evaluate(task, f_perm)["success"])

    def test_broken_formation_separation_downwash_and_hold_fail(self):
        task, base = nominal_fixture()
        # Break formation geometry: push Drone1 forward by 1.5m (slot error 1.0m > 0.80m tolerance)
        f_broken = copy.deepcopy(base)
        f_broken[10]["agents"]["Drone1"]["position_world_ned_m"][0] += 1.5
        res_broken = evaluate(task, f_broken)
        self.assertFalse(res_broken["success"])
        self.assertFalse(res_broken["checks"]["formation_rigidity_maintained"])

        # Yaw turned away from pier (> 12 deg)
        f_yaw = copy.deepcopy(base)
        for f in f_yaw[2:]:
            f["agents"]["Drone2"]["quaternion_xyzw"] = [0.0, 0.0, 0.0, 1.0]
        self.assertFalse(evaluate(task, f_yaw)["success"])

        # Downwash violation: Drone1 1.4m above Drone2 at horizontal distance 1.45m (3D dist 2.015 >= 2.0!)
        f_dw = copy.deepcopy(base)
        p2 = f_dw[10]["agents"]["Drone2"]["position_world_ned_m"]
        f_dw[10]["agents"]["Drone1"]["position_world_ned_m"] = [p2[0] + 1.45, p2[1], p2[2] - 1.40]
        res_dw = evaluate(task, f_dw)
        self.assertFalse(res_dw["success"])
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["separation_and_downwash"])

        # Speed spike interrupting terminal hold -> max continuous hold < 2.0s
        f_spk = copy.deepcopy(base)
        f_spk[25]["agents"]["Drone2"]["velocity_world_ned_mps"] = [0.55, 0.0, 0.0]
        res_spk = evaluate(task, f_spk)
        self.assertFalse(res_spk["success"])
        self.assertFalse(res_spk["checks"]["terminal_hold_achieved"])

        # Airborne collision fails
        f_col = copy.deepcopy(base)
        f_col[10]["agents"]["Drone3"]["collision"] = True
        self.assertFalse(evaluate(task, f_col)["checks"]["airborne_collision_free"])

    def test_privileged_reference_trajectory_and_overview_framing(self):
        task = make_task()
        cam = overview_camera_spec(task)
        min_sep = math.inf
        max_spd = 0.0
        min_u, max_u = 1.0, 0.0
        min_v, max_v = 1.0, 0.0

        steps = int(TOTAL_MOTION_S * HZ) + 1
        zero = 1_000_000_000
        step_ns = round(1e9 / HZ)
        frames = []
        for i in range(steps):
            t = i * STEP
            pos = {}
            nxt = {}
            for n in NAMES:
                p, yaw = reference_pose(task, n, t)
                pn, _ = reference_pose(task, n, t + STEP)
                pos[n] = p.tolist()
                nxt[n] = pn.tolist()
            for a_i, a in enumerate(NAMES):
                spd = math.dist(pos[a], nxt[a]) / STEP
                max_spd = max(max_spd, spd)
                p = projection(pos[a], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16 / 9)
                self.assertTrue(p["in_frame"], f"{a} out of overview at t={t:.2f}s: {p}")
                min_u, max_u = min(min_u, p["u"]), max(max_u, p["u"])
                min_v, max_v = min(min_v, p["v"]), max(max_v, p["v"])
                for b in NAMES[a_i + 1:]:
                    min_sep = min(min_sep, math.dist(pos[a], pos[b]))
            vel_spd = max(math.dist(pos[n], nxt[n]) / STEP for n in NAMES)
            frames.append(make_frame(task, i, zero + i * step_ns, pos, speed=vel_spd))

        self.assertGreaterEqual(min_sep, 2.199)
        self.assertLessEqual(max_spd, MAX_SPEED_MPS)
        self.assertGreaterEqual(min_u, 0.05)
        self.assertLessEqual(max_u, 0.95)
        self.assertGreaterEqual(min_v, 0.05)
        self.assertLessEqual(max_v, 0.95)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)

    def test_offline_demo_video_and_verify_pipeline(self):
        task, frames = nominal_fixture()
        cam = overview_camera_spec(task)
        zero = frames[0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory(prefix="cofly-l1-2-test-") as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", cam)
            (ep / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(f, allow_nan=False) for f in frames) + "\n",
                encoding="utf-8",
            )
            sinks = {name: VideoSink(ep / "video" / name, *size, nominal_hz=HZ) for name, size in STREAM_SIZES.items()}
            try:
                reached = {}
                trail = []
                for i, frame in enumerate(frames):
                    stamp = frame["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    c_xy = [sum(frame["agents"][n]["position_world_ned_m"][k] for n in NAMES) / 3.0 for k in range(2)]
                    trail.append(c_xy)
                    if i == 0:
                        reached["initial_formation"] = {"t_s": t}
                    elif i == 2:
                        reached["radial_retreat_progress"] = {"t_s": t}
                    elif i == 4:
                        reached["retreat_distance_reached"] = {"t_s": t}
                    elif i >= 44 and "terminal_retreat_hold" not in reached:
                        reached["terminal_retreat_hold"] = {"t_s": t}
                    hold_s = max(0.0, t - reached["retreat_distance_reached"]["t_s"]) if "retreat_distance_reached" in reached else 0.0
                    imgs = {
                        "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                        "Drone2": np.full((720, 1280, 3), [35, 90, 65], np.uint8),
                        "Drone3": np.full((720, 1280, 3), [95, 70, 35], np.uint8),
                        "overview": np.full((720, 1280, 3), [45, 55, 65], np.uint8),
                    }
                    imgs["demo"] = demo_view(
                        imgs,
                        task,
                        frame["agents"],
                        t,
                        reached,
                        hold_s=hold_s,
                        trail_xy=trail,
                        active_milestone=trajectory_state_at(t)[2],
                    )
                    for name, img in imgs.items():
                        sinks[name].add(img.tobytes(), stamp, zero, raw_rgb=True)
            finally:
                for sink in sinks.values():
                    sink.close()
            write_json(ep / "success.json", evaluate(task, frames))
            report = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(report["success"])
            self.assertTrue((ep / "trajectory.jpg").is_file())
            self.assertTrue((ep / "start_finish.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
