"""Positive and adversarial negative unit tests for CoFly-S L1-8b (Over-Allocation Dispatch)."""
import copy
import math
from pathlib import Path
import re
import tempfile
import unittest

import av
import numpy as np

from controller import (
    HZ,
    STEP,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    OverallocDispatchPlanner,
    render_demo_frame,
)
from evaluator import (
    NAMES,
    TARGET_NAMES,
    euler_zyx_to_quat,
    evaluate,
    load_task_spec,
    ned_m_to_ue_cm,
    projection,
    ue_cm_to_ned_m,
)


def make_frame(task, index, stamp_ns, positions_ned, *, speeds=None, yaws_deg=None, collision_drones=()):
    pitch_deg = float(task["camera"]["mount_pitch_deg"])
    hfov_deg = float(task["camera"]["hfov_deg"])
    size_px = list(task["camera"]["size_px"])
    agents = {}
    for name in NAMES:
        pos = list(positions_ned[name])
        spd = float(speeds[name]) if speeds is not None else 0.0
        y_deg = float(yaws_deg[name]) if yaws_deg is not None else 180.0
        body_q = euler_zyx_to_quat(0.0, 0.0, y_deg)
        cam_q = euler_zyx_to_quat(0.0, pitch_deg, y_deg)
        agents[name] = {
            "position_world_ned_m": pos,
            "position_ue_cm": ned_m_to_ue_cm(pos),
            "velocity_world_ned_mps": [spd, 0.0, 0.0],
            "quaternion_xyzw": body_q,
            "yaw_deg": y_deg,
            "collision": name in collision_drones,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": cam_q,
                "hfov_deg": hfov_deg,
                "size_px": size_px,
                "pitch_deg": pitch_deg,
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * STEP, "agents": agents}


def build_planner_frames(task, active_assignment=None):
    planner = OverallocDispatchPlanner(task, active_assignment=active_assignment)
    zero = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    n_frames = int(round(TOTAL_MOTION_S * HZ)) + 1
    frames = []
    for i in range(n_frames):
        t_s = i * STEP
        pos = {}
        yaws = {}
        speeds = {}
        for n in NAMES:
            p, y, _ = planner.pose_ned(n, t_s)
            pn, _, _ = planner.pose_ned(n, t_s + STEP)
            pos[n] = p.tolist()
            yaws[n] = y
            speeds[n] = 0.0 if i == 0 else math.dist(p.tolist(), pn.tolist()) / STEP
        frames.append(make_frame(task, i, zero + i * step_ns, pos, speeds=speeds, yaws_deg=yaws))
    return frames


class CoflyL18bEvaluatorTests(unittest.TestCase):
    def test_nominal_overalloc_passes(self):
        task = load_task_spec()
        for pt in ([1910.0, -3500.0, 1400.0], [-3900.0, 1500.0, 1800.0]):
            rt = ned_m_to_ue_cm(ue_cm_to_ned_m(pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        frames = build_planner_frames(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertEqual(res["inferred_roles"]["active_drones"], ["Drone1", "Drone2", "Drone3"])
        self.assertEqual(res["inferred_roles"]["surplus_drones"], ["Drone4", "Drone5"])
        self.assertEqual(
            res["inferred_roles"]["target_assignment"],
            {"Target1": "Drone1", "Target2": "Drone2", "Target3": "Drone3"},
        )
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertEqual(res["surplus_standby_violations"], 0)
        self.assertGreaterEqual(res["joint_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 3.9)
        self.assertEqual(res["downwash_violations"], 0)

    def test_prompt_length_and_clean_milestones(self):
        task = load_task_spec()
        self.assertLessEqual(len(task["prompt_zh"]), 45)
        self.assertEqual(task["prompt_zh"], task["instruction_zh"])
        self.assertEqual(len(task["milestones_zh"]), len(task["milestone_order"]))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone", "Target", "T1", "T2", "T3", "Bay-"):
                self.assertNotIn(forbidden, ms)
            self.assertIsNone(re.search(r"-?\d+\.\d+", ms), f"Numeric coord found in milestone: {ms}")

    def test_permuted_active_standby_subset_passes(self):
        """Permuted subset: Drone2,4,5 active (Drone5->T1, Drone4->T2, Drone2->T3) & Drone1,3 standby."""
        task = load_task_spec()
        assign = {"Target1": "Drone5", "Target2": "Drone4", "Target3": "Drone2"}
        frames = build_planner_frames(task, active_assignment=assign)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"]["active_drones"], ["Drone2", "Drone4", "Drone5"])
        self.assertEqual(res["inferred_roles"]["surplus_drones"], ["Drone1", "Drone3"])
        self.assertEqual(res["inferred_roles"]["target_assignment"], assign)

    def test_omnidirectional_autonomous_standoff_passes(self):
        """Any safe azimuth/radius/altitude inside standoff shells with landmark in FOV must PASS."""
        task = load_task_spec()
        zero = 1_000_000_000_000
        step_ns = round(STEP * 1e9)
        frames = []

        stg = {n: list(task["phases"]["staging"][n]["world_ned_m"]) for n in NAMES}
        # Choose completely different azimuths & radii:
        # Drone3 -> Target1 from North-East (-26, 28, -24)
        # Drone5 -> Target2 from West (-8.0, -0.5, -16)
        # Drone1 -> Target3 from South-East (-38, -36, -20)
        # Drone2, Drone4 remain steady at east pad
        goals = {
            "Drone1": [-38.0, -36.0, -20.0],
            "Drone2": list(stg["Drone2"]),
            "Drone3": [-26.0, 28.0, -24.0],
            "Drone4": list(stg["Drone4"]),
            "Drone5": [-8.0, -0.5, -16.0],
        }
        tgt_center = {
            "Drone1": task["targets"]["Target3"]["center_world_ned_m"],
            "Drone3": task["targets"]["Target1"]["center_world_ned_m"],
            "Drone5": task["targets"]["Target2"]["center_world_ned_m"],
        }

        def yaw_for(n, pos):
            if n not in tgt_center:
                return 180.0
            c = tgt_center[n]
            return math.degrees(math.atan2(c[1] - pos[1], c[0] - pos[0]))

        # Build 60 frames: 3 staging, 15 climb, 22 transit, 20 hold (1.9 s)
        for i in range(60):
            if i < 3:
                pos = {n: list(stg[n]) for n in NAMES}
                spds = dict.fromkeys(NAMES, 0.0)
            elif i < 18:
                u = (i - 2) / 15.0
                pos = {
                    n: [stg[n][0], stg[n][1], stg[n][2] + u * (-24.0 - stg[n][2])] if n in tgt_center else list(stg[n])
                    for n in NAMES
                }
                spds = {n: 0.7 if n in tgt_center else 0.0 for n in NAMES}
            elif i < 40:
                u = (i - 17) / 22.0
                pos = {}
                for n in NAMES:
                    if n == "Drone3":
                        # Route cleanly around Bay-2 via [-18.0, -15.0, -24.0]
                        mid = [-18.0, -15.0, -24.0]
                        if u < 0.5:
                            s = u * 2.0
                            p0 = [stg[n][0], stg[n][1], -24.0]
                            pos[n] = [p0[k] + s * (mid[k] - p0[k]) for k in range(3)]
                        else:
                            s = (u - 0.5) * 2.0
                            pos[n] = [mid[k] + s * (goals[n][k] - mid[k]) for k in range(3)]
                    else:
                        z0 = -24.0 if n in tgt_center else stg[n][2]
                        pos[n] = [
                            stg[n][0] + u * (goals[n][0] - stg[n][0]),
                            stg[n][1] + u * (goals[n][1] - stg[n][1]),
                            z0 + u * (goals[n][2] - z0),
                        ]
                spds = {n: 3.0 if n in tgt_center else 0.0 for n in NAMES}
            else:
                pos = {n: list(goals[n]) for n in NAMES}
                spds = dict.fromkeys(NAMES, 0.0)

            yaws = {n: yaw_for(n, pos[n]) for n in NAMES}
            frames.append(make_frame(task, i, zero + i * step_ns, pos, speeds=spds, yaws_deg=yaws))

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"]["active_drones"], ["Drone1", "Drone3", "Drone5"])
        self.assertEqual(res["inferred_roles"]["surplus_drones"], ["Drone2", "Drone4"])

    def test_four_drones_dispatched_fails(self):
        """Adversarial negative: 4 drones leave staging pad while 3 inspect targets."""
        task = load_task_spec()
        frames = build_planner_frames(task)
        bad = copy.deepcopy(frames)
        # Dispatch Drone4 out to x=5, y=-42 (outside standby zone radius 8.5 m)
        for i in range(25, len(bad)):
            u = min(1.0, (i - 24) / 15.0)
            p0 = bad[24]["agents"]["Drone4"]["position_world_ned_m"]
            pos = [p0[0] + u * (-18.0), p0[1] + u * (-5.0), p0[2]]
            bad[i]["agents"]["Drone4"]["position_world_ned_m"] = pos
            bad[i]["agents"]["Drone4"]["camera"]["position_world_ned_m"] = pos
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["surplus_always_in_standby"])

    def test_two_drones_same_landmark_fails(self):
        """Adversarial negative: Drone4 joins Drone1 at Target1 (concurrency = 2 > 1)."""
        task = load_task_spec()
        frames = build_planner_frames(task)
        bad = copy.deepcopy(frames)
        for i in range(len(bad) - 30, len(bad)):
            pos_d1 = bad[i]["agents"]["Drone1"]["position_world_ned_m"]
            pos = [pos_d1[0] + 3.0, pos_d1[1] + 4.0, pos_d1[2]]
            bad[i]["agents"]["Drone4"]["position_world_ned_m"] = pos
            bad[i]["agents"]["Drone4"]["camera"]["position_world_ned_m"] = pos
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["concurrency_cap_respected"])
        self.assertGreater(res["max_concurrency_observed"], 1)

    def test_standby_drone_drifting_away_fails(self):
        """Adversarial negative: standby drone drifts out of east pad or approaches a target."""
        task = load_task_spec()
        frames = build_planner_frames(task)
        bad = copy.deepcopy(frames)
        for i in range(40, len(bad)):
            p0 = bad[39]["agents"]["Drone5"]["position_world_ned_m"]
            pos = [p0[0] - 12.0, p0[1], p0[2]]
            bad[i]["agents"]["Drone5"]["position_world_ned_m"] = pos
            bad[i]["agents"]["Drone5"]["camera"]["position_world_ned_m"] = pos
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["surplus_always_in_standby"])

    def test_missed_landmark_and_short_hold_fail(self):
        """Adversarial negatives: missing 1 landmark, short hover (<1.5s), and facing away out of FOV."""
        task = load_task_spec()
        frames = build_planner_frames(task)

        # 1. Drone3 never leaves staging (Target3 missed)
        missed = copy.deepcopy(frames)
        stg3 = task["phases"]["staging"]["Drone3"]["world_ned_m"]
        for f in missed:
            f["agents"]["Drone3"]["position_world_ned_m"] = list(stg3)
            f["agents"]["Drone3"]["camera"]["position_world_ned_m"] = list(stg3)
            f["agents"]["Drone3"]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        res_miss = evaluate(task, missed)
        self.assertFalse(res_miss["success"])
        self.assertFalse(res_miss["checks"]["all_targets_inspected_within_deadline"])

        # 2. Truncate terminal hold to 0.7 s (< 1.5 s)
        short = copy.deepcopy(frames[:154])
        res_short = evaluate(task, short)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["all_targets_inspected_within_deadline"])

        # 3. Drone2 arrives at Target2 but faces East (0 deg, away from Bay-2)
        away = copy.deepcopy(frames)
        q_away = euler_zyx_to_quat(0.0, 0.0, 0.0)
        cam_away = euler_zyx_to_quat(0.0, float(task["camera"]["mount_pitch_deg"]), 0.0)
        for i in range(140, len(away)):
            away[i]["agents"]["Drone2"]["quaternion_xyzw"] = q_away
            away[i]["agents"]["Drone2"]["yaw_deg"] = 0.0
            away[i]["agents"]["Drone2"]["camera"]["quaternion_xyzw"] = cam_away
        res_away = evaluate(task, away)
        self.assertFalse(res_away["success"])
        self.assertFalse(res_away["checks"]["all_targets_inspected_within_deadline"])

    def test_separation_downwash_agl_and_collision_fail(self):
        """Adversarial negatives: <2.0m separation, downwash breach, low AGL, and collision."""
        task = load_task_spec()
        base = build_planner_frames(task)

        # Separation < 2.0 m
        bad_sep = copy.deepcopy(base)
        p4 = bad_sep[50]["agents"]["Drone4"]["position_world_ned_m"]
        bad_sep[50]["agents"]["Drone5"]["position_world_ned_m"] = [p4[0] + 1.0, p4[1], p4[2]]
        res_sep = evaluate(task, bad_sep)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation"])

        # Downwash breach (dxy=1.1m < 1.5m, dz=1.8m < 2.5m, d3d=2.11m >= 2.0m)
        bad_dw = copy.deepcopy(base)
        bad_dw[50]["agents"]["Drone5"]["position_world_ned_m"] = [p4[0] + 1.1, p4[1], p4[2] - 1.8]
        res_dw = evaluate(task, bad_dw)
        self.assertFalse(res_dw["success"])
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        # Low AGL (< 1.5 m above ground_z_up=0.58 m -> z_ned > -2.08 m)
        bad_agl = copy.deepcopy(base)
        bad_agl[50]["agents"]["Drone4"]["position_world_ned_m"] = [p4[0], p4[1], -1.0]
        res_agl = evaluate(task, bad_agl)
        self.assertFalse(res_agl["success"])
        self.assertFalse(res_agl["checks"]["agl_safety"])

        # Collision
        bad_col = copy.deepcopy(base)
        bad_col[50]["agents"]["Drone1"]["collision"] = True
        res_col = evaluate(task, bad_col)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["collision_free"])

    def test_overview_framing_and_demo_video_roundtrip(self):
        task = load_task_spec()
        ov = task["overview_camera"]
        ov_ned = ue_cm_to_ned_m(ov["ue_cm"])
        ov_q = euler_zyx_to_quat(ov["rotation_pyr_deg"][2], ov["rotation_pyr_deg"][0], ov["rotation_pyr_deg"][1])
        frames = build_planner_frames(task)
        for f in frames:
            for n in NAMES:
                p = projection(f["agents"][n]["position_world_ned_m"], ov_ned, ov_q, ov["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} out of overview at frame {f['frame']}: {p}")

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)

        planner = OverallocDispatchPlanner(task)
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {k: np.full((720, 1280, 3), [30, 50, 70], np.uint8) for k in ("overview", *NAMES)}
            for f in frames[:5]:
                bgr = render_demo_frame(imgs, task, f["agents"], f["t_s"], res["milestones"], planner=planner)
                writer.add_bgr(bgr, f["simulation_timestamp_ns"], frames[0]["simulation_timestamp_ns"])
            writer.close()

            raw = mp4.read_bytes()
            self.assertLess(raw.find(b"moov"), raw.find(b"mdat"))
            with av.open(str(mp4)) as container:
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), 5)
                self.assertEqual((decoded[0].width, decoded[0].height), (1920, 1080))


if __name__ == "__main__":
    unittest.main()
