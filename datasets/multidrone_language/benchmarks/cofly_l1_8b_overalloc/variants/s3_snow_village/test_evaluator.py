"""Positive and adversarial negative unit tests for CoFly-S L1-8b S3 (Snow Village Over-Allocation Dispatch)."""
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
    default_yaw = float(task["site"]["default_yaw_deg"])
    agents = {}
    for name in NAMES:
        pos = list(positions_ned[name])
        spd = float(speeds[name]) if speeds is not None else 0.0
        y_deg = float(yaws_deg[name]) if yaws_deg is not None else default_yaw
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


class CoflyL18bSnowVillageEvaluatorTests(unittest.TestCase):
    def test_nominal_overalloc_passes(self):
        task = load_task_spec()
        self.assertEqual(task["parent_task_id"], "L1-8b")
        self.assertEqual(task["variant_id"], "s3_snow_village")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["scene_id"], "snow_village")
        self.assertEqual(task["map"], "PostSoviet_Village")
        for pt in ([-157840.0, -122400.0, 5600.0], [-157195.0, -119266.0, 4709.0]):
            rt = ned_m_to_ue_cm(ue_cm_to_ned_m(pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        frames = build_planner_frames(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertEqual(res["inferred_roles"]["active_drones"], ["Drone1", "Drone2", "Drone3"])
        self.assertEqual(res["inferred_roles"]["surplus_drones"], ["Drone4", "Drone5"])
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertEqual(res["surplus_standby_violations"], 0)
        self.assertGreaterEqual(res["joint_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 3.9)
        self.assertEqual(res["downwash_violations"], 0)

    def test_prompt_length_and_clean_milestones(self):
        task = load_task_spec()
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(task["prompt_zh"], task["instruction_zh"])
        self.assertEqual(len(task["milestones_zh"]), len(task["milestone_order"]))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone", "Target", "T1", "T2", "T3"):
                self.assertNotIn(forbidden, ms)
            self.assertIsNone(re.search(r"-?\d+\.\d+", ms), f"Numeric coord found in milestone: {ms}")

    def test_permuted_active_standby_subset_passes(self):
        task = load_task_spec()
        assign = {"Target1": "Drone5", "Target2": "Drone4", "Target3": "Drone2"}
        frames = build_planner_frames(task, active_assignment=assign)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"]["active_drones"], ["Drone2", "Drone4", "Drone5"])
        self.assertEqual(res["inferred_roles"]["surplus_drones"], ["Drone1", "Drone3"])
        self.assertEqual(res["inferred_roles"]["target_assignment"], assign)

    def test_omnidirectional_autonomous_standoff_passes(self):
        """Different azimuths & radii inside standoff shells with landmark in FOV must PASS."""
        task = load_task_spec()
        zero = 1_000_000_000_000
        step_ns = round(STEP * 1e9)
        frames = []
        stg = {n: list(task["phases"]["staging"][n]["world_ned_m"]) for n in NAMES}
        goals = {
            "Drone1": [-1539.0, -1158.0, -59.0],   # Target3 Chimney Cabin from NW
            "Drone2": list(stg["Drone2"]),
            "Drone3": [-1560.0, -1188.0, -54.0],   # Target1 Bridge from NE
            "Drone4": list(stg["Drone4"]),
            "Drone5": [-1530.0, -1206.0, -56.5],   # Target2 Barn from SW
        }
        tgt_center = {
            "Drone1": task["targets"]["Target3"]["center_world_ned_m"],
            "Drone3": task["targets"]["Target1"]["center_world_ned_m"],
            "Drone5": task["targets"]["Target2"]["center_world_ned_m"],
        }

        def yaw_for(n, pos):
            if n not in tgt_center:
                return float(task["site"]["default_yaw_deg"])
            c = tgt_center[n]
            return math.degrees(math.atan2(c[1] - pos[1], c[0] - pos[0]))

        cruise_z = {
            "Drone1": -65.0,
            "Drone3": -58.0,
            "Drone5": -61.5,
        }
        for i in range(60):
            if i < 3:
                pos = {n: list(stg[n]) for n in NAMES}
                spds = dict.fromkeys(NAMES, 0.0)
            elif i < 18:
                u = (i - 2) / 15.0
                pos = {
                    n: [stg[n][0], stg[n][1], stg[n][2] + u * (cruise_z[n] - stg[n][2])] if n in tgt_center else list(stg[n])
                    for n in NAMES
                }
                spds = {n: 0.7 if n in tgt_center else 0.0 for n in NAMES}
            elif i < 40:
                u = (i - 17) / 22.0
                pos = {}
                for n in NAMES:
                    if n == "Drone1":
                        mid = [-1545.0, -1185.0, cruise_z[n]]
                        if u < 0.5:
                            s = u * 2.0
                            p0 = [stg[n][0], stg[n][1], cruise_z[n]]
                            pos[n] = [p0[k] + s * (mid[k] - p0[k]) for k in range(3)]
                        else:
                            s = (u - 0.5) * 2.0
                            pos[n] = [mid[k] + s * (goals[n][k] - mid[k]) for k in range(3)]
                    elif n == "Drone5":
                        mid = [-1552.0, -1218.0, cruise_z[n]]
                        if u < 0.5:
                            s = u * 2.0
                            p0 = [stg[n][0], stg[n][1], cruise_z[n]]
                            pos[n] = [p0[k] + s * (mid[k] - p0[k]) for k in range(3)]
                        else:
                            s = (u - 0.5) * 2.0
                            pos[n] = [mid[k] + s * (goals[n][k] - mid[k]) for k in range(3)]
                    else:
                        z0 = cruise_z[n] if n in tgt_center else stg[n][2]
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

    def test_four_drones_dispatched_and_concurrency_fail(self):
        task = load_task_spec()
        frames = build_planner_frames(task)

        bad_4 = copy.deepcopy(frames)
        for i in range(25, len(bad_4)):
            u = min(1.0, (i - 24) / 15.0)
            p0 = bad_4[24]["agents"]["Drone4"]["position_world_ned_m"]
            pos = [p0[0] + u * 16.0, p0[1] + u * 6.0, p0[2]]
            bad_4[i]["agents"]["Drone4"]["position_world_ned_m"] = pos
            bad_4[i]["agents"]["Drone4"]["camera"]["position_world_ned_m"] = pos
        res4 = evaluate(task, bad_4)
        self.assertFalse(res4["success"])
        self.assertFalse(res4["checks"]["surplus_always_in_standby"])

        bad_conc = copy.deepcopy(frames)
        for i in range(len(bad_conc) - 30, len(bad_conc)):
            p1 = bad_conc[i]["agents"]["Drone1"]["position_world_ned_m"]
            pos = [p1[0] + 3.0, p1[1] + 4.0, p1[2]]
            bad_conc[i]["agents"]["Drone4"]["position_world_ned_m"] = pos
            bad_conc[i]["agents"]["Drone4"]["camera"]["position_world_ned_m"] = pos
        res_c = evaluate(task, bad_conc)
        self.assertFalse(res_c["success"])
        self.assertFalse(res_c["checks"]["concurrency_cap_respected"])

    def test_missed_landmark_short_hold_and_facing_away_fail(self):
        task = load_task_spec()
        frames = build_planner_frames(task)

        missed = copy.deepcopy(frames)
        stg3 = task["phases"]["staging"]["Drone3"]["world_ned_m"]
        for f in missed:
            f["agents"]["Drone3"]["position_world_ned_m"] = list(stg3)
            f["agents"]["Drone3"]["camera"]["position_world_ned_m"] = list(stg3)
            f["agents"]["Drone3"]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        self.assertFalse(evaluate(task, missed)["success"])

        short = copy.deepcopy(frames[:142])
        self.assertFalse(evaluate(task, short)["success"])

        away = copy.deepcopy(frames)
        q_away = euler_zyx_to_quat(0.0, 0.0, 180.0)
        cam_away = euler_zyx_to_quat(0.0, float(task["camera"]["mount_pitch_deg"]), 180.0)
        for i in range(140, len(away)):
            away[i]["agents"]["Drone2"]["quaternion_xyzw"] = q_away
            away[i]["agents"]["Drone2"]["yaw_deg"] = 180.0
            away[i]["agents"]["Drone2"]["camera"]["quaternion_xyzw"] = cam_away
        self.assertFalse(evaluate(task, away)["success"])

    def test_separation_downwash_agl_and_collision_fail(self):
        task = load_task_spec()
        base = build_planner_frames(task)
        p4 = base[50]["agents"]["Drone4"]["position_world_ned_m"]

        bad_sep = copy.deepcopy(base)
        bad_sep[50]["agents"]["Drone5"]["position_world_ned_m"] = [p4[0] + 1.0, p4[1], p4[2]]
        self.assertFalse(evaluate(task, bad_sep)["checks"]["separation"])

        bad_dw = copy.deepcopy(base)
        bad_dw[50]["agents"]["Drone5"]["position_world_ned_m"] = [p4[0] + 1.1, p4[1], p4[2] - 1.8]
        res_dw = evaluate(task, bad_dw)
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        bad_agl = copy.deepcopy(base)
        bad_agl[50]["agents"]["Drone4"]["position_world_ned_m"] = [p4[0], p4[1], -49.0]
        self.assertFalse(evaluate(task, bad_agl)["checks"]["agl_safety"])

        bad_col = copy.deepcopy(base)
        bad_col[50]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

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
