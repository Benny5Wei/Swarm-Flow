"""Discriminating offline unit tests for CoFly-S L1-8a S3 (Cabin_Lake Under-Allocation Scheduling)."""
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
    DemoVideoWriter,
    build_batch_schedule,
    render_demo_frame,
    segment_state,
    total_motion_duration,
)
from evaluator import (
    NAMES,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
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


def nominal_rollout(task):
    sched = build_batch_schedule(task)
    total_s = total_motion_duration(sched)
    n_frames = int(round(total_s * HZ)) + 1
    zero = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    frames = []
    for i in range(n_frames):
        t_s = i * STEP
        pos, yaws, speeds = {}, {}, {}
        for name in NAMES:
            p, yaw, _, _, _ = segment_state(sched, name, t_s)
            pn, _, _, _, _ = segment_state(sched, name, t_s + STEP)
            pos[name] = p.tolist()
            yaws[name] = yaw
            speeds[name] = 0.0 if i == 0 else math.dist(p.tolist(), pn.tolist()) / STEP
        frames.append(make_frame(task, i, zero + i * step_ns, pos, speeds=speeds, yaws_deg=yaws))
    return frames, sched


class CoflyL18aFishingVillageTests(unittest.TestCase):
    def test_nominal_underalloc_passes(self):
        task = load_task_spec()
        self.assertEqual(task["parent_task_id"], "L1-8a")
        self.assertEqual(task["variant_id"], "s3_fishing_village")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["scene_id"], "fishing_village")
        self.assertEqual(task["map"], "Cabin_Lake")
        for pt in ([5200.0, -1050.0, 600.0], [3090.0, 2170.0, 650.0]):
            rt = ned_m_to_ue_cm(ue_cm_to_ned_m(pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        frames, _ = nominal_rollout(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertEqual(res["concurrency_violations"], 0)
        self.assertLessEqual(res["completion_t_s"], task["criteria"]["deadline_s"])
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertEqual(res["downwash_violations"], 0)

    def test_prompt_length_and_clean_milestones(self):
        task = load_task_spec()
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(task["prompt_zh"], task["instruction_zh"])
        self.assertEqual(len(task["milestones_zh"]), len(task["milestone_order"]))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone", "S1", "S2", "S3", "S4"):
                self.assertNotIn(forbidden, ms)
            self.assertIsNone(re.search(r"-?\d+\.\d+", ms))

    def test_autonomous_any_4_cabins_and_permuted_roles_pass(self):
        """Autonomous choice of {S2, S5, S3, S6} at alternate standoff azimuths & permuted roles passes."""
        task = load_task_spec()
        frames, _ = nominal_rollout(task)
        perm_map = {"Drone1": "Drone2", "Drone2": "Drone1"}
        permuted = copy.deepcopy(frames)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        self.assertTrue(evaluate(task, permuted)["success"])

        # Now test S2, S5, S3, S6 from non-south azimuths
        zero = 1_000_000_000_000
        step_ns = round(STEP * 1e9)
        s1 = list(task["phases"]["staging"]["Drone1"]["world_ned_m"])
        s2 = list(task["phases"]["staging"]["Drone2"]["world_ned_m"])
        all_st = {**task["extra_stations"], **task["stations"]}

        def _vantage(tid, standoff_m, az_deg):
            c = all_st[tid]["center_world_ned_m"]
            rad = math.radians(az_deg)
            pos = [c[0] + standoff_m * math.cos(rad), c[1] + standoff_m * math.sin(rad), -7.5]
            yaw = math.degrees(math.atan2(c[1] - pos[1], c[0] - pos[0]))
            return pos, yaw

        p_s2, y_s2 = _vantage("S2", 14.0, 130.0)
        p_s5, y_s5 = _vantage("S5", 14.0, 40.0)
        p_s3, y_s3 = _vantage("S3", 14.0, -70.0)
        p_s6, y_s6 = _vantage("S6", 14.0, -90.0)

        auto_frames = [make_frame(task, 0, zero, {"Drone1": s1, "Drone2": s2})]
        idx = 1
        for _ in range(25):
            auto_frames.append(make_frame(task, idx, zero + idx * step_ns, {"Drone1": p_s2, "Drone2": p_s5}, yaws_deg={"Drone1": y_s2, "Drone2": y_s5}))
            idx += 1
        for _ in range(25):
            auto_frames.append(make_frame(task, idx, zero + idx * step_ns, {"Drone1": p_s3, "Drone2": p_s6}, yaws_deg={"Drone1": y_s3, "Drone2": y_s6}))
            idx += 1
        res = evaluate(task, auto_frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(sorted(res["station_verified"]), ["S2", "S3", "S5", "S6"])

    def test_concurrency_interrupted_hold_and_deadline_fail(self):
        task = load_task_spec()
        frames, _ = nominal_rollout(task)

        # Concurrency = 2 at S1
        bad_conc = copy.deepcopy(frames)
        v1 = list(task["stations"]["S1"]["nominal_standoff_ned_m"])
        bad_conc[95]["agents"]["Drone2"]["position_world_ned_m"] = [v1[0] + 2.5, v1[1], v1[2]]
        res_c = evaluate(task, bad_conc)
        self.assertFalse(res_c["success"])
        self.assertFalse(res_c["checks"]["per_site_concurrency_cap"])

        # Interrupted hold never sums (1.5s + spike + 1.5s < 2.0s)
        zero = 1_000_000_000_000
        step_ns = round(STEP * 1e9)
        s1 = list(task["phases"]["staging"]["Drone1"]["world_ned_m"])
        s2 = list(task["phases"]["staging"]["Drone2"]["world_ned_m"])
        v2 = list(task["stations"]["S2"]["nominal_standoff_ned_m"])
        inter = [make_frame(task, 0, zero, {"Drone1": s1, "Drone2": s2})]
        idx = 1
        for _ in range(16):
            inter.append(make_frame(task, idx, zero + idx * step_ns, {"Drone1": v1, "Drone2": v2}))
            idx += 1
        inter.append(make_frame(task, idx, zero + idx * step_ns, {"Drone1": v1, "Drone2": v2}, speeds={"Drone1": 1.2, "Drone2": 0.0}))
        idx += 1
        for _ in range(16):
            inter.append(make_frame(task, idx, zero + idx * step_ns, {"Drone1": v1, "Drone2": v2}))
            idx += 1
        self.assertLess(evaluate(task, inter)["best_continuous_hold_s"]["S1"], 2.0)

        # Tight deadline fails
        tight = copy.deepcopy(task)
        tight["criteria"]["deadline_s"] = 12.0
        self.assertFalse(evaluate(tight, frames)["checks"]["within_deadline"])

    def test_separation_downwash_agl_collision_and_framing(self):
        task = load_task_spec()
        frames, sched = nominal_rollout(task)
        p1 = frames[80]["agents"]["Drone1"]["position_world_ned_m"]

        bad_sep = copy.deepcopy(frames)
        bad_sep[80]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.0, p1[1], p1[2]]
        self.assertFalse(evaluate(task, bad_sep)["checks"]["separation"])

        bad_dw = copy.deepcopy(frames)
        bad_dw[80]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.1, p1[1], p1[2] - 1.8]
        res_dw = evaluate(task, bad_dw)
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        bad_agl = copy.deepcopy(frames)
        bad_agl[80]["agents"]["Drone1"]["position_world_ned_m"] = [p1[0], p1[1], -0.5]
        self.assertFalse(evaluate(task, bad_agl)["checks"]["agl_safety"])

        bad_col = copy.deepcopy(frames)
        bad_col[80]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

        ov = task["overview_camera"]
        ov_ned = ue_cm_to_ned_m(ov["ue_cm"])
        ov_q = euler_zyx_to_quat(ov["rotation_pyr_deg"][2], ov["rotation_pyr_deg"][0], ov["rotation_pyr_deg"][1])
        for f in frames:
            for n in NAMES:
                p = projection(f["agents"][n]["position_world_ned_m"], ov_ned, ov_q, ov["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} out of overview at frame {f['frame']}: {p}")

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {k: np.full((720, 1280, 3), [30, 50, 70], np.uint8) for k in ("overview", *NAMES)}
            for f in frames[:5]:
                fm = frame_metrics(task, f["agents"])
                sinfo = {n: segment_state(sched, n, f["t_s"])[2:] for n in NAMES}
                bgr = render_demo_frame(
                    imgs, task, f["agents"], f["t_s"], res["milestones"],
                    fm, {tid: 0.0 for tid in task["stations"]}, {}, {n: [] for n in NAMES}, sinfo, 1,
                )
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
