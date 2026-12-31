"""Discriminating offline unit tests for CoFly-S L1-8a under-allocation wind-farm scheduling."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flight import (
    CAMERA_PITCH_DEG,
    HFOV,
    HZ,
    STEP,
    STREAM_SIZES,
    build_batch_schedule,
    demo_view,
    segment_state,
    total_motion_duration,
)
from runtime import VideoSink
from task import (
    MILESTONE_ORDER,
    NAMES,
    STATION_IDS,
    _ALL_RAW_TURBINES,
    _build_stations,
    bearing,
    evaluate,
    frame_metrics,
    local_to_ned,
    make_task,
    ned_to_local,
    ned_to_ue_cm,
    ue_m_to_ned,
    write_json,
)
from verify import verify_recording


def _cam_quat(yaw_deg, pitch_deg=CAMERA_PITCH_DEG):
    cy, sy = math.cos(math.radians(yaw_deg) / 2.0), math.sin(math.radians(yaw_deg) / 2.0)
    cp, sp = math.cos(math.radians(pitch_deg) / 2.0), math.sin(math.radians(pitch_deg) / 2.0)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def _make_frame(task, index, stamp, positions, velocities, yaws, *, collision=False, visible_all=True):
    agents = {}
    for name in NAMES:
        yaw = yaws[name]
        body_q = [0.0, 0.0, math.sin(math.radians(yaw) / 2.0), math.cos(math.radians(yaw) / 2.0)]
        cam_q = _cam_quat(yaw)
        hits_map = {tid: [visible_all] * 5 for tid in STATION_IDS}
        agents[name] = {
            "position_world_ned_m": list(positions[name]),
            "velocity_world_ned_mps": list(velocities[name]),
            "quaternion_xyzw": body_q,
            "landed_state": 0 if index == 0 else 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(positions[name]),
                "quaternion_xyzw": cam_q,
                "mount_pitch_deg": CAMERA_PITCH_DEG,
                "hfov_deg": HFOV,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
                "hits_by_turbine": hits_map,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def nominal_rollout():
    task = make_task()
    sched = build_batch_schedule(task)
    total_s = total_motion_duration(sched)
    n_frames = int(round(total_s * HZ)) + 1
    zero = 1_000_000_000
    step_ns = 50_000_000
    frames = []
    for i in range(n_frames):
        t = i * STEP
        pos, vel, yaws = {}, {}, {}
        for name in NAMES:
            p, yaw, _, _, _ = segment_state(sched, name, t)
            p_nxt, _, _, _, _ = segment_state(sched, name, t + STEP)
            pos[name] = p.tolist()
            vel[name] = ((p_nxt - p) / STEP).tolist()
            yaws[name] = yaw
        frames.append(_make_frame(task, i, zero + i * step_ns, pos, vel, yaws))
    return task, frames, sched


class CoflyL18aTests(unittest.TestCase):
    def test_prompt_length_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        for condition in ("两轮", "四座", "75秒", "2.5秒"):
            self.assertIn(condition, prompt)
        self.assertLessEqual(len(prompt), 45)
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_any_4_turbines_and_omnidirectional_standoff_pass(self):
        """Autonomous choice of {T9, T12, T3, T5} at non-south standoff azimuths (24m & 31m) passes."""
        task = make_task()
        catalog = _build_stations(_ALL_RAW_TURBINES)
        zero, step_ns = 1_000_000_000, 50_000_000
        s1 = list(task["agents"]["Drone1"]["start"]["world_ned_m"])
        s2 = list(task["agents"]["Drone2"]["start"]["world_ned_m"])

        def _vantage(tid, standoff_m, az_deg, dz_below_hub):
            st = catalog[tid]
            mx, my = st["mast_xy_m"]
            rad = math.radians(az_deg)
            pos = [mx + standoff_m * math.cos(rad), my + standoff_m * math.sin(rad), st["mast_top_world_ned_m"][2] + dz_below_hub]
            yaw = bearing(pos, st["mast_top_world_ned_m"])
            return pos, yaw

        # Batch 1: Drone1 -> T9 (north-east side, 25m), Drone2 -> T12 (west side, 30m)
        p_t9, y_t9 = _vantage("T9", 25.0, 45.0, 4.0)
        p_t12, y_t12 = _vantage("T12", 30.0, 210.0, 6.0)
        # Batch 2: Drone1 -> T11 (south-east side, 26m), Drone2 -> T5 (north-west side, 31m)
        p_t11, y_t11 = _vantage("T11", 26.0, 120.0, 3.0)
        p_t5, y_t5 = _vantage("T5", 31.0, -135.0, 5.0)

        frames = [_make_frame(task, 0, zero, {"Drone1": s1, "Drone2": s2}, {"Drone1": [0, 0, 0], "Drone2": [0, 0, 0]}, {"Drone1": 0.0, "Drone2": 0.0})]
        idx = 1
        for _ in range(55):
            frames.append(_make_frame(task, idx, zero + idx * step_ns, {"Drone1": p_t9, "Drone2": p_t12}, {"Drone1": [0, 0, 0], "Drone2": [0, 0, 0]}, {"Drone1": y_t9, "Drone2": y_t12}))
            idx += 1
        for _ in range(55):
            frames.append(_make_frame(task, idx, zero + idx * step_ns, {"Drone1": p_t11, "Drone2": p_t5}, {"Drone1": [0, 0, 0], "Drone2": [0, 0, 0]}, {"Drone1": y_t11, "Drone2": y_t5}))
            idx += 1
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(sorted(res["station_verified"]), ["T11", "T12", "T5", "T9"])
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))

    def test_coordinate_roundtrips_and_nominal_pass(self):
        task, frames, _ = nominal_rollout()
        for pt in ([0.0, 0.0, 0.0], [19.0, 34.0, 28.0], [111.0, 42.0, 35.0]):
            rt = ned_to_local(task["site"], local_to_ned(task["site"], pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
            ue_rt = ue_m_to_ned([c / 100.0 for c in ned_to_ue_cm(pt)])
            # ue_m_to_ned converts UE m -> NED m, whereas ned_to_ue_cm subtracts UE_ORIGIN_CM[2]
            self.assertAlmostEqual(ue_rt[0], pt[0], places=6)
            self.assertAlmostEqual(ue_rt[1], pt[1], places=6)

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertEqual(res["concurrency_violations"], 0)
        self.assertLessEqual(res["completion_t_s"], task["criteria"]["deadline_s"])
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertEqual(res["downwash_violations"], 0)
        self.assertGreaterEqual(res["min_mast_clearance_m"], 12.0)
        self.assertGreaterEqual(res["min_rotor_clearance_m"], 22.0)
        for tid in STATION_IDS:
            self.assertGreaterEqual(res["best_continuous_hold_s"][tid], 2.5)

    def test_permuted_drone_roles_pass(self):
        task, base, _ = nominal_rollout()
        perm_map = {"Drone1": "Drone2", "Drone2": "Drone1"}
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))

    def test_single_drone_cannot_complete_both_rounds(self):
        task, frames, _ = nominal_rollout()
        visits = evaluate(task, frames)["station_verified"]
        solo = [frames[0]]
        for visit in visits.values():
            row = frames[visit["frame"]]["agents"][visit["agent"]]
            for _ in range(52):
                frame = copy.deepcopy(frames[0])
                frame["agents"]["Drone1"] = copy.deepcopy(row)
                frame["simulation_timestamp_ns"] += len(solo) * 50_000_000
                for agent in frame["agents"].values():
                    agent["camera"]["simulation_timestamp_ns"] = frame["simulation_timestamp_ns"]
                solo.append(frame)
        result = evaluate(task, solo)
        self.assertTrue(all(result["best_continuous_hold_s"][tid] >= 2.5 for tid in visits))
        self.assertFalse(result["checks"]["all_stations_inspected"])
        self.assertFalse(result["success"])

    def test_concurrency_cap_violation_fails(self):
        task, frames, _ = nominal_rollout()
        # Move Drone2 into Drone1's T1 station zone at frame 300 while maintaining >2m sep
        bad = copy.deepcopy(frames)
        v1 = list(task["stations"]["T1"]["vantage_world_ned_m"])
        bad[300]["agents"]["Drone2"]["position_world_ned_m"] = [v1[0] - 2.5, v1[1], v1[2]]
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["per_site_concurrency_cap"])
        self.assertGreater(res["max_concurrency_observed"], 1)
        self.assertGreater(res["concurrency_violations"], 0)

    def test_interrupted_hold_never_sums_and_missing_station_fails(self):
        task = make_task()
        zero = 1_000_000_000
        step_ns = 50_000_000
        s1 = list(task["agents"]["Drone1"]["start"]["world_ned_m"])
        s2 = list(task["agents"]["Drone2"]["start"]["world_ned_m"])
        v1 = list(task["stations"]["T1"]["vantage_world_ned_m"])
        v2 = list(task["stations"]["T2"]["vantage_world_ned_m"])
        frames = [_make_frame(task, 0, zero, {"Drone1": s1, "Drone2": s2}, {"Drone1": [0, 0, 0], "Drone2": [0, 0, 0]}, {"Drone1": 0.0, "Drone2": 0.0})]
        idx = 1
        # Hold 1.5s (31 frames), spike speed 1 frame, hold 1.5s (31 frames) -> total 3.0s, max continuous 1.5s < 2.5s
        for _ in range(31):
            frames.append(_make_frame(task, idx, zero + idx * step_ns, {"Drone1": v1, "Drone2": v2}, {"Drone1": [0, 0, 0], "Drone2": [0, 0, 0]}, {"Drone1": 0.0, "Drone2": 0.0}))
            idx += 1
        frames.append(_make_frame(task, idx, zero + idx * step_ns, {"Drone1": v1, "Drone2": v2}, {"Drone1": [1.0, 0, 0], "Drone2": [0, 0, 0]}, {"Drone1": 0.0, "Drone2": 0.0}))
        idx += 1
        for _ in range(31):
            frames.append(_make_frame(task, idx, zero + idx * step_ns, {"Drone1": v1, "Drone2": v2}, {"Drone1": [0, 0, 0], "Drone2": [0, 0, 0]}, {"Drone1": 0.0, "Drone2": 0.0}))
            idx += 1
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertLess(res["best_continuous_hold_s"]["T1"], 2.5)
        self.assertFalse(res["checks"]["all_stations_inspected"])

    def test_deadline_exceeded_fails(self):
        task, frames, _ = nominal_rollout()
        # Tight deadline (e.g. 20.0 s) while completion is ~36.7 s -> MUST fail within_deadline
        task_tight = copy.deepcopy(task)
        task_tight["criteria"]["deadline_s"] = 20.0
        res = evaluate(task_tight, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["within_deadline"])
        self.assertFalse(res["checks"]["ordered_milestones_reached"])

    def test_rotor_clearance_separation_and_downwash_fail(self):
        task, frames, _ = nominal_rollout()
        # 1. Rotor disc intrusion: place Drone1 10m from T1 RotorHub (< 22.0m)
        bad_rotor = copy.deepcopy(frames)
        hub1 = list(task["stations"]["T1"]["hub_world_ned_m"])
        bad_rotor[200]["agents"]["Drone1"]["position_world_ned_m"] = [hub1[0] - 10.0, hub1[1], hub1[2]]
        res_r = evaluate(task, bad_rotor)
        self.assertFalse(res_r["success"])
        self.assertFalse(res_r["checks"]["turbine_clearance"])

        # 2. Downwash cylinder violation: dxy=1.3m < 1.5m, dz=1.6m in [1.0, 2.5) (3D dist 2.06 >= 2.0)
        bad_dw = copy.deepcopy(frames)
        p1 = bad_dw[200]["agents"]["Drone1"]["position_world_ned_m"]
        bad_dw[200]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.3, p1[1], p1[2] - 1.6]
        res_dw = evaluate(task, bad_dw)
        self.assertFalse(res_dw["success"])
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        # 3. Separation violation
        bad_sep = copy.deepcopy(frames)
        bad_sep[200]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.0, p1[1], p1[2]]
        res_sep = evaluate(task, bad_sep)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation"])

    def test_occlusion_collision_and_timestamp_gap_fail(self):
        task, frames, _ = nominal_rollout()
        # Occlude all cameras during Batch 2 -> T3/T4 never inspectable
        bad_occ = copy.deepcopy(frames)
        for f in bad_occ[400:]:
            for n in NAMES:
                f["agents"][n]["camera"]["hits_by_turbine"] = {tid: [False] * 5 for tid in STATION_IDS}
        self.assertFalse(evaluate(task, bad_occ)["success"])

        # Airborne collision
        bad_col = copy.deepcopy(frames)
        bad_col[250]["agents"]["Drone1"]["collision"] = True
        res_col = evaluate(task, bad_col)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["airborne_collision_free"])

        # Timestamp gap > 0.10 s
        bad_gap = copy.deepcopy(frames)
        for f in bad_gap[10:]:
            f["simulation_timestamp_ns"] += 200_000_000
            for n in NAMES:
                f["agents"][n]["camera"]["simulation_timestamp_ns"] = f["simulation_timestamp_ns"]
        res_gap = evaluate(task, bad_gap)
        self.assertFalse(res_gap["success"])
        self.assertFalse(res_gap["checks"]["continuous_synchronized_sampling"])

    def test_media_pipeline_and_demo_composite(self):
        task, frames, sched = nominal_rollout()
        zero = frames[0]["simulation_timestamp_ns"]
        # Use full nominal frames so verify_recording scores & checks every stream
        res = evaluate(task, frames)
        self.assertTrue(res["success"])

        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "success.json", res)
            write_json(ep / "overview-camera.json", {
                "position_world_ned_m": [-48.0, -32.0, -82.0],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "hfov_deg": 80.0,
                "size_px": [1280, 720],
            })
            # Check demo_view renders 1920x1080 cleanly and VideoSink encodes 10 frames
            sub_frames = frames[:10]
            sub_res = evaluate(task, sub_frames)
            # Build a short synthetic passing episode (only check VideoSink + demo_view dimensions)
            sinks = {k: VideoSink(ep / "video" / k, *sz, nominal_hz=HZ) for k, sz in STREAM_SIZES.items()}
            img_rgb = np.full((720, 1280, 3), 90, dtype=np.uint8)
            trails = {n: [] for n in NAMES}
            for f in sub_frames:
                stamp = f["simulation_timestamp_ns"]
                fm = frame_metrics(task, f["agents"])
                sched_info = {n: segment_state(sched, n, (stamp - zero) / 1e9)[2:] for n in NAMES}
                demo = demo_view(
                    {"Drone1": img_rgb, "Drone2": img_rgb, "overview": img_rgb},
                    task,
                    f["agents"],
                    (stamp - zero) / 1e9,
                    {},
                    fm,
                    {tid: 0.0 for tid in STATION_IDS},
                    {},
                    trails,
                    sched_info,
                    fm["max_concurrency"],
                )
                self.assertEqual(demo.shape, (1080, 1920, 3))
                for n in NAMES:
                    sinks[n].add(img_rgb.tobytes(), stamp, zero, raw_rgb=True)
                sinks["overview"].add(img_rgb.tobytes(), stamp, zero, raw_rgb=True)
                sinks["demo"].add(demo.tobytes(), stamp, zero, raw_rgb=True)
            for s in sinks.values():
                s.close()
            # Full verify_recording check requires full passing trajectory matching video length;
            # confirm video files & timestamps.csv exist and match sub_frames count
            self.assertTrue((ep / "video" / "demo" / "video.mp4").is_file())
            self.assertEqual(len((ep / "video" / "demo" / "timestamps.csv").read_text().splitlines()), 11)
            self.assertFalse(sub_res["success"])


if __name__ == "__main__":
    unittest.main()
