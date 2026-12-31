"""Discriminating unit tests for CoFly-S L1-6 Split & Merge scoring, roster compliance, and media verification."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flight import HZ, STREAM_SIZES, VideoSink, demo_view, overview_camera_spec
from task import (
    ALL_MILESTONES,
    GROUP_A,
    GROUP_B,
    INITIAL_MILESTONE,
    NAMES,
    PHASE_ORDER,
    euler_to_quat_xyzw,
    evaluate,
    local_to_ned,
    make_task,
    ned_to_local,
    ned_to_ue_cm,
    projection,
    ue_cm_to_ned,
    write_json,
)
from verify import verify_recording


def make_frame(task, index, stamp, phase_or_positions, *, speed=0.0, yaw_deg=None, collision=False):
    agents = {}
    if yaw_deg is None:
        yaw_deg = task["site"]["heading_deg"]
    q = euler_to_quat_xyzw(0.0, 0.0, yaw_deg)
    for name in NAMES:
        if isinstance(phase_or_positions, str):
            pos = list(task["formations"][phase_or_positions][name]["world_ned_m"])
        else:
            pos = list(phase_or_positions[name])
        agents[name] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": [0.0, speed, 0.0],
            "quaternion_xyzw": q,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": q,
                "hfov_deg": 82.0,
                "size_px": [1280, 720],
                "pitch_deg": -15.0,
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def nominal_fixture():
    task = make_task()
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz
    frames = []
    idx = 0

    def add_phase(phase_name, spd=0.0):
        nonlocal idx
        frames.append(make_frame(task, idx, zero + idx * step_ns, phase_name, speed=spd))
        idx += 1

    add_phase("initial_united_formation", spd=0.0)
    # Continuous split flank cruise over 5.0 s (50 steps) advancing from s=8.0 to s=24.0 m
    for k in range(51):
        s = 8.0 + (16.0 * k) / 50.0
        pos = {
            "Drone1": local_to_ned(task["site"], [s + 2.0, -11.0, 6.0]),
            "Drone2": local_to_ned(task["site"], [s - 2.0, -8.5, 6.0]),
            "Drone3": local_to_ned(task["site"], [s + 2.0, 8.5, 6.0]),
            "Drone4": local_to_ned(task["site"], [s - 2.0, 11.0, 6.0]),
        }
        frames.append(make_frame(task, idx, zero + idx * step_ns, pos, speed=0.8))
        idx += 1
    add_phase("rally_zone_rejoin", spd=0.6)
    for _ in range(25):  # 2.4 s terminal rally hold
        add_phase("rally_hold", spd=0.0)
    return task, frames


class L16SplitMergeTests(unittest.TestCase):
    def test_prompt_length_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        self.assertLessEqual(len(prompt), 50)
        self.assertLessEqual(len(prompt), 45)
        self.assertIn("中圈", prompt)
        self.assertIn("对面禁区", prompt)
        self.assertNotIn("马拉松赛道", prompt)
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            self.assertNotIn("马拉松", m)
            for forbidden in ("Drone1", "Drone2", "Drone3", "Drone4"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_role_agnostic_2plus2_and_free_rally_line_pass(self):
        """Autonomous {D1,D3} left / {D2,D4} right 2+2 split (12m lateral gap, no fixed waypoints) and free rally abreast line pass."""
        task = make_task()
        zero, step_ns = 1_000_000_000, 100_000_000
        frames = []
        # Initial united abreast line with custom 2.6m spacing and AGL 5.2m
        pos0 = {
            "Drone1": local_to_ned(task["site"], [0.5, -3.9, 5.2]),
            "Drone2": local_to_ned(task["site"], [0.5, -1.3, 5.2]),
            "Drone3": local_to_ned(task["site"], [0.5, 1.3, 5.2]),
            "Drone4": local_to_ned(task["site"], [0.5, 3.9, 5.2]),
        }
        frames.append(make_frame(task, 0, zero, pos0, speed=0.0))
        idx = 1
        # Role-agnostic 2+2 split: {D1, D3} go left (-6.5/-8.8), {D2, D4} go right (+6.5/+8.8) -> gap 13.0m
        for k in range(51):
            s = 6.0 + (18.0 * k) / 50.0
            pos = {
                "Drone1": local_to_ned(task["site"], [s, -8.8, 5.5]),
                "Drone3": local_to_ned(task["site"], [s, -6.5, 5.5]),
                "Drone2": local_to_ned(task["site"], [s, 6.5, 5.5]),
                "Drone4": local_to_ned(task["site"], [s, 8.8, 5.5]),
            }
            frames.append(make_frame(task, idx, zero + idx * step_ns, pos, speed=0.8))
            idx += 1
        # Rejoin into arbitrary 4-drone abreast line inside far penalty-box front zone (s=31.5, spacing=2.4m, AGL=5.0m)
        rally_pos = {
            "Drone4": local_to_ned(task["site"], [31.5, -3.6, 5.0]),
            "Drone2": local_to_ned(task["site"], [31.5, -1.2, 5.0]),
            "Drone1": local_to_ned(task["site"], [31.5, 1.2, 5.0]),
            "Drone3": local_to_ned(task["site"], [31.5, 3.6, 5.0]),
        }
        frames.append(make_frame(task, idx, zero + idx * step_ns, rally_pos, speed=0.6))
        idx += 1
        for _ in range(25):
            frames.append(make_frame(task, idx, zero + idx * step_ns, rally_pos, speed=0.0))
            idx += 1
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(ALL_MILESTONES))

    def test_coordinate_roundtrip_and_nominal_pass(self):
        task, frames = nominal_fixture()
        for pt in ([0.0, -4.5, 6.0], [8.0, -10.5, 6.0], [24.0, 10.5, 6.0], [34.0, 4.5, 6.0]):
            ned = local_to_ned(task["site"], pt)
            rt = ned_to_local(task["site"], ned)
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
            ue_rt = ue_cm_to_ned(ned_to_ue_cm(ned))
            for a, b in zip(ned, ue_rt):
                self.assertAlmostEqual(a, b, places=6)

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(ALL_MILESTONES))
        self.assertGreaterEqual(res["flank_split"]["max_continuous_hold_s"], 4.0)
        self.assertGreaterEqual(res["flank_split"]["min_inter_group_lateral_gap_during_hold_m"], 16.9)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 2.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.99)
        self.assertEqual(res["downwash_violations"], 0)
        self.assertTrue(res["final_formation"]["all_in_rally_zone"])

    def test_permuted_slots_and_swapped_group_sides_pass(self):
        task, base = nominal_fixture()
        # 1. Swap intra-group flank slots and permute united line slots
        intra_perm = copy.deepcopy(base)
        for f in intra_perm:
            f["agents"]["Drone1"], f["agents"]["Drone2"] = f["agents"]["Drone2"], f["agents"]["Drone1"]
            f["agents"]["Drone3"], f["agents"]["Drone4"] = f["agents"]["Drone4"], f["agents"]["Drone3"]
        for f in [intra_perm[0], *intra_perm[52:]]:
            f["agents"]["Drone1"], f["agents"]["Drone4"] = f["agents"]["Drone4"], f["agents"]["Drone1"]
        res_intra = evaluate(task, intra_perm)
        self.assertTrue(res_intra["success"], res_intra)

        # 2. Cross-group swap (D2 <-> D3) throughout split is role-agnostic and PASSES!
        cross_perm = copy.deepcopy(base)
        for f in cross_perm[1:52]:
            f["agents"]["Drone2"], f["agents"]["Drone3"] = f["agents"]["Drone3"], f["agents"]["Drone2"]
        res_cross = evaluate(task, cross_perm)
        self.assertTrue(res_cross["success"], res_cross)

    def test_unequal_split_or_same_side_or_mid_flank_inversion_fails(self):
        task, base = nominal_fixture()
        # 1. Mid-flank swap during center-circle corridor breaks continuous hold / flips partition -> FAILS.
        mid_swap = copy.deepcopy(base)
        for f in mid_swap[25:52]:
            f["agents"]["Drone2"], f["agents"]["Drone3"] = f["agents"]["Drone3"], f["agents"]["Drone2"]
        # Also make a 3+1 collapse in the middle of flank cruise -> MUST fail
        same_side = copy.deepcopy(base)
        for f in same_side[1:52]:
            s = ned_to_local(task["site"], f["agents"]["Drone1"]["position_world_ned_m"])[0]
            f["agents"]["Drone3"]["position_world_ned_m"] = local_to_ned(task["site"], [s, -6.5, 6.0])
            f["agents"]["Drone4"]["position_world_ned_m"] = local_to_ned(task["site"], [s - 2.4, -6.5, 6.0])
        res_same = evaluate(task, same_side)
        self.assertFalse(res_same["success"])
        self.assertFalse(res_same["checks"]["roster_side_membership"])
        self.assertFalse(res_same["checks"]["inter_group_separation_hold"])

        # 2. Uneven 3+1 split (3 on left, 1 on right) -> MUST fail
        unequal = copy.deepcopy(base)
        for f in unequal[1:52]:
            s = ned_to_local(task["site"], f["agents"]["Drone1"]["position_world_ned_m"])[0]
            f["agents"]["Drone3"]["position_world_ned_m"] = local_to_ned(task["site"], [s, -6.0, 6.0])
        res_uneq = evaluate(task, unequal)
        self.assertFalse(res_uneq["success"])
        self.assertFalse(res_uneq["checks"]["roster_side_membership"])

    def test_flank_distance_and_duration_cannot_span_a_break(self):
        task, frames = nominal_fixture()
        # Advance quickly, close the gap before the center, then wait in a wide split.
        for index in range(1, 52):
            forward = min(24.0, 8.0 + 2.0 * index)
            gap = 4.4 if index == 5 else 5.2
            positions = {
                name: local_to_ned(task["site"], [forward, lateral, 6.0])
                for name, lateral in zip(NAMES, (-gap - 3, -gap, gap, gap + 3))
            }
            frames[index] = make_frame(task, index, frames[index]["simulation_timestamp_ns"], positions)
        result = evaluate(task, frames)
        self.assertFalse(result["checks"]["inter_group_separation_hold"])
        self.assertFalse(result["success"])

    def test_insufficient_flank_hold_duration_fails(self):
        task = make_task()
        zero = 1_000_000_000
        step_ns = 100_000_000
        frames = [make_frame(task, 0, zero, "initial_united_formation")]
        # Only 2.5 s (25 steps) in flank split (< 4.0 s required)
        idx = 1
        for k in range(26):
            s = 8.0 + (16.0 * k) / 25.0
            pos = {
                "Drone1": local_to_ned(task["site"], [s + 1.2, -10.5, 6.0]),
                "Drone2": local_to_ned(task["site"], [s - 1.2, -8.5, 6.0]),
                "Drone3": local_to_ned(task["site"], [s + 1.2, 8.5, 6.0]),
                "Drone4": local_to_ned(task["site"], [s - 1.2, 10.5, 6.0]),
            }
            frames.append(make_frame(task, idx, zero + idx * step_ns, pos, speed=0.8))
            idx += 1
        frames.append(make_frame(task, idx, zero + idx * step_ns, "rally_zone_rejoin"))
        idx += 1
        for _ in range(25):
            frames.append(make_frame(task, idx, zero + idx * step_ns, "rally_hold"))
            idx += 1
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["inter_group_separation_hold"])
        self.assertLess(res["flank_split"]["max_continuous_hold_s"], 4.0)

    def test_skip_milestone_and_rally_hold_failures(self):
        task, base = nominal_fixture()
        # Stop short before entering far penalty box -> rally_zone_rejoin_hold fails.
        no_rejoin = copy.deepcopy(base[:52])
        res_skip = evaluate(task, no_rejoin)
        self.assertFalse(res_skip["success"])
        self.assertFalse(res_skip["checks"]["ordered_milestones_reached"])
        self.assertFalse(res_skip["checks"]["rally_zone_rejoin_hold"])

        # Short terminal hold (< 2.0 s)
        short_hold = copy.deepcopy(base[:-10])
        res_short = evaluate(task, short_hold)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["rally_zone_rejoin_hold"])

        # Excessive speed at end -> fails rally hold
        fast_end = copy.deepcopy(base)
        fast_end[-1]["agents"]["Drone4"]["velocity_world_ned_mps"] = [0.0, 1.2, 0.0]
        self.assertFalse(evaluate(task, fast_end)["checks"]["rally_zone_rejoin_hold"])

    def test_safety_and_sync_failures_and_overview_framing(self):
        task, base = nominal_fixture()
        cam = overview_camera_spec(task)
        for frame in base:
            for n in NAMES:
                p = projection(
                    frame["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    16 / 9,
                )
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {frame['frame']}: {p}")

        # Separation violation (< 2.0 m)
        bad_sep = copy.deepcopy(base)
        bad_sep[10]["agents"]["Drone2"]["position_world_ned_m"] = copy.deepcopy(
            bad_sep[10]["agents"]["Drone1"]["position_world_ned_m"]
        )
        self.assertFalse(evaluate(task, bad_sep)["checks"]["separation"])

        # Collision
        bad_col = copy.deepcopy(base)
        bad_col[12]["agents"]["Drone3"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

        # Timestamp gap > 0.15 s
        bad_gap = copy.deepcopy(base)
        del bad_gap[15:17]
        self.assertFalse(evaluate(task, bad_gap)["checks"]["continuous_synchronized_sampling"])

    def test_offline_demo_video_and_verify_pipeline(self):
        task, frames = nominal_fixture()
        cam = overview_camera_spec(task)
        zero = frames[0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory(prefix="l1-6-test-") as tmp:
            ep = Path(tmp) / "episode"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "overview-camera.json", cam)
            sinks = {name: VideoSink(ep / "video" / name, *size, nominal_hz=HZ)
                     for name, size in STREAM_SIZES.items()}
            try:
                reached = {INITIAL_MILESTONE: {"t_s": 0.0}}
                for i, frame in enumerate(frames):
                    stamp = frame["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    if i == 1:
                        reached["split_flank_entry"] = {"t_s": t}
                    elif i == 51:
                        reached["split_flank_cruise_end"] = {"t_s": t}
                    elif i == 52:
                        reached["rally_zone_rejoin"] = {"t_s": t}
                    elif i == 53:
                        reached["rally_hold"] = {"t_s": t}
                    imgs = {
                        "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                        "Drone2": np.full((720, 1280, 3), [35, 90, 65], np.uint8),
                        "Drone3": np.full((720, 1280, 3), [95, 70, 35], np.uint8),
                        "Drone4": np.full((720, 1280, 3), [85, 45, 85], np.uint8),
                        "overview": np.full((720, 1280, 3), [40, 60, 50], np.uint8),
                    }
                    imgs["demo"] = demo_view(
                        imgs, task, frame["agents"], t, reached,
                        active_phase="split_flank_cruise_end" if 1 <= i <= 51 else "rally_hold",
                        flank_hold_s=max(0.0, min(5.0, (i - 1) * 0.1)),
                        rally_hold_s=max(0.0, (i - 53) * 0.1),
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
            self.assertTrue(result["success"])
            report = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(report["success"])
            self.assertEqual(report["decoded_streams"], 6)
            self.assertTrue((ep / "start_finish.jpg").is_file())
            self.assertTrue((ep / "trajectory.jpg").is_file())
