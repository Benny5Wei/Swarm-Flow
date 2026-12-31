"""Unit tests for CoFly-S L2-4 evaluator, split/rejoin rules, controller trajectory, and media verification."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from controller import (
    HZ,
    STEP,
    STREAM_SIZES,
    TOTAL_MOTION_S,
    demo_view,
    overview_camera_spec,
    reference_pose,
)
from evaluator import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    DATA,
    GOAL_CENTER_NED_M,
    GROUP_A,
    GROUP_B,
    NAMES,
    PHASE_ORDER,
    START_CENTER_NED_M,
    body_slot_to_ned,
    evaluate,
    make_task,
    projection,
    write_json,
    yaw_quat,
)
from runtime import VideoSink
from verify import verify_recording


def make_frame_from_poses(task, index, stamp, poses, *, speed=0.0, collision=False):
    agents = {}
    for name in NAMES:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, CAMERA_PITCH_DEG),
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def build_reference_trajectory(task):
    steps = int((TOTAL_MOTION_S + 0.4) * HZ) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        if i == 0 or t >= TOTAL_MOTION_S - 2.1:
            spd = 0.0
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            spd = max(math.dist(poses[n][0], nxt[n]) / STEP for n in NAMES)
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return frames


def compact_split_bypass_fixture():
    """Fast 10 Hz fixture covering united start -> split L/R -> opposite bypass -> finish -> rally hold."""
    task = make_task()
    zero = 1_000_000_000
    step_ns = 100_000_000
    yaw = task["site"]["heading_deg"]
    z = task["parameters"]["flight_z_ned_m"]
    slots = task["formation"]["slots_body_m"]

    start_poses = {n: (body_slot_to_ned(START_CENTER_NED_M, yaw, slots[n]), yaw) for n in NAMES}
    goal_poses = {n: (body_slot_to_ned(GOAL_CENTER_NED_M, yaw, slots[n]), yaw) for n in NAMES}

    # Waypoints: frame 0 start, frames 1..5 split/bypass/clear/finish, frames 6..23 rally hold (1.7 s)
    mid_waypoints = [
        (134.0, {"Drone1": [135.5, 4.2, z], "Drone2": [132.5, 1.5, z], "Drone3": [135.5, -23.6, z], "Drone4": [132.5, -25.0, z]}),
        (126.0, {"Drone1": [127.5, 4.2, z], "Drone2": [124.5, 1.5, z], "Drone3": [127.5, -23.6, z], "Drone4": [124.5, -25.0, z]}),
        (119.0, {"Drone1": [120.5, 4.2, z], "Drone2": [117.5, 1.5, z], "Drone3": [120.5, -23.6, z], "Drone4": [117.5, -25.0, z]}),
        (105.0, {"Drone1": [106.5, 4.2, z], "Drone2": [103.5, 1.5, z], "Drone3": [106.5, -23.5, z], "Drone4": [103.5, -24.8, z]}),
        (99.0, {"Drone1": [100.5, 3.2, z], "Drone2": [99.0, 0.2, z], "Drone3": [100.5, -15.0, z], "Drone4": [98.5, -17.5, z]}),
    ]
    frames = [make_frame_from_poses(task, 0, zero, start_poses, speed=0.0)]
    idx = 1
    for _, pos_map in mid_waypoints:
        poses = {n: (pos_map[n], yaw) for n in NAMES}
        frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, poses, speed=2.5))
        idx += 1
    for _ in range(18):
        frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, goal_poses, speed=0.0))
        idx += 1
    return task, frames


class L24SplitBypassTests(unittest.TestCase):
    def test_prompt_length_and_clean_milestones(self):
        task = make_task()
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(PHASE_ORDER))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone", "GroupA", "GroupB", "102", "86"):
                self.assertNotIn(forbidden, ms)

    def test_autonomous_free_downstream_rally_and_custom_spacing_passes(self):
        """Reforming a 4-drone abreast line anywhere in open downstream riverbed (e.g., x=76m, 4.0m spacing, z=-6.8m) must PASS."""
        task, frames = compact_split_bypass_fixture()
        yaw = task["site"]["heading_deg"]
        custom_rally = {
            "Drone1": ([76.0, 2.0, -6.8], yaw),
            "Drone2": ([76.0, -2.0, -6.8], yaw),
            "Drone3": ([76.0, -6.0, -6.8], yaw),
            "Drone4": ([76.0, -10.0, -6.8], yaw),
        }
        for f in frames[6:]:
            for n in NAMES:
                f["agents"][n]["position_world_ned_m"] = list(custom_rally[n][0])
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_nominal_split_bypass_passes_all_checks(self):
        task, frames = compact_split_bypass_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertGreaterEqual(res["min_left_channel_clearance_m"], 2.50)
        self.assertGreaterEqual(res["min_right_channel_clearance_m"], 1.20)
        self.assertTrue(res["all_crossed_finish_line"])
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

    def test_reference_trajectory_passes_evaluator(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

    def test_both_groups_passing_same_side_rejected(self):
        """Both GroupA and GroupB passing on the LEFT (+Y) side of Pillar must fail."""
        task, frames = compact_split_bypass_fixture()
        for f in frames[1:5]:
            f["agents"]["Drone3"]["position_world_ned_m"][1] = 6.5
            f["agents"]["Drone4"]["position_world_ned_m"][1] = 9.0
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["opposite_sides_bypass"])
        self.assertFalse(res["checks"]["roster_split_integrity"])

    def test_permuted_2v2_split_and_rally_passes(self):
        """Permuting drone IDs (e.g. Drone1,Drone3 LEFT and Drone2,Drone4 RIGHT + permuted rally slots) must PASS."""
        task, frames = compact_split_bypass_fixture()
        perm = {"Drone1": "Drone1", "Drone2": "Drone3", "Drone3": "Drone2", "Drone4": "Drone4"}
        permuted = copy.deepcopy(frames)
        for f in permuted:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_split"], {"left_channel": ["Drone1", "Drone3"], "right_channel": ["Drone2", "Drone4"]})
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_unbalanced_3_vs_1_split_rejected(self):
        """An unbalanced 3-left + 1-right split across Pillar must fail opposite_sides_bypass and roster_split_integrity."""
        task, frames = compact_split_bypass_fixture()
        for f in frames[1:5]:
            f["agents"]["Drone3"]["position_world_ned_m"] = [
                f["agents"]["Drone2"]["position_world_ned_m"][0] + 3.0,
                f["agents"]["Drone2"]["position_world_ned_m"][1] + 2.5,
                f["agents"]["Drone2"]["position_world_ned_m"][2],
            ]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["roster_split_integrity"])
        self.assertFalse(res["checks"]["opposite_sides_bypass"])

    def test_channel_clearance_breach_rejected(self):
        """Grazing Pillar on left (< 2.5 m) or right (< 1.2 m) channel must fail channel_clearance."""
        task, frames = compact_split_bypass_fixture()
        left_breach = copy.deepcopy(frames)
        left_breach[3]["agents"]["Drone2"]["position_world_ned_m"][1] = -1.8  # clr = 1.1 m < 2.5 m
        res_l = evaluate(task, left_breach)
        self.assertFalse(res_l["success"])
        self.assertFalse(res_l["checks"]["channel_clearance"])

        right_breach = copy.deepcopy(frames)
        right_breach[3]["agents"]["Drone3"]["position_world_ned_m"][1] = -22.4  # clr = 0.37 m < 1.2 m
        res_r = evaluate(task, right_breach)
        self.assertFalse(res_r["success"])
        self.assertFalse(res_r["checks"]["channel_clearance"])

    def test_failed_downstream_rejoin_and_short_hold_rejected(self):
        """Failing to restore unified formation in rally zone or stopping short of finish must fail."""
        task, frames = compact_split_bypass_fixture()
        # Case 1: GroupB remains split outside rally zone at end
        no_rejoin = copy.deepcopy(frames)
        for f in no_rejoin[6:]:
            f["agents"]["Drone4"]["position_world_ned_m"][1] = -15.0
        res1 = evaluate(task, no_rejoin)
        self.assertFalse(res1["success"])
        self.assertFalse(res1["checks"]["downstream_rejoin_and_hold"])

        # Case 2: Trailing drone stops upstream/alongside Pillar (x=108.0 > 105.0)
        no_finish = copy.deepcopy(frames)
        for f in no_finish[4:]:
            f["agents"]["Drone4"]["position_world_ned_m"][0] = 108.0
        res2 = evaluate(task, no_finish)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["all_crossed_finish_line"])

        # Case 3: Short terminal hold (< 1.5 s)
        res3 = evaluate(task, frames[:-6])
        self.assertFalse(res3["success"])
        self.assertFalse(res3["checks"]["downstream_rejoin_and_hold"])

    def test_collision_separation_altitude_and_gap_rejected(self):
        task, frames = compact_split_bypass_fixture()
        col_f = copy.deepcopy(frames)
        col_f[3]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, col_f)["checks"]["collision_free"])

        sep_f = copy.deepcopy(frames)
        sep_f[3]["agents"]["Drone2"]["position_world_ned_m"] = list(sep_f[3]["agents"]["Drone1"]["position_world_ned_m"])
        self.assertFalse(evaluate(task, sep_f)["checks"]["separation_and_downwash"])

        alt_f = copy.deepcopy(frames)
        alt_f[3]["agents"]["Drone3"]["position_world_ned_m"][2] = -0.5  # AGL = 1.4 m < 3.0 m
        self.assertFalse(evaluate(task, alt_f)["checks"]["altitude_and_corridor"])

        gap_f = copy.deepcopy(frames)
        for f in gap_f[4:]:
            f["simulation_timestamp_ns"] += 200_000_000
            for n in NAMES:
                f["agents"][n]["camera"]["simulation_timestamp_ns"] = f["simulation_timestamp_ns"]
        self.assertFalse(evaluate(task, gap_f)["checks"]["continuous_synchronized_sampling"])

    def test_overview_camera_frames_all_trajectories(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        cam = overview_camera_spec()
        for frame in frames:
            for n in NAMES:
                p = projection(
                    frame["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {frame['frame']}: {p}")

    def test_demo_view_and_video_sink_verify_media_contract(self):
        task, frames = compact_split_bypass_fixture()
        cam = overview_camera_spec()

        with tempfile.TemporaryDirectory(prefix="l2-4-media-") as tmp:
            ep = Path(tmp) / "episode_full"
            ep.mkdir()
            write_json(ep / "task.json", task)
            write_json(ep / "task_spec.json", task)
            write_json(ep / "overview-camera.json", cam)
            res = evaluate(task, frames)
            write_json(ep / "success.json", res)
            write_json(ep / "metrics.json", res)
            write_json(ep / "trajectory.json", frames)
            (ep / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(f, separators=(",", ":")) for f in frames) + "\n",
                encoding="utf-8",
            )
            sinks = {n: VideoSink(ep / "video" / n, *sz, nominal_hz=10) for n, sz in STREAM_SIZES.items()}
            zero = frames[0]["simulation_timestamp_ns"]
            base_720 = np.full((720, 1280, 3), 64, np.uint8)
            trails = {n: [] for n in NAMES}
            try:
                for f in frames:
                    stamp = f["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    imgs = {n: base_720 for n in (*NAMES, "overview")}
                    for n in NAMES:
                        trails[n].append(f["agents"][n]["position_world_ned_m"][:2])
                    imgs["demo"] = demo_view(imgs, task, f["agents"], t, res["phases"], trails=trails)
                    for k, arr in imgs.items():
                        sinks[k].add(arr.tobytes(), stamp, zero, raw_rgb=True)
            finally:
                for s in sinks.values():
                    s.close()

            v = verify_recording(ep, ep / "start_finish.jpg", require_demo=True)
            self.assertTrue(v["success"])
            self.assertEqual(v["frames_per_stream"], len(frames))
            self.assertTrue((ep / "trajectory.jpg").is_file())
            self.assertTrue((ep / "start_finish.jpg").is_file())

            sys.path.insert(0, str(DATA / "skills/multidrone-benchmark/scripts"))
            from verify_media import verify_media
            m = verify_media(ep, ["overview", "demo"])
            self.assertTrue(m["media_verified"])


if __name__ == "__main__":
    unittest.main()
