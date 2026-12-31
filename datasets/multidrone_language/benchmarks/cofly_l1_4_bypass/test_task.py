"""Discriminating unit tests for CoFly-S L1-4 scoring, left-side pier bypass, finish line, and media verification."""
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
    STEP,
    STREAM_SIZES,
    TOTAL_MOTION_S,
    demo_view,
    overview_camera_spec,
    reference_pose,
)
from runtime import VideoSink
from city_pier import pier_coordinates, pier_ned
from task import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    DATA,
    NAMES,
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    make_task,
    projection,
    write_json,
    yaw_quat,
)
from verify import verify_recording


def make_frame_from_poses(task, index, stamp, poses, *, speed=0.0, collision=False):
    agents = {}
    for name in task["agents"]:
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
    steps = int((TOTAL_MOTION_S + 0.5) * HZ) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        if i == 0 or t >= TOTAL_MOTION_S - 1.7:
            spd = 0.0
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            spd = max(math.dist(poses[n][0], nxt[n]) / STEP for n in NAMES)
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return frames


def compact_bypass_fixture():
    """Fast 10 Hz fixture covering start -> approach -> left-side pass -> clear pier -> finish hold."""
    task = make_task()
    zero = 1_000_000_000
    step_ns = 100_000_000  # 10 Hz
    yaw = task["site"]["heading_deg"]
    site = task["site"]
    cy = pier_coordinates(site, site["abreast_center_ned_m"])[1]
    cz = task["parameters"]["flight_z_ned_m"]

    xs = [-10.0, -4.0, -1.0, 0.0, 1.0, 5.0, 9.0, 13.0]
    waypoints = [(-20.0, 0.0, 0.0)] + [(x, cy, 2.5) for x in xs] + [(13.0, cy, 0.0)] * 16
    frames = []
    for i, (cx, offset, spd) in enumerate(waypoints):
        center = pier_ned(site, cx, offset, cz)
        poses = {n: (body_slot_to_ned(center, yaw, task["formation"]["slots_body_m"][n]), yaw) for n in NAMES}
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return task, frames


class L14BypassTests(unittest.TestCase):
    def test_prompt_length_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        self.assertLessEqual(len(prompt), 50)
        self.assertLessEqual(len(prompt), 45)
        self.assertIn("停车区旁第一根桥墩", prompt)
        self.assertNotIn("沙岩桥墩", prompt)
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_curved_left_bypass_and_alt_v_geometry_pass(self):
        task = make_task()
        zero, step_ns = 1_000_000_000, 100_000_000
        yaw = task["site"]["heading_deg"]
        cz = 1.4
        custom_slots = {
            "Drone1": [3.0, 0.0, 0.0],
            "Drone2": [-1.5, -2.2, 0.0],
            "Drone3": [-1.5, 2.2, 0.0],
        }
        task["agents"]["Drone3"] = {}
        waypoints = [
            (-17.0, -6.0, 0.0), (-9.0, -6.5, 2.5), (-3.0, -7.0, 2.5),
            (0.0, -7.5, 2.5), (1.0, -7.5, 2.5), (6.0, -6.5, 2.5),
        ] + [(10.0, -6.0, 0.0)] * 16
        frames = []
        for i, (cx, cy, spd) in enumerate(waypoints):
            center = pier_ned(task["site"], cx, cy, cz)
            poses = {n: (body_slot_to_ned(center, yaw, custom_slots[n]), yaw) for n in custom_slots}
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_nominal_bypass_passes_all_checks(self):
        task, frames = compact_bypass_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertTrue(res["all_crossed_finish_line"])
        self.assertGreaterEqual(res["min_pier_lateral_clearance_m"], 2.79)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 3.60)
        self.assertLessEqual(res["max_slot_error_m"], 1e-6)

    def test_permuted_drone_roles_pass(self):
        task, base = compact_bypass_fixture()
        perm_map = dict(zip(NAMES, NAMES[1:] + NAMES[:1], strict=True))
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_reference_trajectory_passes_evaluator(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)

    def test_wrong_side_right_bypass_rejected(self):
        task, frames = compact_bypass_fixture()
        for frame in frames[3:7]:
            for agent in frame["agents"].values():
                p = agent["position_world_ned_m"]
                along, right = pier_coordinates(task["site"], p)
                agent["position_world_ned_m"] = pier_ned(task["site"], along, -right, p[2])
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_left_side"])

    def test_insufficient_pier_lateral_clearance_rejected(self):
        task, frames = compact_bypass_fixture()
        for agent in frames[4]["agents"].values():
            p = agent["position_world_ned_m"]
            along, right = pier_coordinates(task["site"], p)
            agent["position_world_ned_m"] = pier_ned(task["site"], along, right + 2.0, p[2])
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_left_side"])

    def test_trailing_drone_before_finish_line_rejected(self):
        task, frames = compact_bypass_fixture()
        for f in frames[8:]:
            f["agents"]["Drone2"]["position_world_ned_m"] = pier_ned(task["site"], 2.9, -8.0, 1.55)
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["all_crossed_finish_line_and_hold"])

    def test_formation_breakup_and_heading_drift_rejected(self):
        task, frames = compact_bypass_fixture()
        broken = copy.deepcopy(frames)
        wing = broken[4]["agents"]["Drone2"]
        wing["position_world_ned_m"] = body_slot_to_ned(
            wing["position_world_ned_m"], task["site"]["heading_deg"], [0.0, 1.5, 0.0]
        )
        res = evaluate(task, broken)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["formation_rigidity_maintained"])

        yaw_drift = copy.deepcopy(frames)
        yaw_drift[4]["agents"]["Drone1"]["quaternion_xyzw"] = yaw_quat(105.0, 0.0)
        res2 = evaluate(task, yaw_drift)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["formation_rigidity_maintained"])

    def test_altitude_out_of_bounds_rejected(self):
        task, frames = compact_bypass_fixture()
        for n in NAMES:
            frames[4]["agents"][n]["position_world_ned_m"][2] = 5.0
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["altitude_and_corridor_clearance"])

    def test_collision_and_separation_rejected(self):
        task, frames = compact_bypass_fixture()
        col_frames = copy.deepcopy(frames)
        col_frames[4]["agents"]["Drone2"]["collision"] = True
        self.assertFalse(evaluate(task, col_frames)["checks"]["collision_free"])

        sep_frames = copy.deepcopy(frames)
        sep_frames[4]["agents"]["Drone2"]["position_world_ned_m"] = list(sep_frames[4]["agents"]["Drone1"]["position_world_ned_m"])
        self.assertFalse(evaluate(task, sep_frames)["checks"]["separation_and_downwash"])

    def test_hold_duration_and_sample_gap_rejected(self):
        task, frames = compact_bypass_fixture()
        short_hold = evaluate(task, frames[:-5])
        self.assertFalse(short_hold["checks"]["all_crossed_finish_line_and_hold"])

        gap_frames = copy.deepcopy(frames)
        for f in gap_frames[5:]:
            f["simulation_timestamp_ns"] += 200_000_000
            for n in NAMES:
                f["agents"][n]["camera"]["simulation_timestamp_ns"] = f["simulation_timestamp_ns"]
        self.assertFalse(evaluate(task, gap_frames)["checks"]["continuous_synchronized_sampling"])

    def test_overview_camera_frames_all_trajectories(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        cam = overview_camera_spec(task)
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
        task, frames = compact_bypass_fixture()
        cam = overview_camera_spec(task)

        with tempfile.TemporaryDirectory(prefix="l1-4-media-") as tmp:
            ep2 = Path(tmp) / "episode_full"
            ep2.mkdir()
            write_json(ep2 / "task.json", task)
            write_json(ep2 / "overview-camera.json", cam)
            res = evaluate(task, frames)
            write_json(ep2 / "success.json", res)
            (ep2 / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(f, separators=(",", ":")) for f in frames) + "\n",
                encoding="utf-8",
            )
            sinks = {n: VideoSink(ep2 / "video" / n, *sz, nominal_hz=10) for n, sz in STREAM_SIZES.items()}
            zero = frames[0]["simulation_timestamp_ns"]
            base_720 = np.full((720, 1280, 3), 64, np.uint8)
            trail = []
            try:
                for f in frames:
                    stamp = f["simulation_timestamp_ns"]
                    t = (stamp - zero) / 1e9
                    imgs = {n: base_720 for n in (*NAMES, "overview")}
                    cx = sum(f["agents"][n]["position_world_ned_m"][0] for n in NAMES) / len(NAMES)
                    cy = sum(f["agents"][n]["position_world_ned_m"][1] for n in NAMES) / len(NAMES)
                    trail.append([cx, cy])
                    imgs["demo"] = demo_view(imgs, task, f["agents"], t, res["phases"], trail_xy=trail)
                    for k, arr in imgs.items():
                        sinks[k].add(arr.tobytes(), stamp, zero, raw_rgb=True)
            finally:
                for s in sinks.values():
                    s.close()

            v = verify_recording(ep2, ep2 / "start_finish.jpg", require_demo=True)
            self.assertTrue(v["success"])
            self.assertEqual(v["frames_per_stream"], len(frames))
            self.assertTrue((ep2 / "trajectory.jpg").is_file())
            self.assertTrue((ep2 / "start_finish.jpg").is_file())

            sys.path.insert(0, str(DATA / "skills/multidrone-benchmark/scripts"))
            from verify_media import verify_media
            m = verify_media(ep2, ["overview", "demo"])
            self.assertTrue(m["media_verified"])


if __name__ == "__main__":
    unittest.main()
