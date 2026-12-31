"""Unit tests for CoFly-S L2-13 S2 (Fishing Village): positive, role-permuted, negative, and video roundtrip."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from controller import (
    HZ,
    STEP,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    overview_camera_spec,
    reference_ned,
    reference_yaw_deg,
    render_demo_frame,
)
from evaluator import (
    DEFAULT_NAMES,
    evaluate,
    inward_yaw_deg,
    load_task_spec,
    projection,
    yaw_quat,
)


def make_frame(task, index, stamp_ns, positions_ned, *, speeds=None, yaws=None, collision=False):
    pitch_deg = float(task["camera"]["mount_pitch_deg"])
    hfov_deg = float(task["camera"]["hfov_deg"])
    size_px = list(task["camera"]["size_px"])
    t2d = task["target"]["target_2d_ned_m"]
    agents = {}
    for name, pos in positions_ned.items():
        pos_list = list(pos)
        yaw_d = float(yaws[name]) if yaws is not None else inward_yaw_deg(t2d, pos_list[:2])
        spd = float(speeds[name]) if speeds is not None else 0.0
        agents[name] = {
            "position_world_ned_m": pos_list,
            "velocity_world_ned_mps": [0.0, spd, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_d, 0.0),
            "yaw_deg": yaw_d,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos_list,
                "quaternion_xyzw": yaw_quat(yaw_d, pitch_deg),
                "hfov_deg": hfov_deg,
                "size_px": size_px,
                "pitch_deg": pitch_deg,
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * STEP, "agents": agents}


def nominal_fixture():
    task = load_task_spec()
    zero = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    frames = []
    n_frames = int(round(TOTAL_MOTION_S * HZ)) + 1
    for i in range(n_frames):
        t_s = i * STEP
        pos = {n: reference_ned(task, n, t_s).tolist() for n in DEFAULT_NAMES}
        nxt = {n: reference_ned(task, n, t_s + STEP).tolist() for n in DEFAULT_NAMES}
        spds = {n: math.dist(pos[n], nxt[n]) / STEP for n in DEFAULT_NAMES}
        yaws = {n: reference_yaw_deg(task, n, t_s) for n in DEFAULT_NAMES}
        frames.append(make_frame(task, i, zero + i * step_ns, pos, speeds=spds, yaws=yaws))
    return task, frames


class CoflyL213S2Tests(unittest.TestCase):
    def test_prompt_and_schema(self):
        task = load_task_spec()
        self.assertEqual(task["parent_task_id"], "L2-13")
        self.assertEqual(task["variant_id"], "s2_fishing_village")
        self.assertEqual(task["scene_slot"], "S2")
        self.assertEqual(task["scene_id"], "fishing_village")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertIn("栈桥尽头的礁石堆", task["prompt_zh"])
        for forbidden in ("`", "Drone1", "Drone2", "Drone3", "Drone4", "GroupA", "GroupB"):
            self.assertNotIn(forbidden, task["prompt_zh"])
            for ms in task["milestones_zh"]:
                self.assertNotIn(forbidden, ms)

    def test_nominal_passes(self):
        task, frames = nominal_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertEqual(res["overlap_frames"], 0)

    def test_outer_camera_misses_jetty(self):
        task, frames = nominal_fixture()
        frames[0]["agents"]["Drone4"]["camera"]["quaternion_xyzw"] = yaw_quat(45, 0)
        self.assertFalse(evaluate(task, frames)["success"])

    def test_permuted_drone_ids_passes(self):
        task, frames = nominal_fixture()
        mapping = {"Drone1": "Drone4", "Drone2": "Drone2", "Drone3": "Drone1", "Drone4": "Drone3"}
        swapped = copy.deepcopy(frames)
        for f in swapped:
            f["agents"] = {mapping[k]: v for k, v in f["agents"].items()}
        res = evaluate(task, swapped)
        self.assertTrue(res["success"], res)
        self.assertEqual(set(res["inferred_teams"]["outgoing"]), {"Drone2", "Drone4"})
        self.assertEqual(set(res["inferred_teams"]["incoming"]), {"Drone1", "Drone3"})

    def test_premature_entry_fails(self):
        task, frames = nominal_fixture()
        bad = copy.deepcopy(frames)
        for idx in range(20, 45):
            bad[idx]["agents"]["Drone3"]["position_world_ned_m"] = [68.1, 16.8, -13.5]
            bad[idx]["agents"]["Drone4"]["position_world_ned_m"] = [70.1, 14.8, -13.5]
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["exclusive_gating_zero_overlap"])
        self.assertGreater(res["overlap_frames"], 0)

    def test_outgoing_reentry_fails(self):
        task, frames = nominal_fixture()
        bad = copy.deepcopy(frames)
        for idx in range(110, 130):
            bad[idx]["agents"]["Drone1"]["position_world_ned_m"] = [73.1, 12.0, -13.5]
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["outgoing_cleared_exclusion"])

    def test_overview_and_video_roundtrip(self):
        task, frames = nominal_fixture()
        ov = overview_camera_spec(task)
        for f in frames:
            for n in DEFAULT_NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    ov["position_world_ned_m"],
                    ov["quaternion_xyzw"],
                    ov["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(p["in_frame"], f"{n} out of overview at frame {f['frame']}: {p}")

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {k: np.full((720, 1280, 3), [30, 50, 70], np.uint8) for k in ("overview", *DEFAULT_NAMES)}
            zero = frames[0]["simulation_timestamp_ns"]
            for f in frames[:5]:
                bgr = render_demo_frame(imgs, task, f["agents"], f["t_s"], {})
                writer.add_bgr(bgr, f["simulation_timestamp_ns"], zero)
            writer.close()
            raw = mp4.read_bytes()
            self.assertLess(raw.find(b"moov"), raw.find(b"mdat"))
            with av.open(str(mp4)) as container:
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), 5)
                self.assertEqual((decoded[0].width, decoded[0].height), (1920, 1080))


if __name__ == "__main__":
    unittest.main()
