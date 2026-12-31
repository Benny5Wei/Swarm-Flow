"""Positive and adversarial negative tests for CoFly-S L2-7 S2 (AncientRuins Beacons & StoneArch)."""
import copy
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import DEMO_H, DEMO_W, HZ, STEP, TOTAL_MOTION_S, DemoVideoWriter, overview_camera_spec, reference_pose
from evaluator import (
    NAMES,
    PHASE_ORDER,
    evaluate,
    ground_z_at,
    make_task,
    projection,
    yaw_quat,
)


from cofly_l2_7_dropout_takeover.motor_loss import PAWN_GROUND_CLEARANCE_M, fall_position


def make_frame(task, index, stamp, poses, *, velocities=None, collision=False, events=None, landed_state=1):
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in NAMES:
        pos, yaw_deg = poses[name]
        vel = [0.0, 0.0, 0.0] if velocities is None else velocities[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": list(vel),
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": landed_state,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, cam_cfg["pitch_deg"]),
                "hfov_deg": cam_cfg["hfov_deg"],
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp,
            },
        }
    rec = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}
    if events:
        rec["events"] = events
        rec["dropout_event"] = events[0]
    return rec


def build_reference_trajectory(task):
    steps = int(round(TOTAL_MOTION_S * HZ)) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    drop_cfg = task["dropout"]
    nom_drop = drop_cfg["nominal_agent"]
    t_drop = float(drop_cfg["t_drop_s"])
    frames = []
    dropped = False
    for i in range(steps):
        t = i * STEP
        stamp = zero + i * step_ns
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        if i == 0:
            vels = {n: [0.0, 0.0, 0.0] for n in NAMES}
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            vels = {n: [(nxt[n][k] - poses[n][0][k]) / STEP for k in range(3)] for n in NAMES}
        events = None
        if (not dropped) and t >= t_drop - 1e-6:
            dropped = True
            events = [{
                "event_type": "logical_node_dropout",
                "mechanism": "simulator_power_loss",
                "agent": nom_drop,
                "t_s": t,
                "frame": i,
                "simulation_timestamp_ns": stamp,
            }]
        if dropped:
            pos, yaw = poses[nom_drop]
            ground = ground_z_at(task["site"], pos[0])
            elapsed = max(0.0, t - t_drop)
            poses[nom_drop] = fall_position(pos, elapsed, ground), yaw
            nxt_pos = fall_position(pos, elapsed + STEP, ground)
            vels[nom_drop] = [(p - q) / STEP for p, q in zip(nxt_pos, poses[nom_drop][0])]
        frame = make_frame(task, i, stamp, poses, velocities=vels, events=events)
        if dropped:
            failed = frame["agents"][nom_drop]
            del failed["camera"]
            failed["camera_lost"] = True
            if ground - failed["position_world_ned_m"][2] <= PAWN_GROUND_CLEARANCE_M + 0.05:
                failed["landed_state"] = 0
        frames.append(frame)
    return frames


class L27S2RidgeRuinsTests(unittest.TestCase):
    def test_prompt_and_milestones_contract(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L2-7")
        self.assertEqual(task["variant_id"], "s2_ridge_ruins")
        self.assertEqual(task["scene_slot"], "S2")
        self.assertEqual(task["task_id"], "L2-7__s2_ridge_ruins")
        self.assertEqual(task["scene_id"], "ridge_ruins")
        self.assertEqual(task["backend"], "unrealzoo")
        self.assertEqual(task["map"], "AncientRuins")
        prompt_zh = task["prompt_zh"]
        self.assertLessEqual(len(prompt_zh), 55)
        self.assertIn("矮石墙", prompt_zh)
        self.assertIn("石拱门", prompt_zh)
        self.assertEqual(len(task["milestones_zh"]), len(PHASE_ORDER))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            self.assertIsNone(re.search(r"Drone\d|\bWP\d|\[\d", ms))

    def test_reference_trajectory_passes_and_stays_in_overview(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        cam = overview_camera_spec(task)
        for f in frames:
            for n in NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {f['frame']}: {p}")
        for lm_id, lm in task["landmarks"].items():
            for pt in lm["anchor_samples_ned_m"]:
                p = projection(pt, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"Landmark {lm_id} anchor {pt} not in overview: {p}")

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertLessEqual(res["reconfig_latency_s"], task["criteria"]["reconfig_deadline_s"])
        self.assertGreaterEqual(res["arch_hold_s"], 1.0)
        self.assertGreaterEqual(res["goal_hold_s"], 1.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

    def test_swapped_dropout_and_takeover_ids_passes(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        perm = {"Drone1": "Drone2", "Drone2": "Drone3", "Drone3": "Drone4", "Drone4": "Drone1"}
        permuted = copy.deepcopy(frames)
        for f in permuted:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
            if "events" in f:
                for ev in f["events"]:
                    ev["agent"] = perm[ev["agent"]]
                f["dropout_event"] = copy.deepcopy(f["events"][0])
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"]["dropout_agent"], "Drone1")

    def test_negative_missed_beacon_fails(self):
        task = make_task()
        task["landmarks"]["Beacon_Left"]["world_ned_m"] = [-66.5, -12.0, 215.5]
        task["landmarks"]["Beacon_Left"]["anchor_samples_ned_m"] = [[-66.5, -12.0, 215.5]]
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["pre_fault_beacons_inspected"])

    def test_negative_slow_reconfig_exceeds_deadline_fails(self):
        task = make_task()
        task["criteria"]["reconfig_deadline_s"] = 0.4
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["triangle_reconfig_within_deadline"])

    def test_negative_arch_wall_strike_fails(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        for f in frames:
            if -51.2 <= f["agents"]["Drone1"]["position_world_ned_m"][0] <= -49.0:
                f["agents"]["Drone1"]["position_world_ned_m"][1] = 9.45
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["arch_safe_transit"])

    def test_negative_dropout_blocks_corridor_fails(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        t_drop = task["dropout"]["t_drop_s"]
        for f in frames:
            if f["t_s"] >= t_drop:
                f["agents"]["Drone4"]["position_world_ned_m"] = [-50.2, 10.5, 213.8]
                f["agents"]["Drone4"]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["dropout_safe_exit"])

    def test_video_writer_1080p_faststart_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "test.mp4"
            w = DemoVideoWriter(mp4, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
            img = np.zeros((DEMO_H, DEMO_W, 3), dtype=np.uint8)
            for i in range(4):
                w.add_bgr(img, 1_000_000_000 + i * 100_000_000, 1_000_000_000)
            w.close()
            raw = mp4.read_bytes()
            self.assertLess(raw.find(b"moov"), raw.find(b"mdat"))
            with av.open(str(mp4)) as c:
                v = c.streams.video[0]
                self.assertEqual((v.width, v.height), (DEMO_W, DEMO_H))
                self.assertEqual(sum(1 for _ in c.decode(video=0)), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
