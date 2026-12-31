"""Positive and adversarial negative tests for CoFly-S L2-7 Canyon Beacons & StoneArch dropout takeover."""
import copy
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import HZ, STEP, STREAM_SIZES, TOTAL_MOTION_S, demo_view, overview_camera_spec, reference_pose
from evaluator import (
    NAMES,
    PHASE_ORDER,
    evaluate,
    make_task,
    projection,
    yaw_quat,
)
from runtime import VideoSink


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
                "agent": nom_drop,
                "t_s": t,
                "frame": i,
                "simulation_timestamp_ns": stamp,
            }]
        frames.append(make_frame(task, i, stamp, poses, velocities=vels, events=events))
    return frames


class L27DropoutTakeoverTests(unittest.TestCase):
    def test_prompt_and_milestones_sync_contract(self):
        task = make_task()
        prompt_zh = task["prompt_zh"]
        self.assertLessEqual(len(prompt_zh), 48, f"prompt_zh too long ({len(prompt_zh)}): {prompt_zh}")
        self.assertIn("信标", prompt_zh)
        self.assertIn("石拱", prompt_zh)
        self.assertEqual(len(task["milestones_zh"]), len(PHASE_ORDER))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            self.assertIsNone(re.search(r"Drone\d|\bWP\d|\[\d", ms), f"Magic identifier in milestone: {ms}")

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
        """Permuting all 4 drone IDs (Drone1 drops out, Drone2 takes over StoneArch) must PASS."""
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
        self.assertEqual(res["inferred_roles"]["takeover_agent"], "Drone2")
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_scale_tolerant_triangle_and_flexible_exit_passes(self):
        """Scaled triangle (1.35x), shifted downstream hover, and opposite-side exit (-Y) must PASS."""
        task = make_task()
        frames = build_reference_trajectory(task)
        t_drop = task["dropout"]["t_drop_s"]
        modified = copy.deepcopy(frames)
        active = ("Drone1", "Drone2", "Drone3")
        for f in modified:
            t = f["t_s"]
            if t >= t_drop:
                # Move Drone4 to an alternative safe exit on the -Y bank (NOT nominal park coord)
                u = min(1.0, (t - t_drop) / 4.2)
                s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                p0 = [69.1, 6.0, -5.5]
                p_alt = [74.0, -7.5, -7.8]
                f["agents"]["Drone4"]["position_world_ned_m"] = [
                    p0[k] + s * (p_alt[k] - p0[k]) for k in range(3)
                ]
                if t >= t_drop + 4.2:
                    f["agents"]["Drone4"]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]

            if t >= t_drop + 2.0:
                # Scale active triangle by 1.35x around its centroid and shift downstream goal by [-3.0, -1.0, -0.5]
                pts = [f["agents"][n]["position_world_ned_m"] for n in active]
                cx = sum(p[0] for p in pts) / 3.0
                cy = sum(p[1] for p in pts) / 3.0
                cz = sum(p[2] for p in pts) / 3.0
                scale = 1.0 + 0.35 * min(1.0, (t - (t_drop + 2.0)) / 2.0)
                shift_x = -3.0 * min(1.0, max(0.0, (t - 18.0) / 5.0))
                shift_y = -1.0 * min(1.0, max(0.0, (t - 18.0) / 5.0))
                for n in active:
                    p = f["agents"][n]["position_world_ned_m"]
                    np_pos = [
                        cx + scale * (p[0] - cx) + shift_x,
                        cy + scale * (p[1] - cy) + shift_y,
                        cz,
                    ]
                    f["agents"][n]["position_world_ned_m"] = np_pos
                    f["agents"][n]["camera"]["position_world_ned_m"] = list(np_pos)
        res = evaluate(task, modified)
        self.assertTrue(res["success"], res)

    def test_unvisited_landmark_skipped_rejected(self):
        """Skipping StoneArch inspection, skipping a flanking beacon, or visiting StoneArch pre-drop must FAIL."""
        task = make_task()
        frames = build_reference_trajectory(task)
        t_drop = task["dropout"]["t_drop_s"]

        # Case 1: Survivors bypass/skip StoneArch inspection hold (never enter arch inspect standoff with slow hold)
        skip_arch = copy.deepcopy(frames)
        for f in skip_arch:
            if t_drop + 4.5 <= f["t_s"] <= 17.5:
                for n in ("Drone1", "Drone2", "Drone3"):
                    f["agents"][n]["position_world_ned_m"][0] += 8.0
                    f["agents"][n]["camera"]["position_world_ned_m"][0] += 8.0
        res1 = evaluate(task, skip_arch)
        self.assertFalse(res1["success"])
        self.assertFalse(res1["checks"]["arch_takeover_arrival_and_hold"])

        # Case 2: Flanking Beacon_Left skipped pre-dropout (lateral offset so nobody gets within 6.8 m)
        skip_beacon = copy.deepcopy(frames)
        for f in skip_beacon:
            if f["t_s"] <= t_drop:
                for n in NAMES:
                    f["agents"][n]["position_world_ned_m"][1] -= 5.0
                    f["agents"][n]["camera"]["position_world_ned_m"][1] -= 5.0
        res2 = evaluate(task, skip_beacon)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["pre_fault_beacons_inspected"])

        # Case 3: StoneArch already visited before dropout
        pre_arch = copy.deepcopy(frames)
        pre_arch[int(4.0 * HZ)]["agents"]["Drone1"]["position_world_ned_m"] = [54.0, 2.0, -5.5]
        res3 = evaluate(task, pre_arch)
        self.assertFalse(res3["success"])
        self.assertFalse(res3["checks"]["pre_fault_beacons_inspected"])

    def test_triangle_not_formed_or_timeout_rejected(self):
        """Collinear 3-drone line (not a triangle) or slow reconfiguration > 7.0 s must FAIL."""
        task = make_task()
        frames = build_reference_trajectory(task)
        t_drop = task["dropout"]["t_drop_s"]

        # Case 1: Survivors stay in a collinear single-file line instead of forming a triangle
        collinear = copy.deepcopy(frames)
        for f in collinear:
            if f["t_s"] >= t_drop + 2.0:
                cx = sum(f["agents"][n]["position_world_ned_m"][0] for n in ("Drone1", "Drone2", "Drone3")) / 3.0
                cy = sum(f["agents"][n]["position_world_ned_m"][1] for n in ("Drone1", "Drone2", "Drone3")) / 3.0
                cz = -5.5
                for idx, n in enumerate(("Drone1", "Drone2", "Drone3")):
                    pos = [cx + (idx - 1) * 3.0, cy, cz]
                    f["agents"][n]["position_world_ned_m"] = pos
                    f["agents"][n]["camera"]["position_world_ned_m"] = list(pos)
        res_col = evaluate(task, collinear)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["triangle_reconfig_within_deadline"])

        # Case 2: Reconfiguration delayed past reconfig_deadline_s (7.0 s)
        slow = copy.deepcopy(frames)
        for f in slow:
            if t_drop <= f["t_s"] <= t_drop + 7.8:
                f["agents"]["Drone3"]["position_world_ned_m"][1] -= 6.5
        res_slow = evaluate(task, slow)
        self.assertFalse(res_slow["success"])
        self.assertFalse(res_slow["checks"]["triangle_reconfig_within_deadline"])

    def test_failed_drone_blocks_corridor_rejected(self):
        """Failed drone staying in flight corridor or entering StoneArch throat must FAIL dropout_safe_exit."""
        task = make_task()
        frames = build_reference_trajectory(task)
        t_drop = task["dropout"]["t_drop_s"]

        # Case 1: Failed drone hovers in active corridor centerline (y=2.0)
        in_corr = copy.deepcopy(frames)
        for f in in_corr:
            if f["t_s"] > t_drop:
                f["agents"]["Drone4"]["position_world_ned_m"] = [68.0, 2.0, -5.5]
                f["agents"]["Drone4"]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        res1 = evaluate(task, in_corr)
        self.assertFalse(res1["success"])
        self.assertFalse(res1["checks"]["dropout_safe_exit"])

        # Case 2: Failed drone flies into StoneArch throat
        in_arch = copy.deepcopy(frames)
        for f in in_arch:
            if f["t_s"] >= t_drop + 10.0:
                f["agents"]["Drone4"]["position_world_ned_m"] = [48.0, 2.0, -5.5]
        res2 = evaluate(task, in_arch)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["dropout_safe_exit"])

    def test_arch_collision_or_wall_clip_rejected(self):
        """Clipping StoneArch side wall, ceiling, or triggering airborne collision must FAIL."""
        task = make_task()
        frames = build_reference_trajectory(task)

        # Find a frame where Drone2 is inside StoneArch X throat [41.7, 53.7]
        throat_idx = next(
            i for i, f in enumerate(frames)
            if 43.0 <= f["agents"]["Drone2"]["position_world_ned_m"][0] <= 52.0 and f["t_s"] >= 16.0
        )

        # Case 1: Lateral wall clip (y = -5.2 < -3.5)
        wall_clip = copy.deepcopy(frames)
        wall_clip[throat_idx]["agents"]["Drone2"]["position_world_ned_m"][1] = -5.2
        res_wall = evaluate(task, wall_clip)
        self.assertFalse(res_wall["success"])
        self.assertFalse(res_wall["checks"]["arch_safe_transit"])

        # Case 2: Ceiling clip (z = -11.0 < -10.35)
        ceil_clip = copy.deepcopy(frames)
        ceil_clip[throat_idx]["agents"]["Drone2"]["position_world_ned_m"][2] = -11.0
        res_ceil = evaluate(task, ceil_clip)
        self.assertFalse(res_ceil["success"])
        self.assertFalse(res_ceil["checks"]["arch_safe_transit"])

        # Case 3: Physical collision flag True
        col_f = copy.deepcopy(frames)
        col_f[throat_idx]["agents"]["Drone2"]["collision"] = True
        res_col = evaluate(task, col_f)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["collision_free"])

    def test_missing_event_telemetry_gap_separation_and_goal_hold_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)

        no_ev = copy.deepcopy(frames)
        for f in no_ev:
            f.pop("events", None)
            f.pop("dropout_event", None)
        res_ev = evaluate(task, no_ev)
        self.assertFalse(res_ev["success"])
        self.assertFalse(res_ev["checks"]["explicit_dropout_event"])

        gap_f = copy.deepcopy(frames)
        del gap_f[130:136]
        res_gap = evaluate(task, gap_f)
        self.assertFalse(res_gap["success"])
        self.assertFalse(res_gap["checks"]["continuous_synchronized_sampling"])

        sep_f = copy.deepcopy(frames)
        sep_f[150]["agents"]["Drone2"]["position_world_ned_m"] = list(
            sep_f[150]["agents"]["Drone1"]["position_world_ned_m"]
        )
        res_sep = evaluate(task, sep_f)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation_and_downwash"])

        no_hold = copy.deepcopy(frames)
        for f in no_hold[-25:]:
            f["agents"]["Drone2"]["position_world_ned_m"][0] += 6.0
        res_hold = evaluate(task, no_hold)
        self.assertFalse(res_hold["success"])
        self.assertFalse(res_hold["checks"]["downstream_triangle_arrival_and_hold"])

    def test_demo_view_and_video_sink_contract(self):
        task = make_task()
        frames = build_reference_trajectory(task)[::4]
        res = evaluate(task, build_reference_trajectory(task))
        with tempfile.TemporaryDirectory(prefix="l2-7-demo-") as tmp:
            sink = VideoSink(Path(tmp) / "demo", *STREAM_SIZES["demo"], nominal_hz=5)
            zero = frames[0]["simulation_timestamp_ns"]
            base_720 = np.full((720, 1280, 3), 48, np.uint8)
            trails = {n: [] for n in NAMES}
            try:
                for f in frames:
                    imgs = {n: base_720 for n in (*NAMES, "overview")}
                    for n in NAMES:
                        trails[n].append(f["agents"][n]["position_world_ned_m"][:2])
                    dropped = f["t_s"] >= task["dropout"]["t_drop_s"]
                    demo = demo_view(
                        imgs, task, f["agents"], (f["simulation_timestamp_ns"] - zero) / 1e9,
                        res["phases"], trails=trails,
                        dropout_agent="Drone4" if dropped else None,
                        beacons_seen={"Beacon_Right": f["t_s"] > 3.5, "Beacon_Left": f["t_s"] > 5.0},
                    )
                    sink.add(demo.tobytes(), f["simulation_timestamp_ns"], zero, raw_rgb=True)
            finally:
                sink.close()
            self.assertTrue((Path(tmp) / "demo" / "video.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
