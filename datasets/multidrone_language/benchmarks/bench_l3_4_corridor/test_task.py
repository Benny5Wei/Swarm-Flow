"""Discriminating tests for L3-4 corridor traversal scoring, ordering, downwash, framing, and media verification."""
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
    MAX_SPEED_MPS,
    STEP,
    STREAM_SIZES,
    TOTAL_MOTION_S,
    demo_view,
    overview_camera_spec,
    reference,
)
from runtime import VideoSink
from task import (
    ALL_MILESTONES,
    DATA,
    INITIAL_MILESTONE,
    NAMES,
    PHASE_ORDER,
    evaluate,
    local_to_ned,
    make_task,
    ned_to_local,
    projection,
    write_json,
)
from verify import verify_recording


def make_frame(task, index, stamp, phase_or_positions, *, speed=0.0, yaw_deg=None, collision=False):
    agents = {}
    if yaw_deg is None:
        yaw_deg = task["site"]["heading_deg"]
    q = [0.0, 0.0, math.sin(math.radians(yaw_deg) / 2.0), math.cos(math.radians(yaw_deg) / 2.0)]
    for name in NAMES:
        if isinstance(phase_or_positions, str):
            pos = list(task["formations"][phase_or_positions][name]["world_ned_m"])
        else:
            pos = list(phase_or_positions[name])
        agents[name] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": q,
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": q,
                "hfov_deg": 82.0,
                "size_px": [1280, 720],
                "pitch_deg": -18.0,
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def fixture():
    task = make_task()
    sequence = [
        "initial_wide_formation",
        "corridor_adapt_compress",
        "corridor_entry",
        "corridor_throat_pass",
        "corridor_exit",
        *["post_corridor_recovery_hold"] * 45,
    ]
    zero = 1_000_000_000
    step_ns = 50_000_000  # 20 Hz
    frames = [make_frame(task, i, zero + i * step_ns, phase) for i, phase in enumerate(sequence)]
    return task, frames


class L34CorridorTests(unittest.TestCase):
    def test_coordinate_roundtrip_and_nominal_pass(self):
        task, frames = fixture()
        for pt in ([4.0, -6.75, 8.0], [25.0, 0.0, 3.0], [41.0, 0.0, 3.0], [76.0, 6.75, 8.0]):
            rt = ned_to_local(task["site"], local_to_ned(task["site"], pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(ALL_MILESTONES))
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 2.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.99)
        self.assertGreaterEqual(res["min_downwash_margin_m"], 0.99)
        self.assertEqual(res["downwash_violations"], 0)
        self.assertAlmostEqual(res["corridor_transit"]["max_agl_m"], 3.0, places=4)
        self.assertAlmostEqual(res["final_formation"]["lateral_span_m"], 13.5, places=4)

    def test_skip_or_wrong_milestone_order_fails(self):
        task, frames = fixture()
        bad_skip = copy.deepcopy(frames)
        bad_skip[3] = make_frame(task, 3, bad_skip[3]["simulation_timestamp_ns"], "corridor_entry")
        res_skip = evaluate(task, bad_skip)
        self.assertFalse(res_skip["success"])
        self.assertFalse(res_skip["checks"]["ordered_milestones_reached"])

        bad_order = copy.deepcopy(frames)
        t2, t3 = bad_order[2]["simulation_timestamp_ns"], bad_order[3]["simulation_timestamp_ns"]
        bad_order[2] = make_frame(task, 2, t2, "corridor_throat_pass")
        bad_order[3] = make_frame(task, 3, t3, "corridor_entry")
        res_order = evaluate(task, bad_order)
        self.assertFalse(res_order["success"])
        self.assertFalse(res_order["checks"]["ordered_milestones_reached"])

    def test_corridor_ceiling_and_width_violations_fail(self):
        task, base = fixture()
        # Flying at 6.0 m AGL inside overpass throat violates safe ceiling (4.5 m).
        bad_ceil = copy.deepcopy(base)
        bad_ceil[3]["agents"]["Drone2"]["position_world_ned_m"] = local_to_ned(task["site"], [42.5, 0.0, 6.0])
        res_ceil = evaluate(task, bad_ceil)
        self.assertFalse(res_ceil["success"])
        self.assertFalse(res_ceil["checks"]["corridor_3d_containment"])

        # Lateral spread > 1.2 m or outside safe half width fails containment.
        bad_lat = copy.deepcopy(base)
        bad_lat[3]["agents"]["Drone1"]["position_world_ned_m"] = local_to_ned(task["site"], [45.5, 5.5, 3.0])
        res_lat = evaluate(task, bad_lat)
        self.assertFalse(res_lat["success"])
        self.assertFalse(res_lat["checks"]["corridor_3d_containment"])

    def test_order_swap_in_corridor_fails(self):
        task, base = fixture()
        bad_ord = copy.deepcopy(base)
        a = bad_ord[3]["agents"]
        a["Drone1"], a["Drone2"] = a["Drone2"], a["Drone1"]
        res = evaluate(task, bad_ord)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["order_preserved_in_corridor"])

    def test_downwash_collision_separation_speed_and_timestamp_failures(self):
        task, base = fixture()
        # Downwash violation: vertical stack dz = 1.5 m, dxy = 0.5 m (< r_dw 1.5 m, < h_dw 2.5 m).
        bad_dw = copy.deepcopy(base)
        bad_dw[1]["agents"]["Drone2"]["position_world_ned_m"] = local_to_ned(task["site"], [17.5, 0.5, 4.5])
        bad_dw[1]["agents"]["Drone1"]["position_world_ned_m"] = local_to_ned(task["site"], [17.5, 0.0, 3.0])
        res_dw = evaluate(task, bad_dw)
        self.assertFalse(res_dw["success"])
        self.assertFalse(res_dw["checks"]["downwash_safe"])

        # Collision
        bad_col = copy.deepcopy(base)
        bad_col[3]["agents"]["Drone3"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

        # Excessive speed at terminal hold
        bad_spd = copy.deepcopy(base)
        bad_spd[-1]["agents"]["Drone4"]["velocity_world_ned_mps"] = [0.6, 0.0, 0.0]
        self.assertFalse(evaluate(task, bad_spd)["checks"]["post_corridor_recovery_hold"])

        # Timestamp gap > 0.10 s (deleting two 20 Hz frames creates a 0.15 s gap)
        bad_gap = copy.deepcopy(base)
        del bad_gap[10:12]
        self.assertFalse(evaluate(task, bad_gap)["checks"]["continuous_synchronized_sampling"])

        # Camera timestamp mismatch
        bad_cam = copy.deepcopy(base)
        bad_cam[4]["agents"]["Drone2"]["camera"]["simulation_timestamp_ns"] = 1
        self.assertFalse(evaluate(task, bad_cam)["checks"]["continuous_synchronized_sampling"])

    def test_privileged_reference_trajectory_safety_and_overview_framing(self):
        task = make_task()
        cam = overview_camera_spec(task)
        min_sep = math.inf
        max_spd = 0.0
        min_u, max_u = 1.0, 0.0
        min_v, max_v = 1.0, 0.0

        steps = int((TOTAL_MOTION_S + 2.5) * HZ) + 1
        zero = 1_000_000_000
        step_ns = round(1e9 / HZ)
        frames = []
        for i in range(steps):
            t = i * STEP
            pos = {n: reference(task, n, t).tolist() for n in NAMES}
            nxt = {n: reference(task, n, t + STEP).tolist() for n in NAMES}
            for a_i, a in enumerate(NAMES):
                spd = math.dist(pos[a], nxt[a]) / STEP
                max_spd = max(max_spd, spd)
                p = projection(pos[a], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16 / 9)
                self.assertTrue(p["in_frame"], f"{a} out of overview at t={t:.2f}s: {p}")
                min_u, max_u = min(min_u, p["u"]), max(max_u, p["u"])
                min_v, max_v = min(min_v, p["v"]), max(max_v, p["v"])
                for b in NAMES[a_i + 1:]:
                    min_sep = min(min_sep, math.dist(pos[a], pos[b]))
            vel_spd = max(math.dist(pos[n], nxt[n]) / STEP for n in NAMES)
            frames.append(make_frame(task, i, zero + i * step_ns, pos, speed=vel_spd))

        self.assertGreaterEqual(min_sep, 2.45)
        self.assertLessEqual(max_spd, MAX_SPEED_MPS)
        self.assertGreaterEqual(min_u, 0.04)
        self.assertLessEqual(max_u, 0.96)
        self.assertGreaterEqual(min_v, 0.04)
        self.assertLessEqual(max_v, 0.96)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)

    def test_offline_demo_video_and_verify_pipeline(self):
        task, frames = fixture()
        cam = overview_camera_spec(task)
        zero = frames[0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory(prefix="l3-4-test-") as tmp:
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
                    if 1 <= i <= len(PHASE_ORDER):
                        reached[PHASE_ORDER[i - 1]] = {"t_s": t}
                    hold_s = max(0.0, t - reached["post_corridor_recovery_hold"]["t_s"]) if "post_corridor_recovery_hold" in reached else 0.0
                    imgs = {
                        "Drone1": np.full((720, 1280, 3), [35, 65, 95], np.uint8),
                        "Drone2": np.full((720, 1280, 3), [35, 90, 65], np.uint8),
                        "Drone3": np.full((720, 1280, 3), [95, 70, 35], np.uint8),
                        "Drone4": np.full((720, 1280, 3), [85, 45, 85], np.uint8),
                        "overview": np.full((720, 1280, 3), [45, 55, 65], np.uint8),
                    }
                    imgs["demo"] = demo_view(imgs, task, frame["agents"], t, reached, hold_s=hold_s)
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
            scripts_dir = str(DATA / "skills/multidrone-benchmark/scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from verify_media import verify_media
            media = verify_media(ep, ["overview", "demo"])
            self.assertTrue(media["media_verified"])
            self.assertEqual(media["observations"], len(frames))


if __name__ == "__main__":
    unittest.main()
