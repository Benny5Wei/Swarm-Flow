"""Comprehensive positive and adversarial negative unit tests for CoFly-S L1-5 (City Sample alley morph)."""
import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import HZ, STEP, STREAM_SIZES, demo_view, motion_duration, overview_camera_spec, reference_pose
from evaluator import NAMES, PHASE_ORDER, body_slot_to_ned, evaluate, make_task, projection, world_to_route, yaw_quat
from runtime import VideoSink
from run_benchmark import UE_CITY_PROBE_SOURCE, apply_city_site


def make_frame(task, index, stamp, poses, velocities, *, collision=False):
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in task["parameters"]["drone_names"]:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": list(velocities[name]),
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, cam_cfg["pitch_deg"]),
                "hfov_deg": cam_cfg["hfov_deg"],
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def build_reference_trajectory(task):
    steps = int(round(motion_duration(task)*HZ))+1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        stamp = zero + i * step_ns
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in task["parameters"]["drone_names"]}
        if i == 0:
            vels = {n: [0.0, 0.0, 0.0] for n in task["parameters"]["drone_names"]}
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in task["parameters"]["drone_names"]}
            vels = {n: [(nxt[n][k] - poses[n][0][k]) / STEP for k in range(3)] for n in task["parameters"]["drone_names"]}
        frames.append(make_frame(task, i, stamp, poses, vels))
    return frames


def build_custom_trajectory(task, *, col_offsets_s, line_offsets_r, morph_start=None,
                            morph_done=None, end=None, v_cruise=3.4, z_offset=0.0):
    """Create an independent trajectory for slot spacing and negative scoring cases."""
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    site = task["site"]
    morph_start = site["morph_start_forward_m"] if morph_start is None else morph_start
    morph_done = site["morph_done_forward_m"] if morph_done is None else morph_done
    end = site["end_forward_m"] if end is None else end
    heading = site["heading_deg"]
    t_hold, t_ramp = 0.4, 1.4

    def min_jerk(u):
        u = min(1.0, max(0.0, u))
        return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)

    def pose_at(t):
        forward = 0.0
        if t > t_hold:
            dt = t - t_hold
            dx = (
                0.5 * v_cruise * (dt - (t_ramp / math.pi) * math.sin(math.pi * dt / t_ramp))
                if dt < t_ramp else 0.5 * v_cruise * t_ramp + v_cruise * (dt - t_ramp)
            )
            forward = min(end, dx)
        u_lat = min_jerk((forward - morph_start) / max(1.0, (morph_done - morph_start) * 0.75))
        u_lon = min_jerk((forward - morph_start - 1.0) / max(1.0, morph_done - morph_start - 1.0))
        out = {}
        for idx, name in enumerate(NAMES):
            fwd = forward + (1.0 - u_lon) * col_offsets_s[idx]
            right = u_lat * line_offsets_r[idx]
            out[name] = body_slot_to_ned(site["origin_ned_m"], heading, [fwd, right, -z_offset]), heading
        return out

    total_t = t_hold + 0.5 * t_ramp + end / v_cruise
    steps = int(round(total_t * HZ)) + 1
    for i in range(steps):
        t = i * STEP
        stamp = zero + i * step_ns
        poses = pose_at(t)
        if i == 0:
            vels = {n: [0.0, 0.0, 0.0] for n in NAMES}
        else:
            nxt = pose_at(t + STEP)
            vels = {n: [(nxt[n][0][k] - poses[n][0][k]) / STEP for k in range(3)] for n in NAMES}
        frames.append(make_frame(task, i, stamp, poses, vels))
    return frames


class L15CityMorphTests(unittest.TestCase):
    def test_measured_sidewalls_and_tail_clearing(self):
        compile(UE_CITY_PROBE_SOURCE, "<UE City alley geometry probe>", "exec")
        task = make_task()
        probe = {
            "wall_cross_sections": [{"width_m": width} for width in (3.8, 3.6, 6.4)],
            "ground_z_ned_m": 5.27,
            "route_agl_range_m": [3.1, 4.3],
            "path_hits": [],
            "first_fpv_native_anchors_ned_m": {name: [[552.0, 340.0, 1.6], [554.0, 340.0, 1.6]] for name in NAMES},
        }
        apply_city_site(task, probe)
        frames = build_reference_trajectory(task)
        result = evaluate(task, frames)
        self.assertTrue(result["success"], result)
        exit_forward = task["site"]["passage"]["forward_range_m"][1]
        exit_frame = result["phases"]["column_through_passage"]["frame"]
        tail = min(world_to_route(task["site"], agent["position_world_ned_m"])[0]
                   for agent in frames[exit_frame]["agents"].values())
        self.assertGreaterEqual(tail, exit_forward + task["criteria"]["passage_zone_pad_m"])
        self.assertLess(result["final"]["centroid_ned_m"][1], task["site"]["origin_ned_m"][1])
        probe["wall_cross_sections"][0]["width_m"] = 9.0
        with self.assertRaisesRegex(RuntimeError, "Measured alley walls"):
            apply_city_site(task, probe)

    def test_prompt_and_milestones_clean(self):
        task = make_task()
        prompt = task["prompt_zh"]
        self.assertEqual(prompt, "三机排成纵队穿过前方窄巷。尾机出巷后，不停顿地展开成横队继续前飞。")
        self.assertLessEqual(len(prompt), 40)
        self.assertEqual(len(task["milestones_zh"]), len(PHASE_ORDER))
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in (*NAMES, "48", "5.5", "36", "19"):
                self.assertNotIn(forbidden, m)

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
                self.assertTrue(p["in_frame"], f"{n} out of overview at frame {f['frame']}: {p}")

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertGreaterEqual(res["morph"]["min_agent_fwd_speed_mps"], 1.2)
        self.assertGreaterEqual(res["post_morph_cruise"]["distance_m"], 8.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

    def test_four_drone_template_and_roster_mismatch(self):
        task = make_task()
        names = ["Drone1", "Drone2", "Drone3", "Drone4"]
        task["parameters"]["drone_names"] = names
        task["formations"]["column"]["slots_body_m"] = {
            name: [4.5 - i * 3.0, 0.0, 0.0] for i, name in enumerate(names)
        }
        task["formations"]["abreast"]["slots_body_m"] = {
            name: [0.0, -5.4 + i * 3.6, 0.0] for i, name in enumerate(names)
        }
        frames = build_reference_trajectory(task)
        self.assertTrue(evaluate(task, frames)["success"])
        del task["formations"]["column"]["slots_body_m"]["Drone4"]
        with self.assertRaisesRegex(ValueError, "slots"):
            evaluate(task, frames)

    def test_permuted_drone_order_passes(self):
        """Any drone-to-slot assignment in column and abreast line must PASS."""
        task = make_task()
        frames = build_reference_trajectory(task)
        perm = dict(zip(NAMES, NAMES[1:] + NAMES[:1], strict=True))
        permuted = copy.deepcopy(frames)
        for f in permuted:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_wider_and_narrower_valid_abreast_spans_pass(self):
        """Scale-tolerant abreast span: narrower 9.0m and wider 11.0m both PASS."""
        task = make_task()
        narrower = build_custom_trajectory(
            task,
            col_offsets_s=(3.0, 0.0, -3.0),
            line_offsets_r=(-4.5, 0.0, 4.5),
            z_offset=0.0,
        )
        res_narrow = evaluate(task, narrower)
        self.assertTrue(res_narrow["success"], res_narrow)
        self.assertAlmostEqual(res_narrow["final"]["lateral_span_m"], 9.0, places=2)

        wider = build_custom_trajectory(
            task,
            col_offsets_s=(3.2, 0.0, -3.2),
            line_offsets_r=(-5.5, 0.0, 5.5),
            z_offset=0.5,
        )
        res_wide = evaluate(task, wider)
        self.assertTrue(res_wide["success"], res_wide)
        self.assertAlmostEqual(res_wide["final"]["lateral_span_m"], 11.0, places=2)

    def test_stopping_during_morph_rejected(self):
        """Pausing/hovering mid-morph downstream of alley must fail morph_forward_speed_maintained."""
        task = make_task()
        frames = build_reference_trajectory(task)
        stopped = copy.deepcopy(frames)
        site = task["site"]
        freeze_idx = next(
            i for i, f in enumerate(stopped)
            if sum(world_to_route(site, f["agents"][n]["position_world_ned_m"])[0] for n in NAMES) / len(NAMES)
            >= site["morph_start_forward_m"] + 7.0
        )
        frozen_agents = copy.deepcopy(stopped[freeze_idx]["agents"])
        for n in NAMES:
            frozen_agents[n]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        for k in range(20):
            if freeze_idx + k < len(stopped):
                for n in NAMES:
                    stopped[freeze_idx + k]["agents"][n]["position_world_ned_m"] = list(
                        frozen_agents[n]["position_world_ned_m"]
                    )
                    stopped[freeze_idx + k]["agents"][n]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        res = evaluate(task, stopped)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["morph_forward_speed_maintained"])

    def test_morphing_before_passage_rejected(self):
        """Expanding into abreast line upstream of or inside alley must fail column_maintained_through_passage."""
        task = make_task()
        early = build_custom_trajectory(
            task,
            col_offsets_s=(3.0, 0.0, -3.0),
            line_offsets_r=(-4.5, 0.0, 4.5),
            morph_start=10.0,
            morph_done=24.0,
        )
        res = evaluate(task, early)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["column_maintained_through_passage"])

    def test_clipping_passage_rejected(self):
        """Flying outside alley opening or colliding with passage must fail."""
        task = make_task()
        frames = build_reference_trajectory(task)

        site = task["site"]
        passage = site["passage"]
        low, high = passage["forward_range_m"]
        wall_clip = copy.deepcopy(frames)
        for f in wall_clip:
            agent = f["agents"]["Drone2"]
            forward, _, up = world_to_route(site, agent["position_world_ned_m"])
            if low <= forward <= high:
                offset = [forward, passage["right_range_m"][0] - 1.0, up]
                agent["position_world_ned_m"] = body_slot_to_ned(site["origin_ned_m"], site["heading_deg"], offset)
        res_wall = evaluate(task, wall_clip)
        self.assertFalse(res_wall["success"])
        self.assertFalse(res_wall["checks"]["column_maintained_through_passage"])

        col_clip = copy.deepcopy(frames)
        passage_idx = next(
            i for i, f in enumerate(col_clip)
            if low <= world_to_route(site, f["agents"]["Drone1"]["position_world_ned_m"])[0] <= high
        )
        col_clip[passage_idx]["agents"]["Drone1"]["collision"] = True
        res_col = evaluate(task, col_clip)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["collision_free"])

    def test_no_expansion_or_insufficient_post_cruise_rejected(self):
        """Staying in single-file column past passage or stopping right after morph without forward cruise must fail."""
        task = make_task()
        no_morph = build_custom_trajectory(
            task,
            col_offsets_s=(3.0, 0.0, -3.0),
            line_offsets_r=(-4.5, 0.0, 4.5),
            morph_start=90.0,
            morph_done=110.0,
        )
        res_no = evaluate(task, no_morph)
        self.assertFalse(res_no["success"])
        self.assertFalse(res_no["checks"]["abreast_line_formed_downstream"])
        self.assertFalse(res_no["checks"]["ordered_milestones_reached"])

        # Short post-morph cruise (< 8.0 m)
        short_end = task["site"]["morph_done_forward_m"] + 2.0
        short_post = build_custom_trajectory(
            task,
            col_offsets_s=(3.0, 0.0, -3.0),
            line_offsets_r=(-4.5, 0.0, 4.5),
            end=short_end,
        )
        res_short = evaluate(task, short_post)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["continued_abreast_forward_cruise"])

    def test_unsafe_separation_downwash_and_agl_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)

        sep_f = copy.deepcopy(frames)
        sep_f[120]["agents"]["Drone2"]["position_world_ned_m"] = list(
            sep_f[120]["agents"]["Drone1"]["position_world_ned_m"]
        )
        res_sep = evaluate(task, sep_f)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation_and_downwash"])

        agl_f = copy.deepcopy(frames)
        for n in NAMES:
            agl_f[120]["agents"][n]["position_world_ned_m"][2] = -13.0  # > max_agl_m & above passage
        res_agl = evaluate(task, agl_f)
        self.assertFalse(res_agl["success"])
        self.assertFalse(res_agl["checks"]["altitude_and_corridor_clearance"])

    def test_demo_view_and_video_sink_contract(self):
        task = make_task()
        frames = build_reference_trajectory(task)[::4]
        res = evaluate(task, build_reference_trajectory(task))
        with tempfile.TemporaryDirectory(prefix="l1-5-demo-") as tmp:
            sink = VideoSink(Path(tmp) / "demo", *STREAM_SIZES["demo"], nominal_hz=5)
            zero = frames[0]["simulation_timestamp_ns"]
            base_720 = np.full((720, 1280, 3), 48, np.uint8)
            trails = {n: [] for n in NAMES}
            try:
                for f in frames:
                    imgs = {n: base_720 for n in (*NAMES, "overview")}
                    for n in NAMES:
                        trails[n].append(f["agents"][n]["position_world_ned_m"][:2])
                    demo = demo_view(
                        imgs, task, f["agents"], (f["simulation_timestamp_ns"] - zero) / 1e9,
                        res["phases"], trails=trails, post_cruise_dist_m=10.0,
                    )
                    sink.add(demo.tobytes(), f["simulation_timestamp_ns"], zero, raw_rgb=True)
            finally:
                sink.close()
            self.assertTrue((Path(tmp) / "demo" / "video.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
