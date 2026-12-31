"""Comprehensive positive and adversarial negative unit tests for CoFly-S L2-12 (Behavioral Leapfrog Advance)."""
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
    TOTAL_MOTION_S,
    DemoVideoWriter,
    reference_ned,
    reference_yaw_deg,
    render_demo_frame,
)
from evaluator import (
    NAMES,
    _corridor_axes,
    euler_zyx_to_quat,
    evaluate,
    load_task_spec,
    ned_m_to_ue_cm,
    projection,
    ue_cm_to_ned_m,
)
from run_benchmark import validate_probe


def make_frame(
    task,
    index,
    stamp_ns,
    positions_ned,
    *,
    prev_positions_ned=None,
    dt_s=0.1,
    yaw_deg=None,
    yaws_deg=None,
    collision=False,
):
    pitch_deg = float(task["camera"]["mount_pitch_deg"])
    hfov_deg = float(task["camera"]["hfov_deg"])
    size_px = list(task["camera"]["size_px"])
    default_yaw = float(task["corridor"]["corridor_yaw_deg"]) if yaw_deg is None else float(yaw_deg)
    agents = {}
    for name in NAMES:
        pos = list(positions_ned[name])
        y_deg = float(yaws_deg[name]) if yaws_deg is not None else default_yaw
        body_q = euler_zyx_to_quat(0.0, 0.0, y_deg)
        cam_q = euler_zyx_to_quat(0.0, pitch_deg, y_deg)
        if prev_positions_ned is not None and dt_s > 0:
            vel = [(pos[k] - prev_positions_ned[name][k]) / dt_s for k in range(3)]
        else:
            vel = [0.0, 0.0, 0.0]
        agents[name] = {
            "position_world_ned_m": pos,
            "position_ue_cm": ned_m_to_ue_cm(pos),
            "velocity_world_ned_mps": vel,
            "quaternion_xyzw": body_q,
            "yaw_deg": y_deg,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": cam_q,
                "hfov_deg": hfov_deg,
                "size_px": size_px,
                "pitch_deg": pitch_deg,
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * 0.1, "agents": agents}


def retime(frames):
    zero = frames[0]["simulation_timestamp_ns"]
    for i, f in enumerate(frames):
        stamp = zero + i * 100_000_000
        f["frame"] = i
        f["t_s"] = i * 0.1
        f["simulation_timestamp_ns"] = stamp
        for ag in f["agents"].values():
            ag["camera"]["simulation_timestamp_ns"] = stamp
    return frames


def recompute_velocities(frames, dt_s=0.1):
    for i, f in enumerate(frames):
        for name in NAMES:
            if i == 0:
                f["agents"][name]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
            else:
                p0 = frames[i - 1]["agents"][name]["position_world_ned_m"]
                p1 = f["agents"][name]["position_world_ned_m"]
                f["agents"][name]["velocity_world_ned_mps"] = [(p1[k] - p0[k]) / dt_s for k in range(3)]
    return frames


def _corridor_pt(task, s_fwd, s_perp, z_ned=None):
    ox, oy, cruise_z = task["corridor"]["origin_ned_m"]
    ufx, ufy = task["corridor"]["axis_unit_xy"]
    upx, upy = task["corridor"]["perp_unit_xy"]
    return [ox + s_fwd * ufx + s_perp * upx, oy + s_fwd * ufy + s_perp * upy,
            cruise_z if z_ned is None else float(z_ned)]


def build_leapfrog_trajectory(
    task,
    *,
    pair1=("Drone1", "Drone2"),
    pair2=("Drone3", "Drone4"),
    pair1_perps=(-5.0, -2.0),
    pair2_perps=(2.0, 5.0),
    stops_fwd=(10.0, 24.0, 33.0),
    rally_slots=None,
    rally_yaws=None,
    hold_frames=12,
    rally_hold_frames=18,
):
    """Build a parameterized clean leapfrog + destination-abreast trajectory for testing invariance."""
    zero = 1_000_000_000_000
    step_ns = 100_000_000
    frames = []
    idx = 0
    prev_pos = None
    cor_yaw = float(task["corridor"]["corridor_yaw_deg"])

    def push(pos_map, yaws_map=None):
        nonlocal idx, prev_pos
        frames.append(
            make_frame(
                task,
                idx,
                zero + idx * step_ns,
                pos_map,
                prev_positions_ned=prev_pos,
                yaw_deg=cor_yaw,
                yaws_deg=yaws_map,
            )
        )
        prev_pos = {n: list(pos_map[n]) for n in NAMES}
        idx += 1

    def interp(p_from, p_to, steps, y_from=None, y_to=None):
        for k in range(1, steps + 1):
            u = k / float(steps)
            pos = {n: [p_from[n][i] + u * (p_to[n][i] - p_from[n][i]) for i in range(3)] for n in NAMES}
            ymap = None
            if y_from is not None and y_to is not None:
                ymap = {}
                for n in NAMES:
                    dy = ((y_to[n] - y_from[n] + 180.0) % 360.0) - 180.0
                    ymap[n] = y_from[n] + u * dy
            push(pos, ymap)

    def make_pose(s1, s2):
        return {
            pair1[0]: _corridor_pt(task, s1, pair1_perps[0]),
            pair1[1]: _corridor_pt(task, s1, pair1_perps[1]),
            pair2[0]: _corridor_pt(task, s2, pair2_perps[0]),
            pair2[1]: _corridor_pt(task, s2, pair2_perps[1]),
        }

    stg = make_pose(0.0, 0.0)
    p1 = make_pose(stops_fwd[0], 0.0)
    p2 = make_pose(stops_fwd[0], stops_fwd[1])
    p3 = make_pose(stops_fwd[2], stops_fwd[1])

    if rally_slots is None:
        left, right = sorted((pair1, pair2), key=lambda pair: pair1_perps[0] if pair == pair1 else pair2_perps[0])
        ral = {n: _corridor_pt(task, 36, off)
               for n, off in zip((*left, *right), (-4.5, -1.5, 1.5, 4.5))}
    else:
        ral = rally_slots
    if rally_yaws is None:
        rally_yaws = {n: cor_yaw for n in NAMES}
    cor_yaws = {n: cor_yaw for n in NAMES}

    for _ in range(3):
        push(stg)
    interp(stg, p1, 6)
    for _ in range(hold_frames):
        push(p1)
    interp(p1, p2, 10)
    for _ in range(hold_frames):
        push(p2)
    interp(p2, p3, 10)
    for _ in range(hold_frames):
        push(p3)
    interp(p3, ral, 8, y_from=cor_yaws, y_to=rally_yaws)
    for _ in range(rally_hold_frames):
        push(ral, yaws_map=rally_yaws)
    return frames


class CoflyL212EvaluatorTests(unittest.TestCase):
    def test_geometry_probe_requires_facade_hits_and_side_street_reveal(self):
        task = load_task_spec()
        expected_views = {"Drone1_initial": [0, 0, 0]}
        hit = {"error_m": 0.03, "component": "native facade"}
        report = {
            "visibility": {"Drone1_initial": [hit, hit, None]},
            "obstacles": [],
            "ground_clearance_m": [12.0],
            "side_street": {"blocked_from_ned_m": "native corner", "clear_from_ned_m": None},
        }
        validate_probe(task, report, expected_views, terminal=False)
        report["side_street"]["clear_from_ned_m"] = "native corner"
        with self.assertRaisesRegex(ValueError, "side-street occlusion"):
            validate_probe(task, report, expected_views, terminal=False)
        report["visibility"]["Drone1_initial"][1] = {"error_m": 2.0, "component": "foreground"}
        with self.assertRaisesRegex(ValueError, "facade is obscured"):
            validate_probe(task, report, expected_views, terminal=True)

    def test_nominal_leapfrog_and_destination_rally_passes(self):
        task = load_task_spec()
        for pt in ([-2425.73, 1553.90, 2000.0], [-3200.0, -2500.0, 2000.0]):
            rt = ned_m_to_ue_cm(ue_cm_to_ned_m(pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=5)
        frames = build_leapfrog_trajectory(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertGreaterEqual(res["role_swaps"], 2)
        self.assertGreaterEqual(res["step1_hold_s"], 1.0)
        self.assertTrue(all(h >= 1.0 for h in res["swap_hold_durations_s"]))
        self.assertGreaterEqual(res["rally_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_leapfrog_lane_gap_m"], 2.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertGreaterEqual(res["min_agl_m"], 6.0)
        self.assertEqual(res["downwash_violations"], 0)

    def test_prompt_length_and_clean_milestones(self):
        task = load_task_spec()
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(task["prompt_zh"], task["instruction_zh"])
        self.assertEqual(len(task["milestones_zh"]), len(task["milestone_order"]))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone", "GroupA", "GroupB", "LaneA", "LaneB", "P0", "P1", "P2", "P3", "T1", "T2"):
                self.assertNotIn(forbidden, ms)
            self.assertIsNone(re.search(r"-?\d+\.\d+", ms), f"Numeric coord found in milestone: {ms}")

    def test_swapped_teams_and_east_lane_first_passes(self):
        """Permuting drone IDs across non-trivial pairs AND starting with East lane first must PASS."""
        task = load_task_spec()
        # Non-trivial partition ({D1, D3} vs {D2, D4}) with East lane advancing first
        frames = build_leapfrog_trajectory(
            task,
            pair1=("Drone1", "Drone3"),
            pair2=("Drone2", "Drone4"),
            pair1_perps=(2.0, 5.0),
            pair2_perps=(-5.0, -2.0),
        )
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(set(res["inferred_groups"]["first_pair"]), {"Drone1", "Drone3"})
        self.assertEqual(set(res["inferred_groups"]["second_pair"]), {"Drone2", "Drone4"})
        self.assertGreaterEqual(res["role_swaps"], 2)

    def test_shifted_intermediate_stops_and_free_destination_rally_passes(self):
        """Shifted intermediate stop positions + narrower lane spacing + shifted free-centroid destination rally must PASS."""
        task = load_task_spec()
        destination_c = task["landmarks"]["dest_landmark"]["center_world_ned_m"]
        ral = {n: _corridor_pt(task, 36, off, -12.5)
               for n, off in zip(NAMES, (-5.25, -1.75, 1.75, 5.25))}
        yaws = {
            n: math.degrees(math.atan2(destination_c[1] - p[1], destination_c[0] - p[0]))
            for n, p in ral.items()
        }
        mean_yaw = math.degrees(
            math.atan2(
                sum(math.sin(math.radians(y)) for y in yaws.values()),
                sum(math.cos(math.radians(y)) for y in yaws.values()),
            )
        )
        uniform_yaws = {n: mean_yaw for n in NAMES}

        frames = build_leapfrog_trajectory(
            task,
            pair1=("Drone1", "Drone2"),
            pair2=("Drone3", "Drone4"),
            pair1_perps=(-4.2, -1.7),
            pair2_perps=(1.5, 4.0),  # lane gap = 3.2m (>= 2.5m)
            stops_fwd=(8.5, 19.0, 31.0),  # shifted intermediate stops instead of (13, 26, 39)
            rally_slots=ral,
            rally_yaws=uniform_yaws,
        )
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["role_swaps"], 2)

    def test_simultaneous_advance_without_overwatch_hold_fails(self):
        """Adversarial negative 1: Both pairs advance simultaneously or move before overwatch hold completes."""
        task = load_task_spec()

        # 1a: Both pairs advance together from staging
        base = build_leapfrog_trajectory(task)
        sim_frames = copy.deepcopy(base[:3])
        idx = 3
        zero = sim_frames[0]["simulation_timestamp_ns"]
        for k in range(1, 20):
            s_a = 1.8 * k
            s_b = 1.6 * k
            pos = {
                "Drone1": _corridor_pt(task, s_a, -5.0),
                "Drone2": _corridor_pt(task, s_a, -2.0),
                "Drone3": _corridor_pt(task, s_b, 2.0),
                "Drone4": _corridor_pt(task, s_b, 5.0),
            }
            sim_frames.append(make_frame(task, idx, zero + idx * 100_000_000, pos))
            idx += 1
        recompute_velocities(sim_frames)
        res_1a = evaluate(task, sim_frames)
        self.assertFalse(res_1a["success"])
        self.assertFalse(res_1a["checks"]["no_simultaneous_advance_overwatch_hold"])

        # 1b: Pair 2 departs before Pair 1 finishes >= 1.0 s hold in Step 1 (cuts 8 frames from Step 1 hold)
        early_s2 = recompute_velocities(retime(copy.deepcopy(base[:12] + base[20:])))
        res_1b = evaluate(task, early_s2)
        self.assertFalse(res_1b["success"])
        self.assertFalse(res_1b["checks"]["no_simultaneous_advance_overwatch_hold"])

        # 1c: Stationary overwatch pair moves during Swap #1 overtake
        moving_ow = copy.deepcopy(base)
        for i in range(23, 30):
            for dn in ("Drone1", "Drone2"):
                p = moving_ow[i]["agents"][dn]["position_world_ned_m"]
                p[1] -= 0.8 * (i - 22)  # creeps south at 8 m/s while being overtaken!
        recompute_velocities(moving_ow)
        res_1c = evaluate(task, moving_ow)
        self.assertFalse(res_1c["success"])
        self.assertFalse(res_1c["checks"]["no_simultaneous_advance_overwatch_hold"])

    def test_fewer_than_two_lead_swaps_fails(self):
        """Adversarial negative 2: Only 1 lead swap (or 0 swaps) before destination rally must FAIL."""
        task = load_task_spec()
        base = build_leapfrog_trajectory(task)
        # Take frames up to end of Swap #1 hold (frame 3+6+12+10+12 = 43), then jump straight to rally (skip Swap #2)
        prefix = copy.deepcopy(base[:43])
        p_last = {n: list(prefix[-1]["agents"][n]["position_world_ned_m"]) for n in NAMES}
        ral = {n: _corridor_pt(task, 36, off) for n, off in zip(NAMES, (-4.5, -1.5, 1.5, 4.5))}
        cor_yaw = float(task["corridor"]["corridor_yaw_deg"])
        zero = prefix[0]["simulation_timestamp_ns"]
        idx = len(prefix)
        for k in range(1, 9):
            u = k / 8.0
            pos = {n: [p_last[n][i] + u * (ral[n][i] - p_last[n][i]) for i in range(3)] for n in NAMES}
            ymap = {n: cor_yaw for n in NAMES}
            prefix.append(make_frame(task, idx, zero + idx * 100_000_000, pos, yaws_deg=ymap))
            idx += 1
        for _ in range(18):
            prefix.append(make_frame(task, idx, zero + idx * 100_000_000, ral, yaw_deg=cor_yaw))
            idx += 1
        recompute_velocities(prefix)
        res = evaluate(task, prefix)
        self.assertFalse(res["success"])
        self.assertLess(res["role_swaps"], 2)
        self.assertFalse(res["checks"]["two_lead_swaps_completed"])

    def test_lane_overlap_separation_downwash_agl_collision_fails(self):
        """Adversarial negative 3: Lane overlap, separation < 2m, downwash, AGL < 6m, collision must FAIL."""
        task = load_task_spec()
        base = build_leapfrog_trajectory(task)

        # 3a: Lane overlap during Swap #1 overtake (Pair 2 shifts laterally into Pair 1's lane)
        overlap = copy.deepcopy(base)
        for i in range(22, 31):
            s_cur = 13.0
            overlap[i]["agents"]["Drone3"]["position_world_ned_m"] = _corridor_pt(task, s_cur, -4.0)
            overlap[i]["agents"]["Drone4"]["position_world_ned_m"] = _corridor_pt(task, s_cur, -1.0)
        res_overlap = evaluate(task, overlap)
        self.assertFalse(res_overlap["success"])
        self.assertFalse(res_overlap["checks"]["parallel_lane_separation"])

        # 3b: Separation < 2.0m
        bad_sep = copy.deepcopy(base)
        bad_sep[25]["agents"]["Drone2"]["position_world_ned_m"] = list(
            bad_sep[25]["agents"]["Drone1"]["position_world_ned_m"]
        )
        self.assertFalse(evaluate(task, bad_sep)["checks"]["separation"])

        # 3c: Downwash violation
        bad_dw = copy.deepcopy(base)
        p1 = bad_dw[25]["agents"]["Drone1"]["position_world_ned_m"]
        bad_dw[25]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.1, p1[1], p1[2] - 1.8]
        res_dw = evaluate(task, bad_dw)
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        # Put one drone just above the road.
        low_agl = copy.deepcopy(base)
        low_agl[25]["agents"]["Drone1"]["position_world_ned_m"][2] = task["site"]["ground_z_ned_m"] - 4
        res_agl = evaluate(task, low_agl)
        self.assertFalse(res_agl["success"])
        self.assertFalse(res_agl["checks"]["agl_safety"])

        # 3e: Collision flag
        bad_col = copy.deepcopy(base)
        bad_col[25]["agents"]["Drone4"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

    def test_missing_final_destination_abreast_hover_fails(self):
        """Adversarial negative 4: Missing rally, off-destination rally, wrong yaw (destination out of FOV), or non-abreast."""
        task = load_task_spec()
        base = build_leapfrog_trajectory(task)

        # 4a: Stops after Swap #2 without converging to destination abreast
        no_rally = copy.deepcopy(base[:64])
        res_no = evaluate(task, no_rally)
        self.assertFalse(res_no["success"])
        self.assertFalse(res_no["checks"]["destination_abreast_rally_hold"])

        # 4b: Forms 4-drone abreast at mid-yard far from destination (dist > 30m)
        mid_yard_ral = {n: _corridor_pt(task, 12, off) for n, off in zip(NAMES, (-4.5, -1.5, 1.5, 4.5))}
        frames_far = build_leapfrog_trajectory(task, rally_slots=mid_yard_ral)
        res_far = evaluate(task, frames_far)
        self.assertFalse(res_far["success"])
        self.assertFalse(res_far["checks"]["destination_abreast_rally_hold"])

        # 4c: Forms 4-drone abreast in front of destination but faces away from it.
        facing_away = task["corridor"]["corridor_yaw_deg"] + 180.0
        frames_away = build_leapfrog_trajectory(task, rally_yaws={n: facing_away for n in NAMES})
        res_away = evaluate(task, frames_away)
        self.assertFalse(res_away["success"])
        self.assertFalse(res_away["checks"]["destination_abreast_rally_hold"])

        # 4d: Forms 2x2 square in front of destination instead of 4-drone line-abreast
        box_ral = {n: _corridor_pt(task, along, off)
                   for n, (along, off) in zip(NAMES, ((33, -2), (33, 2), (37, -2), (37, 2)))}
        frames_box = build_leapfrog_trajectory(task, rally_slots=box_ral)
        res_box = evaluate(task, frames_box)
        self.assertFalse(res_box["success"])
        self.assertFalse(res_box["checks"]["destination_abreast_rally_hold"])

    def test_controller_reference_trajectory_and_demo_video_roundtrip(self):
        task = load_task_spec()
        ov = task["overview_camera"]
        ov_ned = ov["eye_ned_m"]
        dx, dy, dz = (b - a for a, b in zip(ov_ned, ov["look_ned_m"]))
        ov_q = euler_zyx_to_quat(0, -math.degrees(math.atan2(dz, math.hypot(dx, dy))), math.degrees(math.atan2(dy, dx)))
        zero = 1_000_000_000_000
        step_ns = round(STEP * 1e9)
        frames = []
        n_frames = int(round(TOTAL_MOTION_S * HZ)) + 1
        prev_pos = None
        for i in range(n_frames):
            t_s = i * STEP
            pos = {n: reference_ned(task, n, t_s).tolist() for n in NAMES}
            yaws = {n: reference_yaw_deg(task, n, t_s) for n in NAMES}
            for n in NAMES:
                p = projection(pos[n], ov_ned, ov_q, ov["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} out of overview at t={t_s:.2f}s: {p}")
            frames.append(
                make_frame(task, i, zero + i * step_ns, pos, prev_positions_ned=prev_pos, dt_s=STEP, yaws_deg=yaws)
            )
            prev_pos = pos

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["min_separation_m"], 2.4)
        site = task["site"]
        self.assertAlmostEqual(res["min_agl_m"], site["ground_z_ned_m"] + site["cruise_alt_up_m"])
        self.assertEqual(res["downwash_violations"], 0)

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {k: np.full((720, 1280, 3), [30, 50, 70], np.uint8) for k in ("overview", *NAMES)}
            for f in frames[:5]:
                bgr = render_demo_frame(imgs, task, f["agents"], f["t_s"], res["milestones"])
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
