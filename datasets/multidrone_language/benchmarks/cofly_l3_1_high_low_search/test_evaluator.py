"""Positive and adversarial negative unit tests for CoFly-S L3-1 High-Low Search & Verify."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from controller import HZ, STEP, DemoVideoWriter, SearchVerifyPlanner, render_demo_frame
from person_visibility import person_silhouette
from evaluator import (
    NAMES,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    inward_yaw_deg,
    load_task_spec,
    ned_m_to_ue_cm,
    projection,
    ring_point_ned,
    ue_cm_to_ned_m,
)


def make_frame(task, index, stamp_ns, pos_map, yaw_map, *, prev_pos_map=None, dt_s=0.1, collision=False):
    pitch_deg = float(task["camera"]["mount_pitch_deg"])
    hfov_deg = float(task["camera"]["hfov_deg"])
    size_px = list(task["camera"]["size_px"])
    agents = {}
    for name in NAMES:
        pos = list(pos_map[name])
        yaw_deg = float(yaw_map[name])
        if prev_pos_map is not None and dt_s > 0:
            vel = [(pos[k] - prev_pos_map[name][k]) / dt_s for k in range(3)]
        else:
            vel = [0.0, 0.0, 0.0]
        agents[name] = {
            "position_world_ned_m": pos,
            "position_ue_cm": ned_m_to_ue_cm(pos),
            "velocity_world_ned_mps": vel,
            "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw_deg),
            "yaw_deg": yaw_deg,
            "collision": collision,
            "camera": {
                "person_framed": True,
                "position_world_ned_m": pos,
                "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw_deg),
                "hfov_deg": hfov_deg,
                "size_px": size_px,
                "pitch_deg": pitch_deg,
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * dt_s, "agents": agents}


def simulate_planner_trajectory():
    task = load_task_spec()
    planner = SearchVerifyPlanner(task)
    zero = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    frames = []
    prev_pos = None

    for idx in range(int(78.0 * HZ)):
        t_s = idx * STEP
        stamp = zero + idx * step_ns
        des_pos, _, des_yaw = planner.desired_state_ned(t_s)
        pos_map = {n: des_pos[n].tolist() for n in NAMES}
        yaw_map = {n: float(des_yaw[n]) for n in NAMES}
        frame = make_frame(task, idx, stamp, pos_map, yaw_map, prev_pos_map=prev_pos, dt_s=STEP)
        prev_pos = pos_map
        fm = frame_metrics(task, frame["agents"])
        emitted = planner.step(idx, t_s, stamp, frame["agents"], fm)
        if emitted:
            frame["events"] = emitted
        frames.append(frame)
        if planner.rally_hold_start_s is not None and t_s - planner.rally_hold_start_s >= 2.0:
            break

    return task, {"task_id": "L3-1", "hz": HZ, "events": planner.events, "frames": frames}


class CoflyL31EvaluatorTests(unittest.TestCase):
    def test_native_depth_silhouette_rejects_wall_and_hidden_person(self):
        def project(point):
            return {"in_frame": True, "u": 0.5 + point[1] / 4, "v": 0.5 + point[2] / 4}

        depth = np.full((180, 240), 8.0)
        depth[65:118, 109:131] = 5.0
        observation = person_silhouette(depth, [0, 0, 0], [5, 0, 0], project, 35, 70)
        self.assertTrue(observation["person_framed"])
        self.assertFalse(person_silhouette(np.full_like(depth, 5.0), [0, 0, 0], [5, 0, 0], project, 35, 70)["person_framed"])
        self.assertFalse(person_silhouette(np.full_like(depth, 3.0), [0, 0, 0], [5, 0, 0], project, 35, 70)["person_framed"])

    def test_prompt_and_milestones_short_and_clean(self):
        task = load_task_spec()
        self.assertLessEqual(len(task["prompt_zh"]), 60)
        self.assertEqual(len(task["milestones_zh"]), len(task["milestone_order"]))
        forbidden = ("Drone1", "Drone2", "Drone3", "Drone4", "`", "摩托车", "石阶")
        for text in (task["prompt_zh"], *task["milestones_zh"]):
            for tok in forbidden:
                self.assertNotIn(tok, text, f"Forbidden token {tok!r} in {text!r}")

    def test_autonomous_planning_alternate_verify_angle_and_event_free_pass(self):
        """Event-free search with alternate verification and measured rendezvous."""
        task, traj = simulate_planner_trajectory()
        auto = copy.deepcopy(traj)
        auto["events"] = []
        for f in auto["frames"]:
            f.pop("events", None)

        self.assertTrue(evaluate(task, auto)["success"])
        # The same flight cannot pass with an unobserved person.
        no_person = copy.deepcopy(auto)
        for frame in no_person["frames"]:
            for agent in frame["agents"].values():
                agent["camera"]["person_framed"] = False
        self.assertFalse(evaluate(task, no_person)["checks"]["s2_verified_true_target_close_and_accurate"])

        # Also test reversed CW search & custom R=17m, z=210m, custom verifier angle with S1/S2 FOV
        cw_frames = []
        zero = 1_000_000_000_000
        step_ns = 100_000_000
        cxy = task["search_zone"]["center_ned_m"][:2]
        s1_pos = task["suspects"]["S1"]["pos_ned_m"]
        s2_pos = task["suspects"]["S2"]["pos_ned_m"]
        s1_az = task["suspects"]["S1"]["azimuth_from_center_deg"]  # ~151.4
        s2_az = task["suspects"]["S2"]["azimuth_from_center_deg"]  # ~17.4
        ov1_pos = task["phases"]["staging"]["Drone1"]["world_ned_m"]
        ov2_pos = task["phases"]["staging"]["Drone2"]["world_ned_m"]
        ov1_yaw = task["phases"]["staging"]["Drone1"]["yaw_deg"]
        ov2_yaw = task["phases"]["staging"]["Drone2"]["yaw_deg"]
        d4_standby = task["phases"]["standby_mid_drone4"]["world_ned_m"]

        def _push_frame(d3_pos, d3_yaw, d4_pos, d4_yaw, d12_pos=None, d12_yaw=None):
            idx = len(cw_frames)
            stamp = zero + idx * step_ns
            p1, y1 = (d12_pos[0], d12_yaw[0]) if d12_pos else (ov1_pos, ov1_yaw)
            p2, y2 = (d12_pos[1], d12_yaw[1]) if d12_pos else (ov2_pos, ov2_yaw)
            prev = cw_frames[-1]["agents"] if cw_frames else None
            prev_m = {n: prev[n]["position_world_ned_m"] for n in NAMES} if prev else None
            fr = make_frame(
                task,
                idx,
                stamp,
                {"Drone1": p1, "Drone2": p2, "Drone3": d3_pos, "Drone4": d4_pos},
                {"Drone1": y1, "Drone2": y2, "Drone3": d3_yaw, "Drone4": d4_yaw},
                prev_pos_map=prev_m,
                dt_s=0.1,
            )
            cw_frames.append(fr)

        # Start at staging frame 0
        _push_frame(
            task["phases"]["staging"]["Drone3"]["world_ned_m"],
            task["phases"]["staging"]["Drone3"]["yaw_deg"],
            task["phases"]["staging"]["Drone4"]["world_ned_m"],
            task["phases"]["staging"]["Drone4"]["yaw_deg"],
        )
        # Searcher moves to R=17m, z=210m and sweeps CW from 100 -> 151.4 (via 100->17.4->0->270->151.4)
        # Sweep CW from 100 -> 151.4? Wait: CW from 100 -> 17 -> 360 -> 151 passes S2 first, or start CW from 180 -> 151.4 (S1) -> 17.4 (S2) -> 0!
        # Keep staging at 100 -> sweep CCW 100 -> 151.4 at R=17m, z=210m (tests non-21m/non-208m + custom verify angle!)
        r_alt, z_alt = 17.5, 210.0
        for k in range(1, 25):
            u = k / 24.0
            r_k = 21.0 + u * (r_alt - 21.0)
            z_k = 208.0 + u * (z_alt - 208.0)
            az_k = 100.0 + u * (s1_az - 100.0)
            p3 = ring_point_ned(cxy, r_k, az_k, z_k)
            _push_frame(p3, inward_yaw_deg(cxy, p3[:2]), d4_standby, 0.0)
        # Pause at S1 breakpoint (already >= 6m from S1? S1 is r=12.5m, p3 at r=19m -> 6.5m! Use r_alt=19.0m)
        p3_bp = ring_point_ned(cxy, 19.0, s1_az, z_alt)
        for _ in range(10):
            _push_frame(p3_bp, inward_yaw_deg(cxy, p3_bp[:2]), d4_standby, 0.0)
        # Verifier approaches S1 from a custom SE angle (4.2m SE of S1, 3.0m above ground)
        s1_custom_ver = [s1_pos[0] + 3.0, s1_pos[1] - 3.0, s1_pos[2] - 3.0]
        s1_custom_yaw = inward_yaw_deg(s1_pos[:2], s1_custom_ver[:2])
        for _ in range(16):
            _push_frame(p3_bp, inward_yaw_deg(cxy, p3_bp[:2]), s1_custom_ver, s1_custom_yaw)
        # Resume CCW from S1 to S2 at R=19.0m, z=210.0m
        arc_s1_s2 = (s2_az - s1_az) % 360.0
        for k in range(1, 70):
            az_k = (s1_az + (k / 69.0) * arc_s1_s2) % 360.0
            p3 = ring_point_ned(cxy, 19.0, az_k, z_alt)
            _push_frame(p3, inward_yaw_deg(cxy, p3[:2]), d4_standby, 0.0)
        # Vacate S2 past S2 by 25 deg
        for k in range(1, 15):
            az_k = (s2_az + (k / 14.0) * 25.0) % 360.0
            p3 = ring_point_ned(cxy, 19.0, az_k, z_alt)
            _push_frame(p3, inward_yaw_deg(cxy, p3[:2]), d4_standby, 0.0)
        p3_post = ring_point_ned(cxy, 19.0, s2_az + 25.0, z_alt)
        # Verifier approaches S2 from custom NE angle
        s2_custom_ver = [s2_pos[0] + 3.0, s2_pos[1] + 3.0, s2_pos[2] - 2.5]
        s2_custom_yaw = inward_yaw_deg(s2_pos[:2], s2_custom_ver[:2])
        for _ in range(16):
            _push_frame(p3_post, inward_yaw_deg(cxy, p3_post[:2]), s2_custom_ver, s2_custom_yaw)
        rally = task["phases"]["rally"]
        for _ in range(22):
            _push_frame(rally["Drone3"]["world_ned_m"], rally["Drone3"]["yaw_deg"],
                        rally["Drone4"]["world_ned_m"], rally["Drone4"]["yaw_deg"])
        res_cw = evaluate(task, {"frames": cw_frames})
        self.assertTrue(res_cw["success"], res_cw)

    def test_direct_s2_discovery_option_a_passes_and_unverified_fails(self):
        """Option A: CW search that directly discovers & verifies true target S2 without hitting decoy S1 passes."""
        task = load_task_spec()
        frames = []
        zero = 1_000_000_000_000
        step_ns = 100_000_000
        cxy = task["search_zone"]["center_ned_m"][:2]
        s2_pos = task["suspects"]["S2"]["pos_ned_m"]
        s2_az = task["suspects"]["S2"]["azimuth_from_center_deg"]  # ~17.4 deg
        ov1_pos = task["phases"]["staging"]["Drone1"]["world_ned_m"]
        ov2_pos = task["phases"]["staging"]["Drone2"]["world_ned_m"]
        ov1_yaw = task["phases"]["staging"]["Drone1"]["yaw_deg"]
        ov2_yaw = task["phases"]["staging"]["Drone2"]["yaw_deg"]
        d4_standby = task["phases"]["standby_mid_drone4"]["world_ned_m"]

        def _push(d3_pos, d3_yaw, d4_pos, d4_yaw, d12_pos=None, d12_yaw=None):
            idx = len(frames)
            stamp = zero + idx * step_ns
            p1, y1 = (d12_pos[0], d12_yaw[0]) if d12_pos else (ov1_pos, ov1_yaw)
            p2, y2 = (d12_pos[1], d12_yaw[1]) if d12_pos else (ov2_pos, ov2_yaw)
            prev = frames[-1]["agents"] if frames else None
            prev_m = {n: prev[n]["position_world_ned_m"] for n in NAMES} if prev else None
            frames.append(make_frame(
                task, idx, stamp,
                {"Drone1": p1, "Drone2": p2, "Drone3": d3_pos, "Drone4": d4_pos},
                {"Drone1": y1, "Drone2": y2, "Drone3": d3_yaw, "Drone4": d4_yaw},
                prev_pos_map=prev_m, dt_s=0.1,
            ))

        # Staging at frame 0 (Drone3 at az=100 deg)
        _push(
            task["phases"]["staging"]["Drone3"]["world_ned_m"],
            task["phases"]["staging"]["Drone3"]["yaw_deg"],
            task["phases"]["staging"]["Drone4"]["world_ned_m"],
            task["phases"]["staging"]["Drone4"]["yaw_deg"],
        )
        # Sweep CW directly from 100 deg -> 17.4 deg (S2) without ever visiting S1 (151.4 deg)
        for k in range(1, 35):
            az_k = 100.0 - (k / 34.0) * (100.0 - s2_az)
            p3 = ring_point_ned(cxy, 21.0, az_k, 208.0)
            _push(p3, inward_yaw_deg(cxy, p3[:2]), d4_standby, 0.0)
        # Continue CW past S2 by 25 deg to vacate sector
        for k in range(1, 15):
            az_k = (s2_az - (k / 14.0) * 25.0) % 360.0
            p3 = ring_point_ned(cxy, 21.0, az_k, 208.0)
            _push(p3, inward_yaw_deg(cxy, p3[:2]), d4_standby, 0.0)
        p3_post = ring_point_ned(cxy, 21.0, (s2_az - 25.0) % 360.0, 208.0)

        # Negative variant: rally directly without close-up verification of S2 -> MUST FAIL
        frames_no_verify = copy.deepcopy(frames)
        rally = task["phases"]["rally"]
        for _ in range(22):
            idx = len(frames_no_verify)
            prev = frames_no_verify[-1]["agents"]
            prev_m = {n: prev[n]["position_world_ned_m"] for n in NAMES}
            frames_no_verify.append(make_frame(
                task, idx, zero + idx * step_ns,
                {n: rally[n]["world_ned_m"] for n in NAMES},
                {n: rally[n]["yaw_deg"] for n in NAMES},
                prev_pos_map=prev_m, dt_s=0.1,
            ))
        res_unverified = evaluate(task, {"frames": frames_no_verify})
        self.assertFalse(res_unverified["success"])
        self.assertFalse(res_unverified["checks"]["s2_verified_true_target_close_and_accurate"])

        # Positive Option A: verifier conducts 1.6s close-up verification of S2, then all 4 rally
        s2_ver = task["suspects"]["S2"]["verify_station_ned_m"]
        s2_yaw = task["suspects"]["S2"]["verify_yaw_deg"]
        for _ in range(16):
            _push(p3_post, inward_yaw_deg(cxy, p3_post[:2]), s2_ver, s2_yaw)
        for _ in range(22):
            _push(
                rally["Drone3"]["world_ned_m"], rally["Drone3"]["yaw_deg"],
                rally["Drone4"]["world_ned_m"], rally["Drone4"]["yaw_deg"],
                d12_pos=(rally["Drone1"]["world_ned_m"], rally["Drone2"]["world_ned_m"]),
                d12_yaw=(rally["Drone1"]["yaw_deg"], rally["Drone2"]["yaw_deg"]),
            )
        res_direct = evaluate(task, {"frames": frames})
        self.assertTrue(res_direct["success"], res_direct)
        self.assertTrue(res_direct["s1"]["bypassed_direct_s2"])
        self.assertLess(res_direct["search_orbit"]["cum_orbit_deg"], 150.0)

    def test_nominal_planner_trajectory_and_video_roundtrip(self):
        task, traj = simulate_planner_trajectory()
        for pt in ([-11000.0, 100.0, -20000.0], [-5800.0, 1000.0, -21681.0]):
            rt = ned_m_to_ue_cm(ue_cm_to_ned_m(pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)

        res = evaluate(task, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertEqual(res["overwatch"]["stable_fraction"], 1.0)
        self.assertGreaterEqual(res["overwatch"]["in_frame_fraction"], 0.98)
        self.assertFalse(res["s1"]["is_target"])
        self.assertTrue(res["s2"]["is_target"])
        self.assertLessEqual(res["s1"]["breakpoint_resume_gap_deg"], 5.0)
        self.assertLessEqual(res["s2"]["confirmed_pos_error_m"], 0.05)
        self.assertGreaterEqual(res["search_orbit"]["cum_orbit_deg"], 350.0)
        self.assertGreaterEqual(res["rally_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertEqual(res["downwash_violations"], 0)

        # Verify overview framing on all frames
        ov = task["overview_camera"]
        ov_ned = ue_cm_to_ned_m(ov["ue_cm"])
        ov_q = euler_zyx_to_quat(ov["rotation_pyr_deg"][2], ov["rotation_pyr_deg"][0], ov["rotation_pyr_deg"][1])
        for f in traj["frames"][::10]:
            for n in NAMES:
                p = projection(f["agents"][n]["position_world_ned_m"], ov_ned, ov_q, ov["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} out of overview at t={f['t_s']:.2f}s: {p}")

        # Verify 1080p DemoVideoWriter faststart roundtrip
        zero = traj["frames"][0]["simulation_timestamp_ns"]
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {k: np.full((720, 1280, 3), [35, 45, 55], np.uint8) for k in ("overview", *NAMES)}
            for f in traj["frames"][:5]:
                bgr = render_demo_frame(imgs, task, f["agents"], f["t_s"], res["milestones"])
                writer.add_bgr(bgr, f["simulation_timestamp_ns"], zero)
            writer.close()
            raw = mp4.read_bytes()
            self.assertLess(raw.find(b"moov"), raw.find(b"mdat"))
            with av.open(str(mp4)) as cont:
                dec = list(cont.decode(video=0))
                self.assertEqual(len(dec), 5)
                self.assertEqual((dec[0].width, dec[0].height), (1920, 1080))

    def test_premature_rally_after_false_alarm_s1_fails(self):
        """Negative 1: Drones converge to rally right after S1 false alarm instead of resuming search."""
        task, traj = simulate_planner_trajectory()
        bad = copy.deepcopy(traj)
        s1_ver_ev = next(e for e in bad["events"] if e["event"] == "verify_result" and e["id"] == "S1")
        idx = s1_ver_ev["frame"] + 2
        ral_pos = task["phases"]["rally"]["Drone4"]["world_ned_m"]
        bad["frames"][idx]["agents"]["Drone4"]["position_world_ned_m"] = list(ral_pos)
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["no_premature_rally_after_false_alarm"])
        self.assertTrue(res["causal_guards"]["premature_rally_after_s1"])

    def test_searcher_fails_to_resume_from_breakpoint_fails(self):
        """Negative 2: Searcher jumps ahead leaving breakpoint resume gap > 5 deg or aborts search."""
        task, traj = simulate_planner_trajectory()
        # Case 2a: Jump ahead past S1 breakpoint right after S1 verify_result (leaving uncovered arc)
        bad_jump = copy.deepcopy(traj)
        s1_ver_ev = next(e for e in bad_jump["events"] if e["event"] == "verify_result" and e["id"] == "S1")
        s2_rep_ev = next(e for e in bad_jump["events"] if e["event"] == "suspect_report" and e["id"] == "S2")
        cut_start = s1_ver_ev["frame"] + 1
        cut_end = cut_start + 65
        del bad_jump["frames"][cut_start:cut_end]
        # Retime remaining frames monotonically
        zero = bad_jump["frames"][0]["simulation_timestamp_ns"]
        for i, f in enumerate(bad_jump["frames"]):
            stamp = zero + i * 100_000_000
            f["frame"] = i
            f["t_s"] = i * 0.1
            f["simulation_timestamp_ns"] = stamp
            for ag in f["agents"].values():
                ag["camera"]["simulation_timestamp_ns"] = stamp
            for ev in f.get("events", []):
                ev["frame"] = i
                ev["timestamp_ns"] = stamp
        bad_jump["events"] = [ev for f in bad_jump["frames"] for ev in f.get("events", [])]
        res_jump = evaluate(task, bad_jump)
        self.assertFalse(res_jump["success"])
        self.assertFalse(res_jump["checks"]["breakpoint_resumed_after_false_alarm"])
        self.assertGreater(res_jump["s1"]["breakpoint_resume_gap_deg"], 5.0)

        # Case 2b: Truncate after S1 false alarm (searcher aborts without finding S2)
        bad_abort = copy.deepcopy(traj)
        bad_abort["frames"] = bad_abort["frames"][: s2_rep_ev["frame"] - 5]
        bad_abort["events"] = [e for e in bad_abort["events"] if e["frame"] < len(bad_abort["frames"])]
        res_abort = evaluate(task, bad_abort)
        self.assertFalse(res_abort["success"])
        self.assertFalse(res_abort["checks"]["s2_reported_and_orbit_completed"])

    def test_overwatch_abandons_high_station_early_fails(self):
        """Negative 3: High-altitude overwatch Drone1 drops altitude / drifts away before S2 confirm."""
        task, traj = simulate_planner_trajectory()
        bad = copy.deepcopy(traj)
        mid = len(bad["frames"]) // 2
        bad["frames"][mid]["agents"]["Drone1"]["position_world_ned_m"][2] += 3.0  # 3m altitude drop
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["overwatch_continuous_no_dropout"])
        self.assertTrue(res["overwatch"]["early_abandon"])

    def test_verifier_inspects_s2_before_report_or_too_high_fails(self):
        """Negative 4: Verifier enters S2 vicinity before report OR inspects from high altitude."""
        task, traj = simulate_planner_trajectory()
        # Case 4a: Verifier enters S2 verification vicinity before S2 report
        bad_early = copy.deepcopy(traj)
        s2_rep_ev = next(e for e in bad_early["events"] if e["event"] == "suspect_report" and e["id"] == "S2")
        early_idx = s2_rep_ev["frame"] - 10
        bad_early["frames"][early_idx]["agents"]["Drone4"]["position_world_ned_m"] = list(
            task["suspects"]["S2"]["verify_station_ned_m"]
        )
        res_early = evaluate(task, bad_early)
        self.assertFalse(res_early["success"])
        self.assertFalse(res_early["checks"]["s2_verified_true_target_close_and_accurate"])
        self.assertFalse(res_early["causal_guards"]["s2_causal_wait_ok"])

        # Case 4b: Verifier hovers 4m too high during S2 verification (violating close low-altitude range)
        bad_high = copy.deepcopy(traj)
        s2_ver_ev = next(e for e in bad_high["events"] if e["event"] == "verify_result" and e["id"] == "S2")
        for i in range(s2_ver_ev["frame"] - 20, s2_ver_ev["frame"] + 1):
            bad_high["frames"][i]["agents"]["Drone4"]["position_world_ned_m"][2] -= 4.5
        res_high = evaluate(task, bad_high)
        self.assertFalse(res_high["success"])
        self.assertFalse(res_high["checks"]["s2_verified_true_target_close_and_accurate"])

    def test_wrong_confirmed_target_position_fails(self):
        """Negative 5: Verifier reports wrong confirmed_pos_ned_m for S2."""
        task, traj = simulate_planner_trajectory()
        bad = copy.deepcopy(traj)
        for ev in bad["events"]:
            if ev.get("event") == "verify_result" and ev.get("id") == "S2":
                ev["confirmed_pos_ned_m"] = [-85.0, 11.0, 219.0]  # Wrongly reports S1 position!
        for f in bad["frames"]:
            for ev in f.get("events", []):
                if ev.get("event") == "verify_result" and ev.get("id") == "S2":
                    ev["confirmed_pos_ned_m"] = [-85.0, 11.0, 219.0]
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["s2_verified_true_target_close_and_accurate"])
        self.assertGreater(res["s2"]["confirmed_pos_error_m"], 5.0)

    def test_collision_spacing_and_downwash_breach_fails(self):
        """Negative 6: Pair separation < 2.0m, downwash cylinder breach, and collision flag."""
        task, traj = simulate_planner_trajectory()

        bad_sep = copy.deepcopy(traj)
        bad_sep["frames"][50]["agents"]["Drone2"]["position_world_ned_m"] = list(
            bad_sep["frames"][50]["agents"]["Drone1"]["position_world_ned_m"]
        )
        self.assertFalse(evaluate(task, bad_sep)["checks"]["separation"])

        bad_dw = copy.deepcopy(traj)
        p1 = bad_dw["frames"][50]["agents"]["Drone1"]["position_world_ned_m"]
        bad_dw["frames"][50]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.0, p1[1], p1[2] + 1.8]
        res_dw = evaluate(task, bad_dw)
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        bad_col = copy.deepcopy(traj)
        bad_col["frames"][50]["agents"]["Drone3"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

    def test_permuted_drone_ids_and_swapped_roles_pass(self):
        """Positive permutation: swap all 4 drone IDs across overwatch, searcher, and verifier roles."""
        task, traj = simulate_planner_trajectory()
        mapping = {"Drone1": "Drone3", "Drone2": "Drone4", "Drone3": "Drone2", "Drone4": "Drone1"}
        perm = copy.deepcopy(traj)
        seen_evs = set()
        for fr in perm["frames"]:
            fr["agents"] = {mapping[k]: v for k, v in fr["agents"].items()}
            for ev in fr.get("events", []):
                if id(ev) not in seen_evs:
                    seen_evs.add(id(ev))
                    if "reporter" in ev:
                        ev["reporter"] = mapping[ev["reporter"]]
                    if "verifier" in ev:
                        ev["verifier"] = mapping[ev["verifier"]]
        for ev in perm.get("events", []):
            if id(ev) not in seen_evs:
                seen_evs.add(id(ev))
                if "reporter" in ev:
                    ev["reporter"] = mapping[ev["reporter"]]
                if "verifier" in ev:
                    ev["verifier"] = mapping[ev["verifier"]]

        res = evaluate(task, perm)
        self.assertTrue(res["success"], res)
        self.assertEqual(set(res["inferred_roles"]["overwatch"]), {"Drone3", "Drone4"})
        self.assertEqual(res["inferred_roles"]["searcher"], "Drone2")
        self.assertEqual(res["inferred_roles"]["verifier"], "Drone1")

        # Negative: wrong reporter ID against dynamically inferred searcher must fail
        bad_rep = copy.deepcopy(perm)
        for ev in bad_rep["events"]:
            if ev.get("event") == "suspect_report":
                ev["reporter"] = "Drone1"
        for fr in bad_rep["frames"]:
            for ev in fr.get("events", []):
                if ev.get("event") == "suspect_report":
                    ev["reporter"] = "Drone1"
        self.assertFalse(evaluate(task, bad_rep)["success"])


if __name__ == "__main__":
    unittest.main()
