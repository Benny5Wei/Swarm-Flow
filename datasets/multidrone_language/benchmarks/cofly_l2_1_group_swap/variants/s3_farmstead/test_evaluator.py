"""Positive and adversarial negative unit tests for CoFly-S L2-1 Group Target Swap & Rally."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from controller import HZ, STEP, TOTAL_MOTION_S, DemoVideoWriter, reference_ned, reference_yaw_deg, render_demo_frame
from evaluator import (
    NAMES,
    euler_zyx_to_quat,
    evaluate,
    load_task_spec,
    ned_m_to_ue_cm,
    projection,
    ue_cm_to_ned_m,
)


def make_frame(task, index, stamp_ns, positions_ned, *, speed=0.0, yaw_deg=180.0, yaws_deg=None, collision=False):
    pitch_deg = float(task["camera"]["mount_pitch_deg"])
    hfov_deg = float(task["camera"]["hfov_deg"])
    size_px = list(task["camera"]["size_px"])
    agents = {}
    for name in NAMES:
        pos = list(positions_ned[name])
        y_deg = float(yaws_deg[name]) if yaws_deg is not None else float(yaw_deg)
        body_q = euler_zyx_to_quat(0.0, 0.0, y_deg)
        cam_q = euler_zyx_to_quat(0.0, pitch_deg, y_deg)
        agents[name] = {
            "position_world_ned_m": pos,
            "position_ue_cm": ned_m_to_ue_cm(pos),
            "velocity_world_ned_mps": [0.0, speed, 0.0],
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


def nominal_fixture():
    task = load_task_spec()
    zero = 1_000_000_000_000
    step_ns = 100_000_000
    frames = []
    idx = 0

    def push(pos_map, yaws_map, speed=0.0):
        nonlocal idx
        frames.append(make_frame(task, idx, zero + idx * step_ns, pos_map, speed=speed, yaws_deg=yaws_map))
        idx += 1

    stg = {n: task["phases"]["staging"][n]["world_ned_m"] for n in NAMES}
    stg_y = {n: task["phases"]["staging"][n]["yaw_deg"] for n in NAMES}
    r1 = {n: task["phases"]["round1"][n]["world_ned_m"] for n in NAMES}
    r1_y = {n: task["phases"]["round1"][n]["yaw_deg"] for n in NAMES}
    r2 = {n: task["phases"]["round2"][n]["world_ned_m"] for n in NAMES}
    r2_y = {n: task["phases"]["round2"][n]["yaw_deg"] for n in NAMES}
    ral = {n: task["phases"]["rally"][n]["world_ned_m"] for n in NAMES}
    ral_y = {n: task["phases"]["rally"][n]["yaw_deg"] for n in NAMES}

    for _ in range(3):
        push(stg, stg_y, speed=0.0)
    for k in range(1, 6):
        u = k / 5.0
        push({n: [stg[n][i] + u * (r1[n][i] - stg[n][i]) for i in range(3)] for n in NAMES}, r1_y, speed=3.0)
    for _ in range(15):
        push(r1, r1_y, speed=0.0)
    sc = task["swap_corridor"]["GroupA_cruise_ue_cm"]
    sb = task["swap_corridor"]["GroupB_cruise_ue_cm"]
    sc = task["swap_corridor"]["GroupA_cruise_ue_cm"]
    sb = task["swap_corridor"]["GroupB_cruise_ue_cm"]
    swap_mid = {
        "Drone1": ue_cm_to_ned_m(sc[0]),
        "Drone2": ue_cm_to_ned_m(sc[1]),
        "Drone3": ue_cm_to_ned_m(sb[0]),
        "Drone4": ue_cm_to_ned_m(sb[1]),
    }
    for k in range(1, 6):
        u = k / 5.0
        push({n: [r1[n][i] + u * (swap_mid[n][i] - r1[n][i]) for i in range(3)] for n in NAMES}, r2_y, speed=3.0)
    for k in range(1, 6):
        u = k / 5.0
        push({n: [swap_mid[n][i] + u * (r2[n][i] - swap_mid[n][i]) for i in range(3)] for n in NAMES}, r2_y, speed=3.0)
    for _ in range(15):
        push(r2, r2_y, speed=0.0)
    ral_mid = {n: [0.5*(r2[n][0]+ral[n][0]), 0.5*(r2[n][1]+ral[n][1]), 0.5*(r2[n][2]+ral[n][2]) + (-2.5 if n in ("Drone1","Drone2") else 2.0)] for n in NAMES}
    for k in range(1, 4):
        u = k / 3.0
        push({n: [r2[n][i] + u * (ral_mid[n][i] - r2[n][i]) for i in range(3)] for n in NAMES}, ral_y, speed=3.0)
    for k in range(1, 4):
        u = k / 3.0
        push({n: [ral_mid[n][i] + u * (ral[n][i] - ral_mid[n][i]) for i in range(3)] for n in NAMES}, ral_y, speed=3.0)
    for _ in range(24):
        push(ral, ral_y, speed=0.0)
    return task, frames


class CoflyL21EvaluatorTests(unittest.TestCase):
    def test_nominal_swap_and_rally_passes(self):
        task, frames = nominal_fixture()
        for pt in (task["phases"]["staging"]["Drone1"]["ue_cm"], task["targets"]["Target1"]["center_ue_cm"]):
            rt = ned_m_to_ue_cm(ue_cm_to_ned_m(pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertEqual(res["target_visitors"], {"Target1": ["GroupA", "GroupB"], "Target2": ["GroupA", "GroupB"]})
        self.assertGreaterEqual(res["round1_hold_s"], 1.2)
        self.assertGreaterEqual(res["round2_hold_s"], 1.2)
        self.assertGreaterEqual(res["rally_hold_s"], 2.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertEqual(res["downwash_violations"], 0)
        self.assertFalse(res["early_swap_violation"])

    def test_prompt_length_and_clean_milestones(self):
        task = load_task_spec()
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(task["milestone_order"]))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone", "GroupA", "GroupB", "Target1", "Target2"):
                self.assertNotIn(forbidden, ms)

    def test_autonomous_standoff_and_free_east_rally_passes(self):
        """Autonomous standoff angles/radii inside band + free-centroid rally must PASS."""
        task = load_task_spec()
        zero = 1_000_000_000_000
        step_ns = 100_000_000
        frames = []
        idx = 0

        def inward(pos, target_name):
            c = task["targets"][target_name]["center_world_ned_m"]
            return math.degrees(math.atan2(c[1] - pos[1], c[0] - pos[0]))

        def push(pos_map, yaws_map, speed=0.0):
            nonlocal idx
            frames.append(make_frame(task, idx, zero + idx * step_ns, pos_map, speed=speed, yaws_deg=yaws_map))
            idx += 1

        stg = {n: task["phases"]["staging"][n]["world_ned_m"] for n in NAMES}
        stg_yaws = {n: task["phases"]["staging"][n]["yaw_deg"] for n in NAMES}
        r1 = {}
        for n, tname in (("Drone1", "Target1"), ("Drone2", "Target1"), ("Drone3", "Target2"), ("Drone4", "Target2")):
            p = list(task["phases"]["round1"][n]["world_ned_m"])
            c = task["targets"][tname]["center_world_ned_m"]
            dx, dy = p[0] - c[0], p[1] - c[1]
            d = math.hypot(dx, dy)
            r1[n] = [p[0] + 1.2 * dx / d, p[1] + 1.2 * dy / d, p[2] - 2.0]
        r1_yaws = {
            "Drone1": inward(r1["Drone1"], "Target1"),
            "Drone2": inward(r1["Drone2"], "Target1"),
            "Drone3": inward(r1["Drone3"], "Target2"),
            "Drone4": inward(r1["Drone4"], "Target2"),
        }
        r2 = {"Drone1": r1["Drone3"], "Drone2": r1["Drone4"], "Drone3": r1["Drone1"], "Drone4": r1["Drone2"]}
        r2_yaws = {
            "Drone1": inward(r2["Drone1"], "Target2"),
            "Drone2": inward(r2["Drone2"], "Target2"),
            "Drone3": inward(r2["Drone3"], "Target1"),
            "Drone4": inward(r2["Drone4"], "Target1"),
        }
        rz = task["rally_zone"]
        rc = [0.5 * sum(rz["x_ned_m_range"]), 0.5 * sum(rz["y_ned_m_range"]), -0.5 * sum(rz["alt_up_m_range"])]
        rally_yaw = stg_yaws["Drone1"] - 10.0
        rad = math.radians(rally_yaw)
        right = (-math.sin(rad), math.cos(rad))
        ral = {n: [rc[0] + off * right[0], rc[1] + off * right[1], rc[2]] for n, off in zip(NAMES, (-6.0, -2.0, 2.0, 6.0))}
        ral_yaws = {n: rally_yaw for n in NAMES}

        for _ in range(3):
            push(stg, stg_yaws, speed=0.0)
        stg_mid = {n: [0.5*(stg[n][0]+r1[n][0]), 0.5*(stg[n][1]+r1[n][1]), 0.5*(stg[n][2]+r1[n][2]) + (-2.5 if n in ("Drone1","Drone2") else 2.0)] for n in NAMES}
        for k in range(1, 4):
            u = k / 3.0
            push({n: [stg[n][i] + u * (stg_mid[n][i] - stg[n][i]) for i in range(3)] for n in NAMES}, r1_yaws, speed=3.0)
        for k in range(1, 4):
            u = k / 3.0
            push({n: [stg_mid[n][i] + u * (r1[n][i] - stg_mid[n][i]) for i in range(3)] for n in NAMES}, r1_yaws, speed=3.0)
        for _ in range(15):
            push(r1, r1_yaws, speed=0.0)
        swap_mid = {
            "Drone1": [0.5*(r1["Drone1"][0]+r2["Drone1"][0]), 0.5*(r1["Drone1"][1]+r2["Drone1"][1]), r1["Drone1"][2] - 5.0],
            "Drone2": [0.5*(r1["Drone2"][0]+r2["Drone2"][0]), 0.5*(r1["Drone2"][1]+r2["Drone2"][1]), r1["Drone2"][2] - 5.0],
            "Drone3": [0.5*(r1["Drone3"][0]+r2["Drone3"][0]), 0.5*(r1["Drone3"][1]+r2["Drone3"][1]), r1["Drone3"][2] + 3.0],
            "Drone4": [0.5*(r1["Drone4"][0]+r2["Drone4"][0]), 0.5*(r1["Drone4"][1]+r2["Drone4"][1]), r1["Drone4"][2] + 3.0],
        }
        for k in range(1, 6):
            u = k / 5.0
            push({n: [r1[n][i] + u * (swap_mid[n][i] - r1[n][i]) for i in range(3)] for n in NAMES}, r2_yaws, speed=3.0)
        for k in range(1, 6):
            u = k / 5.0
            push({n: [swap_mid[n][i] + u * (r2[n][i] - swap_mid[n][i]) for i in range(3)] for n in NAMES}, r2_yaws, speed=3.0)
        for _ in range(15):
            push(r2, r2_yaws, speed=0.0)
        ral_mid = {n: [0.5*(r2[n][0]+ral[n][0]), 0.5*(r2[n][1]+ral[n][1]), 0.5*(r2[n][2]+ral[n][2]) + (-2.5 if n in ("Drone1","Drone2") else 2.0)] for n in NAMES}
        for k in range(1, 4):
            u = k / 3.0
            push({n: [r2[n][i] + u * (ral_mid[n][i] - r2[n][i]) for i in range(3)] for n in NAMES}, ral_yaws, speed=3.0)
        for k in range(1, 4):
            u = k / 3.0
            push({n: [ral_mid[n][i] + u * (ral[n][i] - ral_mid[n][i]) for i in range(3)] for n in NAMES}, ral_yaws, speed=3.0)
        for _ in range(24):
            push(ral, ral_yaws, speed=0.0)

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], task["milestone_order"])

    def test_column_rally_instead_of_abreast_fails(self):
        """Rallying in a single-file column instead of a 4-drone abreast line must fail."""
        task, base = nominal_fixture()
        col_rally = copy.deepcopy(base)
        rz = task["rally_zone"]
        cx = 0.5 * sum(rz["x_ned_m_range"])
        cy = 0.5 * sum(rz["y_ned_m_range"])
        cz = -0.5 * sum(rz["alt_up_m_range"])
        rad0 = math.radians(task["phases"]["rally"]["Drone1"]["yaw_deg"])
        fx, fy = math.cos(rad0), math.sin(rad0)
        col_pos = {
            "Drone1": [cx - 6.0 * fx, cy - 6.0 * fy, cz],
            "Drone2": [cx - 2.0 * fx, cy - 2.0 * fy, cz],
            "Drone3": [cx + 2.0 * fx, cy + 2.0 * fy, cz],
            "Drone4": [cx + 6.0 * fx, cy + 6.0 * fy, cz],
        }
        for i in range(53, len(col_rally)):
            for n in NAMES:
                col_rally[i]["agents"][n]["position_world_ned_m"] = list(col_pos[n])
        res = evaluate(task, col_rally)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["rally_rejoin_hold"])

    def test_permuted_drone_roles_and_swapped_round1_targets_passes(self):
        """Positive permuted-ID test: Drone3,Drone4 take Target1 first, Drone1,Drone2 take Target2 first, and rally slots are permuted."""
        task, base = nominal_fixture()
        perm = {"Drone1": "Drone3", "Drone2": "Drone4", "Drone3": "Drone2", "Drone4": "Drone1"}
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_groups"], {"GroupA": ["Drone3", "Drone4"], "GroupB": ["Drone1", "Drone2"]})
        self.assertEqual(res["target_visitors"], {"Target1": ["GroupA", "GroupB"], "Target2": ["GroupA", "GroupB"]})

    def test_no_swap_fails(self):
        """Negative case 1: Groups finish Round 1 and go straight to rally without swapping."""
        task, base = nominal_fixture()
        # Keep frames up to end of Round 1 hold (index 22), then jump to Rally
        r1_end = copy.deepcopy(base[:23])
        ral_tail = copy.deepcopy(base[-29:])
        no_swap = r1_end + ral_tail
        zero = no_swap[0]["simulation_timestamp_ns"]
        for i, f in enumerate(no_swap):
            stamp = zero + i * 100_000_000
            f["frame"] = i
            f["simulation_timestamp_ns"] = stamp
            for ag in f["agents"].values():
                ag["camera"]["simulation_timestamp_ns"] = stamp
        res = evaluate(task, no_swap)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["round2_settled"])
        self.assertFalse(res["checks"]["both_targets_cross_visited"])

    def test_same_group_visiting_same_target_twice_fails(self):
        """Negative case 2: GroupA returns to Target1 and GroupB returns to Target2 in Round 2 (no cross-visit)."""
        task, base = nominal_fixture()
        same_twice = copy.deepcopy(base)
        r1 = {n: task["phases"]["round1"][n]["world_ned_m"] for n in NAMES}
        # Replace Round 2 hold + swap target with going back to Round 1 stations
        for i in range(23, 53):
            stamp = same_twice[i]["simulation_timestamp_ns"]
            if i < 28:
                # Move away briefly to trigger swap_crossover_deconflicted
                pos = {n: [r1[n][0], r1[n][1] - 6.0, r1[n][2] - 4.0] for n in NAMES}
                same_twice[i] = make_frame(task, i, stamp, pos, speed=2.0, yaws_deg={n: task["phases"]["round1"][n]["yaw_deg"] for n in NAMES})
            else:
                # Re-visit their OWN Round 1 target instead of swapping
                same_twice[i] = make_frame(task, i, stamp, r1, speed=0.0, yaws_deg={n: task["phases"]["round1"][n]["yaw_deg"] for n in NAMES})
        res = evaluate(task, same_twice)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["round2_settled"])
        self.assertFalse(res["checks"]["both_targets_cross_visited"])

    def test_early_swap_before_round1_settles_fails(self):
        """Negative case 3: Groups hover at Round 1 for only 0.4 s (< 1.2 s) before starting swap."""
        task, base = nominal_fixture()
        # Drop most of Round 1 hold (keep only indices 0..12 -> 0.4s at Round 1, then immediately swap)
        early = copy.deepcopy(base[:13] + base[23:])
        zero = early[0]["simulation_timestamp_ns"]
        for i, f in enumerate(early):
            stamp = zero + i * 100_000_000
            f["frame"] = i
            f["simulation_timestamp_ns"] = stamp
            for ag in f["agents"].values():
                ag["camera"]["simulation_timestamp_ns"] = stamp
        res = evaluate(task, early)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["round1_settled"])
        self.assertFalse(res["checks"]["no_early_swap_before_round1_settles"])
        self.assertTrue(res["early_swap_violation"])

    def test_missing_rally_or_outside_rally_zone_fails(self):
        """Negative case 4: Mission ends after Round 2 without rallying, or rallies outside rally_zone."""
        task, base = nominal_fixture()
        # Missing rally completely (stop after Round 2 hold)
        no_rally = copy.deepcopy(base[:48])
        res_missing = evaluate(task, no_rally)
        self.assertFalse(res_missing["success"])
        self.assertFalse(res_missing["checks"]["rally_rejoin_hold"])
        self.assertFalse(res_missing["checks"]["ordered_milestones_reached"])

        # Hover outside rally_zone (X = -22m, far west of [-14, 0]m)
        outside = copy.deepcopy(base)
        for i in range(53, len(outside)):
            for n in NAMES:
                p = list(outside[i]["agents"][n]["position_world_ned_m"])
                p[0] = task["rally_zone"]["x_ned_m_range"][0] - 8.0
                outside[i]["agents"][n]["position_world_ned_m"] = p
        res_out = evaluate(task, outside)
        self.assertFalse(res_out["success"])
        self.assertFalse(res_out["checks"]["rally_rejoin_hold"])

    def test_separation_downwash_and_collision_breach_fails(self):
        """Negative case 5: Separation < 2.0 m, downwash cylinder breach, and collision must fail."""
        task, base = nominal_fixture()
        # Separation breach during swap
        bad_sep = copy.deepcopy(base)
        bad_sep[12]["agents"]["Drone2"]["position_world_ned_m"] = list(
            bad_sep[12]["agents"]["Drone1"]["position_world_ned_m"]
        )
        res_sep = evaluate(task, bad_sep)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation"])

        # Downwash cylinder violation (dxy=1.2m < 1.5m, dz=1.7m < 2.5m, 3D=2.08m >= 2.0m)
        bad_dw = copy.deepcopy(base)
        p1 = bad_dw[12]["agents"]["Drone1"]["position_world_ned_m"]
        bad_dw[12]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0] + 1.2, p1[1], p1[2] - 1.7]
        res_dw = evaluate(task, bad_dw)
        self.assertFalse(res_dw["success"])
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        # Collision
        bad_col = copy.deepcopy(base)
        bad_col[30]["agents"]["Drone3"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

    def test_overview_framing_coverage(self):
        task, frames = nominal_fixture()
        ov = task["overview_camera"]
        ov_ned = ue_cm_to_ned_m(ov["ue_cm"])
        ov_q = euler_zyx_to_quat(ov["rotation_pyr_deg"][2], ov["rotation_pyr_deg"][0], ov["rotation_pyr_deg"][1])
        for f in frames:
            for n in NAMES:
                p = projection(f["agents"][n]["position_world_ned_m"], ov_ned, ov_q, ov["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {f['frame']}: {p}")

    def test_controller_reference_trajectory_and_demo_video_roundtrip(self):
        task = load_task_spec()
        ov = task["overview_camera"]
        ov_ned = ue_cm_to_ned_m(ov["ue_cm"])
        ov_q = euler_zyx_to_quat(ov["rotation_pyr_deg"][2], ov["rotation_pyr_deg"][0], ov["rotation_pyr_deg"][1])
        zero = 1_000_000_000_000
        step_ns = round(STEP * 1e9)
        frames = []
        n_frames = int(round(TOTAL_MOTION_S * HZ)) + 1
        for i in range(n_frames):
            t_s = i * STEP
            pos = {n: reference_ned(task, n, t_s).tolist() for n in NAMES}
            nxt = {n: reference_ned(task, n, t_s + STEP).tolist() for n in NAMES}
            spd = max(math.dist(pos[n], nxt[n]) / STEP for n in NAMES)
            for n in NAMES:
                p = projection(pos[n], ov_ned, ov_q, ov["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} out of overview at t={t_s:.2f}s: {p}")
            yaws_t = {n: reference_yaw_deg(task, n, t_s) for n in NAMES}
            frames.append(make_frame(task, i, zero + i * step_ns, pos, speed=spd, yaws_deg=yaws_t))

        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["min_separation_m"], 3.5)
        self.assertEqual(res["downwash_violations"], 0)

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {
                k: np.full((720, 1280, 3), [30, 50, 70], np.uint8)
                for k in ("overview", *NAMES)
            }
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
