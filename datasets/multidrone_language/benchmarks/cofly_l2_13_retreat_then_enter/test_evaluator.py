"""Positive (including permuted drone IDs) and adversarial negative unit tests for CoFly-S L2-13."""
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
    pitch_deg = float(task["camera_mount"]["pitch_deg"])
    hfov_deg = float(task["camera_mount"]["hfov_deg"])
    size_px = list(task["camera_mount"]["size_px"])
    t2d = task["target"]["target_2d_ned_m"]
    agents = {}
    for name, pos in positions_ned.items():
        pos_list = list(pos)
        yaw_d = float(yaws[name]) if yaws is not None else inward_yaw_deg(t2d, pos_list[:2])
        spd = float(speeds[name]) if speeds is not None else 0.0
        body_q = yaw_quat(yaw_d, 0.0)
        cam_q = yaw_quat(yaw_d, pitch_deg)
        agents[name] = {
            "position_world_ned_m": pos_list,
            "velocity_world_ned_mps": [0.0, spd, 0.0],
            "quaternion_xyzw": body_q,
            "yaw_deg": yaw_d,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos_list,
                "quaternion_xyzw": cam_q,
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


def permute_agent_ids(frames, mapping):
    """Return deep copy of frames with drone IDs remapped via `mapping`."""
    remapped = copy.deepcopy(frames)
    for f in remapped:
        f["agents"] = {mapping[k]: v for k, v in f["agents"].items()}
    return remapped


class CoflyL213EvaluatorTests(unittest.TestCase):
    def test_prompt_has_no_drone_id_or_group_choreography(self):
        task = load_task_spec()
        prompt = task["prompt_zh"]
        self.assertIn("瞭望塔", prompt)
        for forbidden in ("一号", "二号", "三号", "四号", "甲组", "乙组", "Drone1", "Drone2", "Drone3", "Drone4", "GroupA", "GroupB"):
            self.assertNotIn(forbidden, prompt)
        self.assertEqual(len(task["milestones_zh"]), len(task["milestone_order"]))

    def test_nominal_retreat_then_enter_passes(self):
        task, frames = nominal_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_teams"], {
            "valid": True,
            "outgoing": ["Drone1", "Drone2"],
            "incoming": ["Drone3", "Drone4"],
        })
        self.assertEqual(res["milestones_reached"], task["milestone_order"])
        self.assertIsNotNone(res["t_outgoing_cleared_s"])
        self.assertIsNotNone(res["t_incoming_enter_s"])
        self.assertGreater(res["t_incoming_enter_s"], res["t_outgoing_cleared_s"])
        self.assertEqual(res["overlap_frames"], 0)
        self.assertEqual(res["premature_entry_frames"], 0)
        self.assertFalse(res["outgoing_reentered_after_clear"])
        self.assertGreaterEqual(res["incoming_station_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.5)
        self.assertEqual(res["downwash_violations"], 0)

    def test_permuted_drone_ids_passes(self):
        """Positive role-agnostic test: swap outgoing/incoming pairs AND cross-pair drone IDs."""
        task, frames = nominal_fixture()
        # Swap Drone1,2 <-> Drone3,4 AND cross-permute (Drone1->Drone4, Drone2->Drone3, Drone3->Drone2, Drone4->Drone1)
        swapped = permute_agent_ids(frames, {
            "Drone1": "Drone4",
            "Drone2": "Drone2",
            "Drone3": "Drone1",
            "Drone4": "Drone3",
        })
        res = evaluate(task, swapped)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_teams"], {
            "valid": True,
            "outgoing": ["Drone2", "Drone4"],
            "incoming": ["Drone1", "Drone3"],
        })
        self.assertEqual(res["milestones_reached"], task["milestone_order"])

    def test_incoming_enters_prematurely_before_outgoing_clears_fails(self):
        """Negative case 1: Incoming crosses R_excl=12.5m while outgoing is still inside R_excl."""
        task, frames = nominal_fixture()
        premature = copy.deepcopy(frames)
        # At frames 50..80 (t=2.5..4.0s), outgoing is still retreating inside R_excl; inject incoming inside R_excl
        for idx in range(50, 80):
            premature[idx]["agents"]["Drone3"]["position_world_ned_m"] = [38.0, 9.0, -10.5]  # r ~ 9.43m < 12.5m
            premature[idx]["agents"]["Drone4"]["position_world_ned_m"] = [39.5, 6.0, -10.5]  # r ~ 10.31m < 12.5m
        res = evaluate(task, premature)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["exclusive_gating_zero_overlap"])
        self.assertGreater(res["overlap_frames"], 0)
        self.assertGreater(res["premature_entry_frames"], 0)

    def test_outgoing_incomplete_retreat_fails(self):
        """Negative case 2: Outgoing stops at r~10.9m (< R_excl=12.5m) and never clears perimeter."""
        task, frames = nominal_fixture()
        blocked_out = copy.deepcopy(frames)
        for f in blocked_out:
            for n in ("Drone1", "Drone2"):
                p = list(f["agents"][n]["position_world_ned_m"])
                if p[0] < 35.5:
                    p[0] = 35.5  # |46 - 35.5| = 10.5m, r ~ 10.8m < 12.5m
                    f["agents"][n]["position_world_ned_m"] = p
        res = evaluate(task, blocked_out)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["outgoing_cleared_exclusion"])
        self.assertFalse(res["checks"]["exclusive_gating_zero_overlap"])
        self.assertIsNone(res["t_outgoing_cleared_s"])

    def test_outgoing_breaks_formation_or_reenters_fails(self):
        """Negative case 3: Outgoing drifts sideways off radial axis / breaks spacing, or re-enters after clear."""
        task, frames = nominal_fixture()
        drifted = copy.deepcopy(frames)
        drifted[60]["agents"]["Drone1"]["position_world_ned_m"] = [35.0, 21.0, -10.5]
        res_drift = evaluate(task, drifted)
        self.assertFalse(res_drift["success"])
        self.assertFalse(res_drift["checks"]["outgoing_radial_retreat_formation"])

        reentered = copy.deepcopy(frames)
        for idx in range(200, 220):
            reentered[idx]["agents"]["Drone1"]["position_world_ned_m"] = [36.0, 16.5, -10.5]  # r=10.3m < 12.5m
        res_re = evaluate(task, reentered)
        self.assertFalse(res_re["success"])
        self.assertTrue(res_re["outgoing_reentered_after_clear"])
        self.assertFalse(res_re["checks"]["outgoing_cleared_exclusion"])

    def test_incoming_misses_filming_station_or_hold_fails(self):
        """Negative case 4: Incoming stops outside work zone, faces wrong way, or fails 1.5s hold."""
        task, frames = nominal_fixture()
        missed_zone = copy.deepcopy(frames)
        for idx in range(240, len(missed_zone)):
            for n in ("Drone3", "Drone4"):
                p = list(missed_zone[idx]["agents"][n]["position_world_ned_m"])
                p[0] = 35.0  # r ~ 11.1m > R_work=9.5m
                missed_zone[idx]["agents"][n]["position_world_ned_m"] = p
        res_zone = evaluate(task, missed_zone)
        self.assertFalse(res_zone["success"])
        self.assertFalse(res_zone["checks"]["incoming_station_hold"])

        wrong_yaw = copy.deepcopy(frames)
        for idx in range(260, len(wrong_yaw)):
            for n in ("Drone3", "Drone4"):
                wrong_yaw[idx]["agents"][n]["quaternion_xyzw"] = yaw_quat(180.0, 0.0)
                wrong_yaw[idx]["agents"][n]["camera"]["quaternion_xyzw"] = yaw_quat(180.0, -6.0)
        res_yaw = evaluate(task, wrong_yaw)
        self.assertFalse(res_yaw["success"])
        self.assertFalse(res_yaw["checks"]["incoming_station_hold"])

        short_hold = copy.deepcopy(frames[:296])  # < 1.5s hold at final station
        res_hold = evaluate(task, short_hold)
        self.assertFalse(res_hold["success"])
        self.assertFalse(res_hold["checks"]["incoming_station_hold"])

    def test_separation_downwash_and_collision_breach_fails(self):
        """Negative case 5: Separation < 2.5m, downwash cylinder breach, and collision must fail."""
        task, frames = nominal_fixture()
        bad_sep = copy.deepcopy(frames)
        bad_sep[180]["agents"]["Drone4"]["position_world_ned_m"] = list(
            bad_sep[180]["agents"]["Drone3"]["position_world_ned_m"]
        )
        res_sep = evaluate(task, bad_sep)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation"])

        bad_dw = copy.deepcopy(frames)
        p3 = bad_dw[180]["agents"]["Drone3"]["position_world_ned_m"]
        bad_dw[180]["agents"]["Drone4"]["position_world_ned_m"] = [p3[0] + 1.2, p3[1], p3[2] - 2.3]
        res_dw = evaluate(task, bad_dw)
        self.assertFalse(res_dw["success"])
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.5)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        bad_col = copy.deepcopy(frames)
        bad_col[120]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, bad_col)["checks"]["collision_free"])

    def test_overview_framing_and_video_roundtrip(self):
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
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {f['frame']}: {p}")

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "demo_video.mp4"
            writer = DemoVideoWriter(mp4, nominal_hz=HZ)
            imgs = {k: np.full((720, 1280, 3), [30, 50, 70], np.uint8) for k in ("overview", *DEFAULT_NAMES)}
            zero = frames[0]["simulation_timestamp_ns"]
            for f in frames[:5]:
                rgb = render_demo_frame(imgs, task, f["agents"], f["t_s"], {})
                writer.add_rgb(rgb, f["simulation_timestamp_ns"], zero)
            writer.close()

            raw = mp4.read_bytes()
            self.assertLess(raw.find(b"moov"), raw.find(b"mdat"))
            with av.open(str(mp4)) as container:
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), 5)
                self.assertEqual((decoded[0].width, decoded[0].height), (1920, 1080))


if __name__ == "__main__":
    unittest.main()
