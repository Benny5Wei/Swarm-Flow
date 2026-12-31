"""Unit tests for CoFly-S L2-14 S2 (Farmstead)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import re
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import STEP, build_reinforcement_schedule, overview_camera_spec, render_demo_frame, simulate_reference_trajectory  # noqa: E402
from evaluator import _discover_teams_at_t0, evaluate, frame_metrics, inward_yaw_deg, load_task_spec, projection, yaw_quat  # noqa: E402


def _make_frame(spec: dict, index: int, stamp_ns: int, positions_ned: dict, *, yaw_by_drone: dict | None = None, speed: float = 0.0, collision: bool = False) -> dict:
    cam_cfg = spec["camera_mount"]
    agents = {}
    for name in spec["names"]:
        pos = list(positions_ned[name])
        yaw = float((yaw_by_drone or {}).get(name, 0.0))
        agents[name] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw, 0.0),
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * STEP, "agents": agents}


def _build_fixture(spec: dict, team0: tuple[str, str], team1: tuple[str, str], seq0: list[str], seq1: list[str], *, rally_hold_frames: int = 24) -> list[dict]:
    stg = {n: spec["agents"][n]["start"]["world_ned_m"] for n in spec["names"]}
    names = list(spec["names"])
    rz = spec["rally_zone"]
    ral_slots = rz["default_slots_ned_m"]
    r_yaw = float(rz["default_yaw_deg"])

    def expand(members, seq, step_trans):
        pts = [list(stg[m]) for m in members]
        yaws = [float(spec["agents"][m]["start"]["yaw_deg"]) for m in members]
        out_p, out_y = [list(pts) for _ in range(3)], [list(yaws) for _ in range(3)]
        for tid in seq:
            tspec = spec["targets"][tid]
            slots = tspec["standoff_slots_ned_m"]
            t2d = tspec["center_2d_ned_m"]
            tyaws = [inward_yaw_deg(t2d, s[:2]) for s in slots]
            for k in range(1, step_trans + 1):
                u = k / step_trans
                out_p.append([[pts[i][c] + u * (slots[i][c] - pts[i][c]) for c in range(3)] for i in range(2)])
                out_y.append([yaws[i] + u * (tyaws[i] - yaws[i]) for i in range(2)])
            for _ in range(15):
                out_p.append([list(slots[0]), list(slots[1])])
                out_y.append(list(tyaws))
            pts, yaws = [list(slots[0]), list(slots[1])], list(tyaws)
        return out_p, out_y

    p0, y0 = expand(team0, seq0, 8)
    p1, y1 = expand(team1, seq1, 12)
    n_insp = max(len(p0), len(p1))
    while len(p0) < n_insp:
        p0.append(list(p0[-1])); y0.append(list(y0[-1]))
    while len(p1) < n_insp:
        p1.append(list(p1[-1])); y1.append(list(y1[-1]))

    zero, step_ns = 1_000_000_000_000, round(STEP * 1e9)
    frames = []
    for i in range(n_insp):
        pos = {team0[0]: p0[i][0], team0[1]: p0[i][1], team1[0]: p1[i][0], team1[1]: p1[i][1]}
        ymap = {team0[0]: y0[i][0], team0[1]: y0[i][1], team1[0]: y1[i][0], team1[1]: y1[i][1]}
        frames.append(_make_frame(spec, i, zero + i * step_ns, pos, yaw_by_drone=ymap, speed=0.0))

    last = {n: frames[-1]["agents"][n]["position_world_ned_m"] for n in names}
    drones_sorted = sorted(names, key=lambda n: last[n][0])
    ral_sorted = sorted([list(s) for s in ral_slots], key=lambda s: s[0])
    ral = {drones_sorted[i]: ral_sorted[i] for i in range(len(names))}
    for k in range(1, 10):
        u = k / 9.0
        idx = len(frames)
        pos = {n: [last[n][c] + u * (ral[n][c] - last[n][c]) for c in range(3)] for n in names}
        frames.append(_make_frame(spec, idx, zero + idx * step_ns, pos, yaw_by_drone={n: r_yaw for n in names}, speed=2.0))
    for _ in range(rally_hold_frames):
        idx = len(frames)
        frames.append(_make_frame(spec, idx, zero + idx * step_ns, ral, yaw_by_drone={n: r_yaw for n in names}, speed=0.0))
    return frames


class L214S2FarmsteadTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec()
        self.plan = build_reinforcement_schedule(self.spec)
        self.frames = simulate_reference_trajectory(self.spec, self.plan)

    def test_prompt_and_schema_hygiene(self):
        self.assertEqual(self.spec["parent_task_id"], "L2-14")
        self.assertEqual(self.spec["variant_id"], "s2_farmstead")
        self.assertEqual(self.spec["scene_slot"], "S2")
        self.assertEqual(self.spec["scene_id"], "farmstead")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)
        for txt in [self.spec["prompt_zh"], *self.spec["milestones_zh"]]:
            self.assertNotIn("`", txt)
            self.assertFalse(re.search(r"Drone\d|Team_\d|T\d", txt))
        self.assertEqual(len(self.spec["milestones_zh"]), len(self.spec["milestone_order"]))

    def test_positive_nominal_and_hud(self):
        ov = overview_camera_spec(self.spec)
        for tid, tspec in self.spec["targets"].items():
            pr = projection(tspec["look_at_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"])
            self.assertTrue(pr["in_frame"], f"{tid} outside overview: {pr}")
        for fr in self.frames[::15]:
            for n, ag in fr["agents"].items():
                pr = projection(ag["position_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"])
                self.assertTrue(pr["in_frame"], f"{n} exited overview: {pr}")

        res = evaluate(self.spec, self.frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], self.spec["milestone_order"])
        self.assertEqual(res["missing_targets"], [])
        self.assertEqual(res["duplicate_work_violations"], [])
        self.assertEqual(res["concurrency_conflicts"], 0)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

        teams = _discover_teams_at_t0(self.spec, self.frames[0]["agents"])
        fm = frame_metrics(self.spec, self.frames[0]["agents"], teams=teams)
        dummy = {n: np.zeros((720, 1280, 3), dtype=np.uint8) for n in (*self.spec["names"], "overview")}
        hud = render_demo_frame(
            dummy, self.spec, self.plan, self.frames[0]["agents"], 0.0, {"initial_staging": {"t_s": 0.0}},
            fm=fm, wp_status={t: "unstarted" for t in self.spec["targets"]}, wp_owner={}, rally_hold_s=0.0, trails_xy={n: [] for n in self.spec["names"]},
        )
        self.assertEqual(hud.shape, (1080, 1920, 3))

    def test_positive_swapped_pairs_role_agnostic(self):
        perm_spec = copy.deepcopy(self.spec)
        perm_spec["agents"]["Drone1"]["start"] = {"world_ned_m": [470.5, 427.5, -24.5], "yaw_deg": -125.0}
        perm_spec["agents"]["Drone2"]["start"] = {"world_ned_m": [473.5, 424.5, -24.5], "yaw_deg": -125.0}
        perm_spec["agents"]["Drone3"]["start"] = {"world_ned_m": [495.5, 435.5, -24.5], "yaw_deg": 45.0}
        perm_spec["agents"]["Drone4"]["start"] = {"world_ned_m": [498.5, 432.5, -24.5], "yaw_deg": 45.0}
        plan = build_reinforcement_schedule(perm_spec, reinforce_count=1)
        frames = simulate_reference_trajectory(perm_spec, plan)
        res = evaluate(perm_spec, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(set(res["farmhouse_team"]), {"Drone3", "Drone4"})

    def test_negative_no_reinforcement_fails(self):
        frames = _build_fixture(self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"), ["T1"], ["T4", "T3", "T2", "T5", "T6"])
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["reinforce_unstarted_warehouse"])

    def test_negative_duplicate_target_fails(self):
        frames = _build_fixture(self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"), ["T1", "T4", "T6"], ["T4", "T3", "T2", "T5"])
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["zero_duplicate_work"])

    def test_negative_collision_and_missing_target_fail(self):
        bad = copy.deepcopy(self.frames)
        bad[10]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(self.spec, bad)["checks"]["collision_free"])

        miss = _build_fixture(self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"), ["T1", "T6"], ["T4", "T3", "T2"])
        res = evaluate(self.spec, miss)
        self.assertFalse(res["success"])
        self.assertIn("T5", res["missing_targets"])


if __name__ == "__main__":
    unittest.main()
