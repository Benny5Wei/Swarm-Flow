"""Positive (including swapped pairs, 1 vs 2 reinforced turbines, omnidirectional standoffs) and adversarial negative unit tests for CoFly-S L2-14."""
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

from controller import (  # noqa: E402
    STEP,
    build_reinforcement_schedule,
    overview_camera_spec,
    render_demo_frame,
    simulate_reference_trajectory,
)
from evaluator import (  # noqa: E402
    _discover_teams_at_t0,
    evaluate,
    frame_metrics,
    inward_yaw_deg,
    load_task_spec,
    projection,
    yaw_quat,
)


def _make_frame(
    spec: dict,
    index: int,
    stamp_ns: int,
    positions_ned: dict,
    *,
    yaw_by_drone: dict | None = None,
    speed: float = 0.0,
    collision: bool = False,
) -> dict:
    cam_cfg = spec["camera_mount"]
    pitch_deg = float(cam_cfg["pitch_deg"])
    hfov_deg = float(cam_cfg["hfov_deg"])
    size_px = list(cam_cfg["size_px"])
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
                "quaternion_xyzw": yaw_quat(yaw, pitch_deg),
                "hfov_deg": hfov_deg,
                "size_px": size_px,
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * STEP, "agents": agents}


def _omnidirectional_pair_slots(spec: dict, tid: str, azimuth_deg: float, radius_m: float, span_m: float = 4.0) -> list[list[float]]:
    """Generate a pair of safe standoff positions around tower `tid` at arbitrary azimuth & radius."""
    tspec = spec["targets"][tid]
    tx, ty = tspec["center_2d_ned_m"]
    tz = float(tspec["inspect_z_ned_m"])
    rad = math.radians(azimuth_deg)
    cx = tx + radius_m * math.cos(rad)
    cy = ty + radius_m * math.sin(rad)
    tang_x, tang_y = -math.sin(rad), math.cos(rad)
    half = 0.5 * span_m
    return [
        [cx - half * tang_x, cy - half * tang_y, tz],
        [cx + half * tang_x, cy + half * tang_y, tz],
    ]


def _build_piecewise_fixture(
    spec: dict,
    team0: tuple[str, str],
    team1: tuple[str, str],
    seq0: list[str],
    seq1: list[str],
    *,
    slot_fn=None,
    rally_slots: list[list[float]] | None = None,
    rally_yaw: float | None = None,
    step_trans0: int = 8,
    step_trans1: int = 12,
    step_hold: int = 20,
    rally_hold_frames: int = 28,
) -> list[dict]:
    """Build synchronized piecewise trajectory for positive-variant or adversarial tests."""
    stg = {n: spec["agents"][n]["start"]["world_ned_m"] for n in spec["names"]}
    names = list(spec["names"])
    rz = spec["rally_zone"]
    ral_slots = rally_slots or rz["default_slots_ned_m"]
    r_yaw = float(rz["default_yaw_deg"] if rally_yaw is None else rally_yaw)
    ral = {names[i]: list(ral_slots[i]) for i in range(len(names))}

    def expand_team(members: tuple[str, str], seq: list[str], step_trans: int):
        pts = [list(stg[m]) for m in members]
        yaws = [float(spec["agents"][m]["start"]["yaw_deg"]) for m in members]
        out_p = [list(pts) for _ in range(3)]
        out_y = [list(yaws) for _ in range(3)]
        for tid in seq:
            tspec = spec["targets"][tid]
            raw_slots = slot_fn(tid) if slot_fn is not None else tspec["standoff_slots_ned_m"]
            mid_dir = math.dist(
                [(pts[0][k] + raw_slots[0][k]) * 0.5 for k in range(3)],
                [(pts[1][k] + raw_slots[1][k]) * 0.5 for k in range(3)],
            )
            mid_flp = math.dist(
                [(pts[0][k] + raw_slots[1][k]) * 0.5 for k in range(3)],
                [(pts[1][k] + raw_slots[0][k]) * 0.5 for k in range(3)],
            )
            slots = [raw_slots[0], raw_slots[1]] if mid_dir >= mid_flp else [raw_slots[1], raw_slots[0]]
            t2d = tspec["center_2d_ned_m"]
            target_yaws = [inward_yaw_deg(t2d, s[:2]) for s in slots]
            for k in range(1, step_trans + 1):
                u = k / step_trans
                out_p.append([[pts[i][c] + u * (slots[i][c] - pts[i][c]) for c in range(3)] for i in range(2)])
                out_y.append([yaws[i] + u * (target_yaws[i] - yaws[i]) for i in range(2)])
            for _ in range(step_hold):
                out_p.append([list(slots[0]), list(slots[1])])
                out_y.append(list(target_yaws))
            pts = [list(slots[0]), list(slots[1])]
            yaws = list(target_yaws)
        return out_p, out_y

    p0, y0 = expand_team(team0, seq0, step_trans0)
    p1, y1 = expand_team(team1, seq1, step_trans1)
    n_inspect = max(len(p0), len(p1))
    while len(p0) < n_inspect:
        p0.append(list(p0[-1]))
        y0.append(list(y0[-1]))
    while len(p1) < n_inspect:
        p1.append(list(p1[-1]))
        y1.append(list(y1[-1]))

    zero = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    frames = []
    for i in range(n_inspect):
        pos = {team0[0]: p0[i][0], team0[1]: p0[i][1], team1[0]: p1[i][0], team1[1]: p1[i][1]}
        yaw_map = {team0[0]: y0[i][0], team0[1]: y0[i][1], team1[0]: y1[i][0], team1[1]: y1[i][1]}
        frames.append(_make_frame(spec, i, zero + i * step_ns, pos, yaw_by_drone=yaw_map, speed=0.0))

    last = {n: frames[-1]["agents"][n]["position_world_ned_m"] for n in names}
    # Assign rally slots in Y-sorted order matching drone order to avoid crossing in linear fixture transit
    drones_sorted = sorted(names, key=lambda n: last[n][1])
    ral_sorted = sorted([list(s) for s in ral_slots], key=lambda s: s[1])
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


class CoflyL214EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec()
        self.plan = build_reinforcement_schedule(self.spec)
        self.frames = simulate_reference_trajectory(self.spec, self.plan)

    def test_prompt_and_milestones_hygiene(self):
        prompt = self.spec["prompt_zh"]
        self.assertLessEqual(len(prompt), 55, f"prompt_zh too long: {len(prompt)}")
        self.assertNotIn("`", prompt)
        for text in [prompt, *self.spec["milestones_zh"]]:
            self.assertNotIn("`", text)
            self.assertFalse(re.search(r"Drone\d|Team_\d|T\d", text), f"Forbidden ID in text: {text}")
            self.assertFalse(re.search(r"\d+\.\d+", text), f"Magic coordinate/number in text: {text}")
        self.assertEqual(len(self.spec["milestones_zh"]), len(self.spec["milestone_order"]))

    def test_positive_nominal_two_reinforced_turbines_and_hud(self):
        ov = overview_camera_spec(self.spec)
        for tid, tspec in self.spec["targets"].items():
            pr = projection(tspec["look_at_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"])
            self.assertTrue(pr["in_frame"], f"Tower {tid} outside overview: {pr}")
        for fr in self.frames[::15]:
            for n, ag in fr["agents"].items():
                pr = projection(ag["position_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"])
                self.assertTrue(pr["in_frame"], f"{n} exited overview at t={fr['t_s']:.2f}s: {pr}")

        res = evaluate(self.spec, self.frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], self.spec["milestone_order"])
        self.assertEqual(res["lighthouse_team_reinforced_turbines"], ["T2", "T5"])
        self.assertEqual(res["turbine_team_completed_turbines"], ["T3", "T4", "T6"])
        self.assertEqual(res["missing_targets"], [])
        self.assertEqual(res["duplicate_work_violations"], [])
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertEqual(res["concurrency_conflicts"], 0)
        self.assertGreaterEqual(res["rally_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertEqual(res["downwash_violations"], 0)
        self.assertGreaterEqual(res["min_agl_m"], 1.5)
        self.assertGreater(res["target_in_any_fpv_fraction"], 0.90)

        teams = _discover_teams_at_t0(self.spec, self.frames[0]["agents"])
        fm = frame_metrics(self.spec, self.frames[0]["agents"], teams=teams)
        dummy_imgs = {n: np.zeros((720, 1280, 3), dtype=np.uint8) for n in (*self.spec["names"], "overview")}
        hud = render_demo_frame(
            dummy_imgs, self.spec, self.plan, self.frames[0]["agents"], 0.0,
            {"initial_staging": {"frame": 0, "t_s": 0.0}},
            fm=fm, wp_status={t: "unstarted" for t in self.spec["targets"]},
            wp_owner={}, rally_hold_s=0.0, trails_xy={n: [] for n in self.spec["names"]},
        )
        self.assertEqual(hud.shape, (1080, 1920, 3))

    def test_positive_reinforce_one_turbine_only(self):
        """Positive: Lighthouse team finishes T1 and reinforces exactly 1 unstarted turbine (T2); turbine team covers T3,T4,T6,T5."""
        plan1 = build_reinforcement_schedule(self.spec, reinforce_count=1)
        frames1 = simulate_reference_trajectory(self.spec, plan1)
        res = evaluate(self.spec, frames1)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["lighthouse_team_reinforced_turbines"], ["T2"])
        self.assertEqual(res["turbine_team_completed_turbines"], ["T3", "T4", "T5", "T6"])

    def test_positive_swapped_pairs_and_cross_paired_teams(self):
        """Role-agnostic positive: swap Drone1/2 <-> Drone3/4, cross-pair (Drone1,Drone3) vs (Drone2,Drone4), and shuffle rally."""
        perm_spec = copy.deepcopy(self.spec)
        perm_spec["agents"]["Drone1"]["start"]["world_ned_m"] = [6.0, 20.0, -10.5]
        perm_spec["agents"]["Drone2"]["start"]["world_ned_m"] = [6.0, 24.0, -10.5]
        perm_spec["agents"]["Drone3"]["start"]["world_ned_m"] = [6.0, 2.0, -10.5]
        perm_spec["agents"]["Drone4"]["start"]["world_ned_m"] = [6.0, 6.0, -10.5]

        perm_plan = build_reinforcement_schedule(perm_spec)
        self.assertEqual(set(perm_plan["teams"][perm_plan["lighthouse_team"]]), {"Drone3", "Drone4"})
        frames = simulate_reference_trajectory(perm_spec, perm_plan)
        res_swap = evaluate(perm_spec, frames)
        self.assertTrue(res_swap["success"], res_swap)
        self.assertEqual(set(res_swap["lighthouse_team"]), {"Drone3", "Drone4"})
        self.assertEqual(set(res_swap["turbine_team"]), {"Drone1", "Drone2"})

        cross_spec = copy.deepcopy(self.spec)
        cross_spec["agents"]["Drone1"]["start"]["world_ned_m"] = [6.0, 2.0, -10.5]
        cross_spec["agents"]["Drone3"]["start"]["world_ned_m"] = [6.0, 6.0, -10.5]
        cross_spec["agents"]["Drone2"]["start"]["world_ned_m"] = [6.0, 20.0, -10.5]
        cross_spec["agents"]["Drone4"]["start"]["world_ned_m"] = [6.0, 24.0, -10.5]
        cross_plan = build_reinforcement_schedule(cross_spec, taken_targets=["T5"])
        cross_frames = simulate_reference_trajectory(cross_spec, cross_plan)
        res_cross = evaluate(cross_spec, cross_frames)
        self.assertTrue(res_cross["success"], res_cross)
        self.assertEqual(set(res_cross["lighthouse_team"]), {"Drone1", "Drone3"})
        self.assertEqual(res_cross["lighthouse_team_reinforced_turbines"], ["T5"])

    def test_positive_omnidirectional_standoffs_and_angled_lighthouse_rally(self):
        """Positive: Omnidirectional standoff angles/radii per tower + free-centroid angled 4-drone abreast rally SW of Lighthouse."""
        angles_and_radii = {
            "T1": (215.0, 18.0),
            "T2": (130.0, 20.0),
            "T3": (250.0, 16.0),
            "T4": (45.0, 22.0),
            "T5": (160.0, 17.0),
            "T6": (300.0, 21.0),
        }
        # Free-centroid 4-drone abreast formation SW of CoastLighthouse [54, -7] at r=22 m, azimuth=225 deg, facing NE (45 deg)
        lh_xy = self.spec["targets"]["T1"]["center_2d_ned_m"]
        az_rad = math.radians(225.0)
        cx = lh_xy[0] + 22.0 * math.cos(az_rad)
        cy = lh_xy[1] + 22.0 * math.sin(az_rad)
        rally_yaw = inward_yaw_deg(lh_xy, [cx, cy])
        r_rad = math.radians(rally_yaw)
        right = (-math.sin(r_rad), math.cos(r_rad))
        rally_slots = [
            [cx + off * right[0], cy + off * right[1], -9.5]
            for off in (-4.5, -1.5, 1.5, 4.5)
        ]

        frames = _build_piecewise_fixture(
            self.spec,
            ("Drone1", "Drone2"),
            ("Drone3", "Drone4"),
            ["T1", "T2"],
            ["T3", "T4", "T6", "T5"],
            slot_fn=lambda tid: _omnidirectional_pair_slots(self.spec, tid, *angles_and_radii[tid]),
            rally_slots=rally_slots,
            rally_yaw=rally_yaw,
        )
        res = evaluate(self.spec, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["lighthouse_team_reinforced_turbines"], ["T2"])

    def test_negative_no_reinforcement_lighthouse_team_idles_fails(self):
        """Negative 1: Lighthouse pair idles after T1 while turbine pair inspects all 5 turbines T2..T6."""
        frames = _build_piecewise_fixture(
            self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"),
            ["T1"], ["T3", "T2", "T4", "T5", "T6"],
        )
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["reinforce_unstarted_turbine"])
        self.assertEqual(res["lighthouse_team_reinforced_turbines"], [])

    def test_negative_lighthouse_team_starts_turbine_before_lighthouse_fails(self):
        """Negative 2: Lighthouse pair inspects T2 before finishing Lighthouse T1."""
        frames = _build_piecewise_fixture(
            self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"),
            ["T2", "T1"], ["T3", "T4", "T5", "T6"],
        )
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["lighthouse_completed_first"])

    def test_negative_duplicate_completed_turbine_fails(self):
        """Negative 3a: Lighthouse team duplicates already-completed T3 instead of an unstarted turbine."""
        frames = _build_piecewise_fixture(
            self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"),
            ["T1", "T3"], ["T3", "T2", "T4", "T5", "T6"],
        )
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["zero_duplicate_work"])
        self.assertGreater(len(res["duplicate_work_violations"]), 0)

    def test_negative_reinforce_already_started_turbine_fails(self):
        """Negative 3b: Lighthouse team redirects onto IN-PROGRESS turbine T4 instead of unstarted T2/T5/T6."""
        dup = copy.deepcopy(self.frames)
        t4_slots = self.spec["targets"]["T4"]["standoff_slots_ned_m"]
        t4_yaw = inward_yaw_deg(self.spec["targets"]["T4"]["center_2d_ned_m"], t4_slots[0][:2])
        t4_idx = next(
            i for i, f in enumerate(dup)
            if math.dist(f["agents"]["Drone3"]["position_world_ned_m"], t4_slots[0]) <= 0.5
            and math.hypot(*f["agents"]["Drone3"]["velocity_world_ned_mps"]) <= 0.35
        )
        for i in range(t4_idx, min(len(dup), t4_idx + 20)):
            for m, sl in zip(("Drone1", "Drone2"), t4_slots):
                dup[i]["agents"][m]["position_world_ned_m"] = list(sl)
                dup[i]["agents"][m]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
                dup[i]["agents"][m]["quaternion_xyzw"] = yaw_quat(t4_yaw, 0.0)
                dup[i]["agents"][m]["camera"]["position_world_ned_m"] = list(sl)
                dup[i]["agents"][m]["camera"]["quaternion_xyzw"] = yaw_quat(t4_yaw, float(self.spec["camera_mount"]["pitch_deg"]))
        res = evaluate(self.spec, dup)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["zero_duplicate_work"])
        self.assertFalse(res["checks"]["zero_concurrency_conflict"])

    def test_negative_concurrency_conflict_fails(self):
        """Negative 4: Turbine team enters T5 while Lighthouse team is inspecting T5 (concurrency > 1 team)."""
        conf = copy.deepcopy(self.frames)
        t5_slots = self.spec["targets"]["T5"]["standoff_slots_ned_m"]
        t5_yaw = inward_yaw_deg(self.spec["targets"]["T5"]["center_2d_ned_m"], t5_slots[0][:2])
        t5_idx = next(
            i for i, f in enumerate(conf)
            if math.dist(f["agents"]["Drone1"]["position_world_ned_m"], t5_slots[0]) <= 1.0
        )
        for i in range(t5_idx, min(len(conf), t5_idx + 5)):
            for m, sl in zip(("Drone3", "Drone4"), t5_slots):
                p = [sl[0] - 2.5, sl[1], sl[2]]
                conf[i]["agents"][m]["position_world_ned_m"] = p
                conf[i]["agents"][m]["quaternion_xyzw"] = yaw_quat(t5_yaw, 0.0)
                conf[i]["agents"][m]["camera"]["position_world_ned_m"] = p
                conf[i]["agents"][m]["camera"]["quaternion_xyzw"] = yaw_quat(t5_yaw, float(self.spec["camera_mount"]["pitch_deg"]))
        res = evaluate(self.spec, conf)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["zero_concurrency_conflict"])
        self.assertGreater(res["concurrency_conflicts"], 0)
        self.assertGreater(res["max_concurrency_observed"], 1)

    def test_negative_missed_tower_t6_fails(self):
        """Negative 5: Tower T6 is omitted (only 5/6 towers inspected)."""
        frames = _build_piecewise_fixture(
            self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"),
            ["T1", "T2", "T5"], ["T3", "T4"],
        )
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["all_towers_completed_zero_omission"])
        self.assertIn("T6", res["missing_targets"])

    def test_negative_no_lighthouse_rally_empty_air_yaw_column_and_short_hold_fail(self):
        """Negative 6: Empty-air rally, facing away from Lighthouse, non-abreast column, or short hold < 1.5s fail."""
        # 6a. Empty-air rally at old [96, 46, -16]
        empty_air_slots = [[96.0, 40.0, -16.0], [96.0, 44.0, -16.0], [96.0, 48.0, -16.0], [96.0, 52.0, -16.0]]
        frames_air = _build_piecewise_fixture(
            self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"),
            ["T1", "T2", "T5"], ["T3", "T4", "T6"],
            rally_slots=empty_air_slots, rally_yaw=180.0,
        )
        res_air = evaluate(self.spec, frames_air)
        self.assertFalse(res_air["success"])
        self.assertFalse(res_air["checks"]["lighthouse_rally_hold"])

        # 6b. In front of Lighthouse but facing AWAY (180 deg)
        away = copy.deepcopy(self.frames)
        for f in away[-30:]:
            for n in self.spec["names"]:
                f["agents"][n]["quaternion_xyzw"] = yaw_quat(180.0, 0.0)
                f["agents"][n]["camera"]["quaternion_xyzw"] = yaw_quat(180.0, float(self.spec["camera_mount"]["pitch_deg"]))
        res_away = evaluate(self.spec, away)
        self.assertFalse(res_away["success"])
        self.assertFalse(res_away["checks"]["lighthouse_rally_hold"])

        # 6c. Column instead of abreast in front of Lighthouse
        col_slots = [[20.0, -7.0, -10.5], [24.0, -7.0, -10.5], [28.0, -7.0, -10.5], [32.0, -7.0, -10.5]]
        frames_col = _build_piecewise_fixture(
            self.spec, ("Drone1", "Drone2"), ("Drone3", "Drone4"),
            ["T1", "T2", "T5"], ["T3", "T4", "T6"],
            rally_slots=col_slots, rally_yaw=0.0,
        )
        res_col = evaluate(self.spec, frames_col)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["lighthouse_rally_hold"])

        # 6d. Short rally hold < 1.5s
        short_hold = copy.deepcopy(self.frames[:-45])
        res_short = evaluate(self.spec, short_hold)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["lighthouse_rally_hold"])
        self.assertLess(res_short["rally_hold_s"], 1.5)

    def test_negative_blind_fov_and_safety_failures(self):
        """Negative 7: Blind camera FOV during lighthouse inspection, separation/downwash, collision, AGL, and gap > 0.15s."""
        # 7a. Blind FOV on T1 (camera pitched +90 deg skyward so 0 anchors visible)
        blind = copy.deepcopy(self.frames)
        for f in blind[:250]:
            for n in ("Drone1", "Drone2"):
                f["agents"][n]["camera"]["quaternion_xyzw"] = yaw_quat(0.0, 75.0)
        res_blind = evaluate(self.spec, blind)
        self.assertFalse(res_blind["success"])
        self.assertFalse(res_blind["checks"]["lighthouse_completed_first"])

        # 7b. Separation / downwash violation
        sep = copy.deepcopy(self.frames)
        sep[15]["agents"]["Drone2"]["position_world_ned_m"] = list(sep[15]["agents"]["Drone1"]["position_world_ned_m"])
        res_sep = evaluate(self.spec, sep)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation"])
        self.assertFalse(res_sep["checks"]["downwash_safety"])

        # 7c. Airborne collision
        col = copy.deepcopy(self.frames)
        col[15]["agents"]["Drone1"]["collision"] = True
        res_col = evaluate(self.spec, col)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["collision_free"])

        # 7d. Low AGL violation
        low_agl = copy.deepcopy(self.frames)
        low_agl[15]["agents"]["Drone1"]["position_world_ned_m"][2] = 0.5
        res_agl = evaluate(self.spec, low_agl)
        self.assertFalse(res_agl["success"])
        self.assertFalse(res_agl["checks"]["min_agl_safety"])

        # 7e. Sample gap > 0.15s
        gapped = copy.deepcopy(self.frames)
        del gapped[10:15]
        res_gap = evaluate(self.spec, gapped)
        self.assertFalse(res_gap["success"])
        self.assertFalse(res_gap["checks"]["continuous_synchronized_sampling"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
