"""Positive and adversarial negative unit tests for CoFly-S L2-15 dropout-resume orbit."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import HZ, STEP, T_DROP_S, TOTAL_MOTION_S, overview_camera_spec, reference_pose  # noqa: E402
from evaluator import (  # noqa: E402
    DROPOUT_AGENT,
    NAMES,
    evaluate,
    inward_yaw_deg,
    load_task_spec,
    polar_from_target,
    projection,
    ring_point_ned,
    wrap,
    yaw_quat,
)


def build_reference_trajectory(
    spec: dict,
    *,
    dropout_override_fn=None,
    pose_override_fn=None,
    collision_override_fn=None,
    emit_dropout_event: bool = True,
    total_s: float = TOTAL_MOTION_S,
) -> dict:
    """Build a synchronized 20 Hz reference trajectory with optional adversarial perturbations."""
    n_steps = int(round(total_s / STEP)) + 1
    zero_ns = 1_000_000_000
    step_ns = round(STEP * 1e9)
    cam_cfg = spec["camera_mount"]
    t2d = spec["target"]["target_2d_ned_m"]
    frames = []
    events = []
    logged_drop = False

    for i in range(n_steps):
        t = i * STEP
        stamp = zero_ns + i * step_ns
        agents = {}
        frame_events = []

        for n in NAMES:
            pos, yaw = reference_pose(spec, n, t)
            pos_list = pos.tolist()
            if pose_override_fn is not None:
                pos_list, yaw = pose_override_fn(i, t, n, pos_list, yaw)

            if i == 0 or t >= total_s - 1.4:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _ = reference_pose(spec, n, t + STEP)
                nxt_list = nxt.tolist()
                if pose_override_fn is not None:
                    nxt_list, _ = pose_override_fn(i + 1, t + STEP, n, nxt_list, yaw)
                vel = [(nxt_list[k] - pos_list[k]) / STEP for k in range(3)]

            col = bool(collision_override_fn(i, t, n)) if collision_override_fn is not None else False
            agents[n] = {
                "position_world_ned_m": pos_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": col,
                "camera": {
                    "position_world_ned_m": pos_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }

        rec = {"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
        if emit_dropout_event and not logged_drop and t >= T_DROP_S - 1e-6:
            logged_drop = True
            _, az_d3 = polar_from_target(t2d, agents[DROPOUT_AGENT]["position_world_ned_m"][:2])
            ev = {
                "event_type": "logical_node_dropout",
                "agent": DROPOUT_AGENT,
                "takeover_lead": "Drone2",
                "dropout_azimuth_deg": round(az_d3, 4),
                "uncompleted_arc_deg": [round(az_d3, 4), 452.0],
                "t_s": t,
                "timestamp_ns": stamp,
                "frame": i,
            }
            if dropout_override_fn is not None:
                ev = dropout_override_fn(ev)
            events.append(ev)
            frame_events.append(ev)
            rec["dropout_event"] = ev
            rec["events"] = frame_events

        frames.append(rec)

    return {"schema": "cofly-trajectory-v1", "task_id": spec["task_id"], "events": events, "frames": frames}


class L215EvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_task_spec()

    def test_prompt_and_milestones_contract(self):
        prompt = self.spec["prompt_zh"]
        self.assertLessEqual(len(prompt), 55, f"prompt_zh too long ({len(prompt)}c): {prompt}")
        self.assertIn("灯塔", prompt)
        for forbidden in ("`", "Drone1", "Drone2", "Drone3", "24", "32", "23.5", "16.0", "uncompleted_arc"):
            self.assertNotIn(forbidden, prompt)
        milestones = self.spec["milestones_zh"]
        self.assertEqual(len(milestones), len(self.spec["phase_order"]))
        for ms in milestones:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone1", "Drone2", "Drone3", "24", "32"):
                self.assertNotIn(forbidden, ms)

    def test_positive_nominal_reference_and_overview_bounds(self):
        payload = build_reference_trajectory(self.spec)
        res = evaluate(self.spec, payload)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], self.spec["phase_order"])
        self.assertGreaterEqual(res["covered_union_deg"], 359.95)
        self.assertLessEqual(res["uncovered_gap_deg"], 0.05)
        self.assertLessEqual(res["breakpoint_gap_deg"], 0.05)
        self.assertLessEqual(res["rebalance_latency_s"], 5.0)
        self.assertGreaterEqual(res["dropout_final_park_radius_m"], 22.0)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.5)
        self.assertTrue(res["downwash_safe"])

        # Verify all 3 drones stay within the static overview camera across all frames
        ov = overview_camera_spec(self.spec)
        for frame in payload["frames"]:
            for n in NAMES:
                pr = projection(
                    frame["agents"][n]["position_world_ned_m"],
                    ov["position_world_ned_m"],
                    ov["quaternion_xyzw"],
                    ov["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(pr["in_frame"], f"{n} left overview at t={frame['t_s']:.2f}s")

    def test_positive_permuted_dropout_and_active_takeover_passes(self):
        """Permuting Drone1..Drone3 (e.g. Drone1 drops out, Drone3 resumes breakpoint) must pass."""
        perm = {"Drone1": "Drone2", "Drone2": "Drone3", "Drone3": "Drone1"}
        base = build_reference_trajectory(self.spec)
        permuted_frames = []
        for f in base["frames"]:
            nf = copy.deepcopy(f)
            nf["agents"] = {perm[k]: v for k, v in f["agents"].items()}
            if "dropout_event" in nf:
                ev = dict(nf["dropout_event"])
                ev["agent"] = perm[ev["agent"]]
                ev["takeover_lead"] = perm[ev["takeover_lead"]]
                nf["dropout_event"] = ev
                nf["events"] = [dict(ev)]
            permuted_frames.append(nf)
        permuted_events = []
        for e in base["events"]:
            ne = dict(e)
            ne["agent"] = perm[ne["agent"]]
            ne["takeover_lead"] = perm[ne["takeover_lead"]]
            permuted_events.append(ne)
        res = evaluate(self.spec, {"events": permuted_events, "frames": permuted_frames})
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"]["dropout_agent"], "Drone1")
        self.assertEqual(set(res["inferred_roles"]["active_names"]), {"Drone2", "Drone3"})

    def test_positive_autonomous_spacing_park_and_minimal_dropout_event_passes(self):
        """Autonomous planner with 30->45 deg spacing, r=20.6m park at orbit z, minimal JSON event, and 6.5s rebalance passes."""
        spec = copy.deepcopy(self.spec)
        spec["orbit"]["initial_azimuths_deg"] = {"Drone1": 80.0, "Drone2": 110.0, "Drone3": 140.0}
        spec["orbit"]["pre_drop_spacing_deg"] = 30.0
        spec["orbit"]["rebalance_spacing_deg"] = 45.0
        spec["orbit"]["rebalance_lead_az_deg"] = 239.8
        spec["orbit"]["rebalance_trail_az_deg"] = 194.8
        spec["dropout"]["safe_park"]["radius_m"] = 20.6
        spec["dropout"]["safe_park"]["z_ned_m"] = -10.5
        t2d = spec["target"]["target_2d_ned_m"]
        spec["dropout"]["safe_park"]["world_ned_m"] = ring_point_ned(t2d, 20.6, 240.0, -10.5)

        def minimal_ev(ev):
            # Omit uncompleted_arc_deg and dropout_azimuth_deg to verify relaxed JSON schema
            return {"event_type": "logical_node_dropout", "agent": ev["agent"]}

        payload = build_reference_trajectory(spec, dropout_override_fn=minimal_ev)
        res = evaluate(self.spec, payload)
        self.assertTrue(res["success"], res)
        self.assertAlmostEqual(res["final"]["active_spacing_deg"], 45.0, delta=0.5)
        self.assertLess(res["dropout_final_park_radius_m"], 22.0)

    def test_negative_uncompleted_breakpoint_arc_uncovered_gap_fails(self):
        # Stop post-dropout orbit 25 deg short, leaving an uncovered gap > 0 deg
        spec = copy.deepcopy(self.spec)
        spec["orbit"]["post_dropout_sweep_deg"] = 185.0
        payload = build_reference_trajectory(spec)
        res = evaluate(self.spec, payload)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["full_coverage_zero_gap"])
        self.assertGreater(res["uncovered_gap_deg"], 20.0)

    def test_negative_active_drones_restart_from_wrong_angle_leaving_breakpoint_gap_fails(self):
        # After dropout at 240 deg, active Drone2 & Drone1 skip forward past 240 deg to 258 deg (+18 deg forward gap)
        spec = copy.deepcopy(self.spec)
        spec["orbit"]["rebalance_lead_az_deg"] = 258.0
        spec["orbit"]["rebalance_trail_az_deg"] = 226.0
        spec["orbit"]["post_dropout_sweep_deg"] = 196.0
        t2d = self.spec["target"]["target_2d_ned_m"]

        def skip_ahead(idx, t, name, pos, yaw):
            if name in ("Drone1", "Drone2") and t > T_DROP_S:
                _, az = polar_from_target(t2d, pos[:2])
                # Push active lead strictly past dropout azimuth + 3.5 deg right after dropout
                az_shift = 42.0 if t < T_DROP_S + 2.5 else 19.0
                new_pos = ring_point_ned(t2d, 16.0, az + az_shift, -10.5)
                return new_pos, wrap(inward_yaw_deg(t2d, new_pos[:2]))
            return pos, yaw

        payload = build_reference_trajectory(spec, pose_override_fn=skip_ahead)
        res = evaluate(self.spec, payload)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["breakpoint_resume_aligned"])
        self.assertGreater(res["breakpoint_gap_deg"], 3.5)

    def test_negative_dropout_drone_never_exits_safely_fails(self):
        t2d = self.spec["target"]["target_2d_ned_m"]

        def keep_d3_on_ring(idx, t, name, pos, yaw):
            if name == DROPOUT_AGENT and t > T_DROP_S:
                # Stays at R=16.0m instead of exiting radially outward to R>=22.0m
                p = ring_point_ned(t2d, 16.0, 240.0, -10.5)
                return p, wrap(inward_yaw_deg(t2d, p[:2]))
            return pos, yaw

        payload = build_reference_trajectory(self.spec, pose_override_fn=keep_d3_on_ring)
        res = evaluate(self.spec, payload)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["dropout_safe_exit"])

    def test_negative_active_drones_stall_without_resuming_fails(self):
        t2d = self.spec["target"]["target_2d_ned_m"]

        def stall_after_drop(idx, t, name, pos, yaw):
            if name in ("Drone1", "Drone2") and t > T_DROP_S:
                # Active drones stall permanently before breakpoint, never resuming coverage
                az = 192.0 if name == "Drone1" else 216.0
                p = ring_point_ned(t2d, 16.0, az, -10.5)
                return p, wrap(inward_yaw_deg(t2d, p[:2]))
            return pos, yaw

        payload = build_reference_trajectory(self.spec, pose_override_fn=stall_after_drop)
        res = evaluate(self.spec, payload)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["formation_rebalance_within_deadline"])
        self.assertFalse(res["checks"]["full_coverage_zero_gap"])

    def test_negative_radial_drift_and_collision_fail(self):
        t2d = self.spec["target"]["target_2d_ned_m"]

        def radial_drift(idx, t, name, pos, yaw):
            if name == "Drone2" and abs(t - 18.0) <= 0.3:
                _, az = polar_from_target(t2d, pos[:2])
                p = ring_point_ned(t2d, 17.4, az, -10.5)  # +1.4 m radial drift (> 0.60 m)
                return p, wrap(inward_yaw_deg(t2d, p[:2]))
            return pos, yaw

        res_drift = evaluate(self.spec, build_reference_trajectory(self.spec, pose_override_fn=radial_drift))
        self.assertFalse(res_drift["success"])
        self.assertFalse(res_drift["checks"]["radial_altitude_heading_maintained"])

        res_col = evaluate(
            self.spec,
            build_reference_trajectory(self.spec, collision_override_fn=lambda i, t, n: n == "Drone1" and i == 100),
        )
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["collision_free"])

    def test_negative_missing_explicit_dropout_event_fails(self):
        payload = build_reference_trajectory(self.spec, emit_dropout_event=False)
        res = evaluate(self.spec, payload)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["explicit_dropout_event"])


if __name__ == "__main__":
    unittest.main()
