"""Unit & integration tests for the CoFly-S Zero-Privilege Evaluation Harness."""
from __future__ import annotations

import json
import math
from unittest.mock import Mock, patch
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import av

from tools.cofly_eval import (
    ACTION_SCHEMA,
    SELECTED_9_TASKS,
    ZeroPrivilegeSession,
    assert_zero_privilege_payload,
    compute_process_score,
    list_supported_tasks,
    resolve_task_config,
    run_unmodified_evaluator,
)
from tools.cofly_eval.process_score import format_process_score_report, milestone_labels, write_queued_placeholders
from tools.cofly_eval.runtime_events import RuntimeEventTracker, wrap_deg
from tools.cofly_eval.sim_backends import AirSimBackend, UnrealZooBackend
from tools.cofly_eval.task_registry import REPO_ROOT
from tools.dashboard.scanner import scan_zero_priv_evals

SUMMARY_REQUIRED_KEYS = {
    "task_id",
    "level",
    "suite_dir",
    "scene_id",
    "prompt_zh",
    "model",
    "privilege_mode",
    "status",
    "steps_taken",
    "duration_s",
    "process_score_pct",
    "milestone_score_pct",
    "milestones_passed",
    "milestones_total",
    "milestone_details",
    "check_score_pct",
    "checks_passed",
    "checks_total",
    "safety_score_pct",
    "collisions_count",
    "min_separation_m",
    "binary_success",
    "video_relpath",
    "notes",
}


class ZeroPrivilegeHarnessTests(unittest.TestCase):
    def test_01_privileged_key_redaction_rejects_leaks(self) -> None:
        clean = {
            "task_id": "L1-1",
            "prompt_zh": "飞向灯塔",
            "drone_ids": ["Drone1"],
            "drones": {
                "Drone1": {
                    "own_local_xyz_m": [0.0, 0.0, 0.0],
                    "own_yaw_deg": 0.0,
                    "own_speed_mps": 0.0,
                    "agl_m": 10.0,
                    "active": True,
                    "faulted": False,
                    "collision": False,
                    "fpv_image": "/tmp/step_000/fpv_Drone1.png",
                }
            },
            "fpv_images": {"Drone1": "/tmp/step_000/fpv_Drone1.png"},
        }
        assert_zero_privilege_payload(clean)

        leaks = [
            {"position_world_ned_m": [1.0, 2.0, -3.0]},
            {"target_berth": "Berth-2"},
            {"open_side": "left"},
            {"marker_azimuth_deg": 120.0},
            {"task_spec": {}},
            {"fpv_images": {"overview": "/tmp/overview.png"}},
            {"drones": {"Drone1": {"fpv_image": "/tmp/overview.png"}}},
            {"nested": {"changed_dock": "Dock-B"}},
            {"target_color": "red"},
            {"alarm_order": ["S1", "S2"]},
            {"ground_z_ned_m": 1.0},
        ]
        for bad in leaks:
            with self.assertRaises(AssertionError, msg=f"Expected leak rejection for {bad}"):
                assert_zero_privilege_payload(bad)

    def test_02_all_9_real_trajectories_with_unmodified_evaluators(self) -> None:
        self.assertEqual(len(SELECTED_9_TASKS), 9)
        for tid in SELECTED_9_TASKS:
            cfg = resolve_task_config(tid)
            traj_path = cfg.suite_dir / "trajectory.json"
            with self.subTest(task=tid), tempfile.TemporaryDirectory() as td:
                if not traj_path.is_file():
                    self.skipTest(f"External replay missing for {tid}")
                replay = json.loads(traj_path.read_text())
                if isinstance(replay, list) and cfg.trajectory_format == "dict":
                    traj_path = Path(td) / "trajectory.json"
                    traj_path.write_text(json.dumps({"frames": replay}))
                metrics = run_unmodified_evaluator(cfg, traj_path)
                ps = compute_process_score(metrics, cfg)
                self.assertEqual(ps["binary_success"], int(metrics["success"]))
                if not metrics["success"]:
                    # Pre-review captures used a different corridor, rally or object change.
                    rejection = {
                        "L2-9": "within_surveyed_corridor",
                        "L3-1": "post_confirm_rally_rendezvous_hold",
                        "L3-13": "verified_change",
                    }
                    self.assertIn(tid, rejection)
                    self.assertFalse(metrics["checks"][rejection[tid]])
                    self.assertLess(ps["process_score"], 100.0)
                    continue
                self.assertEqual(ps["process_score"], 100.0)
                self.assertEqual(ps["milestone_score"], 100.0)
                self.assertEqual(ps["check_score"], 100.0)
                self.assertEqual(ps["safety_score"], 100.0)

    def test_03_mock_session_all_9_tasks_evaluator_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for tid in SELECTED_9_TASKS:
                sdir = root / tid / "sess"
                rdir = root / tid / "res"
                sess = ZeroPrivilegeSession(
                    tid, session_dir=sdir, results_dir=rdir, mock=True, record_video=False
                )
                obs0 = sess.start()
                assert_zero_privilege_payload(obs0)
                self.assertIn("action_schema", obs0)
                self.assertEqual(obs0["step_index"], 0)
                d0 = obs0["drone_ids"][0]
                self.assertEqual(obs0["drones"][d0]["own_local_xyz_m"], [0.0, 0.0, 0.0])
                self.assertTrue(Path(obs0["fpv_images"][d0]).is_file())

                obs1 = sess.step({
                    d0: {
                        "dfwd_m": 3.0,
                        "dright_m": 1.0,
                        "dup_m": 0.5,
                        "dyaw_deg": 15.0,
                        "speed_mps": 3.0,
                        "duration_s": 1.5,
                        "radio_msg": "moving forward",
                    }
                })
                assert_zero_privilege_payload(obs1)
                self.assertEqual(obs1["step_index"], 1)
                self.assertGreater(obs1["sim_time_s"], 1.0)
                self.assertTrue(Path(obs1["fpv_images"][d0]).is_file())
                self.assertNotEqual(obs1["drones"][d0]["own_local_xyz_m"], [0.0, 0.0, 0.0])

                st = sess.status()
                assert_zero_privilege_payload(st)
                self.assertEqual(st["step_index"], 1)

                summary = sess.finish()
                self.assertEqual(summary["status"], "completed")
                self.assertTrue(SUMMARY_REQUIRED_KEYS.issubset(summary.keys()))
                self.assertTrue((rdir / "eval_trajectory.json").is_file())
                self.assertTrue((rdir / "metrics.json").is_file())
                self.assertTrue((rdir / "summary.json").is_file())

    def test_04_cli_daemon_mock_roundtrip_and_video(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "cli_sess"
            rdir = root / "L1-1_hydrogen_zp"
            py = sys.executable

            def run_cli(*cli_args: str) -> dict:
                proc = subprocess.run(
                    [py, "-m", "tools.cofly_eval.zero_priv_env", *cli_args],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"CLI failed: {proc.stderr}\n{proc.stdout}")
                return json.loads(proc.stdout)

            start_obs = run_cli(
                "start", "--task", "L1-1", "--mock",
                "--session-dir", str(sdir), "--results-dir", str(rdir),
            )
            assert_zero_privilege_payload(start_obs)
            self.assertEqual(start_obs["task_id"], "L1-1")
            self.assertEqual(ACTION_SCHEMA["fields"]["dfwd_m"].startswith("float"), True)

            step_obs = run_cli(
                "step", "--task", "L1-1", "--session-dir", str(sdir),
                "--actions", json.dumps({"Drone1": {"dfwd_m": 4.0, "dyaw_deg": -10.0, "duration_s": 1.5}}),
            )
            assert_zero_privilege_payload(step_obs)
            self.assertEqual(step_obs["step_index"], 1)

            status_obs = run_cli("status", "--task", "L1-1", "--session-dir", str(sdir))
            assert_zero_privilege_payload(status_obs)
            self.assertEqual(status_obs["step_index"], 1)

            finish_summary = run_cli("finish", "--task", "L1-1", "--session-dir", str(sdir))
            self.assertEqual(finish_summary["status"], "completed")
            self.assertEqual(finish_summary["privilege_mode"], "zero_privilege_fpv")
            self.assertEqual(finish_summary["model"], "gemini-4-hydrogen-high")

            mp4 = rdir / "eval_video.mp4"
            self.assertTrue(mp4.is_file() and mp4.stat().st_size > 0)
            with av.open(str(mp4)) as container:
                frames = list(container.decode(video=0))
                self.assertGreater(len(frames), 10)
                self.assertEqual((frames[0].width, frames[0].height), (1920, 1080))

    def test_05_dashboard_summary_contract_and_queued_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_repo = Path(td)
            res_root = fake_repo / "tools/cofly_eval/results"
            written = write_queued_placeholders(results_root=res_root, overwrite=True)
            self.assertEqual(len(written), 9)
            for p in written:
                data = json.loads(p.read_text(encoding="utf-8"))
                self.assertTrue(SUMMARY_REQUIRED_KEYS.issubset(data.keys()))
                self.assertEqual(data["status"], "queued")
                self.assertEqual(data["privilege_mode"], "zero_privilege_fpv")
                self.assertGreater(len(data["milestone_details"]), 0)

            ov_evals = scan_zero_priv_evals(fake_repo)
            self.assertEqual(ov_evals["total"], 9)
            self.assertEqual(len(ov_evals["entries"]), 9)
            self.assertEqual({e["task_id"] for e in ov_evals["entries"]}, set(SELECTED_9_TASKS))


    def test_variant_resolution_and_label_coverage(self):
        rows = list_supported_tasks()
        self.assertEqual(len(rows), 126)
        self.assertEqual(len({r["task_id"] for r in rows}), 126)
        self.assertEqual(sum("__" not in r["task_id"] for r in rows), 42)
        pending = {
            "L2-5", "L2-5__s2_farmstead", "L2-5__s3_citysample", "L2-9__s3_citysample",
            "L2-10", "L2-16__s2_farmstead", "L3-6", "L3-6__s2_ridge_ruins", "L3-6__s3_cargo_port",
            "L3-7", "L3-7__s2_fishing_village", "L3-7__s3_industrial_plant",
        }
        for row in rows:
            with self.subTest(key=row["task_id"]):
                if row["task_id"] in pending:
                    with self.assertRaisesRegex(ValueError, "(?i)verified native"):
                        resolve_task_config(row["task_id"])
                    continue
                cfg = resolve_task_config(row["task_id"])
                self.assertEqual(cfg.task_id, row["task_id"])
                self.assertTrue(cfg.prompt_zh)
                self.assertIn(cfg.eval_support_tier, {"full", "partial_static_scene", "requires_dynamic_scene"})
                self.assertEqual(cfg.eval_support_tier, row["eval_support_tier"])
                self.assertTrue(milestone_labels(cfg))
                self.assertGreaterEqual(len(cfg.drone_ids), 2)
                for n in cfg.drone_ids:
                    pose = cfg.spawn_poses_ned_m[n]
                    self.assertEqual(len(pose["pos_ned_m"]), 3)
                    self.assertTrue(all(math.isfinite(v) for v in [*pose["pos_ned_m"], pose["yaw_deg"]]))
                RuntimeEventTracker(cfg)
        cfg = resolve_task_config("L1-1__s2_cargo_port")
        self.assertEqual(resolve_task_config(cfg.spec_path).task_id, cfg.task_id)
        self.assertEqual(resolve_task_config(cfg.suite_dir).task_id, cfg.task_id)
        self.assertEqual(resolve_task_config("L3-11").ground_z_ned_m, 1.0)
        position = resolve_task_config("L3-12").spawn_poses_ned_m["Drone2"]["pos_ned_m"]
        for actual, expected in zip(position, [23.63, -29.25, -6.0], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_variant_evaluator_entrypoints(self):
        with tempfile.TemporaryDirectory() as td:
            for key in ("L1-2", "L2-4__s3_snow_village", "L2-10__s2_industrial_plant", "L2-16__s3_arctic"):
                with self.subTest(key=key):
                    root = Path(td) / key
                    session = ZeroPrivilegeSession(key, session_dir=root, results_dir=root, mock=True, record_video=False)
                    session.start()
                    session.step(duration_s=session.cfg.dt_s)
                    summary = session.finish()
                    self.assertEqual(summary["process_score_pct"], 0)
                    self.assertFalse(summary["binary_success"])
                    if key == "L2-4__s3_snow_village":
                        self.assertEqual(summary["status"], "insufficient_samples")
                        full = root / "full"
                        session = ZeroPrivilegeSession(key, session_dir=full, results_dir=full, mock=True, record_video=False)
                        session.start()
                        count = session.cfg.raw_spec["criteria"]["min_sample_count"]
                        with patch.object(session.backend, "_render_images", return_value=session.recent[-1][1]):
                            session.step(duration_s=(count - 1) * session.cfg.dt_s)
                        self.assertEqual(session.finish()["status"], "completed")
                        metrics = json.loads((full / "metrics.json").read_text())
                        self.assertIn("split_two_vs_two_around_barn", metrics["checks"])

    def test_cardinal_adapter_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for key, adapter in (("L1-1", AirSimBackend), ("L3-10", UnrealZooBackend)):
                session = ZeroPrivilegeSession(key, session_dir=root, results_dir=root, record_video=False)
                self.assertIsInstance(session.backend, adapter)
                backend = session.backend
                for angle, north, east in ((0, 1, 0), (90, 0, 1), (180, -1, 0), (-90, 0, -1)):
                    with self.subTest(adapter=adapter, angle=angle):
                        for cmd, dn, de in (({"forward": 1}, north, east), ({"right": 1}, -east, north),
                                            ({"dx": north, "dy": east}, north, east)):
                            plan = session._parse_drone_cmd("Drone1", dict(cmd, heading_deg=angle), [0, 0, 0], 0, 1)
                            expected = (dn, de) if adapter == AirSimBackend else (de, dn)
                            self.assertAlmostEqual(plan["p1"][0], expected[0])
                            self.assertAlmostEqual(plan["p1"][1], expected[1])
                            self.assertEqual(backend.horizontal_axes(*expected), (dn, de))
                            self.assertAlmostEqual(wrap_deg(backend.convert_heading(plan["y1"]) - angle), 0)
                            self.assertAlmostEqual(math.cos(math.radians(plan["y1"])), north if adapter == AirSimBackend else east)

    def test_camera_alignment_relative_retry_and_fail_closed(self):
        cfg = resolve_task_config("L3-10")
        backend = UnrealZooBackend(cfg, Path("."))
        backend.api = Mock()
        backend.cam_ids = {"Drone1": 1, "Drone2": 2}
        backend._step_wait = Mock()
        corrected = False

        def request(cmd, **kwargs):
            nonlocal corrected
            if "set_cam" in cmd:
                corrected = True
            if "/object/" in cmd:
                return "0 179 0"
            if cmd.endswith("rotation"):
                return "0 -179 0" if corrected else "0 134 0"

        backend.api.client.request.side_effect = request
        backend._calibrate_cameras(-6)
        self.assertTrue(corrected)
        for value in backend.camera_alignment.values():
            self.assertLessEqual(abs(value["error_deg"]), 2.0)
        backend.api.client.request.side_effect = lambda cmd, **kwargs: "0 60 0" if "/object/" in cmd else "0 0 0"
        with self.assertRaisesRegex(RuntimeError, "Camera alignment"):
            backend._calibrate_cameras(-6)

    def test_runtime_drivers_from_telemetry_only(self):
        expected = {"L3-3": {"logical_node_dropout"}, "L3-5": {"join_event"}, "L3-11": {"logical_node_dropout"}}
        for key, required in expected.items():
            with self.subTest(key=key):
                cfg = resolve_task_config(key)
                tracker = RuntimeEventTracker(cfg)
                path = cfg.suite_dir / "trajectory.json"
                if not path.is_file():
                    self.skipTest(f"External replay missing for {key}")
                frames = json.loads(path.read_text())["frames"]
                seen = set()
                for i, frame in enumerate(frames):
                    t = (frame["simulation_timestamp_ns"] - frames[0]["simulation_timestamp_ns"]) / 1e9
                    events, alerts = tracker.on_substep(frame_idx=i, t_s=t, agents=frame["agents"])
                    assert_zero_privilege_payload(alerts)
                    for event in events:
                        self.assertFalse(event["ue_verified"])
                        seen.add(event["event_type"])
                    if required <= seen:
                        break
                self.assertEqual(seen, required)
                if key == "L3-5":
                    self.assertIsNone(tracker.waiting)

    def test_native_tasks_do_not_replay_synthetic_events(self):
        for key in ("L3-4", "L3-8", "L3-10", "L3-13", "L3-14"):
            with self.subTest(key=key):
                tracker = RuntimeEventTracker(resolve_task_config(key))
                if key == "L3-13":
                    self.assertIsNotNone(tracker.native_change)
                else:
                    self.assertTrue(tracker.native_runner)
                for i in range(3):
                    self.assertEqual(tracker.on_substep(frame_idx=i, t_s=i * 3.0, agents={}), ([], []))

    def test_round_clock_and_premature_east_guard(self):
        cfg = resolve_task_config("L3-10")
        tracker = RuntimeEventTracker(cfg)
        tracker.native_runner = False
        tracker.task = {
            "stack_order": ["A"],
            "criteria": {"max_start_speed_mps": 1, "min_separation_m": 2,
                         "min_agl_m": 1, "west_obs_min_hold_s": 0.4},
        }
        tracker.l3_10_obs_acc = {"A": 0.0}
        tracker.ev = Mock()
        tracker.ev._in_staging_zone.return_value = True
        fm = {
            "min_pair_m": 10, "max_speed_mps": 0, "min_agl_m": 10,
            "positions": {"Drone1": [0.0, 0.0, -10.0]},
            "west_board_obs": {s: {"Drone1": {"obs_ok": True}} for s in tracker.task["stack_order"]},
        }
        with patch.object(tracker.ev, "frame_metrics", return_value=fm):
            tracker.on_substep(frame_idx=0, t_s=0, agents={})
            self.assertEqual(sum(tracker.l3_10_obs_acc.values()), 0)
            tracker.on_substep(frame_idx=1, t_s=0.07, agents={})
            self.assertAlmostEqual(next(iter(tracker.l3_10_obs_acc.values())), 0.07)
            fm["positions"]["Drone1"][0] = 15.0
            events, _ = tracker.on_substep(frame_idx=2, t_s=0.45, agents={})
            self.assertEqual(events, [])
            self.assertFalse(tracker.round_valid)

    def test_stationary_and_keyed_scoring(self):
        cfg = resolve_task_config("L3-10")
        with tempfile.TemporaryDirectory() as td:
            session = ZeroPrivilegeSession("L3-10", session_dir=Path(td), results_dir=Path(td), mock=True, record_video=False)
            session.start()
            session.step(duration_s=cfg.dt_s)
            self.assertEqual(len(session.frames), 2)
            summary = session.finish()
            self.assertEqual(summary["status"], "unsupported")
            self.assertFalse(summary["score_valid"])
            self.assertIsNone(summary["process_score_pct"])
            self.assertEqual(summary["prompt_zh"], cfg.prompt_zh)
            self.assertTrue({"schema_version", "spec_sha256", "evaluator_sha256"} <= summary.keys())
            self.assertEqual(json.loads((Path(td) / "evaluation_inputs.json").read_text())["spec"], cfg.raw_spec)

        metrics = {
            "checks": {"collision_free": True, "collision_free_runtime": False, "strict_hemisphere_separation": True,
                       "separation_and_downwash": True, "altitude_and_corridor": True, "initial_staging": True},
            "phases_reached": ["initial_staging"], "phase_timestamps_s": {"initial_staging": 0.0},
            "collisions": ["Drone1"],
        }
        score = compute_process_score(metrics, "L2-17")
        self.assertEqual(score["process_score"], 0)
        self.assertEqual(score["safety_total"], 3)
        self.assertEqual(score["safety_passed"], 2)
        self.assertEqual(score["milestone_breakdown"][0]["t_s"], 0.0)
        empty = compute_process_score({"collisions": []}, cfg)
        self.assertIsNone(empty["safety_score"])
        self.assertIn("N/A", format_process_score_report(empty))
        cfg = resolve_task_config("L2-17")
        labels = milestone_labels(cfg)
        cfg.raw_spec["milestones_zh_by_key"] = dict(reversed(list(labels.items())))
        score = compute_process_score({"phases": {"overhead_joint_hold": {"t_s": 7.5}}}, cfg)
        last = score["milestone_breakdown"][-1]
        self.assertEqual(last["t_s"], 7.5)
        self.assertIn("悬停", last["description_zh"])
        bypass = compute_process_score({"phases_reached": ["open_side_bypass"],
                                        "checks": {"bypass_on_open_side": False}}, "L2-9")
        self.assertEqual(bypass["process_score"], 0)

    def test_event_interrupt_burst_and_radio(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            session = ZeroPrivilegeSession("L2-7", session_dir=root, results_dir=root, mock=True, record_video=False)
            session.tracker.task["dropout"]["t_drop_s"] = 2 * session.cfg.dt_s
            session.start()
            obs = session.step({"Drone1": {"radio_msg": {"text": "ready"}}, "Drone4": {"forward": 10}}, duration_s=5)
            self.assertEqual(len(session.frames), 3)
            self.assertTrue(obs["step_interrupted"])
            self.assertTrue(obs["drones"]["Drone4"]["faulted"])
            self.assertFalse(obs["drones"]["Drone4"]["controllable"])
            self.assertEqual(obs["drones"]["Drone1"]["radio_inbox"], [])
            self.assertEqual(obs["drones"]["Drone2"]["radio_inbox"][0]["message"], {"text": "ready"})
            self.assertEqual([f["t_s"] for f in obs["frame_burst"]], [session.cfg.dt_s, 2 * session.cfg.dt_s])
            for frame in obs["frame_burst"]:
                self.assertTrue(all(Path(path).is_file() for path in frame["fpv_images"].values()))
            with self.assertRaises(AssertionError):
                session.step({"Drone1": {"radio_msg": {"target_berth": "hidden"}}})

    def test_join_control_payload_and_structured_reports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for key in ("L3-5", "L3-8", "L2-17", "L3-9"):
                session = ZeroPrivilegeSession(key, session_dir=root, results_dir=root, mock=True, record_video=False)
                obs = session.start()
                if key == "L3-5":
                    reserve = session.tracker.waiting
                    self.assertTrue(obs["drones"][reserve]["present"])
                    self.assertFalse(obs["drones"][reserve]["controllable"])
                    self.assertNotIn(reserve, obs["fpv_images"])
                    pos = session.last_agents[reserve]["position_world_ned_m"]
                    session.step({reserve: {"dx": 5, "radio_msg": "early"}}, duration_s=0.1)
                    self.assertEqual(session.last_agents[reserve]["position_world_ned_m"], pos)
                    self.assertFalse(session.messages)
                elif key == "L3-8":
                    for drone in obs["drones"].values():
                        self.assertNotIn("payload_type", drone)
                    self.assertNotIn("sensors", obs)
                else:
                    report = {"L2-17": {"target_id": "Truck_2"},
                              "L3-9": {"target_id": "red_cab", "door_state": "closed"}}[key]
                    result = session.step({"Drone1": {"declare_finding": report}}, duration_s=0.1)
                    self.assertIs(session._finding_result(), True if key == "L2-17" else None)
                    self.assertEqual(session.frames[1]["events"][0]["reporter"], "Drone1")
                    self.assertNotIn("finding_correct", result)
                    if key == "L3-9":
                        summary = session.finish()
                        self.assertEqual(summary["status"], "unsupported")
                        self.assertIsNone(summary["process_score_pct"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
