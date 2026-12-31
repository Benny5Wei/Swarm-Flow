"""Regression tests for benchmark-specific runtime changes."""
from dataclasses import replace
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .runtime_events import RuntimeEventTracker, euler_zyx_to_quat, format_eval_trajectory, uses_simulator_power_loss
from .sim_backends import AirSimBackend, UnrealZooBackend
from .task_registry import resolve_task_config
from .zero_priv_env import ZeroPrivilegeSession


ORBIT_TASKS = ("L2-15", "L2-15__s2_forest", "L2-15__s3_pyramid")


def inward_orbit_sample(cfg, progress):
    task = cfg.internal_task
    p = task["parameters"]
    x, y = task["target"]["target_2d_ned_m"]
    agents = {}
    for index, name in enumerate(cfg.drone_ids):
        az = 15.0 + index * (360 / len(cfg.drone_ids)) + progress
        theta = math.radians(az)
        pos = [x + p["orbit_radius_m"] * math.cos(theta),
               y + p["orbit_radius_m"] * math.sin(theta), p["orbit_z_ned_m"]]
        yaw = az + 180.0
        target_z = task["target"]["look_at_world_ned_m"][2]
        pitch = -math.degrees(math.atan2(target_z - pos[2], p["orbit_radius_m"]))
        agents[name] = {
            "position_world_ned_m": pos, "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw),
            "camera": {"position_world_ned_m": pos, "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch, yaw),
                       "hfov_deg": 86.0, "size_px": [1280, 720]},
        }
    return agents


class FaultClient:
    """Readback-only fixture for the UnrealZoo native command path."""

    def __init__(self, cfg):
        self.commands = []
        self.poses = {
            n: [st["pos_ned_m"][0] * 100, st["pos_ned_m"][1] * 100, -st["pos_ned_m"][2] * 100]
            for n, st in cfg.spawn_poses_ned_m.items()
        }
        self.camera_ids = {str(i): n for i, n in enumerate(cfg.drone_ids, 1)}
        self.camera_ids["0"] = "overview"
        depth = io.BytesIO()
        np.save(depth, np.full((3, 3), 400.0))
        self.depth = depth.getvalue()

    def request(self, command, **_options):
        self.commands.append(command)
        parts = command.split()
        if command == "vget /cameras":
            return "overview " + " ".join(f"CID-{n}-0" for i, n in self.camera_ids.items() if i != "0")
        if command.endswith("depth npy"):
            return self.depth
        if parts[0] == "vset" and parts[1].startswith("/object/") and parts[1].endswith("/location"):
            self.poses[parts[1].split("/")[2]] = list(map(float, parts[2:]))
        if parts[0] == "vget" and parts[1].endswith("/location"):
            key = parts[1].split("/")[2]
            return " ".join(map(str, self.poses.get(key, (0.0, 0.0, 0.0))))
        if command.endswith("/rotation"):
            return "0 0 0"
        if command.endswith("get_hit"):
            return '{"Hit":0}'
        return "ok"


class ReviewRuntimeTests(unittest.TestCase):
    def test_task_text_does_not_announce_losses_or_assign_recovery(self):
        for key in (
            "L2-7", "L3-3__s2_forest", "L3-8", "L3-8__s2_arctic", "L3-8__s3_coast",
            "L3-11__s2_industrial_plant", "L3-11__s3_snow_village",
        ):
            with self.subTest(task=key):
                cfg = resolve_task_config(key)
                self.assertTrue(cfg.prompt_zh)
                for field in ("prompt_zh", "instruction_zh", "instruction"):
                    text = cfg.raw_spec.get(field, "").lower()
                    self.assertNotRegex(text, "失效|中断|失联|故障|余机|补位|接手|三角|fail|loses power|dropout|triangle")

    def test_fault_alert_has_no_recovery_command(self):
        tracker = RuntimeEventTracker(resolve_task_config("L3-11"))
        tracker.native_runner = False
        with patch.object(tracker, "_fault", return_value="Drone2"):
            events, alerts = tracker.on_substep(frame_idx=1, t_s=2.0, agents={})
        self.assertEqual([event["event_type"] for event in events], ["logical_node_dropout"])
        self.assertEqual(alerts, [{"from": "SYSTEM", "type": "FAULT_ALERT", "agent": "Drone2", "t_s": 2.0}])

    def test_patrol_only_issues_return_instruction_at_checkpoint(self):
        for key in ("L3-4", "L3-4__s2_fishing_village", "L3-4__s3_farmstead"):
            tracker = RuntimeEventTracker(resolve_task_config(key))
            self.assertEqual(tracker.task["native_patrol"]["interrupt"]["instruction_zh"], "返回原址")
            tracker.native_runner = False
            with patch.object(tracker, "_interrupt_ready", side_effect=[False, True]):
                self.assertEqual(tracker.on_substep(frame_idx=1, t_s=1.0, agents={}), ([], []))
                events, alerts = tracker.on_substep(frame_idx=2, t_s=2.0, agents={})
                self.assertEqual(events[0]["command_zh"], "返回原址")
                self.assertEqual(alerts[0]["message"], "返回原址")
                self.assertEqual(tracker.on_substep(frame_idx=3, t_s=3.0, agents={}), ([], []))

    def test_power_loss_supports_v2_but_excludes_legacy_specs(self):
        for key, version in (
            ("L2-7", "cofly-s-l2-7-citysample-native-power-loss-v2"),
            ("L2-7__s2_ridge_ruins", "cofly-s-l2-7-ridge-ruins-power-loss-v2"),
        ):
            cfg = resolve_task_config(key)
            v2 = replace(cfg, raw_spec={**cfg.raw_spec, "task_version": version})
            prior = replace(cfg, raw_spec={**cfg.raw_spec, "task_version": "old"})
            self.assertTrue(uses_simulator_power_loss(v2))
            self.assertFalse(uses_simulator_power_loss(prior))

    def test_timed_takeover_does_not_use_legacy_parking(self):
        for key in ("L2-7", "L2-7__s2_ridge_ruins", "L2-7__s3_industrial_plant"):
            cfg = resolve_task_config(key)
            tracker = RuntimeEventTracker(cfg)
            self.assertTrue(uses_simulator_power_loss(cfg))
            drop = cfg.internal_task["dropout"]
            name = drop["nominal_agent"]
            state = {name: {"position_world_ned_m": [2.0, 3.0, -6.0], "camera": {}}}
            inject = Mock()
            early = tracker.on_substep(frame_idx=1, t_s=drop["t_drop_s"] - 0.01, agents=state,
                                       timestamp_ns=9, inject_power_loss=inject)
            self.assertEqual(early, ([], []))
            events, alerts = tracker.on_substep(frame_idx=2, t_s=drop["t_drop_s"], agents=state,
                                                timestamp_ns=10, inject_power_loss=inject)
            inject.assert_called_once_with(name, [2.0, 3.0, -6.0], 10)
            self.assertEqual(events[0]["mechanism"], "simulator_power_loss")
            self.assertTrue(events[0]["ue_verified"])
            self.assertEqual(alerts[0]["agent"], name)
            self.assertTrue(state[name]["camera_lost"])
            self.assertNotIn("camera", state[name])
            self.assertEqual(tracker.dropout_safe_park_ned, {})
            self.assertEqual(tracker.on_substep(frame_idx=3, t_s=20.0, agents=state, timestamp_ns=11,
                                                inject_power_loss=inject), ([], []))

    def test_orbit_requires_measured_progress_not_time(self):
        for key in ORBIT_TASKS:
            cfg = resolve_task_config(key)
            tracker = RuntimeEventTracker(cfg)
            inject = Mock()
            for idx, angle in enumerate((0.0, 0.0, -15.0, 0.0, 24.0, 39.0, 49.0), 1):
                state = inward_orbit_sample(cfg, angle)
                events, _ = tracker.on_substep(frame_idx=idx, t_s=idx * 10.0, timestamp_ns=idx,
                                               agents=state, inject_power_loss=inject)
                self.assertFalse(events, (key, angle))
            last = inward_orbit_sample(cfg, 55.0)
            events, _ = tracker.on_substep(frame_idx=8, t_s=85.0, timestamp_ns=8,
                                           agents=last, inject_power_loss=inject)
            self.assertEqual(len(events), 1, key)
            self.assertEqual(events[0]["agent"], cfg.internal_task["parameters"]["nominal_dropout_drone"])
            self.assertEqual(events[0]["simulation_timestamp_ns"], 8)

    def test_unrealzoo_advances_existing_motor_loss_and_reads_actual_position(self):
        cfg = resolve_task_config("L2-15__s3_pyramid")
        with tempfile.TemporaryDirectory() as td:
            backend = UnrealZooBackend(cfg, Path(td), port=9260)
            client = FaultClient(cfg)
            backend.api = SimpleNamespace(client=client, decoder=SimpleNamespace(decode_img=lambda *_: np.zeros((2, 2, 3))))
            backend.cam_ids = {name: int(i) for i, name in client.camera_ids.items()}
            _, state, _ = backend._read_synced()
            name = cfg.internal_task["parameters"]["nominal_dropout_drone"]
            initial = state[name]["position_world_ned_m"]
            backend.inject_power_loss(name, initial, backend.zero_ns)
            with patch.object(backend, "_step_wait"):
                for _ in range(11):
                    targets = {n: {"pos_ned_m": st["position_world_ned_m"],
                                   "ff_vel_mps": [0, 0, 0], "yaw_deg": 0}
                               for n, st in state.items() if n != name}
                    _, state, images = backend.step_tick(targets, state)
            self.assertTrue(state[name]["camera_lost"])
            self.assertNotIn("camera", state[name])
            self.assertNotIn(name, images)
            self.assertAlmostEqual(state[name]["position_world_ned_m"][2], initial[2] + 3.55)
            self.assertEqual(state[name]["velocity_world_ned_mps"], [0.0, 0.0, 0.0])
            cid = backend.cam_ids[name]
            fault_idx = client.commands.index(f"vbp {name} set_move 0 0 0 0")
            self.assertNotIn(f"vget /camera/{cid}/lit bmp", client.commands[fault_idx:])
            self.assertEqual(sum(cmd.startswith(f"vbp {name} set_move ") for cmd in client.commands), 1)

    def test_airsim_zero_pwm_retains_measured_ground_and_suppresses_capture(self):
        cfg = resolve_task_config("L2-7")
        with tempfile.TemporaryDirectory() as td:
            backend = AirSimBackend(cfg, Path(td), port=9261)
            backend.client = Mock()
            backend.streaming_origin = [20.0, 30.0, 60.0]
            name = cfg.internal_task["dropout"]["nominal_agent"]
            backend.capture = SimpleNamespace(channels=[(name, name, "0"), ("Drone1", "overview", "overview")])
            ground_hit = {"actor": "Road", "object": "RoadNative", "fraction": 0.1}
            module = SimpleNamespace(probe_site=Mock(return_value={"failure_ground": [ground_hit]}))
            with patch("tools.cofly_eval.sim_backends._load_module", return_value=module):
                backend.inject_power_loss(name, [1.0, 2.0, -3.0], 100)
            backend.client.moveByMotorPWMsAsync.assert_called_once_with(0.0, 0.0, 0.0, 0.0, 3600.0, vehicle_name=name)
            self.assertEqual(backend.capture.channels, [("Drone1", "overview", "overview")])
            self.assertEqual(backend.failure_ground_actor, ["Road", "RoadNative"])
            self.assertEqual(backend.measured_ground_z_ned_m, 1.0)
            frozen = format_eval_trajectory(cfg, [], RuntimeEventTracker(cfg),
                                            measured_ground_z_ned_m=backend.measured_ground_z_ned_m,
                                            failure_ground_actor=backend.failure_ground_actor)
            self.assertEqual(frozen["failure_ground_actor"], ["Road", "RoadNative"])

    def test_staging_yaw_aligns_rebuilt_arrivals_but_preserves_old_specs(self):
        for key, version in (
            ("L1-1__s2_cargo_port", "cofly-s-l1-1-arrive-cargo_port-single-landmark-v2"),
            ("L1-1__s3_pyramid", "cofly-s-l1-1-arrive-pyramid-single-landmark-v2"),
        ):
            cfg = resolve_task_config(key)
            v2 = replace(cfg, raw_spec={**cfg.raw_spec, "task_version": version})
            prior = replace(cfg, raw_spec={**cfg.raw_spec, "task_version": "old"})
            with tempfile.TemporaryDirectory() as td:
                for current, revised in ((cfg, True), (v2, True), (prior, False)):
                    backend = UnrealZooBackend(current, Path(td), port=9262)
                    client = FaultClient(current)
                    backend.api = SimpleNamespace(client=client, new_obj_fromPath=Mock())
                    with patch.object(backend, "_step_wait"), patch.object(backend, "_calibrate_cameras"):
                        backend._reset_drone_cameras()
                    self.assertEqual(any(c.startswith("vbp Drone1 set_rotation ") for c in client.commands), revised)
                    self.assertEqual(any(c.startswith("vset /object/Drone1/rotation ") for c in client.commands), not revised)

    def test_scout_s1_does_not_spawn_synthetic_barrier(self):
        cfg = resolve_task_config("L2-9")
        with tempfile.TemporaryDirectory() as td, patch("tools.cofly_eval.sim_backends._load_module") as load:
            AirSimBackend(cfg, Path(td), port=9263)._spawn_task_props()
            load.assert_not_called()
            old = replace(cfg, raw_spec={**cfg.raw_spec, "task_version": "old"})
            AirSimBackend(old, Path(td), port=9263)._spawn_task_props()
            load.return_value.spawn_barrier_wall.assert_called_once()

    def test_failure_png_is_removed_only_at_and_after_event(self):
        with tempfile.TemporaryDirectory() as td:
            session = ZeroPrivilegeSession("L2-15__s2_forest", session_dir=Path(td), results_dir=Path(td),
                                           mock=True, record_video=False)
            cfg = session.cfg
            name = cfg.internal_task["parameters"]["nominal_dropout_drone"]
            stamp = session.backend.zero_ns
            before = session.backend._build_agents(stamp)
            imgs = {n: np.zeros((8, 8, 3), dtype=np.uint8) for n in cfg.drone_ids}
            session._record_frame_and_video(stamp, before, dict(imgs))
            state = session.backend._build_agents(stamp + 100000000)
            state[name].pop("camera")
            state[name]["camera_lost"] = True
            evt = {"agent": name, "event_type": "logical_node_dropout", "mechanism": "simulator_power_loss",
                   "frame": 1, "t_s": 0.1, "ue_verified": True}
            session.tracker.faulted_drones.add(name)
            session.tracker.dropout_event_record = evt
            session._record_frame_and_video(stamp + 100000000, state, imgs, frame_events=[evt])
            self.assertIn(name, session.recent[0][1])
            self.assertNotIn(name, session.recent[1][1])
            self.assertEqual(session.frames[1]["dropout_event"], evt)
            with patch.object(session.backend, "step_tick") as advance:
                session._capture_event([evt])
                advance.assert_not_called()
            paths = session._save_step_fpv(imgs)
            obs = session._build_pilot_obs(paths, include_schema=False)
            self.assertNotIn("fpv_image", obs["drones"][name])
            self.assertFalse(obs["drones"][name]["controllable"])
            self.assertNotIn(name, obs["fpv_images"])


if __name__ == "__main__":
    unittest.main()
