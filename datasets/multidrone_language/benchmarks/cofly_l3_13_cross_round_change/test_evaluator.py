"""Regression cases for paired observation and the native-load transition."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from controller import HZ, reference_pose_ned, schedule
from native_change import NAMES, NativeChangeTracker, evaluate, euler_zyx_to_quat, load_task_spec

HERE = Path(__file__).resolve().parent


def reference(task):
    path = schedule(task)
    frames = []
    previous = {}
    for idx in range(int(path[0][-1][0] * HZ) + 1):
        t = idx / HZ
        stamp = round(1e9 * t)
        agents = {}
        for name in NAMES:
            pos, yaw, _ = reference_pose_ned(task, name, t, path)
            vel = [(x-y)*HZ for x, y in zip(pos, previous.get(name, pos))]
            previous[name] = pos
            agents[name] = {
                "position_world_ned_m": pos,
                "velocity_world_ned_mps": vel,
                "collision": False,
                "quaternion_xyzw": euler_zyx_to_quat(0, 0, yaw),
                "camera": {
                    "simulation_timestamp_ns": stamp,
                    "hfov_deg": 86,
                    "position_world_ned_m": pos,
                    "quaternion_xyzw": euler_zyx_to_quat(0, task["camera"]["mount_pitch_deg"], yaw),
                },
            }
        frames.append({"agents": agents, "simulation_timestamp_ns": stamp})
    changed = task["changed_index"]
    after = [300] * 3
    after[changed] = 0
    event = {"operation": "hide", "before": [300]*3, "after": after, "t_s": path[1],
             "actor": task["stations_native"][changed]["actor"]}
    return {"frames": frames, "native_change": event}


class NativeInspection(unittest.TestCase):
    def test_reference(self):
        task = load_task_spec(HERE / "task_spec.json")
        result = evaluate(task, reference(task))
        self.assertTrue(result["success"], result)

    def test_terminal_departure_cancels_hold(self):
        task = load_task_spec(HERE / "task_spec.json")
        payload = reference(task)
        frames = payload["frames"]
        start = frames[0]["agents"]["Drone1"]["position_world_ned_m"]
        frames[-1]["agents"]["Drone1"]["position_world_ned_m"] = start
        self.assertFalse(evaluate(task, payload)["success"])

    def test_change_requires_first_round_and_independent_confirmation(self):
        task = load_task_spec(HERE / "task_spec.json")
        payload = reference(task)
        expected = payload["native_change"]
        client = Mock()
        locations = [" ".join(map(str, obj["origin_ue_cm"])) for obj in task["stations_native"]]
        client.request.side_effect = [*locations, "ok"]
        tracker = NativeChangeTracker(task)
        events = []
        with patch("native_change.mask_counts", side_effect=[expected["before"], expected["after"]]):
            for idx, frame in enumerate(payload["frames"]):
                time_s = frame["simulation_timestamp_ns"] / 1e9
                if tracker.step(client, frame["agents"], time_s, 1 / HZ if idx else 0, idx == 0):
                    events.append(time_s)
        self.assertEqual(client.request.call_count, 4)
        self.assertEqual(len(events), 1)
        self.assertGreaterEqual(events[0] - tracker.event["t_s"], 0.3 - 1e-6)
        payload["native_change"] = tracker.event
        self.assertTrue(evaluate(task, payload)["success"])

    def test_no_change_and_wrong_target(self):
        task = load_task_spec(HERE / "task_spec.json")
        payload = reference(task)
        payload["native_change"]["actor"] = "wrong"
        self.assertFalse(evaluate(task, payload)["success"])
        payload.pop("native_change")
        self.assertFalse(evaluate(task, payload)["success"])

    def test_early_change_and_double_change(self):
        task = load_task_spec(HERE / "task_spec.json")
        payload = reference(task)
        event = payload["native_change"]
        event["after"] = [0, 0, 0]
        self.assertFalse(evaluate(task, payload)["success"])
        payload = reference(task)
        payload["native_change"]["t_s"] = 0.2
        self.assertFalse(evaluate(task, payload)["success"])

    def test_camera_collision_and_gap(self):
        task = load_task_spec(HERE / "task_spec.json")
        payload = reference(task)
        frames = payload["frames"]
        frames[20]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, payload)["success"])
        frames[20]["agents"]["Drone1"]["collision"] = False
        frames[20]["simulation_timestamp_ns"] += 400_000_000
        self.assertFalse(evaluate(task, payload)["success"])
        payload = reference(task)
        for f in payload["frames"]:
            f["agents"]["Drone1"]["camera"]["quaternion_xyzw"] = euler_zyx_to_quat(0, 80, 0)
        self.assertFalse(evaluate(task, payload)["success"])
