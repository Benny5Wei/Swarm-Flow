"""Positive and adversarial negative unit tests for CoFly-S L3-10 S3 (Coast 3D Color Memory & Recall)."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import (  # noqa: E402
    HZ,
    TOTAL_MOTION_S,
    reference_pose_ned,
    render_demo_frame,
)
from evaluator import (  # noqa: E402
    configure_task,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    load_task_spec,
    wrap_deg,
)


def make_frame(task, index, stamp_ns, poses_by_drone, *, speeds=None):
    cam_cfg = task["camera"]
    pitch_deg = float(cam_cfg["mount_pitch_deg"])
    hfov_deg = float(cam_cfg["hfov_deg"])
    size_px = list(cam_cfg["size_px"])
    agents = {}
    for name in ("Drone1", "Drone2"):
        pos, yaw = poses_by_drone[name]
        spd = 0.0 if speeds is None else speeds[name]
        rad = math.radians(yaw)
        vel = [spd * math.cos(rad), spd * math.sin(rad), 0.0]
        agents[name] = {
            "position_world_ned_m": [float(v) for v in pos],
            "velocity_world_ned_mps": vel,
            "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw),
            "yaw_deg": float(yaw),
            "collision": False,
            "camera": {
                "position_world_ned_m": [float(v) for v in pos],
                "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw),
                "hfov_deg": hfov_deg,
                "size_px": size_px,
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {
        "frame": index,
        "simulation_timestamp_ns": stamp_ns,
        "t_s": round(index * 0.1, 6),
        "agents": agents,
    }


import math  # noqa: E402


def build_synthetic_episode(*, target_color="blue", stack_colors=None, orbit_direction=None):
    base = load_task_spec()
    task = configure_task(base, target_color=target_color, stack_colors=stack_colors, orbit_direction=orbit_direction)
    stack_order = list(task["stack_order"])
    palette = task["color_palette"]
    expected_stack = task["expected_stack"]
    c = task["criteria"]
    fp = task["flight_plan"]
    orbit_sign = 1.0 if fp["orbit_direction"] == "clockwise" else -1.0

    scene_props = {
        "west_boards": {
            s: {
                "actor": task["stacks"][s]["marker_actor"],
                "color": task["stack_colors"][s],
                "rgb": list(palette[task["stack_colors"][s]]["rgb"]),
                "pos_ned_m": list(task["stacks"][s]["marker_center_ned_m"]),
                "spawned": True,
                "removed_after_round1": False,
                "removed_t_s": None,
                "visible_after_removal": True,
            }
            for s in stack_order
        },
        "east_beacon": {
            "actor": task["east_gantry"]["beacon_actor"],
            "color": task["target_color"],
            "rgb": list(palette[task["target_color"]]["rgb"]),
            "pos_ned_m": list(task["east_gantry"]["beacon_center_ned_m"]),
            "spawned": True,
            "initially_hidden": True,
            "revealed": False,
            "revealed_t_s": None,
        },
    }

    zero = 1_000_000_000_000
    step_ns = 100_000_000
    STEP = 0.1
    max_frames = int((TOTAL_MOTION_S + 25.0) * 10)
    frames = []
    phase_state = {"west_obs_done": []}
    west_obs_acc = dict.fromkeys(stack_order, 0.0)
    beacon_obs_acc = 0.0
    bypass_since = None
    turn_since = None
    arrived_orbit = False
    orbit_settle_since = None
    prev_az = None
    cum_orb = 0.0
    ver_hold_since = None
    best_ver_hold = 0.0

    for i in range(max_frames):
        t_s = i * STEP
        stamp = zero + i * step_ns
        poses, spds = {}, {}
        for n in ("Drone1", "Drone2"):
            p, y, _ = reference_pose_ned(task, n, t_s, phase_state)
            pn, _, _ = reference_pose_ned(task, n, t_s + STEP, phase_state)
            poses[n] = (p.tolist(), y)
            spds[n] = math.dist(p.tolist(), pn.tolist()) / STEP
        fr = make_frame(task, i, stamp, poses, speeds=spds)
        frames.append(fr)
        fm = frame_metrics(task, fr["agents"])

        if not phase_state.get("boards_removed"):
            cur_idx = len(phase_state["west_obs_done"])
            if cur_idx < len(stack_order):
                sname = stack_order[cur_idx]
                if any(fm["west_board_obs"][sname][n]["obs_ok"] for n in ("Drone1", "Drone2")) and fm["max_speed_mps"] <= 1.2:
                    west_obs_acc[sname] += STEP
                if west_obs_acc[sname] >= c["west_obs_min_hold_s"] + 0.20:
                    phase_state["west_obs_done"].append(sname)
                    key_map = {"Stack-1": "stack1_obs_t", "Stack-2": "stack2_obs_t", "Stack-3": "r1_done_t"}
                    phase_state[key_map[sname]] = t_s
            if len(phase_state["west_obs_done"]) == len(stack_order):
                for sname in stack_order:
                    scene_props["west_boards"][sname]["removed_after_round1"] = True
                    scene_props["west_boards"][sname]["removed_t_s"] = t_s
                    scene_props["west_boards"][sname]["visible_after_removal"] = False
                phase_state["boards_removed"] = True
                scene_props["east_beacon"]["revealed"] = True
                scene_props["east_beacon"]["revealed_t_s"] = t_s
                phase_state["beacon_revealed"] = True
        elif not phase_state.get("beacon_observed"):
            if phase_state.get("bypass_t") is None:
                d_bp = max(
                    math.dist(fm["positions"]["Drone1"], [72.0, -6.0, -24.5]),
                    math.dist(fm["positions"]["Drone2"], [68.0, -3.0, -26.0]),
                )
                if d_bp <= 1.2:
                    bypass_since = t_s if bypass_since is None else bypass_since
                    if t_s - bypass_since >= 0.20:
                        phase_state["bypass_t"] = t_s
            elif phase_state.get("east_turn_t") is None:
                phase_state["east_turn_t"] = t_s
            else:
                if any(fm["east_beacon_obs"][n]["obs_ok"] and fm["speeds_mps"][n] <= 0.8 for n in ("Drone1", "Drone2")):
                    beacon_obs_acc += STEP
                if beacon_obs_acc >= c["beacon_obs_min_hold_s"] + 0.30:
                    phase_state["beacon_obs_done_t"] = t_s
                    phase_state["beacon_observed"] = True
                    phase_state["recalled_stack"] = expected_stack
        elif not arrived_orbit:
            if fm["exp_in_orbit_shell"]["Drone1"] and fm["speeds_mps"]["Drone1"] <= 0.55:
                orbit_settle_since = t_s if orbit_settle_since is None else orbit_settle_since
                if t_s - orbit_settle_since >= 0.45:
                    arrived_orbit = True
                    phase_state["arrived_orbit_t"] = t_s
                    prev_az = fm["exp_azimuths_deg"]["Drone1"]
            else:
                orbit_settle_since = None
        elif phase_state.get("orbit_done_t") is None:
            az = fm["exp_azimuths_deg"]["Drone1"]
            cum_orb += orbit_sign * wrap_deg(az - prev_az)
            prev_az = az
            if cum_orb >= 355.0:
                phase_state["orbit_done_t"] = t_s
        else:
            if fm["exp_in_closeup_steady"]["Drone2"] and fm["speeds_mps"]["Drone1"] <= c["max_hold_speed_mps"]:
                ver_hold_since = t_s if ver_hold_since is None else ver_hold_since
                best_ver_hold = max(best_ver_hold, t_s - ver_hold_since)
                if best_ver_hold >= c["verify_hold_s"] + 0.4:
                    break
            else:
                ver_hold_since = None

    return task, {"scene_props": scene_props, "frames": frames}


class CoflyL310S3CoastTests(unittest.TestCase):
    def test_prompt_and_schema(self):
        task = load_task_spec()
        self.assertEqual(task["parent_task_id"], "L3-10")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["scene_id"], "coast")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), 5)

    def test_nominal_blue_passes(self):
        task, traj = build_synthetic_episode(target_color="blue")
        res = evaluate(task, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["first_visited_stack"], "Stack-2")
        self.assertGreaterEqual(res["orbit_covered_deg"], 300.0)
        self.assertGreaterEqual(res["best_closeup_hold_s"], 1.5)

    def test_red_ccw_and_yellow_pass(self):
        task_r, traj_r = build_synthetic_episode(target_color="red", stack_colors={"Stack-1": "yellow", "Stack-2": "blue", "Stack-3": "red"}, orbit_direction="ccw")
        res_r = evaluate(task_r, traj_r)
        self.assertTrue(res_r["success"], res_r)
        self.assertEqual(res_r["first_visited_stack"], "Stack-3")

    def test_wrong_first_stack_fails(self):
        task, traj = build_synthetic_episode(target_color="blue")
        bad = copy.deepcopy(traj)
        rev_idx = next(i for i, f in enumerate(bad["frames"]) if f["t_s"] >= bad["scene_props"]["east_beacon"]["revealed_t_s"] + 1.0)
        bad["frames"][rev_idx]["agents"]["Drone1"]["position_world_ned_m"] = [47.0, 26.0, -10.5]
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["first_shot_target_stack"])

    def test_hud_and_video_writer(self):
        task, traj = build_synthetic_episode(target_color="blue")
        dummy = {
            "overview": np.full((720, 1280, 3), 64, np.uint8),
            "Drone1": np.full((720, 1280, 3), 80, np.uint8),
            "Drone2": np.full((720, 1280, 3), 96, np.uint8),
        }
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "test.mp4"
            with av.open(str(mp4), mode="w", options={"movflags": "faststart"}) as container:
                stream = container.add_stream("libx264", rate=HZ)
                stream.width = 1920
                stream.height = 1080
                stream.pix_fmt = "yuv420p"
                for fr in traj["frames"][:10]:
                    img = render_demo_frame(dummy, task, fr["agents"], fr["t_s"], {})
                    self.assertEqual(img.shape, (1080, 1920, 3))
                    vf = av.VideoFrame.from_ndarray(img[:, :, ::-1], format="rgb24")
                    for pkt in stream.encode(vf):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)
            with av.open(str(mp4)) as c:
                self.assertEqual(sum(1 for _ in c.decode(video=0)), 10)


if __name__ == "__main__":
    unittest.main()
