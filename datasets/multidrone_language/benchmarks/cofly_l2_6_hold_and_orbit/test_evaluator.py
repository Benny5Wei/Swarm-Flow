"""Unit tests for CoFly-S L2-6 (Overwatch + Mobile Orbit + Rejoin) evaluator, controller, and media."""
import copy
import json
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
    _ffmpeg_writer,
    demo_view,
    overview_camera_spec,
    reference_pose,
)
from evaluator import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    MOBILE_GROUP,
    NAMES,
    OVERWATCH_GROUP,
    PHASE_ORDER,
    RALLY_CENTER_NED_M,
    START_CENTER_NED_M,
    body_slot_to_ned,
    evaluate,
    inward_yaw_deg,
    make_task,
    projection,
    ring_point_ned,
    write_json,
    yaw_quat,
)


def make_frame_from_poses(task, index, stamp, poses, *, speed_map=None, collision=False):
    agents = {}
    for name in NAMES:
        pos, yaw_deg = poses[name]
        spd = 0.0 if speed_map is None else speed_map.get(name, 0.0)
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [spd, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, CAMERA_PITCH_DEG),
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [1280, 720],
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def build_reference_trajectory(task):
    steps = int((TOTAL_MOTION_S + 0.2) * HZ) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        if i == 0 or t >= TOTAL_MOTION_S - 1.6:
            spds = {n: 0.0 for n in NAMES}
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            spds = {n: math.dist(poses[n][0], nxt[n]) / STEP for n in NAMES}
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed_map=spds))
    return frames


def compact_nominal_fixture():
    """Compact 10 Hz fixture covering start -> overwatch+entry -> 210 deg orbit -> return & rejoin hold."""
    task = make_task()
    zero = 1_000_000_000
    step_ns = 100_000_000
    yaw = task["site"]["heading_deg"]
    slots = task["formation"]["slots_body_m"]
    p2d = task["orbit"]["center_2d_ned_m"]
    r_orb = task["orbit"]["radius_m"]
    z_orb = task["orbit"]["orbit_z_ned_m"]

    start_poses = {n: (body_slot_to_ned(START_CENTER_NED_M, yaw, slots[n]), yaw) for n in NAMES}
    rally_poses = {n: (body_slot_to_ned(RALLY_CENTER_NED_M, yaw, slots[n]), yaw) for n in NAMES}

    ow_poses = {
        n: (list(task["site"]["overlook_slots_ned_m"][n]), inward_yaw_deg(p2d, task["site"]["overlook_slots_ned_m"][n][:2]))
        for n in OVERWATCH_GROUP
    }

    def mob_at(az3, az4):
        p3 = ring_point_ned(p2d, r_orb, az3, z_orb)
        p4 = ring_point_ned(p2d, r_orb, az4, z_orb)
        return {
            "Drone3": (p3, inward_yaw_deg(p2d, p3[:2])),
            "Drone4": (p4, inward_yaw_deg(p2d, p4[:2])),
        }

    frames = []
    idx = 0
    # Frame 0: initial united formation
    frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, start_poses))
    idx += 1

    # Frames 1..5: overwatch arrives + mobile holds at orbit entry (0.4 s)
    entry_mob = mob_at(294.0, 270.0)
    for _ in range(5):
        poses = {**ow_poses, **entry_mob}
        frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, poses))
        idx += 1

    # Frames 6..19: mobile orbits 210 deg CCW in 15 deg steps (14 steps) while overwatch holds stably
    for step_k in range(1, 15):
        d = step_k * 15.0
        mob = mob_at(294.0 - d, 270.0 - d)
        poses = {**ow_poses, **mob}
        spds = {"Drone1": 0.0, "Drone2": 0.0, "Drone3": 2.8, "Drone4": 2.8}
        frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, poses, speed_map=spds))
        idx += 1

    # Frames 20..35: return & rejoin rally hold (1.5 s)
    for _ in range(16):
        frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, rally_poses))
        idx += 1

    return task, frames


class L26HoldAndOrbitTests(unittest.TestCase):
    def test_prompt_length_and_clean_milestones(self):
        task = make_task()
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(PHASE_ORDER))
        for ms in task["milestones_zh"]:
            self.assertNotIn("`", ms)
            for forbidden in ("Drone", "OverwatchGroup", "MobileGroup", "250", "16m"):
                self.assertNotIn(forbidden, ms)

    def test_autonomous_overlook_orbit_no_deadstop_over_250deg_and_free_rally_passes(self):
        """Custom elevated overlook, r=19m/z=-5.2m orbit, no dead-stop, >250 deg CCW, and free upstream abreast rally must PASS."""
        task = make_task()
        zero = 1_000_000_000
        step_ns = 100_000_000
        yaw = task["site"]["heading_deg"]
        p2d = task["orbit"]["center_2d_ned_m"]
        start_poses = {n: (body_slot_to_ned([150.0, -12.0, -5.8], yaw, [0.0, off, 0.0]), yaw) for n, off in zip(NAMES, (-6.0, -2.0, 2.0, 6.0))}
        rally_poses = {n: (body_slot_to_ned([156.0, -10.0, -5.8], yaw, [0.0, off, 0.0]), yaw) for n, off in zip(NAMES, (-6.0, -2.0, 2.0, 6.0))}
        ow_poses = {
            "Drone1": ([145.0, -6.0, -11.0], inward_yaw_deg(p2d, [145.0, -6.0])),
            "Drone2": ([145.0, -10.0, -11.0], inward_yaw_deg(p2d, [145.0, -10.0])),
        }
        r_custom, z_custom = 19.0, -5.2

        def mob_at(az3, az4):
            p3 = ring_point_ned(p2d, r_custom, az3, z_custom)
            p4 = ring_point_ned(p2d, r_custom, az4, z_custom)
            return {"Drone3": (p3, inward_yaw_deg(p2d, p3[:2])), "Drone4": (p4, inward_yaw_deg(p2d, p4[:2]))}

        frames = []
        idx = 0
        frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, start_poses))
        idx += 1
        # Flying entry straight into 330 deg CCW orbit (no pre-orbit dead-stop, > 250 deg cap!)
        for step_k in range(0, 23):
            d = step_k * 15.0
            mob = mob_at(310.0 - d, 280.0 - d)
            poses = {**ow_poses, **mob}
            spds = {"Drone1": 0.0, "Drone2": 0.0, "Drone3": 2.8, "Drone4": 2.8}
            frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, poses, speed_map=spds))
            idx += 1
        for _ in range(16):
            frames.append(make_frame_from_poses(task, idx, zero + idx * step_ns, rally_poses))
            idx += 1
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertGreater(res["min_mobile_orbit_arc_deg"], 250.0)

    def test_overwatch_at_same_altitude_as_mobile_rejected(self):
        """Overwatch hovering at same altitude as mobile (not strictly above orbit layer) must fail."""
        task, frames = compact_nominal_fixture()
        z_mob = task["orbit"]["orbit_z_ned_m"]
        for f in frames[1:20]:
            for n in OVERWATCH_GROUP:
                f["agents"][n]["position_world_ned_m"][2] = z_mob
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["simultaneous_overwatch_stability"])

    def test_compact_nominal_passes_all_checks(self):
        task, frames = compact_nominal_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertEqual(res["overwatch_stable_fraction"], 1.0)
        self.assertGreaterEqual(res["min_mobile_orbit_arc_deg"], 180.0)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.0)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

    def test_permuted_overwatch_and_mobile_roles_passes(self):
        """Swapping overwatch & mobile roles across drone IDs (e.g. Drone3,Drone4 overwatch and Drone1,Drone2 orbit) must PASS."""
        task, frames = compact_nominal_fixture()
        perm = {"Drone1": "Drone3", "Drone2": "Drone4", "Drone3": "Drone2", "Drone4": "Drone1"}
        permuted = copy.deepcopy(frames)
        for f in permuted:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_groups"], {"overwatch": ["Drone3", "Drone4"], "mobile": ["Drone1", "Drone2"]})
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_reference_trajectory_passes_evaluator_and_overview_framing(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertEqual(res["overwatch_stable_fraction"], 1.0)
        self.assertGreaterEqual(res["min_mobile_orbit_arc_deg"], 205.0)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

        cam = overview_camera_spec(task)
        for f in frames:
            for n in NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(p["in_frame"], f"{n} out of overview frame at {f['frame']}: {p}")

    def test_overwatch_drifts_or_abandons_station_during_orbit_rejected(self):
        """Overwatch drifting or abandoning station during mobile orbit must fail."""
        task, frames = compact_nominal_fixture()
        # Drift Drone1 by 2.5 m midway through orbit (frame 12)
        drifted = copy.deepcopy(frames)
        for f in drifted[11:15]:
            f["agents"]["Drone1"]["position_world_ned_m"][0] += 2.5
        res1 = evaluate(task, drifted)
        self.assertFalse(res1["success"])
        self.assertFalse(res1["checks"]["simultaneous_overwatch_stability"])

        # Overwatch turns camera away from Pillar during orbit
        turned = copy.deepcopy(frames)
        for f in turned[10:14]:
            f["agents"]["Drone2"]["quaternion_xyzw"] = yaw_quat(0.0, 0.0)
            f["agents"]["Drone2"]["camera"]["quaternion_xyzw"] = yaw_quat(0.0, CAMERA_PITCH_DEG)
        res2 = evaluate(task, turned)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["simultaneous_overwatch_stability"])

    def test_mobile_fails_orbit_arc_or_radius_rejected(self):
        """Mobile stopping before 180 deg, reversing, or cutting radius must fail."""
        task, frames = compact_nominal_fixture()
        # Case 1: Mobile stops at 150 deg (slice frames 16..19, jump straight to rejoin)
        short_arc = copy.deepcopy(frames[:16] + frames[20:])
        for i, f in enumerate(short_arc):
            f["frame"] = i
            f["simulation_timestamp_ns"] = 1_000_000_000 + i * 100_000_000
            for n in NAMES:
                f["agents"][n]["camera"]["simulation_timestamp_ns"] = f["simulation_timestamp_ns"]
        res_arc = evaluate(task, short_arc)
        self.assertFalse(res_arc["success"])
        self.assertFalse(res_arc["checks"]["mobile_orbit_arc_completed"])

        # Case 2: Mobile cuts radius inward to r = 12.0 m during orbit (below 15m safe ring and off initial 16m)
        bad_rad = copy.deepcopy(frames)
        p2d = task["orbit"]["center_2d_ned_m"]
        p_in = ring_point_ned(p2d, 12.0, 165.0, task["orbit"]["orbit_z_ned_m"])
        bad_rad[12]["agents"]["Drone3"]["position_world_ned_m"] = p_in
        bad_rad[12]["agents"]["Drone3"]["camera"]["position_world_ned_m"] = p_in
        res_rad = evaluate(task, bad_rad)
        self.assertFalse(res_rad["success"])
        self.assertFalse(res_rad["checks"]["mobile_orbit_radius_and_altitude"])

    def test_missing_final_rejoin_or_short_hold_rejected(self):
        """Mobile failing to rejoin rally formation or holding < 1.0 s must fail."""
        task, frames = compact_nominal_fixture()
        no_rejoin = copy.deepcopy(frames)
        for f in no_rejoin[20:]:
            f["agents"]["Drone4"]["position_world_ned_m"][1] = -26.0
        res1 = evaluate(task, no_rejoin)
        self.assertFalse(res1["success"])
        self.assertFalse(res1["checks"]["rejoin_rally_and_hold"])

        short_hold = copy.deepcopy(frames[:-8])  # ~0.7 s hold < 1.0 s
        res2 = evaluate(task, short_hold)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["rejoin_rally_and_hold"])

    def test_collision_separation_and_sample_gap_rejected(self):
        task, frames = compact_nominal_fixture()
        col_f = copy.deepcopy(frames)
        col_f[10]["agents"]["Drone3"]["collision"] = True
        self.assertFalse(evaluate(task, col_f)["checks"]["collision_free"])

        sep_f = copy.deepcopy(frames)
        sep_f[10]["agents"]["Drone4"]["position_world_ned_m"] = list(sep_f[10]["agents"]["Drone3"]["position_world_ned_m"])
        self.assertFalse(evaluate(task, sep_f)["checks"]["separation_and_downwash"])

        gap_f = copy.deepcopy(frames)
        for f in gap_f[10:]:
            f["simulation_timestamp_ns"] += 200_000_000
            for n in NAMES:
                f["agents"][n]["camera"]["simulation_timestamp_ns"] = f["simulation_timestamp_ns"]
        self.assertFalse(evaluate(task, gap_f)["checks"]["continuous_synchronized_sampling"])

    def test_demo_view_and_mp4_encoding(self):
        task, frames = compact_nominal_fixture()
        base_720 = np.full((720, 1280, 3), 64, np.uint8)
        trails = {n: [] for n in NAMES}
        with tempfile.TemporaryDirectory(prefix="l2-6-media-") as tmp:
            mp4 = Path(tmp) / "demo_video.mp4"
            proc = _ffmpeg_writer(mp4, 1920, 1080, fps=10)
            try:
                for f in frames:
                    imgs = {n: base_720 for n in (*NAMES, "overview")}
                    for n in NAMES:
                        trails[n].append(f["agents"][n]["position_world_ned_m"][:2])
                    hud = demo_view(imgs, task, f["agents"], f["t_s"], {}, trails=trails)
                    self.assertEqual(hud.shape, (1080, 1920, 3))
                    proc.stdin.write(hud.tobytes())
            finally:
                if proc.stdin:
                    proc.stdin.close()
                self.assertEqual(proc.wait(), 0)
            with av.open(str(mp4)) as container:
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), len(frames))
                self.assertEqual((decoded[0].width, decoded[0].height), (1920, 1080))


if __name__ == "__main__":
    unittest.main()
