"""Launch Coast UE 5.8.3, spawn 3D West boards + Lighthouse dispatch beacon, record L3-10 S3, and export deliverables."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import av
import cosysairsim as air
import cv2

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]
sys.path.insert(0, str(DATA / "service"))
from runtime import SCENES, launch_args_for, settings_for  # noqa: E402

from controller import (  # noqa: E402
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    TOTAL_MOTION_S,
    T_ORBIT_SETTLE_S,
    command_drones,
    prepare_lighting,
    read_images,
    read_observations,
    render_demo_frame,
    setup_cameras,
)
from evaluator import (  # noqa: E402
    NAMES,
    _stack_visited_at,
    evaluate,
    frame_metrics,
    load_task_spec,
    wrap_deg,
    write_json,
)

UE_COAST_PROBE_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        actors = u.GameplayStatics.get_all_actors_of_class(w, u.StaticMeshActor)
        terrains = [a for a in actors if a.get_actor_label() == "CoastTerrain"]
        if len(terrains) != 1:
            raise RuntimeError(f"Expected 1 CoastTerrain actor, got {len(terrains)}")
        origin = terrains[0].get_actor_location()

        def ned_to_ue(p):
            return origin + u.Vector(p[0] * 100.0, p[1] * 100.0, -p[2] * 100.0)

        def trace(start_ned, end_ned, radius_m=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, [], u.DrawDebugTrace.NONE, False)
            su, eu = ned_to_ue(start_ned), ned_to_ue(end_ned)
            h = u.SystemLibrary.sphere_trace_single(w, su, eu, radius_m * 100.0, *args) if radius_m > 0 else u.SystemLibrary.line_trace_single(w, su, eu, *args)
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            imp = (d["impact_point"] - origin) / 100.0
            return {
                "actor": act.get_actor_label() if act else None,
                "impact_ned_m": [float(imp.x), float(imp.y), -float(imp.z)],
            }

        lh_xy = req["lighthouse_xy"]
        finial_top = trace([lh_xy[0], lh_xy[1], -40.0], [lh_xy[0], lh_xy[1], 0.0], radius_m=0.4)

        pts_hits = []
        for label, pt in req["waypoints"].items():
            h = trace([pt[0], pt[1], pt[2] - 2.0], [pt[0], pt[1], pt[2] + 2.0], radius_m=0.8)
            if h and h["actor"] != "BP_FlyingPawn":
                pts_hits.append({"waypoint": label, "hit": h})

        ans = {"stamp": req["stamp"], "finial_top": finial_top, "waypoint_hits": pts_hits}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    tmp.replace(p)
'''

UE_PROPS_PAINTER_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        if not w:
            raise RuntimeError("Coast world not loaded")

        def make_mat(candidates, rgb_01):
            for path in candidates:
                try:
                    mat = u.load_asset(path)
                    if mat:
                        return mat, path
                except Exception:
                    pass
            base = u.load_asset("/Engine/BasicShapes/BasicShapeMaterial")
            dyn = u.MaterialLibrary.create_dynamic_material_instance(w, base)
            col = u.LinearColor(float(rgb_01[0]), float(rgb_01[1]), float(rgb_01[2]), 1.0)
            dyn.set_vector_parameter_value("Color", col)
            dyn.set_vector_parameter_value("BaseColor", col)
            return dyn, f"DynamicBasicShape({rgb_01})"

        updates = req.get("updates", {})
        hide_actors = set(req.get("hide_actors", []))
        show_actors = set(req.get("show_actors", []))
        disable_col = set(req.get("disable_collision_actors", []))
        painted = {}
        for a in u.GameplayStatics.get_all_actors_of_class(w, u.Actor):
            nm = a.get_name()
            lbl = a.get_actor_label() if hasattr(a, "get_actor_label") else ""
            tags = [str(t) for t in getattr(a, "tags", [])]
            keys = {nm, lbl, *tags}
            hit = next((k for k in keys if k in updates or k in hide_actors or k in show_actors or k in disable_col), None)
            if not hit:
                continue
            if hit in disable_col:
                if hasattr(a, "set_actor_enable_collision"):
                    a.set_actor_enable_collision(False)
                for smc in a.get_components_by_class(u.StaticMeshComponent):
                    smc.set_collision_enabled(u.CollisionEnabled.NO_COLLISION)
            if hit in hide_actors and hasattr(a, "set_actor_hidden_in_game"):
                a.set_actor_hidden_in_game(True)
            if hit in show_actors and hasattr(a, "set_actor_hidden_in_game"):
                a.set_actor_hidden_in_game(False)
            if hit in updates:
                info = updates[hit]
                smcs = list(a.get_components_by_class(u.StaticMeshComponent))
                if smcs:
                    mat_obj, mat_src = make_mat(info.get("materials", []), info["rgb_01"])
                    smcs[0].set_material(0, mat_obj)
                    painted[hit] = mat_src
        ans = {"stamp": req["stamp"], "painted": painted}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    tmp.replace(p)
'''


class DemoMp4Writer:
    def __init__(self, path: Path, *, width=DEMO_W, height=DEMO_H, nominal_hz=HZ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "26", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts = None
        self.closed = False

    def add_bgr(self, bgr_img, stamp_ns, zero_ns):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = pts
        frame.time_base = Fraction(1, 1_000_000)
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)
        self.last_pts = pts

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()


def _run_ue_python(client, work: Path, tag: str, source: str, payload: dict, timeout_s: float = 30.0) -> dict:
    mod = work / f"{tag}_mod.py"
    runner = work / f"{tag}_run.py"
    req_path = work / f"{tag}_req.json"
    res_path = work / f"{tag}_res.json"
    res_path.unlink(missing_ok=True)
    mod.write_text(source, encoding="utf-8")
    runner.write_text(f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom {tag}_mod import run\nrun({str(req_path)!r})\n", encoding="utf-8")
    req_data = dict(payload)
    req_data["stamp"] = int(time.time() * 1000)
    req_data["response"] = str(res_path)
    write_json(req_path, req_data)
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError(f"UE rejected python command for {tag}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == req_data["stamp"]:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError(f"UE python command {tag} timed out")
    if "error" in res:
        raise RuntimeError(f"UE {tag} error: {res['error']}")
    return res


def _spawn_cue_cube(client, actor_name, center_ned_m, size_m):
    existing = set(client.simListSceneObjects())
    if actor_name in existing:
        client.simDestroyObject(actor_name)
    actual = client.simSpawnObject(
        actor_name,
        "Cube",
        air.Pose(air.Vector3r(*center_ned_m), air.euler_to_quaternion(0.0, 0.0, 0.0)),
        air.Vector3r(*size_m),
        False,
        False,
    )
    if not actual:
        raise RuntimeError(f"Failed to spawn {actor_name}")
    return actual


def spawn_memory_props(client, task: dict, work: Path):
    palette = task["color_palette"]
    stack_colors = task["stack_colors"]
    updates = {}
    disable_col = []
    hide_actors = []
    board_actors = {}

    for sname in task["stack_order"]:
        sc = task["stacks"][sname]
        col = stack_colors[sname]
        mx, my, mz = sc["marker_center_ned_m"]
        sx, sy, sz = sc["marker_size_m"]
        frame_act = _spawn_cue_cube(client, f"{sc['marker_actor']}_Frame", [mx, my + 0.14, mz], [sx + 0.5, 0.2, sz + 0.5])
        board_act = _spawn_cue_cube(client, sc["marker_actor"], [mx, my, mz], [sx, sy, sz])
        board_actors[sname] = (board_act, frame_act)
        updates[frame_act] = {"materials": ["/Game/SwarmFlow/Field/Materials/M_Chalk"], "rgb_01": [0.94, 0.94, 0.94]}
        updates[board_act] = {"materials": palette[col]["materials"], "rgb_01": palette[col]["rgb_01"]}
        disable_col.extend([frame_act, board_act])

    eg = task["east_gantry"]
    t_col = task["target_color"]
    bx, by, bz = eg["beacon_center_ned_m"]
    bsx, bsy, bsz = eg["beacon_size_m"]
    collar_act = _spawn_cue_cube(client, "LighthouseBeaconCollar", [bx, by, bz + 1.5], [bsx + 0.5, bsy + 0.5, 0.45])
    beacon_act = _spawn_cue_cube(client, eg["beacon_actor"], eg["hidden_ned_m"], [bsx, bsy, bsz])
    updates[collar_act] = {"materials": ["/Game/SwarmFlow/Field/Materials/M_Chalk"], "rgb_01": [0.94, 0.94, 0.94]}
    updates[beacon_act] = {"materials": palette[t_col]["materials"], "rgb_01": palette[t_col]["rgb_01"]}
    disable_col.extend([collar_act, beacon_act])
    hide_actors.append(beacon_act)

    _run_ue_python(client, work, "ue_spawn_props", UE_PROPS_PAINTER_SOURCE, {
        "updates": updates,
        "hide_actors": hide_actors,
        "disable_collision_actors": disable_col,
    })
    return board_actors, beacon_act


@contextmanager
def owned_coast_scene(task: dict, work: Path, *, graphics_adapter: int = 7, port: int = 41812):
    scene = SCENES["coast"]
    stg = task["staging_zone"]["staging"]
    spawn_origins = {n: list(stg[n]["world_ned_m"]) for n in NAMES}
    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))} for n in NAMES],
    }
    settings = settings_for(req, {n: float(stg[n]["yaw_deg"]) for n in NAMES})
    settings["SettingsVersion"] = 1.2
    settings.update(ApiServerPort=port, BenchmarkInstance=uuid.uuid4().hex)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", "-saveddirsuffix=cofly_l3_10_s3", f"-graphicsadapter={graphics_adapter}"])
    print(f"Launching Coast UE 5.8.3 on port {port} GPU {graphics_adapter}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Coast UE exited with {game.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("Timed out waiting for Coast UE RPC port")

        time.sleep(1.0)
        last_err = None
        for _ in range(20):
            if game.poll() is not None:
                raise RuntimeError(f"Coast UE exited with {game.returncode}")
            try:
                client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=300)
                if json.loads(client.getSettingsString()).get("BenchmarkInstance") != settings["BenchmarkInstance"]:
                    raise RuntimeError("Connected to unexpected UE instance")
                break
            except Exception as exc:
                last_err = exc
                if client is not None:
                    try:
                        client.client.close()
                    except Exception:
                        pass
                    client = None
                time.sleep(1.0)
        else:
            raise RuntimeError(f"Failed to connect to Coast UE RPC on port {port}: {last_err}")
        if set(client.listVehicles()) != set(NAMES):
            raise RuntimeError(f"Expected vehicles {NAMES}, got {client.listVehicles()}")
        client.simPause(True)
        time.sleep(3.0)
        client.reset()
        client.simPause(True)
        prepare_lighting(client)
        with ExitStack() as stack:
            for name in NAMES:
                client.enableApiControl(True, vehicle_name=name)
                stack.callback(client.enableApiControl, False, name)
                client.armDisarm(True, vehicle_name=name)
                stack.callback(client.armDisarm, False, name)
            yield client, spawn_origins
    finally:
        if client is not None:
            try:
                client.simPause(False)
            except Exception:
                pass
            try:
                client.client.close()
            except Exception:
                pass
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=20)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def verify_mp4_stream(mp4_path: Path, expected_frames: int) -> None:
    count = 0
    with av.open(str(mp4_path)) as c:
        for fr in c.decode(video=0):
            if (fr.width, fr.height) != (DEMO_W, DEMO_H):
                raise RuntimeError(f"Unexpected resolution {(fr.width, fr.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"MP4 frame count {count} != {expected_frames}")
    if mp4_path.stat().st_size > 25 * 1024 * 1024:
        raise RuntimeError(f"MP4 exceeds 25 MB: {mp4_path.stat().st_size}")


def run_episode(client, spawn_origins, task, output_dir: Path, work: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    c = task["criteria"]
    fp = task["flight_plan"]
    stack_order = list(task["stack_order"])
    palette = task["color_palette"]
    target_color = task["target_color"]
    expected_stack = task["expected_stack"]
    orbit_sign = 1.0 if fp["orbit_direction"] == "clockwise" else -1.0

    waypoints = {n: task["staging_zone"]["staging"][n]["world_ned_m"] for n in NAMES}
    for sname in stack_order:
        for k, slot in enumerate(task["stacks"][sname]["west_obs_slots_ned_m"]):
            waypoints[f"{sname}_w{k}"] = slot
    for k, slot in enumerate(task["east_gantry"]["east_obs_slots_ned_m"]):
        waypoints[f"lh_{k}"] = slot
    probe = _run_ue_python(client, work, "ue_coast_probe", UE_COAST_PROBE_SOURCE, {
        "lighthouse_xy": task["east_gantry"]["landmark_xy_ned_m"],
        "waypoints": waypoints,
    })
    if probe["waypoint_hits"]:
        raise RuntimeError(f"Coast waypoint obstructed: {probe['waypoint_hits']}")
    print(f"Coast finial top probe: {probe['finial_top']}", flush=True)

    capture = setup_cameras(client, task, spawn_origins)
    board_actors, beacon_act = spawn_memory_props(client, task, work)

    client.simPause(True)
    time.sleep(0.2)
    scene_props = {
        "west_boards": {
            sname: {
                "actor": task["stacks"][sname]["marker_actor"],
                "color": task["stack_colors"][sname],
                "rgb": list(palette[task["stack_colors"][sname]]["rgb"]),
                "pos_ned_m": list(task["stacks"][sname]["marker_center_ned_m"]),
                "spawned": True,
                "removed_after_round1": False,
                "removed_t_s": None,
                "visible_after_removal": True,
            }
            for sname in stack_order
        },
        "east_beacon": {
            "actor": task["east_gantry"]["beacon_actor"],
            "color": target_color,
            "rgb": list(palette[target_color]["rgb"]),
            "pos_ned_m": list(task["east_gantry"]["beacon_center_ned_m"]),
            "spawned": True,
            "initially_hidden": True,
            "revealed": False,
            "revealed_t_s": None,
        },
    }

    frames = []
    milestones = {}
    phase_state = {"west_obs_done": []}
    west_obs_acc = dict.fromkeys(stack_order, 0.0)
    beacon_obs_acc = 0.0
    bypass_settled_since = None
    arrived_orbit = False
    orbit_settle_since = None
    prev_az = None
    cum_orbit_deg = 0.0
    verify_hold_since = None
    best_verify_hold_s = 0.0
    zero_ns = None
    max_frames = int((TOTAL_MOTION_S + 65.0) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoMp4Writer(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp, agents = read_observations(client, spawn_origins)
            images_bgr = read_images(capture, task, spawn_origins, agents, stamp)
            if zero_ns is None:
                zero_ns = stamp
            t_s = (stamp - zero_ns) / 1e9

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t_s:.2f}s ({agents[n]['collision_object']})")

            fm = frame_metrics(task, agents, names=NAMES)
            if index == 0:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

            if not phase_state.get("boards_removed"):
                cur_idx = len(phase_state["west_obs_done"])
                if cur_idx < len(stack_order):
                    sname = stack_order[cur_idx]
                    if any(fm["west_board_obs"][sname][n]["obs_ok"] for n in NAMES) and fm["max_speed_mps"] <= 1.2:
                        west_obs_acc[sname] += STEP
                    if west_obs_acc[sname] >= c["west_obs_min_hold_s"] + 0.20:
                        phase_state["west_obs_done"].append(sname)
                        key_map = {"Stack-1": "stack1_obs_t", "Stack-2": "stack2_obs_t", "Stack-3": "r1_done_t"}
                        phase_state[key_map[sname]] = t_s
                        print(f"Observed west board {sname} ({task['stack_colors'][sname]}) at t={t_s:.2f}s", flush=True)
                if len(phase_state["west_obs_done"]) == len(stack_order):
                    hide_list = []
                    for sname in stack_order:
                        b_act, f_act = board_actors[sname]
                        hide_list.extend([b_act, f_act])
                        client.simSetObjectPose(b_act, air.Pose(air.Vector3r(0.0, 0.0, 40.0), air.Quaternionr()), teleport=True)
                        client.simSetObjectPose(f_act, air.Pose(air.Vector3r(0.0, 0.0, 40.0), air.Quaternionr()), teleport=True)
                        scene_props["west_boards"][sname]["removed_after_round1"] = True
                        scene_props["west_boards"][sname]["removed_t_s"] = t_s
                        scene_props["west_boards"][sname]["visible_after_removal"] = False
                    bx, by, bz = task["east_gantry"]["beacon_center_ned_m"]
                    client.simSetObjectPose(beacon_act, air.Pose(air.Vector3r(bx, by, bz), air.Quaternionr()), teleport=True)
                    _run_ue_python(client, work, "ue_swap_cues", UE_PROPS_PAINTER_SOURCE, {
                        "hide_actors": hide_list,
                        "show_actors": [beacon_act],
                    })
                    phase_state["boards_removed"] = True
                    scene_props["east_beacon"]["revealed"] = True
                    scene_props["east_beacon"]["revealed_t_s"] = t_s
                    phase_state["beacon_revealed"] = True
                    milestones["round1_west_boards_observed"] = {"frame": index, "t_s": t_s}
                    print(f"Removed 3 west boards & lit {beacon_act} ({target_color}) at t={t_s:.2f}s", flush=True)

            if "round1_west_boards_observed" in milestones and "east_beacon_observed" not in milestones:
                if phase_state.get("bypass_t") is None:
                    d_bp = max(
                        math.dist(fm["positions"]["Drone1"], [72.0, -6.0, -24.5]),
                        math.dist(fm["positions"]["Drone2"], [68.0, -3.0, -26.0]),
                    )
                    if d_bp <= 1.5:
                        bypass_settled_since = t_s if bypass_settled_since is None else bypass_settled_since
                        if t_s - bypass_settled_since >= 0.20:
                            phase_state["bypass_t"] = t_s
                            phase_state["east_turn_t"] = t_s
                else:
                    if any(fm["east_beacon_obs"][n]["obs_ok"] and fm["speeds_mps"][n] <= 0.8 for n in NAMES):
                        beacon_obs_acc += STEP
                    if beacon_obs_acc >= c["beacon_obs_min_hold_s"] + 0.30:
                        phase_state["beacon_obs_done_t"] = t_s
                        phase_state["beacon_observed"] = True
                        phase_state["recalled_stack"] = expected_stack
                        milestones["east_beacon_observed"] = {"frame": index, "t_s": t_s}
                        print(f"Observed LighthouseDispatchBeacon ({target_color}) -> recalled {expected_stack} at t={t_s:.2f}s", flush=True)

            if phase_state.get("beacon_observed") and phase_state.get("first_visited_stack") is None:
                for n in NAMES:
                    for sname in stack_order:
                        if _stack_visited_at(fm, task, n, sname):
                            phase_state["first_visited_stack"] = sname
                            if sname != expected_stack:
                                raise RuntimeError(
                                    f"Wrong first stack visited: {sname} != {expected_stack} by {n} at "
                                    f"pos={fm['positions'][n]} dists={fm['stack_xy_dists_m'][n]}"
                                )
                            break
                    if phase_state.get("first_visited_stack"):
                        break

            if phase_state.get("first_visited_stack") == expected_stack and not arrived_orbit:
                if fm["exp_in_orbit_shell"]["Drone1"] and fm["speeds_mps"]["Drone1"] <= 0.65:
                    orbit_settle_since = t_s if orbit_settle_since is None else orbit_settle_since
                    if t_s - orbit_settle_since >= T_ORBIT_SETTLE_S - 1e-6:
                        arrived_orbit = True
                        phase_state["arrived_orbit_t"] = t_s
                        prev_az = fm["exp_azimuths_deg"]["Drone1"]
                else:
                    orbit_settle_since = None

            if arrived_orbit and phase_state.get("orbit_done_t") is None:
                az_curr = fm["exp_azimuths_deg"]["Drone1"]
                d_az = wrap_deg(az_curr - prev_az)
                prev_az = az_curr
                cum_orbit_deg += orbit_sign * d_az
                if cum_orbit_deg >= 355.0:
                    phase_state["orbit_done_t"] = t_s
                    milestones["first_shot_target_and_orbit"] = {"frame": index, "t_s": t_s}
                    print(f"Completed first-shot & orbit survey ({cum_orbit_deg:.1f} deg) at t={t_s:.2f}s", flush=True)

            if "first_shot_target_and_orbit" in milestones:
                if fm["exp_in_closeup_steady"]["Drone2"] and fm["speeds_mps"]["Drone1"] <= c["max_hold_speed_mps"]:
                    verify_hold_since = t_s if verify_hold_since is None else verify_hold_since
                    best_verify_hold_s = max(best_verify_hold_s, t_s - verify_hold_since)
                    if "closeup_verify_hold_complete" not in milestones and best_verify_hold_s >= c["verify_hold_s"]:
                        milestones["closeup_verify_hold_complete"] = {"frame": index, "t_s": t_s}
                        print(f"Reached closeup_verify_hold_complete at t={t_s:.2f}s", flush=True)
                else:
                    verify_hold_since = None

            demo_bgr = render_demo_frame(
                images_bgr, task, agents, t_s, milestones,
                fm=fm, phase_state=phase_state, orbit_arc_deg=cum_orbit_deg, verify_hold_s=best_verify_hold_s,
            )
            writer.add_bgr(demo_bgr, stamp, zero_ns)

            command_drones(client, task, agents, t_s, phase_state)
            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp,
                "t_s": t_s,
                "agents": agents,
            })

            if index % 50 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  milestones={len(milestones)}/{len(task['milestone_order'])}  "
                    f"sep={fm['min_pair_m']:4.2f}m  orbit={cum_orbit_deg:5.1f}d",
                    flush=True,
                )

            if "closeup_verify_hold_complete" in milestones and best_verify_hold_s >= c["verify_hold_s"] + 0.6:
                break
            client.simContinueForTime(STEP)
    finally:
        writer.close()

    verify_mp4_stream(video_path, len(frames))
    traj = {
        "task_id": task["task_id"],
        "task_slug": task["task_slug"],
        "scene": {"scene_id": task["scene_id"], "map": task["map"], "backend": task["backend"]},
        "names": list(NAMES),
        "scene_props": scene_props,
        "frames": frames,
    }
    metrics = evaluate(task, traj)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "trajectory.json", traj)
    if not metrics["success"]:
        raise RuntimeError(f"Evaluation failed: {json.dumps(metrics, ensure_ascii=False)}")
    print(
        f"L3-10 S3 PASS: {len(frames)} frames, duration={metrics['duration_s']:.2f}s, "
        f"first={metrics['first_visited_stack']}, orbit={metrics['orbit_covered_deg']:.1f}d, "
        f"hold={metrics['best_closeup_hold_s']:.2f}s, min_sep={metrics['min_separation_m']:.2f}m",
        flush=True,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run CoFly-S L3-10 S3 Coast benchmark.")
    parser.add_argument("--graphics-adapter", type=int, default=7)
    parser.add_argument("--port", type=int, default=41812)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()

    task = load_task_spec()
    with tempfile.TemporaryDirectory(prefix="l3c_l310s3_") as tmp_s:
        work = args.work_dir or Path(tmp_s)
        work.mkdir(parents=True, exist_ok=True)
        with owned_coast_scene(task, work, graphics_adapter=args.graphics_adapter, port=args.port) as (client, spawn_origins):
            run_episode(client, spawn_origins, task, args.output_dir, work)


if __name__ == "__main__":
    main()
