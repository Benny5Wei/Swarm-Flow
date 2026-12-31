"""Launch isolated UnrealZoo PostSoviet_Village on CFS, execute L3-4, and save deliverables."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from controller import (
    DEMO_H,
    DEMO_W,
    HZ,
    ORBIT_SCHEDULE_TOTAL_S,
    STEP,
    STEP_TICKS,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    command_drones,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    NAMES,
    add_arc_interval,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    load_task_spec,
    merge_circle_intervals,
    ue_cm_to_ned_m,
    wrap,
    write_json,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


def _wait_unrealzoo_ready(proc, log_path, port, timeout_s):
    deadline = time.monotonic() + timeout_s
    port_token = f"Start listening on {port}"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="ignore")[-2000:] if log_path.is_file() else ""
            raise RuntimeError(f"UnrealZoo exited early ({proc.returncode}):\n{tail}")
        if log_path.is_file():
            txt = log_path.read_text(errors="ignore")
            if port_token in txt and "Sampling complete" in txt:
                return
        time.sleep(0.3)
    raise TimeoutError(f"UnrealZoo Cabin_Lake did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_fishing_village(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l3a_l3_4_s3"),
    port=9297,
    graphics_adapter=0,
    startup_timeout=180.0,
):
    """Create isolated UnrealZoo runtime, launch Cabin_Lake, and connect Character_API."""
    for pkg in (uz_packages / "runtime-packages", uz_packages / "unrealzoo-gym"):
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.append(str(pkg))
    from gym_unrealcv.envs.agent.character import Character_API

    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    app = "UnrealZoo_UE5_7"
    bin_rel = Path(app, "Binaries/Linux")
    (work_dir / bin_rel).mkdir(parents=True)

    for rel in (
        Path("Engine"),
        Path(app, "Content"),
        Path(app, "Plugins"),
        bin_rel / "libmujoco.so.3.9.0",
        bin_rel / "mujoco_plugin",
    ):
        (work_dir / rel).symlink_to(runtime_dir / rel)

    executable = work_dir / bin_rel / app
    shutil.copyfile(runtime_dir / bin_rel / app, executable)
    executable.chmod(0o700)
    (executable.parent / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=86\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{ld_prev}" if ld_prev else DEFAULT_VULKAN_DEPS

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        "Cabin_Lake",
        "-RenderOffScreen",
        f"-graphicsadapter={graphics_adapter}",
        "-ResX=1280",
        "-ResY=720",
        "-nosplash",
        "-nosound",
        "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0",
        "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=60.0",
        f"-abslog={log_path}",
    ]
    print(f"Launching UnrealZoo Cabin_Lake on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    api = None
    try:
        _wait_unrealzoo_ready(proc, log_path, port, startup_timeout)
        time.sleep(0.8)
        api = Character_API(port=port, ip="127.0.0.1", resolution=(1280, 720), comm_mode="tcp")
        api.check_connection()
        yield api
    finally:
        if api is not None:
            try:
                api.client.disconnect()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def setup_scene(api, task):
    """Pause UE, spawn lakeside culvert/station markers beside cottages P1..P4, and stage 4 scaled drones."""
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    # Spawn lakeside boardwalk & stilt cabin cues alongside real Cabin_Lake houses + drainage culvert
    def _spawn_pbr(cname, cloc, cscale, crgb):
        cube_bp = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"
        res = client.request(f"vset /objects/spawn_from_path {cube_bp} {cname} {cloc[0]:.1f} {cloc[1]:.1f} {cloc[2]:.1f}")
        if "error" in str(res).lower():
            client.request(f"vset /objects/spawn_cube {cname} {cloc[0]:.1f} {cloc[1]:.1f} {cloc[2]:.1f}")
        client.request(f"vset /object/{cname}/scale {cscale[0]:.2f} {cscale[1]:.2f} {cscale[2]:.2f}")
        client.request(f"vbp {cname} set_mat 0 {crgb[0] / 255.0:.3f} {crgb[1] / 255.0:.3f} {crgb[2] / 255.0:.3f} 0.0 0.5 0.4 1 None")
        client.request(f"vset /object/{cname}/color {crgb[0]} {crgb[1]} {crgb[2]}")

    _spawn_pbr("LakeBoardwalk_Main", [3700.0, 2600.0, 120.0], [3.2, 68.0, 0.35], [148, 108, 68])

    for oname, oinfo in task["outlets"].items():
        sx, sy, sz = oinfo["center_ue_cm"]
        gz = float(oinfo["ground_z_ue_cm"])
        tag = oname.replace("@", "_")
        # P2 has native SM_Houses_Cube_618 ([2361..3778, 1698..2735]); spawn stilt cabins for P1, P3, P4
        if oname != "Outlet@P2":
            cx, cy = 3050.0, sy
            _spawn_pbr(f"StiltCabin_{tag}_Body", [cx, cy, 420.0], [5.2, 4.8, 3.2], [185, 152, 108])
            _spawn_pbr(f"StiltCabin_{tag}_Roof", [cx, cy, 610.0], [5.8, 5.4, 0.7], [120, 58, 42])
            for p_idx, (dx, dy) in enumerate(((-210.0, -190.0), (210.0, -190.0), (-210.0, 190.0), (210.0, 190.0))):
                _spawn_pbr(f"StiltCabin_{tag}_Pile{p_idx}", [cx + dx, cy + dy, 100.0], [0.35, 0.35, 3.6], [75, 52, 34])
        post_x = 3880.0 if oname == "Outlet@P2" else sx
        post_z = 0.5 * (gz + sz)
        api.new_obj_fromPath("/Engine/BasicShapes/Cylinder.Cylinder", f"Station_{tag}", [post_x, sy, post_z], [0.0, 0.0, 0.0])
        client.request(f"vset /object/Station_{tag}/scale 0.8 0.8 3.6")
        client.request(f"vset /object/Station_{tag}/color 230 140 35")
        if oname == "Outlet@P1":
            api.new_obj_fromPath(
                "/Engine/BasicShapes/Cylinder.Cylinder",
                "Culvert_P1",
                [sx + 80.0, sy, gz + 125.0],
                [90.0, 0.0, 0.0],
            )
            client.request("vset /object/Culvert_P1/scale 0.8 0.8 2.4")
            client.request("vset /object/Culvert_P1/color 45 145 215")

    ov = task["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    drones = tuple(task.get("drones", NAMES))
    roster = task["default_roster"]
    pair_a = tuple(roster["PairA"])
    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(drones):
        stg = task["default_nominal_phases"]["staging"][name]
        ue_cm = list(stg["ue_cm"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        yaw = float(stg["yaw_deg"])
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {0 if name in pair_a else 2}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in drones:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["default_nominal_phases"]["staging"][name]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in drones:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        client.request(f"vset /camera/{cam_ids[name]}/fov {cam_cfg['hfov_deg']}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in drones:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["default_nominal_phases"]["staging"][name]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 1)
    d1_cid = cam_ids["Drone1"]
    print(
        f"Setup pose Drone1 rot={client.request('vget /object/Drone1/rotation')} "
        f"cam={client.request(f'vget /camera/{d1_cid}/rotation')}",
        flush=True,
    )
    return cam_ids


def read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, dt_s):
    client = api.client
    cam_cfg = task["camera"]
    drones = tuple(task.get("drones", NAMES))
    agents = {}
    for name in drones:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)

        pos_ned = ue_cm_to_ned_m(loc_ue)
        if name in prev_pos_ned and dt_s > 0:
            vel_ned = [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
        else:
            vel_ned = [0.0, 0.0, 0.0]

        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "pitch_deg": cam_rot_pyr[0],
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images_bgr(api, cam_ids, drones):
    """Capture synchronized BGR frames using required UnrealCV BMP decoder."""
    images = {}
    for key in ("overview", *drones):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, task, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids = setup_scene(api, task)

    c = task["criteria"]
    drones = tuple(task.get("drones", NAMES))
    roster = task["default_roster"]
    lane_pairs = {"LaneA": tuple(roster["PairA"]), "LaneB": tuple(roster["PairB"])}
    first_mover_lane = "LaneA"
    second_mover_lane = "LaneB"

    frames = []
    interrupt_events = []
    milestones = {}
    leader_seq = []
    phase_state = {}

    step1_hold_start_s = None
    step2_hold_start_s = None
    step3_hold_start_s = None
    step4_hold_start_s = None
    rally_hold_start_s = None
    prev_pos_ned = {}

    orbit_started = False
    orbit_arc_done_t_s = None
    prev_az_o1 = {}
    per_drone_intervals_o1 = {n: [] for n in lane_pairs[first_mover_lane]}
    min_orbit_arc_deg = 0.0
    overwatch_max_drift_m = 0.0
    interrupt_elapsed_s = 0.0

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((TOTAL_MOTION_S + 15.0) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in drones}
            images_bgr = read_images_bgr(api, cam_ids, drones)

            for n in drones:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s")

            fm = frame_metrics(task, agents, lane_pairs=lane_pairs)
            if fm["leader_lane"] is not None and (not leader_seq or leader_seq[-1] != fm["leader_lane"]):
                leader_seq.append(fm["leader_lane"])

            if index == 0:
                stg_yaw = float(task["checkpoints"]["P0"]["yaw_deg"])
                stg_slots_a = task["checkpoints"]["P0"]["LaneA_slots_ned_m"]
                stg_slots_b = task["checkpoints"]["P0"]["LaneB_slots_ned_m"]
                init_ok = all(
                    fm["agents"][n]["speed_mps"] <= c["max_start_speed_mps"]
                    and abs(wrap(fm["agents"][n]["yaw_deg"] - stg_yaw)) <= c["heading_error_deg"]
                    for n in drones
                ) and all(
                    math.dist(agents[n]["position_world_ned_m"], sl) <= c["start_pos_error_m"]
                    for n, sl in zip(lane_pairs["LaneA"], stg_slots_a)
                ) and all(
                    math.dist(agents[n]["position_world_ned_m"], sl) <= c["start_pos_error_m"]
                    for n, sl in zip(lane_pairs["LaneB"], stg_slots_b)
                )
                if not init_ok:
                    raise RuntimeError(f"Initial staging rejected: {fm['agents']}")
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_staging at t={t_s:.2f}s", flush=True)

            cps = fm["checkpoints"]
            rally_hold_s = 0.0

            if "initial_staging" in milestones and "step1_t" not in phase_state:
                if cps[f"{first_mover_lane}@P1"]["steady"]:
                    if step1_hold_start_s is None:
                        step1_hold_start_s = t_s
                    if t_s - step1_hold_start_s >= c["step1_hold_s"]:
                        phase_state["step1_t"] = t_s
                        print(f"Settled P1 at t={t_s:.2f}s", flush=True)
                else:
                    step1_hold_start_s = None

            elif "step1_t" in phase_state and "step2_t" not in phase_state:
                if cps[f"{second_mover_lane}@P2"]["steady"]:
                    if step2_hold_start_s is None:
                        step2_hold_start_s = t_s
                    if t_s - step2_hold_start_s >= c["step2_hold_s"]:
                        phase_state["step2_t"] = t_s
                        phase_state["cmd_t"] = t_s + 0.20
                        milestones["initial_leapfrog_p1_p2_settled"] = {"frame": index, "t_s": t_s}
                        print(f"Reached initial_leapfrog_p1_p2_settled at t={t_s:.2f}s", flush=True)
                else:
                    step2_hold_start_s = None

            frame_ev = None
            if "cmd_t" in phase_state and not interrupt_events and t_s >= phase_state["cmd_t"] - 1e-6:
                frame_ev = {
                    "frame": index,
                    "t_s": t_s,
                    "command_id": "orbit_most_recent_outlet",
                    "command_zh": "返回原址",
                    "progress_at_cmd": {
                        "completed_checkpoints": ["P1", "P2"],
                        "active_front_checkpoint": "P2",
                        "last_passed_outlet": "Outlet@P1",
                        "first_uncompleted_waypoint": "P3",
                    },
                    "selected_overwatch_members": list(lane_pairs[second_mover_lane]),
                    "selected_mobile_members": list(lane_pairs[first_mover_lane]),
                    "selected_outlet": "Outlet@P1",
                    "resume_waypoint": "P3",
                    "orbit_time_limit_s": c["interrupt_time_limit_s"],
                }
                interrupt_events.append(frame_ev)
                print(f"Issued ad-hoc interrupt_event at t={t_s:.2f}s -> Outlet@P1", flush=True)

            if "cmd_t" in phase_state and "interrupt_done_t" not in phase_state and t_s >= phase_state["cmd_t"] - 1e-6:
                interrupt_elapsed_s = t_s - phase_state["cmd_t"]
                overwatch_max_drift_m = max(overwatch_max_drift_m, cps[f"{second_mover_lane}@P2"]["max_pos_error_m"])

                mob_pair = lane_pairs[first_mover_lane]
                all_on_ring = all(
                    fm["agents"][n]["outlet_p1_radius_err_m"] <= c["orbit_radius_error_m"]
                    and fm["agents"][n]["outlet_p1_z_err_m"] <= c["orbit_z_error_m"]
                    for n in mob_pair
                )
                all_inward = all(
                    fm["agents"][n]["outlet_p1_inward_err_deg"] <= c["orbit_heading_error_deg"]
                    for n in mob_pair
                )
                if not orbit_started and all_on_ring and all_inward:
                    orbit_started = True
                if orbit_started and all_on_ring and orbit_arc_done_t_s is None:
                    for n in mob_pair:
                        az = fm["agents"][n]["outlet_p1_az_deg"]
                        if n in prev_az_o1:
                            daz = wrap(az - prev_az_o1[n])
                            if daz > 0.0:
                                add_arc_interval(per_drone_intervals_o1[n], prev_az_o1[n], daz)
                        prev_az_o1[n] = az
                    min_orbit_arc_deg = min(merge_circle_intervals(per_drone_intervals_o1[n])[1] for n in mob_pair)
                    if min_orbit_arc_deg >= c["min_orbit_arc_deg"]:
                        orbit_arc_done_t_s = t_s

                lane_yaw = float(task["lanes"][first_mover_lane]["yaw_deg"])
                station_z = float(task["checkpoints"]["P1"]["z_ned_m"])
                returned = all(
                    fm["agents"][n]["in_assigned_lane"]
                    and abs(wrap(fm["agents"][n]["yaw_deg"] - lane_yaw)) <= c["heading_error_deg"]
                    and abs(agents[n]["position_world_ned_m"][2] - station_z) <= c["station_alt_error_m"]
                    for n in mob_pair
                )
                if (
                    orbit_arc_done_t_s is not None
                    and t_s >= phase_state["cmd_t"] + ORBIT_SCHEDULE_TOTAL_S - 1e-6
                    and returned
                ):
                    phase_state["interrupt_done_t"] = t_s
                    milestones["interrupt_orbit_outlet_p1_completed"] = {"frame": index, "t_s": t_s}
                    print(
                        f"Reached interrupt_orbit_outlet_p1_completed at t={t_s:.2f}s "
                        f"(elapsed={interrupt_elapsed_s:.2f}s, arc={min_orbit_arc_deg:.1f}d)",
                        flush=True,
                    )

            elif "interrupt_done_t" in phase_state and "step3_t" not in phase_state:
                if cps[f"{first_mover_lane}@P3"]["steady"]:
                    if step3_hold_start_s is None:
                        step3_hold_start_s = t_s
                    if t_s - step3_hold_start_s >= c["step3_hold_s"]:
                        phase_state["step3_t"] = t_s
                        print(f"Settled P3 at t={t_s:.2f}s", flush=True)
                else:
                    step3_hold_start_s = None

            elif "step3_t" in phase_state and "step4_t" not in phase_state:
                if cps[f"{second_mover_lane}@P4"]["steady"]:
                    if step4_hold_start_s is None:
                        step4_hold_start_s = t_s
                    if t_s - step4_hold_start_s >= c["step4_hold_s"]:
                        phase_state["step4_t"] = t_s
                        milestones["resume_patrol_p3_p4_settled"] = {"frame": index, "t_s": t_s}
                        print(f"Reached resume_patrol_p3_p4_settled at t={t_s:.2f}s", flush=True)
                else:
                    step4_hold_start_s = None

            elif "step4_t" in phase_state:
                if fm["rally_steady"]:
                    if rally_hold_start_s is None:
                        rally_hold_start_s = t_s
                    rally_hold_s = t_s - rally_hold_start_s
                    if "rally_rendezvous_hold" not in milestones and rally_hold_s >= c["rally_hold_s"]:
                        milestones["rally_rendezvous_hold"] = {"frame": index, "t_s": t_s}
                        print(f"Reached rally_rendezvous_hold at t={t_s:.2f}s", flush=True)
                else:
                    rally_hold_start_s = None

            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones,
                fm=fm,
                phase_state=phase_state,
                lane_pairs=lane_pairs,
                first_mover_lane=first_mover_lane,
                min_orbit_arc_deg=min_orbit_arc_deg,
                overwatch_max_drift_m=overwatch_max_drift_m,
                interrupt_elapsed_s=interrupt_elapsed_s,
                role_swaps=max(0, len(leader_seq) - 1),
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(
                api.client, task, agents, t_s, phase_state, lane_pairs=lane_pairs, first_mover_lane=first_mover_lane
            )
            rec = {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents}
            if frame_ev is not None:
                rec["interrupt_event"] = frame_ev
            frames.append(rec)

            if index % 40 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  milestones={len(milestones)}/{len(task['milestone_order'])}  "
                    f"sep={fm['min_pair_m']:4.2f}m  ow_drift={overwatch_max_drift_m:4.2f}m",
                    flush=True,
                )

            if "rally_rendezvous_hold" in milestones and rally_hold_s >= c["rally_hold_s"] + 0.4:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "interrupt_events": interrupt_events,
        "frames": frames,
    }
    write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(task, frames, interrupt_events=interrupt_events)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(
        f"L3-4 PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"orbit_arc={result['min_orbit_arc_deg']:.1f}d, ow_drift={result['overwatch_max_drift_m']:.3f}m, "
        f"int_elapsed={result['interrupt_elapsed_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l3a_l3_4_s3"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9298)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keyframe-dir", type=Path, default=Path("/tmp/uz_l3a_l3_4_s3_kf"))
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    try:
        with owned_unrealzoo_fishing_village(
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
        ) as api:
            run_episode(api, task, args.output_dir)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    spec_path = Path(__file__).with_name("task_spec.json")
    sys.path.insert(0, str(spec_path.parents[2]))
    from native_patrol import main as run_native_patrol

    run_native_patrol(spec_path)
