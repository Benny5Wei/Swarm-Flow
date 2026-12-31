"""Launch isolated UnrealZoo PostSoviet_Village on CFS GPU 2, probe corridor, execute L2-10 S3, and save deliverables."""
import argparse
import copy
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tempfile

import cv2
import numpy as np

from controller import (
    HZ,
    STEP,
    STEP_TICKS,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    command_drones,
    overview_camera_spec,
    reference_ned,
    reference_yaw_deg,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    DEFAULT_NAMES,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    load_task_spec,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    wrap_deg,
    write_json,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


SURVEY_ROOT = Path(__file__).resolve().parents[3] / "cofly_l1_4_bypass"
sys.path.insert(0, str(SURVEY_ROOT))
from unrealzoo_bypass_survey import actors_near, measure_landmark, visible_native_floe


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
    raise TimeoutError(f"UnrealZoo PostSoviet_Village did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l2d_l2_10_s3"),
    port=9272,
    graphics_adapter=2,
    map_name="PostSoviet_Village",
    startup_timeout=180.0,
):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=False)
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
    if Path(DEFAULT_VULKAN_DEPS).is_dir():
        ld_prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{ld_prev}" if ld_prev else DEFAULT_VULKAN_DEPS

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        map_name,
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
    print(f"Launching UnrealZoo {map_name} on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    for pkg in (uz_packages / "runtime-packages", uz_packages / "unrealzoo-gym"):
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
    from gym_unrealcv.envs.agent.character import Character_API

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


def probe_corridor(api, task, report_path):
    client = api.client
    client.request("vset /action/game/pause")
    client.request("vset /camera/0/rotation -89 0 0")
    client.request("vset /camera/0/fov 90")

    pts = []
    for t in np.linspace(0.0, TOTAL_MOTION_S, 45):
        for n in DEFAULT_NAMES:
            pts.append((float(t), n, reference_ned(task, n, float(t)).tolist()))

    min_agl = 999.0
    for t, n, ned in pts:
        ue = ned_m_to_ue_cm(ned)
        probe_z = ue[2] + 50.0
        client.request(f"vset /camera/0/location {ue[0]} {ue[1]} {probe_z}")
        step_wait(client, 1)
        arr = np.load(io.BytesIO(client.request("vget /camera/0/depth npy")))
        surface_z_cm = probe_z - float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
        agl_m = (ue[2] - surface_z_cm) / 100.0
        min_agl = min(min_agl, agl_m)
        if agl_m < float(task["criteria"]["min_agl_m"]):
            return {"min_agl_m": min_agl, "obstruction": {"kind": "terrain", "t_s": t, "agent": n, "position_ned_m": ned}}

    pname = "ProbePath"
    api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [-157000.0, -119000.0, 14000.0], [0.0, 0.0, 0.0])
    try:
        client.request(f"vset /object/{pname}/scale 0.1 0.1 0.1")
        client.request(f"vbp {pname} set_random 0")
        client.request(f"vbp {pname} set_interval 1000")
        client.request(f"vbp {pname} set_phy 1")
        hull = json.loads(client.request(f"vbp {pname} nav_update_collision"))["ReturnValue"]
        if hull <= 0:
            raise ValueError(f"Invalid native snow route collision hull: {hull}")
        client.request(f"vbp {pname} set_move 0 0 0 0")
        step_wait(client, 2)
        samples = []
        seen = set()
        for t in np.arange(0.0, TOTAL_MOTION_S + 0.11, 0.15):
            for n in DEFAULT_NAMES:
                ned = reference_ned(task, n, float(t)).tolist()
                position = tuple(round(value, 2) for value in ned)
                if position not in seen:
                    seen.add(position)
                    samples.append((float(t), n, ned))
        for t, n, ned in samples:
            ue = ned_m_to_ue_cm(ned)
            client.request(f"vbp {pname} set_loc {ue[0]:.2f} {ue[1]:.2f} {ue[2]:.2f}")
            client.request(f"vbp {pname} set_move 0 0 0 0")
            step_wait(client, 1)
            raw = client.request(f"vbp {pname} get_hit")
            if _parse_hit(raw):
                hit = {"kind": "native_hull", "t_s": t, "agent": n, "position_ned_m": ned, "response": str(raw)}
                return {"min_agl_m": min_agl, "obstruction": hit}
    finally:
        client.request(f"vset /object/{pname}/destroy")
        step_wait(client, 2)
    write_json(report_path, {"hull_sample_count": len(samples), "minimum_agl_m": min_agl})
    return {"min_agl_m": min_agl, "obstruction": None}


def select_snow_route(api, spec, work):
    attempts = []
    for lift, end, lateral in ((2.5, -3.0, 0.0), (4.5, -3.0, 0.0), (2.5, 1.0, 2.0),
                               (4.5, 1.0, 2.0), (5.5, -3.0, 3.0), (0.0, 0.0, 0.0)):
        task = copy.deepcopy(spec)
        corridor = task["corridor"]
        corridor["flight_z_ned_m"] -= lift
        corridor["origin_ned_m"][2] = corridor["flight_z_ned_m"]
        corridor["downstream_s_m"] += end
        for key in ("staging_side_offsets_m", "batch1_transit_side_offsets_m", "batch2_transit_side_offsets_m", "rejoin_side_offsets_m"):
            corridor[key] = [offset + lateral for offset in corridor[key]]
        result = probe_corridor(api, task, work / "snow-clearance.json")
        attempts.append({"lift_m": lift, "terminal_shift_m": end, "lateral_shift_m": lateral, **result})
        write_json(work / "snow-route-candidates.json", attempts)
        if result["obstruction"] is None:
            return task, result["min_agl_m"]
    raise RuntimeError(f"Native snow bridge has no collision-free candidate; see {work / 'snow-route-candidates.json'}")


def _read_observation(api, task, prev_pos):
    client = api.client
    agents = {}
    for n in DEFAULT_NAMES:
        loc_cm = _parse_floats(client.request(f"vget /object/{n}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{n}/rotation"), 3)
        ned = ue_cm_to_ned_m(loc_cm)
        if prev_pos is not None and n in prev_pos:
            vel = [(c - p) / STEP for c, p in zip(ned, prev_pos[n])]
        else:
            vel = [0.0, 0.0, 0.0]
        yaw = float(rot_pyr[1])
        hit = _parse_hit(client.request(f"vbp {n} get_hit"))
        agents[n] = {
            "position_world_ned_m": ned,
            "velocity_world_ned_mps": vel,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], yaw),
            "yaw_deg": yaw,
            "collision": bool(hit),
        }
    return agents


def _capture_bgr(api, cam_id):
    raw = api.client.request(f"vget /camera/{cam_id}/lit bmp", timeout=30)
    return api.decoder.decode_img(raw, "bmp", False)


def capture_bridge_views(api, cameras, survey, output):
    client = api.client
    landmark = {key: survey[key] for key in ("bounds_x_ned_m", "bounds_y_ned_m")}
    landmark["bounds_z_ned_m"] = [survey["top_z_ned_m"], survey["top_z_ned_m"] + 1.6]
    target = [sum(bounds) / 2.0 for bounds in landmark.values()]
    visibility, frames, trials = {}, {}, {}
    for name, camera in cameras.items():
        camera_ned = ue_cm_to_ned_m(_parse_floats(client.request(f"vget /camera/{camera}/location"), 3))
        dx, dy, dz = [a - b for a, b in zip(target, camera_ned)]
        yaw = math.degrees(math.atan2(dy, dx))
        pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        attempts = []
        for yaw_offset, pitch_offset in ((0, 0), (-14, 0), (14, 0), (-24, 0), (24, 0), (0, -7), (-14, -7), (14, -7)):
            orientation = [pitch + pitch_offset, yaw + yaw_offset, 0.0]
            client.request(f"vset /camera/{camera}/rotation {orientation[0]:.2f} {orientation[1]:.2f} 0.0")
            image = _capture_bgr(api, camera)
            frames[name] = image
            actual = _parse_floats(client.request(f"vget /camera/{camera}/rotation"), 3)
            attempted = {"command_pyr_deg": orientation, "measured_pyr_deg": actual}
            try:
                evidence = visible_native_floe(client, {name: camera}, survey["colors_bgr"], landmark, output)
            except ValueError as error:
                attempted["rejected"] = str(error)
                attempts.append(attempted)
                cv2.imwrite(str(output / f"initial_probe_{name}_{yaw_offset:+d}_{pitch_offset:+d}.jpg"), image)
                continue
            attempts.append(attempted)
            visibility[name] = evidence[name]
            break
        trials[name] = attempts
        cv2.imwrite(str(output / f"initial_{name}.jpg"), frames[name])
    write_json(output / "initial_view_trials.json", trials)
    write_json(output / "initial_visibility.json", visibility)
    if set(visibility) != set(cameras):
        raise RuntimeError(f"Wooden bridge does not have a complete first view from {set(cameras) - set(visibility)}")
    return visibility, frames


def run_episode(api, task, out_dir, survey):
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")
    cam_pitch = float(task["camera"]["pitch_deg"])
    cam_fov = float(task["camera"]["hfov_deg"])

    spawn_ue = {}
    for idx, n in enumerate(DEFAULT_NAMES):
        ned0 = reference_ned(task, n, 0.0)
        ue0 = ned_m_to_ue_cm(ned0)
        spawn_ue[n] = ue0
        yaw0 = reference_yaw_deg(task, n, 0.0)
        tmp_ue = [ue0[0], ue0[1], ue0[2] + 1500.0 + 400.0 * idx]
        api.new_obj_fromPath(DRONE_ASSET_PATH, n, tmp_ue, [0.0, yaw0, 0.0])
        client.request(f"vset /object/{n}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{n}/location {ue0[0]} {ue0[1]} {ue0[2]}")
        client.request(f"vbp {n} set_rotation {yaw0:.2f}")
        client.request(f"vbp {n} set_phy 1")
        client.request(f"vbp {n} set_random 0")
        client.request(f"vbp {n} set_interval 1000")
        client.request(f"vbp {n} nav_update_collision")
        client.request(f"vbp {n} set_move 0 0 0 0")
        client.request(f"vbp {n} set_app {0 if idx < 2 else 2}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for _ in range(60):
        max_yerr = 0.0
        for n in DEFAULT_NAMES:
            ue0 = spawn_ue[n]
            yaw0 = reference_yaw_deg(task, n, 0.0)
            client.request(f"vset /object/{n}/location {ue0[0]} {ue0[1]} {ue0[2]}")
            cur_yaw = _parse_floats(client.request(f"vget /object/{n}/rotation"), 3)[1]
            yerr = wrap_deg(yaw0 - cur_yaw)
            max_yerr = max(max_yerr, abs(yerr))
            cmd_yaw = 0.0 if abs(yerr) < 0.4 else max(-0.8, min(0.8, yerr / 45.0))
            client.request(f"vbp {n} set_move 0 0 0 {cmd_yaw:.4f}")
        step_wait(client, STEP_TICKS)
        if max_yerr < 0.8:
            break

    for n in DEFAULT_NAMES:
        ue0 = spawn_ue[n]
        client.request(f"vset /object/{n}/location {ue0[0]} {ue0[1]} {ue0[2]}")
        client.request(f"vbp {n} set_move 0 0 0 0")
        client.request(f"vbp {n} set_cam 0 40 0 0 {cam_pitch:.1f} 90.0")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_map = {}
    for n in DEFAULT_NAMES:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{n}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {n} in {cam_tokens}")
        cam_map[n] = matched[0]
        client.request(f"vset /camera/{cam_map[n]}/fov {cam_fov}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_map.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    ov = task["overview_camera"]
    ov_spec = overview_camera_spec(task)
    client.request(f"vset /camera/0/location {ov['eye_ue_cm'][0]} {ov['eye_ue_cm'][1]} {ov['eye_ue_cm'][2]}")
    client.request(f"vset /camera/0/rotation {ov_spec['ue_pitch_deg']:.3f} {ov_spec['ue_yaw_deg']:.3f} 0")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")
    step_wait(client, 2)

    visibility, first_views = capture_bridge_views(api, cam_map, survey, out_dir)
    first_views["overview"] = _capture_bgr(api, 0)
    cv2.imwrite(str(out_dir / "initial_overview.jpg"), first_views["overview"])
    survey["initial_visibility"] = visibility
    writer = DemoVideoWriter(out_dir / "demo_video.mp4", nominal_hz=HZ)
    frames = []
    trails = {n: [] for n in DEFAULT_NAMES}
    milestones = {}
    stage_hold = 0.0
    rejoin_hold = 0.0
    b1_entered_all = False
    b1_all_exited_t = None
    b2_entered_any = False
    b2_exited_all = False
    prev_pos = None
    n_steps = int(round(TOTAL_MOTION_S * HZ)) + 1
    batches = {"Batch1": ("Drone1", "Drone2"), "Batch2": ("Drone3", "Drone4")}

    try:
        for k in range(n_steps):
            t_s = round(k * STEP, 4)
            stamp_ns = int(round(t_s * 1e9))
            agents = _read_observation(api, task, prev_pos)
            if any(agents[n]["collision"] for n in DEFAULT_NAMES):
                write_json(out_dir / "partial_trajectory.json", {"frames": frames + [{"frame": k, "t_s": t_s, "timestamp_ns": stamp_ns, "agents": agents}]})
                raise RuntimeError(f"Native snow bridge flight collision at t={t_s:.2f}s: "
                                   f"{[n for n in DEFAULT_NAMES if agents[n]['collision']]}")
            prev_pos = {n: list(agents[n]["position_world_ned_m"]) for n in DEFAULT_NAMES}
            command_drones(client, task, agents, t_s)

            fm = frame_metrics(task, agents, batches=batches)
            am = fm["agents"]
            crit = task["criteria"]
            dt = STEP if k > 0 else 0.0

            if "initial_staging_hover" not in milestones:
                stage_hold = (stage_hold + dt) if fm["staging_ok"] else 0.0
                if stage_hold >= crit["initial_staging_hold_s"]:
                    milestones["initial_staging_hover"] = {"t_s": round(t_s, 3), "frame": k}
            if all(am[n]["in_channel_zone"] or am[n]["exited"] for n in batches["Batch1"]):
                b1_entered_all = True
            if b1_entered_all and b1_all_exited_t is None and all(am[n]["exited"] for n in batches["Batch1"]):
                b1_all_exited_t = t_s
                if "initial_staging_hover" in milestones and "batch1_channel_bypass_complete" not in milestones:
                    milestones["batch1_channel_bypass_complete"] = {"t_s": round(t_s, 3), "frame": k}
            if not b2_entered_any and any(am[n]["in_channel_zone"] or am[n]["exited"] for n in batches["Batch2"]):
                b2_entered_any = True
                if "batch1_channel_bypass_complete" in milestones and "batch2_gated_entry_verified" not in milestones:
                    milestones["batch2_gated_entry_verified"] = {"t_s": round(t_s, 3), "frame": k}
            if "batch2_gated_entry_verified" in milestones and not b2_exited_all and all(am[n]["exited"] for n in batches["Batch2"]):
                b2_exited_all = True
                milestones["batch2_channel_bypass_complete"] = {"t_s": round(t_s, 3), "frame": k}
            if "batch2_channel_bypass_complete" in milestones and "downstream_abreast_rejoin_hold" not in milestones:
                rejoin_hold = (rejoin_hold + dt) if fm["rejoin_ok"] else 0.0
                if rejoin_hold >= crit["rejoin_hold_s"]:
                    milestones["downstream_abreast_rejoin_hold"] = {"t_s": round(t_s, 3), "frame": k}

            for n in DEFAULT_NAMES:
                trails[n].append(agents[n]["position_world_ned_m"])

            imgs = first_views if k == 0 else {name: _capture_bgr(api, camera) for name, camera in {"overview": 0, **cam_map}.items()}
            canvas = render_demo_frame(imgs, task, agents, t_s, milestones, fm=fm, trails=trails, batches=batches)
            writer.add_bgr(canvas, stamp_ns, 0)
            frames.append({"frame": k, "t_s": t_s, "timestamp_ns": stamp_ns, "agents": agents})

            if k < n_steps - 1:
                step_wait(client, STEP_TICKS)
    finally:
        writer.close()

    trajectory = {
        "parent_task_id": task["parent_task_id"],
        "variant_id": task["variant_id"],
        "scene_slot": task["scene_slot"],
        "task_id": task["task_id"],
        "scene_id": task["scene_id"],
        "backend": task["backend"],
        "map": task["map"],
        "prompt_zh": task["prompt_zh"],
        "hz": HZ,
        "overview_camera": ov_spec,
        "frames": frames,
    }
    write_json(out_dir / "trajectory.json", trajectory)
    metrics = evaluate(trajectory, task)
    write_json(out_dir / "metrics.json", metrics)
    if not metrics["success"]:
        raise RuntimeError(f"Episode failed evaluation: {metrics}")
    print(f"Episode SUCCESS: {metrics['milestones']}", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--port", type=int, default=9272)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    ap.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    args = ap.parse_args()
    if args.out_dir.exists():
        ap.error(f"Run directory already exists: {args.out_dir}")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".cofly-l2-10-s3-", dir=args.out_dir.parent)).resolve()
    output = stage / "episode"
    output.mkdir()
    task = load_task_spec(DEFAULT_BENCH_DIR / "task_spec.json")
    work = (args.work_dir or stage / "runtime").resolve()
    print(f"Capture workspace: {stage}", flush=True)
    with owned_unrealzoo_scene(runtime_dir=args.runtime_dir.resolve(), uz_packages=args.uz_packages.resolve(),
                              work_dir=work, port=args.port, graphics_adapter=args.gpu, map_name=task["map"]) as api:
        client = api.client
        client.request("vset /action/game/pause")
        cor = task["corridor"]
        actor = actors_near(client, "^SM_Bridge01_2$", cor["obstacle_center_ned_m"][:2], 20.0)
        if len(actor) != 1:
            raise ValueError(f"Expected the existing wooden bridge: {actor}")
        survey = measure_landmark(client, actor, step_wait)
        left, right = survey["bounds_y_ned_m"]
        start, end = survey["bounds_x_ned_m"]
        ox, oy, _ = cor["origin_ned_m"]
        if right - oy >= min(cor["batch2_transit_side_offsets_m"]) - task["criteria"]["min_channel_clearance_m"]:
            raise ValueError(f"Bridge is too wide for the configured bypass: {survey}")
        cor.update(along_entry_m=min(cor["along_entry_m"], start - ox),
                   along_exit_m=max(cor["along_exit_m"], end - ox),
                   channel_edge_side_coord_m=max(cor["channel_edge_side_coord_m"], right - oy))
        task, survey["min_agl_m"] = select_snow_route(api, task, stage)
        write_json(output / "task_spec.json", task)
        write_json(output / "scene.json", survey)
        run_episode(api, task, output, survey)
        (output / "task_spec.json").write_text(json.dumps(task, ensure_ascii=False, indent=2) + "\n")
        (output / "scene.json").write_text(json.dumps(survey, ensure_ascii=False, indent=2) + "\n")
    output.rename(args.out_dir)


if __name__ == "__main__":
    main()
