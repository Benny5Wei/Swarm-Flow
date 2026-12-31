"""Launch isolated UnrealZoo Map_ChemicalPlant_1 on CFS GPU 2, probe corridor, execute L2-10 S2, and save deliverables."""
import argparse
from contextlib import contextmanager
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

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
    _infer_batches,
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
    raise TimeoutError(f"UnrealZoo Map_ChemicalPlant_1 did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l2d_l2_10_s2"),
    port=9271,
    graphics_adapter=2,
    map_name="Map_ChemicalPlant_1",
    startup_timeout=180.0,
):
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


def probe_corridor(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    client.request("vset /camera/0/rotation -89 0 0")
    client.request("vset /camera/0/fov 90")

    pts = []
    for t in np.linspace(0.0, TOTAL_MOTION_S, 15):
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
            raise RuntimeError(f"Insufficient AGL at t={t:.1f}s {n}: {agl_m:.2f}m")

    pname = "ProbePath"
    api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [0.0, 0.0, -10000.0], [0.0, 0.0, 0.0])
    try:
        client.request(f"vset /object/{pname}/scale 0.1 0.1 0.1")
        client.request(f"vbp {pname} set_random 0")
        client.request(f"vbp {pname} set_interval 1000")
        client.request(f"vbp {pname} set_phy 1")
        client.request(f"vbp {pname} nav_update_collision")
        client.request(f"vbp {pname} set_move 0 0 0 0")
        step_wait(client, 2)
        for t, n, ned in pts:
            ue = ned_m_to_ue_cm(ned)
            client.request(f"vset /object/{pname}/location {ue[0]} {ue[1]} {ue[2]}")
            step_wait(client, 2)
            if _parse_hit(client.request(f"vbp {pname} get_hit")):
                raise RuntimeError(f"Path obstructed at t={t:.1f}s for {n} UE={ue}")
    finally:
        client.request(f"vset /object/{pname}/location 0.0 0.0 -10000.0")
    print(f"Probe OK: min_agl={min_agl:.2f}m, 0 collision hits across {len(pts)} waypoints", flush=True)
    return min_agl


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


def run_episode(api, task, out_dir):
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

    for n in DEFAULT_NAMES:
        obj_rot = _parse_floats(client.request(f"vget /object/{n}/rotation"), 3)
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_map[n]}/rotation"), 3)
        cam_yaw_err = wrap_deg(obj_rot[1] - cam_rot[1])
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {n} set_cam 0 40 0 0 {cam_pitch:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_map[n]}/lit bmp", timeout=30)

    ov = task["overview_camera"]
    ov_spec = overview_camera_spec(task)
    client.request(f"vset /camera/0/location {ov['eye_ue_cm'][0]} {ov['eye_ue_cm'][1]} {ov['eye_ue_cm'][2]}")
    client.request(f"vset /camera/0/rotation {ov_spec['ue_pitch_deg']:.3f} {ov_spec['ue_yaw_deg']:.3f} 0")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")
    step_wait(client, 2)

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

            imgs = {"overview": _capture_bgr(api, 0)}
            for n, cid in cam_map.items():
                imgs[n] = _capture_bgr(api, cid)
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
    ap.add_argument("--out-dir", default=str(DEFAULT_BENCH_DIR))
    ap.add_argument("--port", type=int, default=9271)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--work-dir", default="/tmp/uz_l2d_l2_10_s2")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    task = load_task_spec(DEFAULT_BENCH_DIR / "task_spec.json")
    work_dir = Path(args.work_dir)
    try:
        with owned_unrealzoo_scene(work_dir=work_dir, port=args.port, graphics_adapter=args.gpu, map_name=task["map"]) as api:
            probe_corridor(api, task)
            run_episode(api, task, out_dir)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
