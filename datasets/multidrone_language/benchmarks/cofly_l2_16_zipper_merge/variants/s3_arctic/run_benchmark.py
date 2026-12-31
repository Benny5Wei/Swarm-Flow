"""Launch isolated UnrealZoo Arctic on CFS GPU 4, execute L2-16 S3, and save deliverables."""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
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
    PAR_END_S,
    STEP,
    STEP_TICKS,
    TOTAL_END_S,
    TRANSIT_END_S,
    ZIP_END_S,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    build_zipper_schedule,
    command_drones,
    render_demo_frame,
    reference_pose,
    step_wait,
)
from evaluator import (
    TASK_SPEC_PATH,
    euler_zyx_to_quat,
    evaluate,
    load_spec,
    ned_m_to_ue_cm,
    score_directory,
    ue_cm_to_ned_m,
    write_json,
)

HERE = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


SURVEY_ROOT = Path(__file__).resolve().parents[3] / "cofly_l1_4_bypass"
sys.path.insert(0, str(SURVEY_ROOT))
from unrealzoo_bypass_survey import route_ground, visible_native_floe
sys.path.insert(0, str(SURVEY_ROOT / 'variants/s3_arctic'))
from ice_site import select_floe


def _wait_unrealzoo_ready(proc, log_path: Path, port: int, timeout_s: float) -> None:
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
    raise TimeoutError(f"UnrealZoo Arctic did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l2e_l2_16_s3"),
    port: int = 9285,
    graphics_adapter: int = 4,
    map_name: str = "Arctic",
    startup_timeout: float = 180.0,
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
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=90\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    if DEFAULT_VULKAN_DEPS not in ld_prev:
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


def setup_scene(api, spec: dict) -> dict:
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov = spec["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = spec["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(spec["names"]):
        stg = spec["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(stg["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1200.0 + 350.0 * idx]
        yaw = float(stg["yaw_deg"])
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {idx}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in spec["names"]:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in spec["names"]:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        client.request(f"vset /camera/{cam_ids[name]}/fov {cam_cfg['hfov_deg']}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in spec["names"]:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    return cam_ids


def read_observations(api, spec: dict, cam_ids: dict, stamp_ns: int, prev_pos_ned: dict | None, dt_s: float) -> dict:
    client = api.client
    cam_cfg = spec["camera"]
    agents = {}
    for name in spec["names"]:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)

        pos_ned = ue_cm_to_ned_m(loc_ue)
        vel_ned = [0.0, 0.0, 0.0] if prev_pos_ned is None else [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
        yaw_deg = float(rot_pyr[1])
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "yaw_deg": yaw_deg,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "landed_state": 1,
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images(api, cam_ids: dict) -> dict:
    imgs = {}
    for key, cid in cam_ids.items():
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        if isinstance(raw, str):
            raise RuntimeError(f"Failed reading camera {key} ({cid}): {raw}")
        bgr = api.decoder.decode_img(raw, "bmp", False)
        if bgr is None:
            raise RuntimeError(f"Decoded None for camera {key} ({cid})")
        imgs[key] = bgr[:, :, :3].copy()
    return imgs


def record_episode(api, spec: dict, sched: dict, cam_ids: dict, out_dir: Path) -> dict:
    client = api.client
    names = list(spec["names"])
    zero_ns = 1_000_000_000
    step_ns = round(STEP * 1e9)
    n_steps = int(round(TOTAL_END_S * HZ)) + 1

    writer = DemoVideoWriter(out_dir / "demo_video.mp4")
    frames = []
    trails_xy = {n: [] for n in names}
    prev_pos: dict[str, list[float]] | None = None

    try:
        for index in range(n_steps):
            t_s = round(index * STEP, 4)
            stamp_ns = zero_ns + index * step_ns
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos, STEP)
            prev_pos = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
            images = read_images(api, cam_ids)

            if t_s < 1.2:
                ms = "initial_staging"
            elif t_s < PAR_END_S:
                ms = "parallel_column_cruise"
            elif t_s < ZIP_END_S:
                ms = "zipper_merge_complete"
            elif t_s < TRANSIT_END_S:
                ms = "single_file_gate_transit"
            else:
                ms = "post_gate_hold"

            bgr_frame = render_demo_frame(images, spec, agents, t_s, active_milestone=ms, trails_xy=trails_xy)
            writer.add_bgr(bgr_frame, stamp_ns, zero_ns)

            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "agents": {n: {k: v for k, v in agents[n].items() if k != "position_ue_cm"} for n in names},
            })
            command_drones(client, spec, sched, agents, t_s)
            if index % 40 == 0:
                print(f"Frame {index:3d} t={t_s:5.2f}s [{ms}]", flush=True)
            step_wait(client, STEP_TICKS)
    finally:
        writer.close()

    ov = spec["overview_camera"]
    p_ov, y_ov, r_ov = ov["rotation_pyr_deg"]
    traj = {
        "schema": "cofly-trajectory-v1",
        "task_id": spec["task_id"],
        "hz": HZ,
        "overview_camera": {
            "position_world_ned_m": list(ov["eye_ned_m"]),
            "quaternion_xyzw": euler_zyx_to_quat(r_ov, p_ov, y_ov),
            "hfov_deg": float(ov["hfov_deg"]),
            "size_px": list(ov["size_px"]),
        },
        "frames": frames,
    }
    write_json(out_dir / "trajectory.json", traj)
    res = evaluate(spec, traj)
    write_json(out_dir / "metrics.json", res)
    if not res["success"]:
        raise RuntimeError(f"Live episode failed evaluation: {json.dumps(res['checks'])}")
    print(f"L2-16 S3 LIVE PASS: order={res['merged_order']} gaps={res['final_gaps_m']}", flush=True)
    return res


def freeze_site(spec, survey, *, side=-1, offset_m=7.0, flight_z_ned_m=None):
    cor = spec["corridor"]
    x0, x1 = survey["bounds_x_ned_m"]
    y0, y1 = survey["bounds_y_ned_m"]
    origin_x = x0 - 25.0
    lane_y = y0 - offset_m if side < 0 else y1 + offset_m
    z = cor["cruise_z_ned_m"] if flight_z_ned_m is None else flight_z_ned_m
    cor.update(origin_xy_ned_m=[origin_x, lane_y], gate_s_m=25.0,
               exit_s_m=x1 - origin_x, final_lead_s_m=x1 - origin_x + 18.0,
               cruise_z_ned_m=z)
    for i, name in enumerate(spec["names"]):
        spec["agents"][name]["start"]["world_ned_m"] = [origin_x - (6.0 if i % 2 else 0.0),
                                                         lane_y + (3.5 if i < 2 else -3.5), z]
    spec["landmark"].update(actor_label=survey["actors"][0], center_2d_ned_m=[(x0+x1)/2, (y0+y1)/2],
                            bounds_x_m=[x0,x1], bounds_y_m=[y0,y1], survey_required=False)
    eye = [origin_x - 16.0, lane_y - 32.0, z - 26.0]
    look = [(x0 + x1) / 2, lane_y + 2.0, z]
    dx, dy, dz = (b - a for a, b in zip(eye, look))
    ov = spec["overview_camera"]
    ov.update(eye_ned_m=eye, ue_cm=ned_m_to_ue_cm(eye), look_at_world_ned_m=look,
              rotation_pyr_deg=[-math.degrees(math.atan2(dz, math.hypot(dx, dy))), math.degrees(math.atan2(dy, dx)), 0.0])


def select_floe_route(spec, survey, client, work):
    attempts = []
    nominal = spec["corridor"]["cruise_z_ned_m"]
    clearance = spec["criteria"]["min_agl_m"]
    for side, lateral in ((-1, 7.0), (1, 7.0), (-1, 11.0), (1, 11.0), (-1, 15.0), (1, 15.0)):
        task = copy.deepcopy(spec)
        freeze_site(task, survey, side=side, offset_m=lateral)
        schedule = build_zipper_schedule(task)
        samples = [reference_pose(task, schedule, name, float(t))[0].tolist()
                   for t in np.arange(0.0, TOTAL_END_S + 0.05, 0.5) for name in task["names"]]
        try:
            surface = route_ground(client, [[x, y, z - 14.0] for x, y, z in samples], step_wait)
        except ValueError as error:
            attempts.append({"side": side, "lateral_m": lateral, "terrain_error": str(error)})
            write_json(work / "floe-route-candidates.json", attempts)
            continue
        flight_z = min(nominal, min(surface) - clearance - 0.85)
        minimum = min(ground - flight_z for ground in surface)
        attempts.append({"side": side, "lateral_m": lateral, "flight_z_ned_m": flight_z, "min_local_agl_m": minimum,
                         "surface_z_ned_m": surface})
        write_json(work / "floe-route-candidates.json", attempts)
        if flight_z >= nominal - 11.0:
            freeze_site(task, survey, side=side, offset_m=lateral, flight_z_ned_m=flight_z)
            survey["ground_z_ned_m"] = surface
            return task
    raise ValueError(f"No clear approach to the selected floe, see {work / 'floe-route-candidates.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graphics-adapter", type=int, default=4)
    parser.add_argument("--port", type=int, default=9285)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.evaluate_only:
        res = score_directory(args.output_dir, args.output_dir / "task_spec.json")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        raise SystemExit(0 if res["success"] else 1)

    if args.output_dir.exists():
        parser.error(f"Run directory already exists: {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".cofly-l2-16-s3-", dir=args.output_dir.parent)).resolve()
    output = stage / "episode"
    output.mkdir()
    spec = load_spec(TASK_SPEC_PATH)
    work = (args.work_dir or stage / "runtime").resolve()
    print(f"Capture workspace: {stage}", flush=True)
    with owned_unrealzoo_scene(runtime_dir=args.runtime_dir.resolve(), uz_packages=args.uz_packages.resolve(),
                              work_dir=work, port=args.port, graphics_adapter=args.graphics_adapter) as api:
        api.client.request("vset /action/game/pause")
        survey = select_floe(api.client, spec, step_wait)
        spec = select_floe_route(spec, survey, api.client, stage)
        sched = build_zipper_schedule(spec)
        cam_ids = setup_scene(api, spec)
        landmark = {"bounds_x_ned_m": survey["bounds_x_ned_m"], "bounds_y_ned_m": survey["bounds_y_ned_m"],
                    "bounds_z_ned_m": [survey["top_z_ned_m"], spec["site"]["ground_z_ned_m"]]}
        for name, image in read_images(api, cam_ids).items():
            cv2.imwrite(str(output / f"initial_{name}.jpg"), image)
        write_json(output / "task_spec.json", spec)
        write_json(output / "scene.json", survey)
        survey["initial_visibility"] = visible_native_floe(api.client, cam_ids, survey["colors_bgr"], landmark, output)
        write_json(output / "scene.json", survey)
        record_episode(api, spec, sched, cam_ids, output)
    output.rename(args.output_dir)


if __name__ == "__main__":
    main()
