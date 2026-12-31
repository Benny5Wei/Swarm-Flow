"""Launch isolated UnrealZoo Map_ChemicalPlant_1 on CFS GPU 4, execute L2-14 S3, and save deliverables."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import av
import cv2
import numpy as np

from controller import (
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    STEP_TICKS,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    build_reinforcement_schedule,
    command_drones,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    _discover_teams_at_t0,
    _semantic_target_sets,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    load_task_spec,
    load_trajectory,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    write_json,
)

HERE = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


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
    raise TimeoutError(f"UnrealZoo Map_ChemicalPlant_1 did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l2e_l2_14_s3"),
    port: int = 9282,
    graphics_adapter: int = 4,
    map_name: str = "Map_ChemicalPlant_1",
    startup_timeout: float = 180.0,
):
    work_dir = Path(work_dir)

    app = "UnrealZoo_UE5_7"
    bin_rel = Path(app, "Binaries/Linux")
    work_dir.mkdir(parents=True, exist_ok=False)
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


def camera_geometry(spec: dict, name: str) -> tuple[float, float]:
    camera = spec["camera"]
    if spec["scene_id"] == "industrial_plant" and name in spec["names"][:2]:
        return camera["tank_pair_mount_pitch_deg"], camera["tank_pair_hfov_deg"]
    return camera["mount_pitch_deg"], camera["hfov_deg"]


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

    spawn_origins_ue = {}
    for idx, name in enumerate(spec["names"]):
        stg = spec["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(stg["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 350.0 * idx]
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
        client.request(f"vbp {name} set_app {0 if name in ('Drone1', 'Drone2') else 2}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in spec["names"]:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        pitch, _ = camera_geometry(spec, name)
        client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in spec["names"]:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        _, hfov = camera_geometry(spec, name)
        client.request(f"vset /camera/{cam_ids[name]}/fov {hfov}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in spec["names"]:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        pitch, _ = camera_geometry(spec, name)
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.1f} {90.0+cam_yaw_err:.2f}")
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
                "hfov_deg": float(camera_geometry(spec, name)[1]),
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


def verify_primary_landmark(api, spec, cam_ids, out):
    primary_id, _ = _semantic_target_sets(spec)
    target = spec["targets"][primary_id]
    label = target["actor_label"]
    client = api.client
    pose = ue_cm_to_ned_m(_parse_floats(client.request(f"vget /object/{label}/location"), 3))
    expected = target["center_2d_ned_m"]
    if sum((a - b) ** 2 for a, b in zip(pose[:2], expected)) > 1.0:
        raise RuntimeError(f"Native primary landmark {label} not at surveyed location: {pose}")
    parts = target.get("assembly_actor_labels",[label])
    colors = []
    for part in parts:
        raw_color = client.request(f"vget /object/{part}/color")
        channels = dict(re.findall(r"([RGBA])\s*=\s*(\d+)",raw_color))
        colors.append([int(channels[k]) for k in "BGR"] if channels else [int(c) for c in raw_color.split()[:3]][::-1])
    for name in spec["names"][:2]:
        rgb = client.request(f"vget /camera/{cam_ids[name]}/lit png",timeout=30)
        (out / f"first-{name}.png").write_bytes(rgb)
        client.request(f"vget /camera/{cam_ids[name]}/object_mask png",timeout=30)
        raw = client.request(f"vget /camera/{cam_ids[name]}/object_mask png", timeout=30)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        mask = np.logical_or.reduce([np.all(image==bgr,axis=2) for bgr in colors])
        if np.count_nonzero(mask) < 200 or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
            (out / f"first-{name}-object-mask.png").write_bytes(raw)
            raise RuntimeError(f"{name} initial view does not frame native landmark {label}: {np.count_nonzero(mask)} pixels")


def verify_cargo_stack_views(api, spec, cam_ids):
    client = api.client
    labels = [row["actor_label"] for row in spec["targets"].values()][1:]
    stack_colors = {}
    for label in labels:
        raw = client.request(f"vget /object/{label}/color")
        channels = dict(re.findall(r"([RGBA])\s*=\s*(\d+)", raw))
        stack_colors[label] = [int(channels[k]) for k in "BGR"] if channels else [int(c) for c in raw.split()[:3]][::-1]
    for name in spec["names"][2:]:
        raw = client.request(f"vget /camera/{cam_ids[name]}/object_mask png", timeout=30)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        hidden = [label for label, color in stack_colors.items() if np.count_nonzero(np.all(image == color, axis=2)) < 60]
        if hidden:
            raise RuntimeError(f"{name} initial view lacks native container stack evidence: {hidden}")


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def record_episode(api, spec: dict, plan: dict, cam_ids: dict, out_dir: Path) -> tuple[list[dict], dict]:
    client = api.client
    names = list(spec["names"])
    c = spec["criteria"]
    target_ids = tuple(spec["targets"].keys())
    lh_id, fan_ids = _semantic_target_sets(spec)

    zero_ns = 1_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int(round((plan["total_duration_s"] + 2.5) / STEP))

    wp_status = dict.fromkeys(target_ids, "unstarted")
    wp_owner: dict[str, str | None] = dict.fromkeys(target_ids, None)
    wp_started_t: dict[str, float] = {}
    wp_started_by: dict[str, str] = {}
    wp_completed_t: dict[str, float] = {}
    wp_completed_by: dict[str, str] = {}
    team_ids = ("Team_0", "Team_1")
    wp_hold_since: dict[tuple[str, str], float | None] = {(tm, tid): None for tm in team_ids for tid in target_ids}

    frames: list[dict] = []
    milestones: dict[str, dict] = {}
    teams = None
    lh_team_live = None
    all_done_t_s = None
    rally_hold_since = None
    prev_pos_ned = None
    trails_xy = {n: [] for n in names}

    tmp_mp4 = out_dir / "demo_video.tmp.mp4"
    final_mp4 = out_dir / "demo_video.mp4"
    writer = DemoVideoWriter(tmp_mp4, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for idx in range(max_frames):
            stamp_ns = zero_ns + idx * step_ns
            t = idx * STEP
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            if idx == 0:
                teams = _discover_teams_at_t0(spec, agents)
            images = read_images(api, cam_ids)
            fm = frame_metrics(spec, agents, teams=teams)

            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and fm["agents"][n]["agl_m"] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s")

            if idx == 0:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0, "teams": {k: list(v) for k, v in teams.items()}}

            if all_done_t_s is None:
                tt = fm["team_target"]
                for tid in target_ids:
                    for tm in team_ids:
                        st = tt[f"{tm}@{tid}"]
                        if st["within_occupancy"] and tid not in wp_started_t:
                            wp_started_t[tid] = t
                            wp_started_by[tid] = tm
                            wp_owner[tid] = tm
                            wp_status[tid] = "in_progress"
                        if st["steady"]:
                            if wp_hold_since[(tm, tid)] is None:
                                wp_hold_since[(tm, tid)] = t
                            if t - wp_hold_since[(tm, tid)] >= c["waypoint_hold_s"] and tid not in wp_completed_by:
                                wp_completed_by[tid] = tm
                                wp_completed_t[tid] = t
                                wp_status[tid] = "completed"
                        else:
                            wp_hold_since[(tm, tid)] = None

                if "factory_complete" not in milestones and lh_id in wp_completed_by:
                    lh_team_live = wp_completed_by[lh_id]
                    milestones["factory_complete"] = {"frame": idx, "t_s": t}

                if "factory_complete" in milestones and "reinforce_unstarted_fan" not in milestones and lh_team_live:
                    taken = sorted(
                        w for w in fan_ids
                        if wp_started_by.get(w) == lh_team_live and wp_started_t.get(w, 1e9) >= wp_completed_t[lh_id] - 1e-6
                    )
                    if taken:
                        milestones["reinforce_unstarted_fan"] = {"frame": idx, "t_s": t, "taken_target": taken[0]}

                if (
                    "reinforce_unstarted_fan" in milestones
                    and "all_towers_inspected" not in milestones
                    and all(w in wp_completed_by for w in target_ids)
                ):
                    all_done_t_s = t
                    milestones["all_towers_inspected"] = {"frame": idx, "t_s": t}

            if all_done_t_s is not None and fm["rally_steady"]:
                rally_hold_since = t if rally_hold_since is None else rally_hold_since
            else:
                rally_hold_since = None
            hold_s = (t - rally_hold_since) if rally_hold_since is not None else 0.0
            if all_done_t_s is not None and hold_s >= c["rally_hold_s"] and "factory_rally_hold" not in milestones:
                milestones["factory_rally_hold"] = {"frame": idx, "t_s": t}

            hud = render_demo_frame(
                images, spec, plan, agents, t, milestones,
                fm=fm, wp_status=wp_status, wp_owner=wp_owner, rally_hold_s=hold_s, trails_xy=trails_xy,
            )
            writer.add_bgr(hud, stamp_ns, zero_ns)

            clean_agents = {
                n: {k: v for k, v in agents[n].items() if k not in ("position_ue_cm", "yaw_deg", "active_target")}
                for n in names
            }
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp_ns, "t_s": t, "agents": clean_agents})

            if idx % 50 == 0:
                print(f"Frame {idx:4d} t={t:5.2f}s done={len(wp_completed_by)}/6 sep={fm['min_pair_m']:4.2f}m", flush=True)
            if all_done_t_s is not None and hold_s >= c["rally_hold_s"] + 0.40:
                break

            command_drones(client, spec, plan, agents, t)
            step_wait(client, STEP_TICKS)
    finally:
        writer.close()

    write_json(out_dir / "trajectory.json", {"task_id": spec["task_id"], "frames": frames})
    if tmp_mp4.stat().st_size > 25 * 1024 * 1024:
        help_text = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "full"], text=True)
        timing_options = ["-fps_mode", "passthrough"] if "-fps_mode" in help_text else ["-vsync", "0"]
        for crf in ("22", "24", "26", "28", "30", "32"):
            subprocess.run([
                "ffmpeg", "-y", "-i", str(tmp_mp4), *timing_options,
                "-c:v", "libx264", "-threads", "3", "-crf", crf, "-preset", "medium", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(final_mp4),
            ], check=True, stdout=subprocess.DEVNULL)
            if final_mp4.stat().st_size <= 25 * 1024 * 1024:
                tmp_mp4.unlink(missing_ok=True)
                break
        else:
            raise RuntimeError("MP4 exceeded 25 MB limit even at CRF 32")
    else:
        tmp_mp4.replace(final_mp4)

    metrics = evaluate(spec, frames)
    if not metrics["success"]:
        write_json(out_dir / "failed_metrics.json", metrics)
        raise RuntimeError(f"Evaluation failed: {metrics['checks']} role={metrics['team_role_resolution']}")
    return frames, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--graphics-adapter", type=int, default=4)
    parser.add_argument("--port", type=int, default=9282)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l2e_l2_14_s3"))
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--offline-verify", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_task_spec(args.spec)
    if args.offline_verify:
        frames = load_trajectory(args.output_dir / "trajectory.json")
        metrics = evaluate(spec, frames)
        verify_mp4_stream(args.output_dir / "demo_video.mp4", len(frames), (DEMO_W, DEMO_H))
        print(json.dumps({"offline_verify": True, "metrics": metrics}, ensure_ascii=False, indent=2))
        sys.exit(0 if metrics["success"] else 1)

    plan = build_reinforcement_schedule(spec)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with owned_unrealzoo_scene(
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            map_name=spec["map"],
        ) as api:
            cam_ids = setup_scene(api, spec)
            verify_primary_landmark(api,spec,cam_ids,args.output_dir)
            if spec["scene_id"] == "cargo_port":
                verify_cargo_stack_views(api, spec, cam_ids)
            frames, metrics = record_episode(api, spec, plan, cam_ids, args.output_dir)
        write_json(args.output_dir / "metrics.json", metrics)
        verify_mp4_stream(args.output_dir / "demo_video.mp4", len(frames), (DEMO_W, DEMO_H))
        print(f"L2-14 S3 PASS: frames={len(frames)}, reinforced={metrics['factory_team_reinforced_fans']}, rally={metrics['rally_hold_s']:.2f}s", flush=True)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
