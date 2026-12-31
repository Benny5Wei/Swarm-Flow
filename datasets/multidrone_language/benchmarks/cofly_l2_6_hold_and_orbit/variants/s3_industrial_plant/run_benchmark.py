"""Live UnrealZoo benchmark runner for L2-6 S3 (industrial_plant / Map_ChemicalPlant_1)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from controller import HoldAndOrbitPlanner  # noqa: E402
from evaluator import NAMES, evaluate, wrap_deg  # noqa: E402
sys.path.insert(0, str(_HERE.parents[5]))
from tools.cofly_eval.video_compose import FaststartVideoWriter


DEFAULT_UZ_ROOT = _HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_DEPS = "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
DRONE_BP_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"
DRONE_APP_IDS = {"Drone1": 0, "Drone2": 1, "Drone3": 2, "Drone4": 3}


def _ensure_uz_paths(uz_root: Path) -> None:
    for rel in ("runtime-packages", "unrealzoo-gym"):
        p = str(uz_root / rel)
        if p not in sys.path:
            sys.path.insert(0, p)


def ned_to_ue(pos_ned: list[float] | np.ndarray) -> list[float]:
    return [float(pos_ned[0]) * 100.0, float(pos_ned[1]) * 100.0, -float(pos_ned[2]) * 100.0]


def ue_to_ned(pos_ue: list[float] | np.ndarray) -> list[float]:
    return [float(pos_ue[0]) / 100.0, float(pos_ue[1]) / 100.0, -float(pos_ue[2]) / 100.0]


def check_native_tank(api, spec):
    landmark = spec["site"]["landmark"]
    raw = api.client.request(f"vget /object/{landmark['name']}/location")
    measured = ue_to_ned(list(map(float, raw.split())))
    if math.dist(measured, landmark["center_ned_m"]) > 0.5:
        raise RuntimeError(f"Native sphere is not at its surveyed position: {measured}")


def check_tank_in_first_views(api, spec, cam_ids, out):
    label = spec["site"]["landmark"]["name"]
    raw_color = api.client.request(f"vget /object/{label}/color")
    channels = dict(re.findall(r"([RGBA])\s*=\s*(\d+)", raw_color))
    if channels:
        color = [int(channels[k]) for k in "BGR"]
    else:
        color = [int(c) for c in raw_color.split()[:3]][::-1]
    for name, cam in cam_ids.items():
        rgb = api.client.request(f"vget /camera/{cam}/lit png",timeout=30)
        (out / f"first-{name}.png").write_bytes(rgb)
        api.client.request(f"vget /camera/{cam}/object_mask png",timeout=30)
        raw = api.client.request(f"vget /camera/{cam}/object_mask png", timeout=30)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        mask = np.all(image == color, axis=2)
        if np.count_nonzero(mask) < 200 or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
            (out / f"first-{name}-object-mask.png").write_bytes(raw)
            raise RuntimeError(f"{name} initial view does not frame native spherical tank {label}: {np.count_nonzero(mask)} pixels")


def _look_at_rpy_ue(cam_ue: list[float], target_ue: list[float]) -> tuple[float, float, float]:
    dx = target_ue[0] - cam_ue[0]
    dy = target_ue[1] - cam_ue[1]
    dz = target_ue[2] - cam_ue[2]
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, max(1e-6, math.hypot(dx, dy))))
    return (pitch, yaw, 0.0)


def _setup_private_runtime(runtime_dir: Path, private_dir: Path, port: int, width: int = 960, height: int = 540) -> Path:
    private_dir.mkdir(parents=True, exist_ok=False)
    os.symlink(runtime_dir / "Engine", private_dir / "Engine")
    proj_src = runtime_dir / "UnrealZoo_UE5_7"
    proj_dst = private_dir / "UnrealZoo_UE5_7"
    proj_dst.mkdir()
    for sub in ("Content", "Config", "Plugins"):
        if (proj_src / sub).exists():
            os.symlink(proj_src / sub, proj_dst / sub)
    bin_src = proj_src / "Binaries/Linux"
    bin_dst = proj_dst / "Binaries/Linux"
    bin_dst.mkdir(parents=True)
    for item in bin_src.iterdir():
        if item.name == "unrealcv.ini":
            continue
        if item.name == "UnrealZoo_UE5_7":
            shutil.copy2(item, bin_dst / item.name)
        else:
            os.symlink(item, bin_dst / item.name)
    (bin_dst / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth={width}\nHeight={height}\nFOV=90\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )
    return bin_dst / "UnrealZoo_UE5_7"


def _wait_ue_ready(log_path: Path, proc: subprocess.Popen[bytes], timeout_s: float = 120.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"UnrealZoo exited early with code {proc.returncode}")
        if log_path.is_file():
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            if "CreateFreeCamera" in txt or "LogDirectNavPointExporter" in txt:
                time.sleep(2.0)
                return
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for UnrealZoo startup log {log_path}")


def _decode_bgr(api: Any, cam_id: int) -> np.ndarray:
    raw = api.client.request(f"vget /camera/{cam_id}/lit bmp")
    if isinstance(raw, str):
        raise RuntimeError(f"Camera {cam_id} lit capture failed: {raw}")
    img = api.decoder.decode_img(raw, "bmp", False)
    if img is None:
        raise RuntimeError(f"Failed decoding BMP frame for cam {cam_id}")
    return img[:, :, :3].copy()


class DemoVideoWriter:
    """Compose 1920x1080 H.264 +faststart overview + 4 FPV thumbnails."""

    def __init__(self, out_path: Path, fps: float = 20.0) -> None:
        self._writer = FaststartVideoWriter(out_path, nominal_hz=int(fps))

    def write(self, views: list[np.ndarray], fpv_map: dict[str, np.ndarray], time_s: float, phase: str) -> None:
        canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas[:810, :1440] = cv2.resize(views[0], (1440, 810), interpolation=cv2.INTER_AREA)
        for index, image in enumerate(views[1:]):
            left = index * 480
            canvas[810:, left:left + 480] = cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (left, 810), (left + 130, 837), (20, 20, 20), -1)
            cv2.putText(canvas, f"EXTERIOR {index + 1}", (left + 8, 830),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        for idx, name in enumerate(NAMES):
            top = idx * 270
            canvas[top:top + 270, 1440:] = cv2.resize(fpv_map[name], (480, 270), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (1440, top), (1565, top + 28), (20, 20, 20), -1)
            cv2.putText(canvas, f"{name} FPV", (1448, top + 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, 775), (590, 810), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"OVERHEAD   |   {time_s:05.1f} s   |   {phase}",
            (16, 799),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        self._writer.add_bgr(canvas, round(time_s * 1e9), 0)

    def close(self) -> None:
        self._writer.close()


def _spawn_drones(api: Any, planner: HoldAndOrbitPlanner, step_ticks_fn: Any) -> tuple[dict[str, str], dict[str, int], dict[str, float]]:
    actors: dict[str, str] = {}
    cam_ids: dict[str, int] = {}
    cam_yaw_offsets: dict[str, float] = {}
    for i, name in enumerate(NAMES):
        actor = f"l26_s3_{name.lower()}"
        actors[name] = actor
        tmp_ue = [
            float(planner.start_pos[name][0]) * 100.0 - 2000.0,
            float(planner.start_pos[name][1]) * 100.0 + i * 2200.0,
            -float(planner.start_pos[name][2]) * 100.0 + 400.0,
        ]
        res = api.client.request(f"vset /objects/spawn_from_path {DRONE_BP_PATH} {actor}")
        if isinstance(res, str) and "error" in res.lower():
            raise RuntimeError(f"Spawn {actor} failed: {res}")
        api.client.request(f"vset /object/{actor}/location {tmp_ue[0]:.2f} {tmp_ue[1]:.2f} {tmp_ue[2]:.2f}")
        api.client.request(f"vset /object/{actor}/scale 0.1 0.1 0.1")
    step_ticks_fn(2)

    desired_yaw = planner.heading_deg
    for name in NAMES:
        actor = actors[name]
        st_ue = ned_to_ue(planner.start_pos[name])
        api.client.request(f"vset /object/{actor}/location {st_ue[0]:.2f} {st_ue[1]:.2f} {st_ue[2]:.2f}")
        api.set_rotation(actor, desired_yaw - 180.0)
        api.set_phy(actor, 1)
        api.set_random(actor, 0)
        api.set_interval(actor, 1000)
        nav_res = api.client.request(f"vbp {actor} nav_update_collision")
        if "-1" in str(nav_res):
            raise RuntimeError(f"nav_update_collision failed for {actor}: {nav_res}")
        api.set_move_bp(actor, [0.0, 0.0, 0.0, 0.0])
        api.set_appearance(actor, DRONE_APP_IDS[name])
    step_ticks_fn(3)

    all_cams = api.get_camera_list()
    api.cam = api.get_camera_config()
    for name in NAMES:
        actor_l = actors[name].lower()
        matches = [idx for idx, cname in enumerate(all_cams) if actor_l in str(cname).lower()]
        if not matches:
            raise RuntimeError(f"Camera for {actors[name]} not found in {all_cams}")
        cam_ids[name] = matches[0]
        api.set_cam(actors[name], loc=[0.0, 40.0, 0.0], rot=[0.0, -10.0, 90.0])
    step_ticks_fn(2)
    for name in NAMES:
        rot = api.get_cam_rotation(cam_ids[name])
        yaw_err = wrap_deg(desired_yaw - float(rot[1]))
        cam_yaw_offsets[name] = 90.0 + (yaw_err if abs(yaw_err) > 5.0 else 0.0)
        if abs(yaw_err) > 5.0:
            api.set_cam(actors[name], loc=[0.0, 40.0, 0.0], rot=[0.0, -10.0, cam_yaw_offsets[name]])
    step_ticks_fn(2)
    return actors, cam_ids, cam_yaw_offsets


def place_exterior_cameras(api, spec, step_ticks):
    target = np.asarray(spec["scene_cues"]["overview_target_ue_cm"])
    overhead = target + [-1600, 0, 5300]
    views = [overhead]
    for bearing in (0, 120, 240):
        angle = math.radians(bearing)
        views.append(target + [4700 * math.cos(angle), 4700 * math.sin(angle), 2700])
    cameras = [0]
    for _ in views[1:]:
        index = len(api.get_camera_list())
        response = api.set_new_camera()
        if len(api.get_camera_list()) != index + 1:
            raise RuntimeError(f"UnrealZoo could not spawn an independent exterior camera: {response}")
        cameras.append(index)
    for index, eye in zip(cameras, views, strict=True):
        pose = [*eye, *_look_at_rpy_ue(eye, target)]
        api.set_cam_pose(index, pose)
        api.client.request(f"vset /camera/{index}/fov 95")
    step_ticks(2)
    for index, eye in zip(cameras, views, strict=True):
        actual = api.get_cam_pose(index)
        if math.dist(actual[:3], eye) > 5.0:
            raise RuntimeError(f"Exterior camera {index} has the wrong location: {actual[:3]}")
    return cameras


def capture_flight(api, planner, actors, cam_ids, cam_yaw_offsets, exterior_ids, writer, step_ticks):
    dt = 0.1
    n_max_steps = int(round(planner.total_duration / dt)) + 1
    frames: list[dict[str, Any]] = []
    prev_pos: dict[str, np.ndarray] = {}
    cam_order = [cam_ids[n] for n in NAMES] + exterior_ids

    for step_idx in range(n_max_steps):
        t_sim = step_idx * dt
        ref = planner.sample(t_sim)

        pose_cmds = []
        for n in NAMES:
            a = actors[n]
            cid = cam_ids[n]
            pose_cmds.extend([
                f"vget /object/{a}/location",
                f"vget /object/{a}/rotation",
                f"vbp {a} get_hit",
                f"vget /camera/{cid}/location",
                f"vget /camera/{cid}/rotation",
            ])
        pose_res = api.client.request(pose_cmds)

        move_cmds = []
        step_agents: dict[str, Any] = {}
        for idx, name in enumerate(NAMES):
            actor = actors[name]
            base = 5 * idx
            p_ue = [float(x) for x in str(pose_res[base]).split()]
            r_obj = [float(x) for x in str(pose_res[base + 1]).split()]
            hit_str = pose_res[base + 2]
            cam_loc_ue = [float(x) for x in str(pose_res[base + 3]).split()]
            cam_rot_ue = [float(x) for x in str(pose_res[base + 4]).split()]

            p_ned = np.asarray(ue_to_ned(p_ue), dtype=float)
            vel_ned = (p_ned - prev_pos[name]) / dt if name in prev_pos else np.zeros(3, dtype=float)
            prev_pos[name] = p_ned

            actor_yaw_deg = float(r_obj[1]) if len(r_obj) >= 2 else planner.heading_deg
            cam_yaw_deg = float(cam_rot_ue[1]) if len(cam_rot_ue) >= 2 else actor_yaw_deg
            err_ned = ref[name]["pos_ned_m"] - p_ned
            v_cmd_ned = ref[name]["vel_ned_mps"] + 1.6 * err_ned + 0.30 * (ref[name]["vel_ned_mps"] - vel_ned)
            move_yaw_rad = math.radians(actor_yaw_deg)
            cf, sf = math.cos(move_yaw_rad), math.sin(move_yaw_rad)
            v_fwd = float(v_cmd_ned[0] * cf + v_cmd_ned[1] * sf)
            v_right = float(-v_cmd_ned[0] * sf + v_cmd_ned[1] * cf)
            v_up = float(-v_cmd_ned[2])

            vmax_xy, vmax_z = 8.0, 6.0
            yaw_err = wrap_deg(ref[name]["yaw_deg"] - cam_yaw_deg)
            move_cmds.append(
                api.set_move_bp(
                    actor,
                    [
                        float(np.clip(v_fwd / vmax_xy, -1.0, 1.0)),
                        float(np.clip(v_right / vmax_xy, -1.0, 1.0)),
                        float(np.clip(v_up / vmax_z, -1.0, 1.0)),
                        float(np.clip(yaw_err / 45.0, -0.5, 0.5)),
                    ],
                    return_cmd=True,
                )
            )
            move_cmds.append(
                api.set_cam(
                    actor,
                    loc=[0.0, 40.0, 0.0],
                    rot=[0.0, float(ref[name]["cam_pitch_deg"]), cam_yaw_offsets[name]],
                    return_cmd=True,
                )
            )
            step_agents[name] = {
                "pos_ned_m": [round(float(x), 4) for x in p_ned],
                "vel_ned_mps": [round(float(x), 4) for x in vel_ned],
                "yaw_deg": round(wrap_deg(actor_yaw_deg), 2),
                "cam_pos_ned_m": [round(float(x), 4) for x in ue_to_ned(cam_loc_ue)],
                "cam_rot_deg": [round(float(cam_rot_ue[0]), 2), round(float(cam_rot_ue[1]), 2), round(float(cam_rot_ue[2]), 2)],
                "hit": ("1" in str(hit_str)),
            }

        api.client.request(move_cmds)
        img_raws = api.client.request([f"vget /camera/{cid}/lit bmp" for cid in cam_order])
        fpv_map = {
            name: api.decoder.decode_img(img_raws[i], "bmp", False)[:, :, :3].copy()
            for i, name in enumerate(NAMES)
        }
        exterior = [api.decoder.decode_img(raw, "bmp", False)[:, :, :3].copy()
                    for raw in img_raws[len(NAMES):]]
        if step_idx == 0:
            samples = [image[::8, ::8].astype(np.float32) for image in exterior]
            if min(float(np.mean(np.abs(a - b))) for i, a in enumerate(samples) for b in samples[i + 1:]) < 4.0:
                raise RuntimeError("Exterior cameras returned duplicate images")
        if t_sim < planner.deploy_end:
            phase = "DEPLOY"
        elif t_sim < planner.inspection_start:
            phase = "FIRST ARC"
        elif t_sim < planner.inspection_end:
            phase = "INSPECTION HOLD"
        elif t_sim < planner.orbit_end:
            phase = "RESUME ORBIT"
        else:
            phase = "REJOIN AND HOVER"
        writer.write(exterior, fpv_map, t_sim, phase)
        frames.append({"frame": step_idx, "time_s": round(t_sim, 4), "agents": step_agents})
        if step_idx % 40 == 0:
            print(f"Frame {step_idx:3d} t={t_sim:5.2f}s", flush=True)

        step_ticks(6)

    for name in NAMES:
        api.set_move_bp(actors[name], [0.0, 0.0, 0.0, 0.0])

    return frames


def run_recording(
    output_dir: Path,
    uz_root: Path = DEFAULT_UZ_ROOT,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    port: int = 9255,
    gpu_id: int = 4,
    dry_run: bool = False,
    work_dir: Path | None = None,
    keep_work: bool = False,
    spec_path: Path = _HERE / "task_spec.json",
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    planner = HoldAndOrbitPlanner(spec)

    if dry_run:
        traj = planner.build_synthetic_trajectory(hz=float(spec["parameters"]["record_hz"]))
        metrics = evaluate(traj, spec)
        (output_dir / "trajectory.json").write_text(json.dumps(traj, indent=2) + "\n", encoding="utf-8")
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return metrics

    _ensure_uz_paths(uz_root)
    from gym_unrealcv.envs.agent.character import Character_API

    class _FastCharacterAPI(Character_API):
        def init_map(self) -> None:
            self.cam = self.get_camera_config()

    temp_root = Path(tempfile.mkdtemp(prefix="cofly-l26-s3-")) if work_dir is None else None
    private_dir = temp_root / "runtime" if temp_root is not None else work_dir.resolve()
    bin_path = _setup_private_runtime(runtime_dir, private_dir, port=port, width=960, height=540)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{VULKAN_DEPS}:{env.get('LD_LIBRARY_PATH', '')}"

    print(f"Launching UnrealZoo {spec['map']} on port={port}, gpu={gpu_id}", flush=True)
    proc = subprocess.Popen(
        [
            str(bin_path),
            "UnrealZoo_UE5_7",
            spec["map"],
            "-RenderOffScreen",
            f"-graphicsadapter={gpu_id}",
            "-ResX=1280",
            "-ResY=720",
            "-nosplash",
            "-nosound",
            "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0",
            "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=60.0",
            f"-abslog={private_dir / 'ue_engine.log'}",
        ],
        stdout=(private_dir / "ue.log").open("wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    api = None
    writer = None
    try:
        _wait_ue_ready(private_dir / "ue_engine.log", proc, timeout_s=120.0)
        print(f"UE log ready; connecting FastCharacterAPI on port {port}...", flush=True)
        api = _FastCharacterAPI(port=port, ip="127.0.0.1", resolution=(960, 540))
        api.config_ue(resolution=(960, 540), quality=2, disable_all_screen_messages=True, Lumen=False)
        api.client.request("vset /action/game/pause")
        check_native_tank(api, spec)
        print("FastCharacterAPI connected; spawning drones...", flush=True)

        def step_ticks(n: int = 1) -> None:
            reply = api.client.request(f"vset /action/game/step_ticks {n}")
            if "error" in str(reply).lower():
                raise RuntimeError(f"UnrealZoo rejected fixed ticks: {reply}")
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if str(api.client.request("vget /action/game/is_paused")).strip().lower() == "true":
                    return
                time.sleep(0.003)
            raise TimeoutError("UnrealZoo fixed ticks did not resume pause")

        actors, cam_ids, cam_yaw_offsets = _spawn_drones(api, planner, step_ticks)
        for cam in cam_ids.values():
            api.client.request(f"vset /camera/{cam}/fov {spec['parameters']['fov_h_deg']}")
        step_ticks(2)
        check_tank_in_first_views(api,spec,cam_ids,output_dir)

        exterior_ids = place_exterior_cameras(api, spec, step_ticks)
        writer = DemoVideoWriter(output_dir / "demo_video.mp4", fps=10.0)
        frames = capture_flight(api, planner, actors, cam_ids, cam_yaw_offsets, exterior_ids, writer, step_ticks)

        w = writer
        writer = None
        w.close()
        traj = {"variant_id": spec["variant_id"], "frames": frames}
        (output_dir / "trajectory.json").write_text(json.dumps(traj, indent=2) + "\n", encoding="utf-8")
        metrics = evaluate(traj, spec)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (output_dir / "task_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return metrics
    finally:
        if writer is not None:
            writer.close()
        if api is not None:
            try:
                api.client.disconnect()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait()
        if not keep_work:
            shutil.rmtree(temp_root or private_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run L2-6 S3 industrial_plant benchmark.")
    parser.add_argument("--output-dir", type=Path, default=_HERE)
    parser.add_argument("--uz-root", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-port", type=int, default=9255)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--spec", type=Path, default=_HERE / "task_spec.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    metrics = run_recording(
        output_dir=args.output_dir,
        uz_root=args.uz_root,
        runtime_dir=args.runtime_dir,
        port=args.uz_port,
        gpu_id=args.gpu,
        dry_run=args.dry_run,
        work_dir=args.work_dir,
        keep_work=args.keep_work,
        spec_path=args.spec,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
