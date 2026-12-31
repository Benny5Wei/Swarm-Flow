"""Live UnrealZoo benchmark runner for L2-4 S3 (snow_village / PostSoviet_Village)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import tempfile
from typing import Any

import cv2
import numpy as np


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from controller import SplitBypassPlanner, TOTAL_DURATION_S  # noqa: E402
from evaluator import NAMES, default_task_spec, evaluate  # noqa: E402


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


def _wrap_deg(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def _look_at_rpy_ue(cam_ue: list[float], target_ue: list[float]) -> tuple[float, float, float]:
    dx = target_ue[0] - cam_ue[0]
    dy = target_ue[1] - cam_ue[1]
    dz = target_ue[2] - cam_ue[2]
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, max(1e-6, math.hypot(dx, dy))))
    return (pitch, yaw, 0.0)


def _setup_private_runtime(runtime_dir: Path, private_dir: Path, port: int, width: int = 960, height: int = 540) -> Path:
    private_dir.mkdir(parents=True, exist_ok=True)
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

    def __init__(self, out_path: Path, fps: float = 20.0, prompt_zh: str = "") -> None:
        self.out_path = Path(out_path)
        self.raw_path = self.out_path.with_suffix(".raw.mp4")
        self.fps = float(fps)
        self.prompt_zh = prompt_zh
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.raw_path), fourcc, self.fps, (1920, 1080))
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open OpenCV VideoWriter for {self.raw_path}")

    def write(
        self,
        overview_bgr: np.ndarray,
        fpv_map: dict[str, np.ndarray],
        time_s: float,
        total_s: float,
    ) -> None:
        canvas = cv2.resize(overview_bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
        tw, th = 320, 180
        gap = 12
        y0 = 1080 - th - 16
        x_start = 1920 - len(NAMES) * (tw + gap) - 8
        for idx, name in enumerate(NAMES):
            thumb = cv2.resize(fpv_map[name], (tw, th), interpolation=cv2.INTER_AREA)
            x0 = x_start + idx * (tw + gap)
            canvas[y0:y0 + th, x0:x0 + tw] = thumb
            cv2.rectangle(canvas, (x0, y0), (x0 + tw, y0 + th), (235, 235, 235), 2)
            cv2.putText(canvas, name, (x0 + 8, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        pct = min(1.0, max(0.0, time_s / max(1e-3, total_s)))
        cv2.rectangle(canvas, (20, 20), (360, 56), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"L2-4 S3 Snow Village  t={time_s:4.1f}s / {total_s:4.1f}s",
            (30, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (20, 62), (20 + int(340 * pct), 68), (80, 220, 120), -1)
        self._writer.write(canvas)

    def close(self) -> None:
        if not self._writer.isOpened():
            return
        self._writer.release()
        cmd = [
            "ffmpeg", "-y",
            "-i", str(self.raw_path),
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-vsync", "0", "-threads", "2",
            str(self.out_path),
        ]
        subprocess.run(cmd, check=True)
        self.raw_path.unlink(missing_ok=True)


def _spawn_drones(api: Any, planner: SplitBypassPlanner, step_ticks_fn: Any) -> tuple[dict[str, str], dict[str, int]]:
    actors: dict[str, str] = {}
    cam_ids: dict[str, int] = {}
    for i, name in enumerate(NAMES):
        actor = f"l24_s3_{name.lower()}"
        actors[name] = actor
        tmp_ue = [
            float(planner.start_pos[name][0]) * 100.0 + i * 2200.0,
            float(planner.start_pos[name][1]) * 100.0 - 2500.0,
            -float(planner.start_pos[name][2]) * 100.0 + 400.0,
        ]
        res = api.client.request(f"vset /objects/spawn_from_path {DRONE_BP_PATH} {actor}")
        if isinstance(res, str) and "error" in res.lower():
            raise RuntimeError(f"Spawn {actor} failed: {res}")
        api.client.request(f"vset /object/{actor}/location {tmp_ue[0]:.2f} {tmp_ue[1]:.2f} {tmp_ue[2]:.2f}")
        api.client.request(f"vset /object/{actor}/scale 0.1 0.1 0.1")
    step_ticks_fn(2)

    desired_yaw = planner.heading_deg
    for i, name in enumerate(NAMES):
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

    pitch = planner.spec["camera_mount"]["pitch_deg"]
    hfov = planner.spec["camera_mount"]["hfov_deg"]
    all_cams = api.get_camera_list()
    api.cam = api.get_camera_config()
    for name in NAMES:
        actor_l = actors[name].lower()
        matches = [idx for idx, cname in enumerate(all_cams) if actor_l in str(cname).lower()]
        if not matches:
            raise RuntimeError(f"Camera for {actors[name]} not found in {all_cams}")
        cam_ids[name] = matches[0]
        api.set_cam(actors[name], loc=[0.0, 40.0, 0.0], rot=[0.0, pitch, 90.0])
        api.client.request(f"vset /camera/{cam_ids[name]}/fov {hfov}")
    step_ticks_fn(2)
    for name in NAMES:
        cid = cam_ids[name]
        rot = api.get_cam_rotation(cid)
        yaw_err = _wrap_deg(desired_yaw - float(rot[1]))
        if abs(yaw_err) > 5.0:
            api.set_cam(actors[name], loc=[0.0, 40.0, 0.0], rot=[0.0, pitch, 90.0 + yaw_err])
    step_ticks_fn(2)
    return actors, cam_ids


def run_recording(
    output_dir: Path,
    uz_root: Path = DEFAULT_UZ_ROOT,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    port: int = 9252,
    gpu_id: int = 4,
    dry_run: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = default_task_spec()
    planner = SplitBypassPlanner(spec)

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

    private_dir = Path(tempfile.mkdtemp(prefix=f"uz_l24_s3_{port}_"))
    bin_path = _setup_private_runtime(runtime_dir, private_dir, port=port, width=960, height=540)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{VULKAN_DEPS}:{env.get('LD_LIBRARY_PATH', '')}"

    log_path = private_dir / "ue.log"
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
        stdout=log_path.open("wb"),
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
        print("FastCharacterAPI connected; spawning drones...", flush=True)

        api.client.request("vset /action/game/pause")

        def step_ticks(n: int = 1) -> None:
            response = api.client.request(f"vset /action/game/step_ticks {n}")
            if "error" in str(response).lower():
                raise RuntimeError(f"UnrealZoo step failed: {response}")
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if str(api.client.request("vget /action/game/is_paused")).strip().lower() == "true":
                    return
                time.sleep(0.003)
            raise TimeoutError("UnrealZoo did not pause after requested ticks")

        ov_ue = spec["scene_cues"]["overview_cam_ue_cm"]
        tgt_ue = spec["scene_cues"]["overview_target_ue_cm"]
        ov_pitch, ov_yaw, ov_roll = _look_at_rpy_ue(ov_ue, tgt_ue)
        api.set_cam_pose(0, [ov_ue[0], ov_ue[1], ov_ue[2], ov_pitch, ov_yaw, ov_roll])

        barn = spec["site"]["landmark"]["name"]
        if barn not in str(api.client.request("vget /objects")).split():
            raise RuntimeError(f"Native barn actor not found: {barn}")
        actors, cam_ids = _spawn_drones(api, planner, step_ticks)
        dt = 0.10
        fps = 10.0
        writer = DemoVideoWriter(output_dir / "demo_video.mp4", fps=fps, prompt_zh=spec["prompt_zh"])

        n_steps = int(round(TOTAL_DURATION_S / dt)) + 1
        frames: list[dict[str, Any]] = []
        prev_pos: dict[str, np.ndarray] = {}
        cam_order = [0] + [cam_ids[n] for n in NAMES]

        for step_idx in range(n_steps):
            t_sim = step_idx * dt
            ref = planner.sample(min(TOTAL_DURATION_S, t_sim))

            # Batch query locations, rotations, and hit flags in one RPC.
            pose_cmds = []
            for n in NAMES:
                a = actors[n]
                pose_cmds.extend([f"vget /object/{a}/location", f"vget /object/{a}/rotation", f"vbp {a} get_hit"])
            pose_res = api.client.request(pose_cmds)

            move_cmds = []
            step_agents: dict[str, Any] = {}
            for idx, name in enumerate(NAMES):
                actor = actors[name]
                loc_str, rot_str, hit_str = pose_res[3 * idx], pose_res[3 * idx + 1], pose_res[3 * idx + 2]
                p_ue = [float(x) for x in str(loc_str).split()]
                r_obj = [float(x) for x in str(rot_str).split()]
                p_ned = np.asarray(ue_to_ned(p_ue), dtype=float)
                vel_ned = (p_ned - prev_pos[name]) / dt if name in prev_pos else np.zeros(3, dtype=float)
                prev_pos[name] = p_ned

                actor_yaw_deg = float(r_obj[1]) if len(r_obj) >= 2 else planner.heading_deg
                err_ned = ref[name]["pos_ned_m"] - p_ned
                v_cmd_ned = ref[name]["vel_ned_mps"] + 1.4 * err_ned + 0.25 * (ref[name]["vel_ned_mps"] - vel_ned)
                move_yaw_rad = math.radians(actor_yaw_deg)
                cf, sf = math.cos(move_yaw_rad), math.sin(move_yaw_rad)
                v_fwd = float(v_cmd_ned[0] * cf + v_cmd_ned[1] * sf)
                v_right = float(-v_cmd_ned[0] * sf + v_cmd_ned[1] * cf)
                v_up = float(-v_cmd_ned[2])

                vmax_xy, vmax_z = 8.0, 5.0
                yaw_err = _wrap_deg(ref[name]["yaw_deg"] - actor_yaw_deg)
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
                step_agents[name] = {
                    "pos_ned_m": [round(float(x), 4) for x in p_ned],
                    "vel_ned_mps": [round(float(x), 4) for x in vel_ned],
                    "yaw_deg": round(_wrap_deg(actor_yaw_deg), 2),
                    "hit": bool(int(json.loads(hit_str)["Hit"])),
                }

            api.client.request(move_cmds)
            img_raws = api.client.request([f"vget /camera/{cid}/lit bmp" for cid in cam_order])
            ov_bgr = api.decoder.decode_img(img_raws[0], "bmp", False)[:, :, :3].copy()
            fpv_map = {
                name: api.decoder.decode_img(img_raws[1 + i], "bmp", False)[:, :, :3].copy()
                for i, name in enumerate(NAMES)
            }
            if not frames:
                cv2.imwrite(str(output_dir / "first_overview.png"), ov_bgr)
                for name, image in fpv_map.items():
                    cv2.imwrite(str(output_dir / f"first_{name}.png"), image)
                (output_dir / "scene.json").write_text(json.dumps({
                    "map": spec["map"], "native_barn": spec["site"]["landmark"],
                }, ensure_ascii=False, indent=2))
            writer.write(ov_bgr, fpv_map, t_sim, TOTAL_DURATION_S)
            frames.append({"frame": step_idx, "time_s": round(t_sim, 4), "agents": step_agents})
            if step_idx % 40 == 0 or step_idx == n_steps - 1:
                ys = [step_agents[n]["pos_ned_m"][1] for n in NAMES]
                print(f"Frame {step_idx:3d} t={t_sim:5.2f}s Y=[{min(ys):.2f},{max(ys):.2f}]", flush=True)

            if step_idx + 1 < n_steps:
                step_ticks(6)

        for name in NAMES:
            api.set_move_bp(actors[name], [0.0, 0.0, 0.0, 0.0])

        traj = {"variant_id": spec["variant_id"], "frames": frames}
        (output_dir / "trajectory.json").write_text(json.dumps(traj, indent=2) + "\n", encoding="utf-8")
        metrics = evaluate(traj, spec)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return metrics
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
            except Exception:
                proc.kill()
                proc.wait()
        shutil.rmtree(private_dir, ignore_errors=True)
        if writer is not None:
            writer.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run L2-4 S3 snow_village benchmark.")
    parser.add_argument("--output-dir", type=Path, default=_HERE)
    parser.add_argument("--uz-root", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-port", type=int, default=9252)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    metrics = run_recording(
        output_dir=args.output_dir,
        uz_root=args.uz_root,
        runtime_dir=args.runtime_dir,
        port=args.uz_port,
        gpu_id=args.gpu,
        dry_run=args.dry_run,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
