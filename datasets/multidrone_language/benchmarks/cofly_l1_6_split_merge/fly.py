"""Launch an isolated UnrealZoo UE 5.7 Stadium session and record one CoFly-S L1-6 split-merge episode."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from task import DATA, MAP_ASSET, TASK_ID, make_task, write_json

DEFAULT_PACKAGES = DATA.parents[1] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME = DEFAULT_PACKAGES / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)


def _wait_port_free(port, timeout_s=65.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        sock = socket.socket()
        try:
            sock.bind(("127.0.0.1", port))
            return
        except OSError:
            time.sleep(1.0)
        finally:
            sock.close()
    raise TimeoutError(f"Port {port} remained busy after {timeout_s}s")


@contextmanager
def owned_unrealzoo_stadium(
    work,
    *,
    runtime=DEFAULT_RUNTIME,
    port=9116,
    graphics_adapter=5,
    startup_timeout=180.0,
):
    """Create private /tmp/uz_l1_6/ symlinks + binary copy, launch UE 5.7 Stadium, and connect Character_API."""
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    bin_rel = Path("UnrealZoo_UE5_7/Binaries/Linux")
    (work / bin_rel).mkdir(parents=True)
    for rel in (
        Path("Engine"),
        Path("UnrealZoo_UE5_7/Content"),
        Path("UnrealZoo_UE5_7/Plugins"),
        bin_rel / "libmujoco.so.3.9.0",
        bin_rel / "mujoco_plugin",
    ):
        (work / rel).symlink_to(runtime / rel)

    executable = work / bin_rel / "UnrealZoo_UE5_7"
    shutil.copyfile(runtime / bin_rel / "UnrealZoo_UE5_7", executable)
    executable.chmod(0o700)

    (executable.parent / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=82\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    _wait_port_free(port)
    log_path = work / "ue.log"
    env = os.environ.copy()
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{ld_prev}" if ld_prev else DEFAULT_VULKAN_DEPS

    cmd = [
        str(executable),
        "UnrealZoo_UE5_7",
        "Stadium",
        "-RenderOffScreen",
        f"-graphicsadapter={graphics_adapter}",
        "-ResX=1280",
        "-ResY=720",
        "-nosplash",
        "-nosound",
        "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=30.0",
        f"-abslog={log_path}",
    ]
    print(f"Launching UnrealZoo Stadium on port={port} gpu={graphics_adapter} work={work}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(work), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    api = None
    try:
        deadline = time.monotonic() + startup_timeout
        port_msg = f"Start listening on {port}"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"UnrealZoo exited early with {proc.returncode}. See {log_path}")
            if log_path.is_file():
                txt = log_path.read_text(encoding="utf-8", errors="ignore")
                if port_msg in txt and "Sampling complete" in txt:
                    break
            time.sleep(0.3)
        else:
            raise TimeoutError(f"UnrealZoo Stadium startup timed out after {startup_timeout}s")

        time.sleep(0.5)
        for pkg in (DEFAULT_PACKAGES / "runtime-packages", DEFAULT_PACKAGES / "unrealzoo-gym"):
            if pkg.is_dir() and str(pkg) not in sys.path:
                sys.path.insert(0, str(pkg))
        from gym_unrealcv.envs.agent.character import Character_API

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
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Output run directory (default: dated dataset runs)")
    parser.add_argument("--uz-work", type=Path, default=Path("/tmp/uz_l1_6"), help="Private UnrealZoo working dir")
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME, help="UnrealZoo_UE5_7_Linux_v3.1.5 path")
    parser.add_argument("--port", type=int, default=9116, help="UnrealCV TCP port")
    parser.add_argument("--graphics-adapter", type=int, default=5, help="GPU adapter index")
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true", help="Keep /tmp/uz_l1_6 after completion")
    args = parser.parse_args()

    now = datetime.now()
    output = args.output or DATA / "runs" / now.date().isoformat() / now.strftime("cofly_l1_6_split_merge_%H%M%S_%f")
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    task = make_task()
    from flight import capture_unrealzoo
    from verify import verify_recording

    with owned_unrealzoo_stadium(
        args.uz_work,
        runtime=args.runtime,
        port=args.port,
        graphics_adapter=args.graphics_adapter,
        startup_timeout=args.startup_timeout,
    ) as api:
        probe = capture_unrealzoo(api, task, args.uz_work)
        write_json(
            args.uz_work / "episode" / "scene.json",
            {
                "site_id": task["site"]["site_id"],
                "map": MAP_ASSET,
                "scene_id": "stadium",
                "backend": "unrealzoo_ue5_7",
                "coordinate_frame": "UE world cm (+Z up) converted to NED m (+Z down)",
                "track_corridor_local_m": task["track_corridor"],
                "capture_info": probe,
            },
        )

    ep = args.uz_work / "episode"
    verify_recording(ep, ep / "start_finish.jpg", require_demo=True)

    with tempfile.TemporaryDirectory(prefix=".l1-6-", dir=output.parent) as staging:
        ready = Path(staging) / "episode"
        shutil.copytree(ep, ready)
        ready.rename(output)

    if not args.keep_work and args.uz_work.exists():
        shutil.rmtree(args.uz_work)
    print(f"Published {output}", flush=True)


if __name__ == "__main__":
    main()
