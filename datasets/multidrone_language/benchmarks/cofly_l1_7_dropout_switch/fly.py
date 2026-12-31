"""Launch an isolated UnrealZoo UE 5.7 Pyramid instance and record one CoFly-S L1-7 episode."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from flight import capture
from task import TASK_ID, make_task

DEFAULT_UZ_ROOT = Path(__file__).resolve().parents[4] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_UNREALCV_PKG = DEFAULT_UZ_ROOT / "runtime-packages"
MANDATORY_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)
DATA = Path(__file__).resolve().parents[2]


def _wait_port_free(port, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        sock = socket.socket()
        try:
            sock.bind(("127.0.0.1", port))
            return
        except OSError:
            time.sleep(0.5)
        finally:
            sock.close()
    raise TimeoutError(f"Port {port} remained busy after {timeout_s}s")


def _wait_unrealzoo_ready(proc, log_path, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="ignore")[-2000:] if log_path.is_file() else ""
            raise RuntimeError(f"UnrealZoo exited early ({proc.returncode}):\n{tail}")
        if log_path.is_file():
            txt = log_path.read_text(errors="ignore")
            m = re.search(r"Start listening on (\d+)", txt)
            if m and "Sampling complete" in txt:
                return int(m.group(1))
        time.sleep(0.3)
    raise TimeoutError(f"UnrealZoo Pyramid did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    work_dir=Path("/tmp/uz_l1_7"),
    port=9117,
    graphics_adapter=6,
    startup_timeout=180.0,
    keep_work=False,
):
    app = "UnrealZoo_UE5_7"
    bin_rel = Path(app, "Binaries/Linux")
    runtime_dir = Path(runtime_dir).resolve()
    work_dir = Path(work_dir).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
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
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=82\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    _wait_port_free(port)
    env = os.environ.copy()
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{MANDATORY_VULKAN_DEPS}:{ld_prev}" if ld_prev else MANDATORY_VULKAN_DEPS

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        "Pyramid",
        "-RenderOffScreen",
        "-nosplash",
        "-nosound",
        "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0,g.TimeoutForBlockOnRenderFence 300000",
        f"-abslog={log_path}",
    ]
    if graphics_adapter is not None:
        cmd.append(f"-graphicsadapter={graphics_adapter}")

    print(f"Launching UnrealZoo Pyramid on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    if str(DEFAULT_UNREALCV_PKG) not in sys.path and DEFAULT_UNREALCV_PKG.is_dir():
        sys.path.insert(0, str(DEFAULT_UNREALCV_PKG))
    import unrealcv

    client = None
    try:
        actual_port = _wait_unrealzoo_ready(proc, log_path, startup_timeout)
        time.sleep(1.0)
        client = unrealcv.Client(("127.0.0.1", actual_port))
        client.connect()
        if not client.isconnected():
            raise RuntimeError(f"Failed to connect UnrealCV client on port {actual_port}")
        yield client
    finally:
        if client is not None:
            try:
                client.disconnect()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if not keep_work and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="Output episode directory")
    parser.add_argument("--graphics-adapter", type=int, default=6)
    parser.add_argument("--port", type=int, default=9117)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l1_7"))
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    now = datetime.now()
    date_dir = DATA / "runs" / now.date().isoformat()
    out = (args.output or (date_dir / f"cofly_l1_7_dropout_switch_{now.strftime('%H%M%S_%f')}")).resolve()
    if out.exists():
        parser.error(f"Run already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    task = make_task()
    with tempfile.TemporaryDirectory(prefix=".l1_7_work-", dir=out.parent) as tmp:
        work = Path(tmp)
        with owned_unrealzoo(
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
            keep_work=args.keep_work,
        ) as client:
            ep = capture(client, task, work)
        shutil.move(str(ep), str(out))

    from verify import verify_recording
    verify_recording(out, out / "start_finish.jpg", require_demo=True)
    print(f"{TASK_ID} published and verified: {out}", flush=True)


if __name__ == "__main__":
    main()
