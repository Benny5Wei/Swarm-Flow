#!/usr/bin/env python3
"""Scan the seven LHF maps with the official generator and guard disk space."""

import argparse
import faulthandler
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "local/data/FLIGHT"
ENV = DATA / "FLIGHT_env"
VALIDATION = DATA / "validation"
TRACK = ENV / "settings/Track"
GIB = 1024**3
SCENES = {
    "Greek_Island": ("UE4", 17),
    "Venice": ("UE4", 45),
    "SuburbNeighborhood_Day": ("UE4", 25),
    "ModularNeighborhood": ("UE4", 39),
    "Tokyo": ("UE5", 28),
    "MiddleEast": ("UE5", 26),
    "AsianMedivalCity": ("UE5", 20),
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def disk_guard():
    free = shutil.disk_usage(DATA).free
    # Stop two GiB above the user's conservative 100 GiB floor.
    if free < 102 * GIB:
        raise RuntimeError(f"Disk guard: {free / GIB:.2f} GiB free, require 102 GiB")
    return free


def stop_group(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def worker(scene):
    """Use upstream actor scanning, with a bounded Linux launcher and RGB check."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (GIB, GIB))
    faulthandler.dump_traceback_later(90, repeat=False)
    socket.setdefaulttimeout(30)
    sys.path.insert(0, str(ROOT / "local/third_party/FLIGHT/FLIGHT_eval"))
    import generate_env_config_batch as upstream
    from PIL import Image

    engine, _ = SCENES[scene]
    manifest = json.loads((ENV / "bundle-manifest.json").read_text())
    binary = ENV / manifest["executables"][engine]
    work = VALIDATION / scene
    work.mkdir(parents=True, exist_ok=True)
    launchers = []
    apis = []

    class Launcher(upstream.RunUnreal):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.process = None
            self.ini = Path(self.path2unrealcv)
            self.original_ini = self.ini.read_bytes() if self.ini.exists() else None
            launchers.append(self)

        def start(self, *args, **kwargs):
            disk_guard()
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            self.ini.write_text(
                f"[UnrealCV.Core]\nPort={port}\nWidth=640\nHeight=480\n"
                "EnableInput=false\nEnableRightEye=false\n"
            )
            self.log = (work / "engine.log").open("w")
            command = [str(binary), scene, "-RenderOffScreen", "-nosound",
                       "-unattended", "-NoCrashDialog", "-ResX=640", "-ResY=480",
                       f"-userdir={work / 'runtime'}", "-stdout", "-FullStdOutLogOutput"]
            # Inherit the worker's process group so the disk guard stops all children.
            self.process = subprocess.Popen(command, stdout=self.log, stderr=self.log)
            self.ue_pid = self.process.pid
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                disk_guard()
                if self.process.poll() is not None:
                    raise RuntimeError(f"Engine exited {self.process.returncode}; see {scene}/engine.log")
                # An early TCP probe can stall older UnrealCV servers before map load.
                # Read the launch log instead, leaving the first connection to the SDK.
                if "Start listening" in (work / "engine.log").read_text(errors="replace"):
                    time.sleep(12)
                    return "127.0.0.1", port
                time.sleep(1)
            raise TimeoutError("UnrealCV server did not become ready in 240 seconds")

        def close(self):
            # Keep the engine alive through the post-generation image check.
            pass

        def cleanup(self):
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if hasattr(self, "log"):
                self.log.close()
            if self.original_ini is not None:
                self.ini.write_bytes(self.original_ini)
            else:
                self.ini.unlink(missing_ok=True)

    class API(upstream.UnrealCv_API):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # These shipped servers switch to UDS after the first TCP disconnect.
            # Keep that first connection through the RGB validation.
            self.real_disconnect = self.client.disconnect
            self.client.disconnect = lambda: None
            apis.append(self)

        def set_map(self, name, return_cmd=False):
            current = self.client.request("vget /level/name")
            if not return_cmd and str(current).rsplit("/", 1)[-1].lower() == name.lower():
                return
            return super().set_map(name, return_cmd)

    upstream.RunUnreal = Launcher
    upstream.UnrealCv_API = API
    args = SimpleNamespace(use_docker=False, resolution="640x480", display=None,
                           use_opengl=False, offscreen=True, nullrhi=False,
                           gpu_id=0, target_dir=str(work / "raw"))
    try:
        (work / "raw" / f"{scene}.json").unlink(missing_ok=True)
        upstream.process_batch(str(binary), [scene], engine == "UE4", args)
        raw = work / "raw" / f"{scene}.json"
        config = json.loads(raw.read_text())
        drone = config["agents"].get("drone")
        if not drone or not drone["name"]:
            raise RuntimeError("Official scan found no drone actors")
        api = apis[-1]
        api.client.connect()
        current = api.client.request("vget /level/name")
        if str(current).rsplit("/", 1)[-1].lower() != scene.lower():
            raise RuntimeError(f"Unexpected loaded map: {current}")
        camera = drone["cam_id"][0]
        # UnrealCV's PNG decoder returns BGR; store standard RGB evidence images.
        rgb = api.get_image(camera, "lit", "png")[:, :, ::-1]
        if rgb.shape[:2] != (480, 640):
            raise RuntimeError(f"Unexpected RGB shape {rgb.shape}")
        if float(rgb.std()) < 1:
            raise RuntimeError("Rendered image is blank or nearly constant")
        Image.fromarray(rgb[:, :, :3]).save(work / "drone-rgb.png")
        config["env_bin"] = manifest["executables"][engine]
        # The bundle ships Linux binaries only; do not pretend they run on Windows/macOS.
        config["env_bin_win"] = None
        config["env_bin_mac"] = None
        write_json(TRACK / f"{scene}.json", config)
        # Retain raw scan values but remove the machine-specific binary path.
        raw_data = json.loads(raw.read_text())
        for key in ("env_bin", "env_bin_win", "env_bin_mac"):
            raw_data[key] = manifest["executables"][engine]
        write_json(raw, raw_data)
        report = {
            "scene": scene, "engine": engine, "status": "passed",
            "map_observed": current, "object_count": config["obj_num"],
            "drone_names": drone["name"], "drone_camera_ids": drone["cam_id"],
            "rgb_shape": list(rgb.shape), "rgb_std": float(rgb.std()),
            "image_color_space": "RGB",
            "image": f"validation/{scene}/drone-rgb.png",
            "config": f"FLIGHT_env/settings/Track/{scene}.json",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": hashlib.sha256((TRACK / f"{scene}.json").read_bytes()).hexdigest(),
        }
        write_json(work / "result.json", report)
        print(json.dumps(report), flush=True)
    finally:
        faulthandler.cancel_dump_traceback_later()
        for api in apis:
            api.real_disconnect()
        for launcher in launchers:
            launcher.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=SCENES)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    subprocess.run([sys.executable, str(Path(__file__).with_name("check_scene_generation.py"))],
                   check=True)
    minimum_free = disk_guard()
    previous_status = DATA / "scene-generation-status.json"
    if previous_status.exists():
        previous = json.loads(previous_status.read_text())
        minimum_free = min(minimum_free, previous.get("minimum_observed_disk_free_gib", minimum_free / GIB) * GIB)
    results = []
    for scene in args.scenes:
        work = VALIDATION / scene
        work.mkdir(parents=True, exist_ok=True)
        result_path = work / "result.json"
        if result_path.exists() and (TRACK / f"{scene}.json").exists():
            result = json.loads(result_path.read_text())
            digest = hashlib.sha256((TRACK / f"{scene}.json").read_bytes()).hexdigest()
            if result.get("status") == "passed" and result.get("config_sha256") == digest:
                results.append(result)
                print(f"Reusing validated {scene}", flush=True)
                continue
        print(f"Generating {scene}; free={disk_guard() / GIB:.2f} GiB", flush=True)
        ini_manifest = json.loads((ENV / "bundle-manifest.json").read_text())
        ini = (ENV / ini_manifest["executables"][SCENES[scene][0]]).parent / "unrealcv.ini"
        original_ini = ini.read_bytes() if ini.exists() else None
        try:
            with (work / "generation.log").open("w") as log:
                process = subprocess.Popen([sys.executable, "-u", __file__, "--worker", scene],
                                           stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    deadline = time.monotonic() + 900
                    while process.poll() is None:
                        minimum_free = min(minimum_free, disk_guard())
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"{scene}: generation exceeded 900 seconds")
                        time.sleep(0.5)
                    if process.returncode:
                        raise RuntimeError(f"{scene}: worker exited {process.returncode}; see {work / 'generation.log'}")
                finally:
                    stop_group(process)
            result = json.loads(result_path.read_text())
        except Exception as error:
            result = {"scene": scene, "status": "failed", "error": str(error)}
            write_json(result_path, result)
        finally:
            if original_ini is not None:
                ini.write_bytes(original_ini)
            else:
                ini.unlink(missing_ok=True)
        results.append(result)
        write_json(DATA / "scene-generation-status.json", {
            "results": results, "minimum_observed_disk_free_gib": minimum_free / GIB,
            "disk_floor_gib": 100, "stop_threshold_gib": 102,
            "monitor_interval_seconds": 0.5,
        })
        print(f"{scene}: {result['status']}", flush=True)
        disk_guard()
    write_json(DATA / "scene-generation-status.json", {
        "results": results, "minimum_observed_disk_free_gib": minimum_free / GIB,
        "disk_floor_gib": 100, "stop_threshold_gib": 102,
        "monitor_interval_seconds": 0.5,
    })
    if any(r["status"] != "passed" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
