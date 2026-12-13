#!/usr/bin/env python3
"""Download and package the Linux FLIGHT LHF engines described in env.md."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile
import tempfile
import zipfile


REPO_ROOT = Path(__file__).resolve().parents[2]
GIB = 1024**3
SCENES = {
    "UE4": ["Greek_Island", "Venice", "SuburbNeighborhood_Day",
            "ModularNeighborhood"],
    "UE5": ["Tokyo", "MiddleEast", "AsianMedivalCity"],
}
SOURCES = [
    {
        "engine": "UE4",
        "file": "Collection_v4_LinuxNoEditor.zip",
        "url": "https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE4/"
               "resolve/master/Collection_v4_LinuxNoEditor.zip",
    },
    *[
        {
            "engine": "UE5",
            "file": f"UnrealZoo_UE5_5_Linux_v1.0.5.tar.gz{suffix}",
            "url": "https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE5/"
                   "resolve/master/UnrealZoo_UE5_5_Linux_v1.0.5/"
                   f"UnrealZoo_UE5_5_Linux_v1.0.5.tar.gz{suffix}",
        }
        for suffix in ("aa", "ab")
    ],
]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_download(directory, source):
    candidates = [directory / source["file"]]
    if source["engine"] == "UE5":
        candidates.append(directory / "UnrealZoo_UE5_5_Linux_v1.0.5" / source["file"])
    return next((path for path in candidates if path.is_file()), candidates[0])


def preflight(root, downloads):
    try:
        socket.getaddrinfo("modelscope.cn", 443)
        dns = "ok"
    except OSError as error:
        dns = str(error)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=20,
    ) if shutil.which("nvidia-smi") else None
    files = [
        {"file": source["file"], "available": locate_download(downloads, source).is_file()}
        for source in SOURCES
    ]
    missing = any(not item["available"] for item in files)
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "free_gib": round(shutil.disk_usage(root).free / GIB, 2),
        "modelscope_dns": dns,
        "downloads": files,
        "gpu_available": gpu is not None and gpu.returncode == 0,
        "gpu_detail": ((gpu.stdout + gpu.stderr).strip() if gpu else "nvidia-smi missing"),
        "download_blocked": missing and dns != "ok",
        "simulation_validated": False,
    }


def download_sources(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        path = locate_download(directory, source)
        if path.is_file():
            print(f"Use existing: {path.name}", flush=True)
            continue
        partial = path.with_suffix(path.suffix + ".part")
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "5",
            "--connect-timeout", "30", "--speed-limit", "1024",
            "--speed-time", "120", "--continue-at", "-",
            "--output", str(partial), source["url"],
        ], check=True)
        partial.replace(path)


class SplitReader:
    """Read split gzip parts sequentially without making a combined copy."""

    def __init__(self, paths):
        self.paths = iter(paths)
        self.stream = None

    def read(self, size):
        chunks = []
        while size:
            if self.stream is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.stream = path.open("rb")
            chunk = self.stream.read(size)
            if chunk:
                chunks.append(chunk)
                size -= len(chunk)
            else:
                self.stream.close()
                self.stream = None
        return b"".join(chunks)

    def close(self):
        if self.stream:
            self.stream.close()


def extract_zip(source, destination):
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError(f"Unsafe ZIP path: {member.filename}")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"ZIP symlink requires inspection: {member.filename}")
            archive.extract(member, destination)
            mode = (member.external_attr >> 16) & 0o777
            if mode:
                target.chmod(mode)


def unpack_nested_zip(root):
    """Unwrap the ZIP distributed inside the official UE5 split tarball."""
    entries = list(root.iterdir())
    if len(entries) == 1 and entries[0].is_file() and entries[0].suffix == ".zip":
        source = entries[0]
        with zipfile.ZipFile(source) as archive:
            required = sum(member.file_size for member in archive.infolist())
        if shutil.disk_usage(root).free < required + 5 * GIB:
            raise RuntimeError("Insufficient free space to unpack the nested UE5 ZIP")
        print(f"Extracting nested UE5 ZIP: {source.name} ({required / GIB:.1f} GiB)...",
              flush=True)
        extract_zip(source, root)
        # Only remove the temporary wrapper after all ZIP CRC checks succeed.
        source.unlink()


def extract_engines(downloads, destination):
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing environment: {destination}")
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        ue4 = staging / "UE4"
        ue5 = staging / "UE5"
        ue4.mkdir()
        ue5.mkdir()
        print("Extracting UE4 (ZIP CRC is checked while reading)...", flush=True)
        extract_zip(locate_download(downloads, SOURCES[0]), ue4)
        print("Extracting UE5 split gzip stream...", flush=True)
        reader = SplitReader([locate_download(downloads, item) for item in SOURCES[1:]])
        try:
            with tarfile.open(fileobj=reader, mode="r|gz") as archive:
                archive.extractall(ue5, filter="data")
        finally:
            reader.close()
        unpack_nested_zip(ue5)
        # Keep upstream layouts intact: Engine/ may be a sibling of the project.
        staging.rename(destination)


def inspect_engines(root):
    result = {}
    for engine, project in (("UE4", "Collection"), ("UE5", "UnrealZoo_UE5_5")):
        candidates = sorted(
            path for path in (root / engine).rglob("*")
            if path.is_file() and path.parent.name == "Linux"
            and path.parent.parent.name == "Binaries" and path.name.startswith(project)
            and path.suffix not in {".debug", ".sym", ".so"}
            and is_elf(path)
        )
        if len(candidates) != 1:
            raise ValueError(f"Expected one {engine} executable, found {len(candidates)}")
        binary = candidates[0]
        binary.chmod(binary.stat().st_mode | 0o111)
        for script in (root / engine).rglob("*.sh"):
            script.chmod(script.stat().st_mode | 0o111)
        result[engine] = binary.relative_to(root).as_posix()
    return result


def is_elf(path):
    with path.open("rb") as stream:
        return stream.read(4) == b"\x7fELF"


def create_archive(source, target, members):
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite archive: {target}")
    temporary = target.with_suffix(target.suffix + ".partial")
    command = ["tar", "-I", "pigz -1", "-cf", str(temporary)] if shutil.which("pigz") else [
        "tar", "-czf", str(temporary)
    ]
    subprocess.run(command + ["-C", str(source), *members], check=True)
    # Read the complete compressed stream, including the gzip CRC/trailer.
    subprocess.run(["gzip", "-t", str(temporary)], check=True)
    subprocess.run(["tar", "-tzf", str(temporary)], check=True, stdout=subprocess.DEVNULL)
    checksum = sha256(temporary)
    temporary.replace(target)
    target.with_suffix(target.suffix + ".sha256").write_text(f"{checksum}  {target.name}\n")
    return {"file": target.name, "bytes": target.stat().st_size, "sha256": checksum}


def package_settings(source, root):
    names = [f"{scene}.json" for scenes in SCENES.values() for scene in scenes]
    for name in names:
        value = json.loads((source / name).read_text())
        if not isinstance(value, dict) or not value:
            raise ValueError(f"Empty or invalid setting: {name}")
    return create_archive(source, root / "FLIGHT_env_settings_lhf.tar.gz", names)


def build(args, report):
    root, downloads = args.output, args.downloads
    environment = root / "FLIGHT_env"
    manifest = {
        "scope": "FLIGHT LHF, 7 scenes; full upstream engine assets retained",
        "sources": SOURCES, "required_scenes": SCENES,
        "status": "preparing", "settings": "not_generated",
        "simulation_validated": False,
        "ue5_windows_v1_0_4_parity": "not_verified",
    }
    write_json(root / "packaging-status.json", manifest)
    if not environment.exists():
        if report["download_blocked"]:
            raise RuntimeError("Required archives are absent and modelscope.cn cannot be resolved.")
        if report["free_gib"] < args.min_free_gib:
            raise RuntimeError(f"Require at least {args.min_free_gib} GiB free before extraction.")
        download_sources(downloads)
        # Verify gzip CRC across BOTH parts before extraction.
        print("Checking complete UE5 gzip stream...", flush=True)
        with subprocess.Popen(["gzip", "-t"], stdin=subprocess.PIPE) as checker:
            try:
                for source in SOURCES[1:]:
                    with locate_download(downloads, source).open("rb") as stream:
                        shutil.copyfileobj(stream, checker.stdin, 8 * 1024**2)
            finally:
                checker.stdin.close()
            if checker.wait():
                raise RuntimeError("UE5 split gzip integrity check failed")
        manifest["source_checksums"] = {
            source["file"]: sha256(locate_download(downloads, source)) for source in SOURCES
        }
        extract_engines(downloads, environment)
        write_json(environment / "bundle-manifest.json", manifest)
    elif (environment / "bundle-manifest.json").exists():
        previous = json.loads((environment / "bundle-manifest.json").read_text())
        if "source_checksums" in previous:
            manifest["source_checksums"] = previous["source_checksums"]
    manifest["executables"] = inspect_engines(environment)
    manifest["status"] = "engines_extracted_runtime_validation_pending"
    write_json(environment / "bundle-manifest.json", manifest)
    total_bytes = sum(path.stat().st_size for path in environment.rglob("*") if path.is_file())
    if shutil.disk_usage(root).free < total_bytes + 5 * GIB:
        raise RuntimeError("Insufficient free space for archive; extracted engines preserved.")
    print("Creating and verifying environment archive...", flush=True)
    manifest["environment_archive"] = create_archive(root, root / "FLIGHT_env_lhf.tar.gz", ["FLIGHT_env"])
    if args.settings_dir:
        manifest["settings_archive"] = package_settings(args.settings_dir, root)
        manifest["settings"] = "provided_json_syntax_checked_runtime_not_validated"
    manifest["status"] = "engines_packaged_runtime_validation_pending"
    write_json(root / "packaging-status.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "local/data/FLIGHT")
    parser.add_argument("--downloads", type=Path, help="Existing archives or resumable download cache")
    parser.add_argument("--settings-dir", type=Path, help="Seven generated Track JSON files")
    parser.add_argument("--min-free-gib", type=float, default=350,
                        help="Conservative initial space guard; actual required space depends on build")
    parser.add_argument("--check", action="store_true", help="Only check prerequisites")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.downloads = (args.downloads or args.output / "downloads").resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        report = preflight(args.output, args.downloads)
        write_json(args.output / "preflight.json", report)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        if args.check:
            return int(report["download_blocked"])
        build(args, report)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError,
            tarfile.TarError, zipfile.BadZipFile) as error:
        path = args.output / "packaging-status.json"
        status = json.loads(path.read_text()) if path.exists() else {}
        status.update(status="blocked_or_failed", error=str(error))
        write_json(path, status)
        print(f"Packaging incomplete: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
