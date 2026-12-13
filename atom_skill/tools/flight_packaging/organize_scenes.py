#!/usr/bin/env python3
"""Publish validated scene settings with OpenFly-style per-scene entry folders."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

from generate_scenes import DATA, ENV, ROOT, SCENES, TRACK, VALIDATION, disk_guard, write_json


def relative_link(link, target):
    relative = os.path.relpath(target, link.parent)
    if link.is_symlink():
        if os.readlink(link) == relative:
            return
        raise RuntimeError(f"Unexpected existing symlink: {link}")
    if link.exists():
        if link.is_file() and target.is_file() and link.read_bytes() == target.read_bytes():
            return
        raise RuntimeError(f"Refusing to overwrite {link}")
    link.symlink_to(relative, target_is_directory=target.is_dir())


def main():
    disk_guard()
    bundle = json.loads((ENV / "bundle-manifest.json").read_text())
    scenes = []
    for scene, (engine, count) in SCENES.items():
        result = json.loads((VALIDATION / scene / "result.json").read_text())
        config_path = TRACK / f"{scene}.json"
        config = json.loads(config_path.read_text())
        assert result["status"] == "passed", scene
        assert result["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest(), scene
        assert config["env_map"] == scene and config["agents"]["drone"]["name"], scene
        binary = ENV / config["env_bin"]
        assert binary.is_file(), binary
        assert not Path(config["env_bin"]).is_absolute(), scene
        for agent in config["agents"].values():
            assert len(agent["name"]) == len(agent["cam_id"]) == len(agent["class_name"])
        entry = ENV / f"env_{scene}"
        entry.mkdir(exist_ok=True)
        build_root = binary.parents[3]
        relative_link(entry / "LinuxNoEditor", build_root)
        relative_link(entry / "settings.json", config_path)
        relative_binary = os.path.relpath(binary, entry)
        launcher = (
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'SCENE_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"\n'
            'ulimit -c 0\n'
            f'exec "$SCENE_DIR/{relative_binary}" {scene} '
            '-RenderOffScreen -ResX=640 -ResY=480 -unattended -NoCrashDialog "$@"\n'
        )
        (entry / "start.sh").write_text(launcher)
        (entry / "start.sh").chmod(0o755)
        subprocess.run(["bash", "-n", str(entry / "start.sh")], check=True)
        metadata = {
            "scene_id": scene, "engine": engine, "lhf_task_count": count,
            "entry_dir": entry.name, "setting": f"settings/Track/{scene}.json",
            "env_bin": config["env_bin"],
            "gym_id": f"UnrealTrack-{scene}-ContinuousColor-v0",
            "base_gym_id": f"UnrealAgent-{scene}-ContinuousColor-v0",
            "agent_categories": ["drone"], "resolution": [640, 480],
            "offscreen": True, "runtime_scan_and_rgb_validated": True,
            "gym_reset_validated": False,
        }
        write_json(entry / "scene.json", metadata)
        scenes.append(metadata)
        for folder in ("Track", "env_config"):
            gym_path = ROOT / "local/third_party/unrealzoo-gym/gym_unrealcv/envs/setting" / folder
            gym_path.mkdir(parents=True, exist_ok=True)
            destination = gym_path / f"{scene}.json"
            # Keep upstream settings for provenance, then install the observed Linux settings.
            if destination.is_file() and not destination.is_symlink():
                backup = destination.with_suffix(".json.upstream")
                if not backup.exists():
                    destination.rename(backup)
                else:
                    raise RuntimeError(f"Both upstream config and backup exist: {destination}")
            relative_link(destination, config_path)
    index = {
        "name": "FLIGHT LHF", "scene_count": 7, "task_count": 200,
        "reference_dataset": "SimpleNav/OpenFly_env",
        "reference_revision": "cf69793dd399d1dd40cb81cff62989f7ad49db1a",
        "layout": "env_<scene>/ with relative links to shared UE4/UE5 builds",
        "unreal_env_root": ".", "scenes": scenes,
        "ue5_windows_v1_0_4_parity": "not_verified",
        "validation_scope": "Actual Linux map load, upstream actor scan, drone presence and 640x480 RGB; not full Gym reset or FLIGHT evaluation.",
    }
    write_json(ENV / "scenes.json", index)
    readme = """# FLIGHT LHF: 7 个 Linux 场景

7 个场景共对应 200 条 LHF 任务。场景配置由 FLIGHT 官方生成器扫描真实运行的
UE 地图生成，逐场景验证地图名、drone actor 和 640×480 RGB。测试图像与报告在
同级 `../validation/`。尚未验证完整 Gym reset、闭环评测以及 Linux UE5 v1.0.5
与 Windows v1.0.4 的地图一致性。

## 目录

参考 SimpleNav/OpenFly_env 的 `env_*` 逐场景入口，保留 UnrealZoo 共享引擎的分发方式：

```text
FLIGHT_env/
├── UE4/、UE5/                    # 已有共享引擎和资源
├── env_Greek_Island/             # 其余 6 个场景同构
│   ├── LinuxNoEditor -> ../UE4/Collection_v4_LinuxNoEditor
│   ├── settings.json -> ../settings/Track/Greek_Island.json
│   ├── scene.json
│   └── start.sh
├── settings/Track/               # 7 份官方格式 JSON
└── scenes.json                   # 场景、任务数、入口、Gym ID
```

这些入口依赖本包中的共享资源，不是七套独立引擎。迁移时保留相对软链接，
勿使用 `cp -L` 或 `tar -h` 展开链接，否则会重复复制大量资源。

## 使用

在本目录运行：

```bash
export UnrealEnv="$PWD"
bash env_Greek_Island/start.sh
```

`env_bin` 相对于 `UnrealEnv`；Windows/macOS 二进制未包含。
Gym ID 见 `scenes.json`，不是裸场景名。将 `settings/Track/*.json` 安装到
unrealzoo-gym 的 `gym_unrealcv/envs/setting/Track/`，通用 UnrealAgent 环境则使用
`env_config/`。本工作区已为这两处建立相对链接。FLIGHT 使用 drone 类别。

## 归档

原 `FLIGHT_env_lhf.tar.gz` 保留先前的引擎版本，不重建大归档。
先解压引擎包，再在同一目标目录解压 `FLIGHT_env_scenes_lhf.tar.gz`，即可补齐
场景入口、配置、更新后的 manifest 和本说明。只需 7 份 JSON 时使用
`FLIGHT_env_settings_lhf.tar.gz`。校验文件为各归档同名 `.sha256`。
"""
    (ENV / "README.md").write_text(readme)
    bundle.update(settings="settings/Track", status="seven_scenes_scanned_and_rgb_validated",
                  simulation_validated=True,
                  validation_scope=index["validation_scope"], scene_index="scenes.json")
    write_json(ENV / "bundle-manifest.json", bundle)
    outputs = {}
    for filename, members in {
        "FLIGHT_env_settings_lhf.tar.gz": [(TRACK / f"{s}.json", f"{s}.json") for s in SCENES],
        "FLIGHT_env_scenes_lhf.tar.gz": [
            (ENV / name, f"FLIGHT_env/{name}")
            for name in ["settings", "scenes.json", "README.md", "bundle-manifest.json"]
            + [f"env_{s}" for s in SCENES]
        ],
    }.items():
        disk_guard()
        destination = DATA / filename
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with tarfile.open(temporary, "w:gz", dereference=False) as archive:
            for source, name in members:
                archive.add(source, arcname=name)
        temporary.replace(destination)
        with tarfile.open(destination, "r:gz") as archive:
            for item in archive:
                if item.isfile():
                    payload = archive.extractfile(item).read()
                    if item.name.endswith(".json"):
                        json.loads(payload)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        (DATA / (filename + ".sha256")).write_text(f"{digest}  {filename}\n")
        outputs[filename] = {"bytes": destination.stat().st_size, "sha256": digest}
    write_json(DATA / "scene-bundle-report.json", {
        "scene_count": len(scenes), "task_count": sum(s["lhf_task_count"] for s in scenes),
        "archives": outputs, "status": "complete", "disk_free_bytes": disk_guard(),
        "validation_scope": index["validation_scope"],
    })
    packaging_path = DATA / "packaging-status.json"
    packaging = json.loads(packaging_path.read_text())
    packaging.update(status="engines_packaged_seven_scenes_scanned_and_rgb_validated",
                     settings="FLIGHT_env/settings/Track", simulation_validated=True,
                     validation_scope=index["validation_scope"],
                     scene_archives=outputs,
                     environment_archive_contains_new_settings=False,
                     scene_overlay_required_after_engine_archive=True,
                     original_downloads_removed=True)
    write_json(packaging_path, packaging)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
