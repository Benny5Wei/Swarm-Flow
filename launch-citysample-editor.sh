#!/usr/bin/env bash
# 只打开 CitySample 场景编辑器，不启动游戏模式或采集流程。
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
EDITOR="$ROOT_DIR/UE5/Engine/Binaries/Linux/UnrealEditor"
PROJECT="$ROOT_DIR/datasets/multidrone_language/system/releases/collection-v12-20261020/projects/CitySample/CitySample.uproject"
MAP='/Game/Map/Big_City_LVL'

if [[ ! -x "$EDITOR" ]]; then
  printf '错误：找不到可执行的 UnrealEditor：%s\n' "$EDITOR" >&2
  exit 1
fi
if [[ ! -f "$PROJECT" ]]; then
  printf '错误：找不到 CitySample 项目：%s\n' "$PROJECT" >&2
  exit 1
fi

cd -- "$ROOT_DIR"
exec "$EDITOR" "$PROJECT" "$MAP"
