#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
data=$(cd -- "$here/../.." && pwd)
root=$(cd -- "$data/../.." && pwd)
project="$data/system/releases/collection-v12-20261020/projects/Blocks"
work="$data/system/field_scenes"
mkdir -p "$work"
case "${1:-all}" in
    all) export FIELD_MAPS=forest,canyon,coast ;;
    forest|canyon|coast) export FIELD_MAPS="$1" ;;
    *) echo 'Usage: build.sh [all|forest|canyon|coast]' >&2; exit 2 ;;
esac
python3 "$here/prepare.py"
"$root/UE5/Engine/Binaries/Linux/UnrealEditor" "$project/Blocks.uproject" \
  -run=pythonscript "-script=$here/build_ue.py" -EnablePlugins=GeometryScripting \
  -unattended -nop4 -nosound -nullrhi -NoSplash -NoLiveCoding -NoLogTimes \
  "-abslog=$work/build.log" >"$work/build.stdout" 2>&1 || { grep -E "Error:|LogPython:" "$work/build.log" | tail -20; exit 1; }
for key in ${FIELD_MAPS//,/ }; do
    level="$project/Content/SwarmFlow/Field/${key^}.umap"
    test -s "$level" && grep -q "Saved field map /Game/SwarmFlow/Field/${key^}" "$work/build.log" || exit 1
    echo "$level"
done
