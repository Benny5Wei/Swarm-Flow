#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
c++ -std=c++17 -O2 -fPIC -shared -Iinclude -I/usr/include/eigen3 \
 src/poly_traj_optimizer.cpp src/swarm_graph.cpp src/bridge.cpp -o build/libswarmformation_optimizer.so.tmp
mv build/libswarmformation_optimizer.so.tmp build/libswarmformation_optimizer.so
python3 - <<'PY'
import hashlib,json
from pathlib import Path
files=sorted(Path('include').rglob('*.*'))+sorted(Path('src').glob('*.cpp'))+[Path('UPSTREAM.json'),Path('build.sh')]
Path('build/build-manifest.json').write_text(json.dumps({'abi':1,'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'binary_sha256':hashlib.sha256(Path('build/libswarmformation_optimizer.so').read_bytes()).hexdigest()},indent=2)+'\n')
PY
