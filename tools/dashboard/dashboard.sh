#!/usr/bin/env bash
# Launch the Swarm-Flow Drone Task-Construction Dashboard (modeled after EVA Dashboard).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$(pwd -P)"

if [[ -n "${SWARMFLOW_PYTHON:-}" ]]; then
  PY="$SWARMFLOW_PYTHON"
elif [[ -x ".venv-airsim/bin/python" ]]; then
  PY=".venv-airsim/bin/python"
else
  PY="$(command -v python3)"
fi

exec "$PY" -m tools.dashboard.server "$@"
