#!/usr/bin/env bash
# Build an isolated Swarm-Formation reproduction image from the locked source.
# It never writes into downloads/Swarm-Formation or the active data-collection
# service.  Generated build context and image provenance are kept under
# swarmcv/.work and swarmcv/runs, both ignored by Git.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$SWARMCV_ROOT/.." && pwd)"
UPSTREAM_DIR="${SWARM_FORMATION_UPSTREAM_DIR:-$WORKSPACE_ROOT/downloads/Swarm-Formation}"
EXPECTED_COMMIT="967a4bdfae949e994691f8ffc87dbb0147cbebb7"
IMAGE_TAG="${SWARM_FORMATION_IMAGE_TAG:-swarmcv/swarm-formation:${EXPECTED_COMMIT:0:12}}"
BUILD_CONTEXT="$SWARMCV_ROOT/.work/swarm-formation/${EXPECTED_COMMIT}/docker-context"
RUN_DIR="${SWARM_FORMATION_REPRO_RUN_DIR:-$SWARMCV_ROOT/runs/reproduction-${EXPECTED_COMMIT:0:12}-$(date -u +%Y%m%dT%H%M%SZ)}"

require() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: required command not found: $1" >&2
    exit 127
  }
}
for command in docker git tar; do require "$command"; done

if [[ ! -d "$UPSTREAM_DIR/.git" ]]; then
  echo "ERROR: upstream repository not found: $UPSTREAM_DIR" >&2
  exit 2
fi
if [[ -n "$(git -C "$UPSTREAM_DIR" status --porcelain)" ]]; then
  echo "ERROR: upstream tree is dirty; refusing to build an untraceable image: $UPSTREAM_DIR" >&2
  exit 2
fi
actual_commit="$(git -C "$UPSTREAM_DIR" rev-parse HEAD)"
if [[ "$actual_commit" != "$EXPECTED_COMMIT" ]]; then
  echo "ERROR: locked commit mismatch: expected $EXPECTED_COMMIT, got $actual_commit" >&2
  exit 2
fi

docker info >/dev/null
rm -rf "$BUILD_CONTEXT"
mkdir -p "$BUILD_CONTEXT/src" "$RUN_DIR"
# Export exactly the committed upstream source, excluding .git and all local
# untracked files.  This is the boundary that protects downloads/ from changes.
git -C "$UPSTREAM_DIR" archive --format=tar "$actual_commit" | tar -xf - -C "$BUILD_CONTEXT/src"
cp "$SCRIPT_DIR/Dockerfile" "$BUILD_CONTEXT/Dockerfile"
printf '%s\n' "$actual_commit" > "$BUILD_CONTEXT/UPSTREAM_COMMIT"

# Ubuntu's distro-packaged Docker may use the legacy builder and reject
# BuildKit-only --progress flags, so keep the invocation portable.
docker build --tag "$IMAGE_TAG" "$BUILD_CONTEXT"

image_id="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
image_created="$(docker image inspect --format '{{.Created}}' "$IMAGE_TAG")"
base_image_id="$(docker history --no-trunc --format '{{.ID}}' "$IMAGE_TAG" | tail -n 1)"
cat > "$RUN_DIR/image-provenance.json" <<JSON
{
  "upstream_repository": "https://github.com/ZJU-FAST-Lab/Swarm-Formation",
  "upstream_commit": "$actual_commit",
  "image_tag": "$IMAGE_TAG",
  "image_id": "$image_id",
  "image_created": "$image_created",
  "base_history_id": "$base_image_id",
  "dockerfile_sha256": "$(sha256sum "$SCRIPT_DIR/Dockerfile" | awk '{print $1}')"
}
JSON
printf 'IMAGE_TAG=%s\nRUN_DIR=%s\n' "$IMAGE_TAG" "$RUN_DIR"
