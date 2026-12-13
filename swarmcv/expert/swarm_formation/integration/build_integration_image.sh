#!/usr/bin/env bash
# Build a separate, project-owned three-drone shadow integration image.
# It reads the locked upstream checkout only via git archive and never writes
# into downloads/Swarm-Formation or datasets/multidrone_language.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWARMCV_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$SWARMCV_ROOT/.." && pwd)"
UPSTREAM_DIR="${SWARM_FORMATION_UPSTREAM_DIR:-$WORKSPACE_ROOT/downloads/Swarm-Formation}"
EXPECTED_COMMIT="967a4bdfae949e994691f8ffc87dbb0147cbebb7"
UPSTREAM_IMAGE="${SWARM_FORMATION_UPSTREAM_IMAGE:-swarmcv/swarm-formation:${EXPECTED_COMMIT:0:12}}"
IMAGE_TAG="${SWARM_FORMATION_INTEGRATION_IMAGE_TAG:-swarmcv/swarm-formation-triangle-shadow:${EXPECTED_COMMIT:0:12}}"
CONTEXT="$SWARMCV_ROOT/.work/swarm-formation-integration/${EXPECTED_COMMIT}/docker-context"
RUN_DIR="${SWARM_FORMATION_INTEGRATION_RUN_DIR:-$SWARMCV_ROOT/runs/integration-image-${EXPECTED_COMMIT:0:12}-$(date -u +%Y%m%dT%H%M%SZ)}"

for command in docker git sha256sum; do
  command -v "$command" >/dev/null || { echo "ERROR: missing $command" >&2; exit 127; }
done
[[ -d "$UPSTREAM_DIR/.git" ]] || { echo "ERROR: upstream repository missing: $UPSTREAM_DIR" >&2; exit 2; }
[[ -z "$(git -C "$UPSTREAM_DIR" status --porcelain)" ]] || { echo "ERROR: refusing dirty upstream tree" >&2; exit 2; }
actual_commit="$(git -C "$UPSTREAM_DIR" rev-parse HEAD)"
[[ "$actual_commit" == "$EXPECTED_COMMIT" ]] || { echo "ERROR: locked commit mismatch: $actual_commit" >&2; exit 2; }
docker image inspect "$UPSTREAM_IMAGE" >/dev/null || { echo "ERROR: required upstream image absent: $UPSTREAM_IMAGE" >&2; exit 2; }

# The reproduction base image was built from this exact locked commit; this
# script independently re-checks the local checkout before deriving the image.
rm -rf "$CONTEXT"
mkdir -p "$CONTEXT/patches" "$CONTEXT/ros_adapter" "$CONTEXT/airsim_shadow_bridge" "$RUN_DIR"
cp "$SCRIPT_DIR/Dockerfile" "$CONTEXT/Dockerfile"
cp "$SWARMCV_ROOT/expert/swarm_formation/patches/0001-add-triangle-formation.patch" "$CONTEXT/patches/"
cp "$SWARMCV_ROOT/expert/swarm_formation/patches/0002-add-optional-virtual-floor.patch" "$CONTEXT/patches/"
cp "$SWARMCV_ROOT/expert/swarm_formation/patches/0003-add-optional-vertical-inflation.patch" "$CONTEXT/patches/"
cp -a "$SWARMCV_ROOT/expert/swarm_formation/ros_adapter/." "$CONTEXT/ros_adapter/"
cp -a "$SWARMCV_ROOT/expert/swarm_formation/airsim_shadow_bridge/." "$CONTEXT/airsim_shadow_bridge/"

docker build --build-arg "UPSTREAM_IMAGE=$UPSTREAM_IMAGE" --tag "$IMAGE_TAG" "$CONTEXT"
image_id="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")"
cat > "$RUN_DIR/image-provenance.json" <<JSON
{
  "kind": "project_owned_triangle_shadow_integration",
  "upstream_repository": "https://github.com/ZJU-FAST-Lab/Swarm-Formation",
  "upstream_commit": "$actual_commit",
  "base_image": "$UPSTREAM_IMAGE",
  "image_tag": "$IMAGE_TAG",
  "image_id": "$image_id",
  "patches": [
    "patches/0001-add-triangle-formation.patch",
    "patches/0002-add-optional-virtual-floor.patch",
    "patches/0003-add-optional-vertical-inflation.patch"
  ],
  "triangle_patch_sha256": "$(sha256sum "$SWARMCV_ROOT/expert/swarm_formation/patches/0001-add-triangle-formation.patch" | awk '{print $1}')",
  "virtual_floor_patch_sha256": "$(sha256sum "$SWARMCV_ROOT/expert/swarm_formation/patches/0002-add-optional-virtual-floor.patch" | awk '{print $1}')",
  "vertical_inflation_patch_sha256": "$(sha256sum "$SWARMCV_ROOT/expert/swarm_formation/patches/0003-add-optional-vertical-inflation.patch" | awk '{print $1}')",
  "shadow_protocol_sha256": "$(sha256sum "$SWARMCV_ROOT/expert/swarm_formation/airsim_shadow_bridge/protocol.py" | awk '{print $1}')",
  "shadow_receiver_sha256": "$(sha256sum "$SWARMCV_ROOT/expert/swarm_formation/airsim_shadow_bridge/ros_receiver.py" | awk '{print $1}')"
}
JSON
printf 'IMAGE_TAG=%s\nRUN_DIR=%s\n' "$IMAGE_TAG" "$RUN_DIR"
