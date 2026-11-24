#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd -- "${script_dir}/.." && pwd)"
foundationpose_root="${FOUNDATIONPOSE_ROOT:-${repository_root}/third_party/FoundationPose}"
data_dir="${FOUNDATIONPOSE_DATA_DIR:-${repository_root}/outputs/foundationpose}"
image_name="${FOUNDATIONPOSE_IMAGE:-foundationpose}"
container_name="${FOUNDATIONPOSE_CONTAINER:-synctwin-foundationpose-backend}"

if [[ ! -d "${foundationpose_root}" ]]; then
    echo "FoundationPose checkout not found: ${foundationpose_root}" >&2
    exit 2
fi
mkdir -p "${data_dir}"

docker run --rm --gpus all \
    --name "${container_name}" \
    --network host \
    --ipc host \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    --volume "${foundationpose_root}:/workspace/FoundationPose" \
    --volume "${repository_root}:/workspace/SyncTwin:ro" \
    --volume "${data_dir}:/data" \
    --workdir /workspace/FoundationPose \
    "${image_name}" \
    python /workspace/SyncTwin/synctwin/integrations/foundationpose/synctwin_pose_server.py "$@"
