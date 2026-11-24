#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd -- "${script_dir}/.." && pwd)"
cd "${repository_root}"

if command -v python >/dev/null 2>&1; then
    python_bin=python
elif command -v python3 >/dev/null 2>&1; then
    python_bin=python3
else
    echo "Python was not found; activate the SyncTwin environment first." >&2
    exit 2
fi

exec "${python_bin}" -m \
    synctwin.offline.segmentation.segment_pointcloud_with_mask "$@"
