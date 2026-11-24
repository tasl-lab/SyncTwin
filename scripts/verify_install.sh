#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd -- "${script_dir}/.." && pwd)"
verification_dir="$(mktemp -d /tmp/synctwin-verify-XXXXXX)"
trap 'rm -rf -- "${verification_dir}"' EXIT

cd "${repository_root}"
if command -v python >/dev/null 2>&1; then
    python_bin=python
elif command -v python3 >/dev/null 2>&1; then
    python_bin=python3
else
    echo "Python was not found; activate the SyncTwin environment first." >&2
    exit 2
fi

"${python_bin}" -m pip check
"${python_bin}" -m compileall -q synctwin tests
"${python_bin}" -m unittest discover -s tests -p 'test_*.py'
"${python_bin}" -m synctwin.demos.pointcloud_segmentation_demo \
    --output "${verification_dir}/demo"
"${python_bin}" -m synctwin.memory_bank.validate_assets
"${python_bin}" -m synctwin.online.run_pipeline --list-objects
bash -n scripts/*.sh \
    synctwin/online/realtime_segmentation/start.sh \
    synctwin/offline/segmentation/run_interactive.sh

echo "SyncTwin installation verification passed."
