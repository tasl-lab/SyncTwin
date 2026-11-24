#!/usr/bin/env bash
set -euo pipefail

skip_pip_check=false
while (($#)); do
    case "$1" in
        --skip-pip-check)
            skip_pip_check=true
            ;;
        -h|--help)
            echo "Usage: $0 [--skip-pip-check]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--skip-pip-check]" >&2
            exit 2
            ;;
    esac
    shift
done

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

if [[ "${skip_pip_check}" == false ]]; then
    "${python_bin}" -m pip check
else
    echo "Skipping the environment-wide pip dependency check."
fi
"${python_bin}" -c "import numpy, PIL, trimesh"
"${python_bin}" -m compileall -q synctwin tests
if "${python_bin}" -c "import cv2, open3d, torch" 2>/dev/null; then
    full_client_dependencies=true
    "${python_bin}" -m unittest discover -s tests -p 'test_*.py'
else
    full_client_dependencies=false
    echo "Full client dependencies are absent; running base-package tests."
    "${python_bin}" -m unittest \
        tests/test_pointcloud_demo.py \
        tests/test_mask_pointcloud_segmentation.py \
        tests/test_offline_multiview_demo.py
fi
"${python_bin}" -m synctwin.demos.pointcloud_segmentation_demo \
    --output "${verification_dir}/demo"
"${python_bin}" -m synctwin.demos.offline_multiview_segmentation_demo \
    --output "${verification_dir}/offline_multiview/object1.ply"
"${python_bin}" -m synctwin.memory_bank.validate_assets
if [[ "${full_client_dependencies}" == true ]]; then
    "${python_bin}" -m synctwin.online.run_pipeline --list-objects
else
    echo "Skipping the full online-client check in the base installation."
fi
bash -n scripts/*.sh \
    synctwin/online/realtime_segmentation/start.sh \
    synctwin/offline/segmentation/run_interactive.sh

echo "SyncTwin installation verification passed."
