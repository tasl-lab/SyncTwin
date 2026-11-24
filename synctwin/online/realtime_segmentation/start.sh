#!/usr/bin/env bash
set -euo pipefail

# Quick Start Script for SAM2 + RealSense Real-time Segmentation
# Usage: ./start.sh [options]

echo "🎯 SAM2 + RealSense Real-time Segmentation"
echo "=============================================="

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

# Activate the named environment only when no Conda environment is active.
# Prefix-based clean installs have no fixed environment name and are valid.
if [[ -z "${CONDA_PREFIX:-}" ]]; then
    if ! command -v conda >/dev/null 2>&1; then
        echo "❌ Error: conda was not found"
        exit 1
    fi
    echo "⚠️  Activating conda environment 'SyncTwin'..."
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate SyncTwin
fi

cd "$REPOSITORY_ROOT"

# Default arguments
WIDTH=640
HEIGHT=480
FPS=30
DEVICE=cuda
MODEL=configs/sam2.1/sam2.1_hiera_l.yaml
CHECKPOINT="${REPOSITORY_ROOT}/weights/sam2/sam2.1_hiera_large.pt"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --high-res)
            WIDTH=1280
            HEIGHT=720
            FPS=15
            echo "🎨 High resolution mode enabled"
            shift
            ;;
        --low-res)
            WIDTH=320
            HEIGHT=240
            FPS=30
            echo "⚡ Low resolution mode enabled"
            shift
            ;;
        --cpu)
            DEVICE=cpu
            echo "🖥️  CPU mode enabled"
            shift
            ;;
        --small-model)
            MODEL=configs/sam2.1/sam2.1_hiera_s.yaml
            CHECKPOINT="${REPOSITORY_ROOT}/weights/sam2/sam2.1_hiera_small.pt"
            echo "🤖 Small model enabled"
            shift
            ;;
        --help|-h)
            echo ""
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --high-res       High resolution (1280x720@15fps)"
            echo "  --low-res        Low resolution (320x240@30fps)"
            echo "  --cpu            Use CPU instead of GPU"
            echo "  --small-model    Use small SAM2 model"
            echo "  --help, -h       Show this help message"
            echo ""
            echo "Default: Standard resolution (640x480@30fps) with large model on GPU"
            echo ""
            echo "Controls in application:"
            echo "  Left click: Add positive point"
            echo "  Ctrl+Left click: Add negative point"
            echo "  Shift+Left drag: Draw bounding box"
            echo "  Space: Queue object (add to batch)"
            echo "  Enter: Process all queued objects"
            echo "  A: Add a new object while tracking"
            echo "  S: Save results (images + point clouds)"
            echo "  V: Visualize current point clouds"
            echo "  C: Clear prompts"
            echo "  X: Clear queued objects"
            echo "  R: Reset session"
            echo "  Q: Quit"
            exit 0
            ;;
        *)
            echo "❌ Unknown option: $1"
            echo "💡 Use --help for available options"
            exit 1
            ;;
    esac
done

ARGS=(--width "$WIDTH" --height "$HEIGHT" --fps "$FPS"
      --device "$DEVICE" --model "$MODEL" --checkpoint "$CHECKPOINT")

echo "🚀 Starting with arguments: ${ARGS[*]}"
echo ""

# Check for required files
if ! python -c 'import sam2' >/dev/null 2>&1; then
    echo "❌ Error: the external SAM 2 package is not installed"
    echo "💡 Run scripts/setup_models.sh sam2-large"
    exit 1
fi

if [[ ! -s "$CHECKPOINT" ]]; then
    echo "❌ Error: model checkpoint not found: $CHECKPOINT"
    echo "💡 Run scripts/setup_models.sh sam2-large"
    exit 1
fi

if ! python -c 'import cv2; raise SystemExit("GUI: NONE" in cv2.getBuildInformation())'; then
    echo "❌ Error: the installed OpenCV package has no GUI support"
    echo "💡 In the SyncTwin environment, replace opencv-python-headless with opencv-python"
    exit 1
fi

# Run the application
python -m synctwin.online.realtime_segmentation.run "${ARGS[@]}"

echo ""
echo "🏁 Application finished"
