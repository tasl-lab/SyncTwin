#!/usr/bin/env bash
set -euo pipefail

# 交互式批量分割工具启动脚本
# 操作逻辑：在第一张图片上选择点，然后批量处理所有图片

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPOSITORY_ROOT}"

echo "=== Interactive Batch Segmentation Tool ==="
echo ""

# 检查输入目录，如果不存在则自动运行图像准备
if [ ! -d "${SCRIPT_DIR}/prepared_images" ]; then
    echo "Prepared images directory not found. Running image preparation..."
    echo ""

    # 运行图像准备脚本
    python -m synctwin.offline.segmentation.prepare_images

    echo ""
    echo "Image preparation completed successfully!"
    echo ""
fi

# 检查是否有图片文件
if [ ! -f "${SCRIPT_DIR}/prepared_images/00000.jpg" ]; then
    echo "Error: No prepared images found after preparation"
    echo "Please check if the source images exist and the preparation script works correctly"
    exit 1
fi

# 检查SAM2模型文件
SAM2_CHECKPOINT="${REPOSITORY_ROOT}/weights/sam2/sam2.1_hiera_large.pt"
if [ ! -f "$SAM2_CHECKPOINT" ]; then
    echo "Error: SAM2 model file not found"
    echo "Run scripts/setup_models.sh sam2-large"
    exit 1
fi

echo "Found prepared images and SAM2 model"
echo ""

# 显示图片数量
IMAGE_COUNT=$(find "${SCRIPT_DIR}/prepared_images" -maxdepth 1 -name '*.jpg' | wc -l)
echo "Found $IMAGE_COUNT images for batch processing"
echo ""

echo "=== Operation Logic ==="
echo "1. Select objects on the FIRST image"
echo "2. Press ENTER to start batch processing"
echo "3. All images will be processed automatically"
echo "4. Mask files will be saved for each object"
echo ""

echo "=== Instructions ==="
echo "- Left Click: Add positive point (include region)"
echo "- Right Click: Add negative point (exclude region)"
echo "- N key: Start new object"
echo "- U key: Undo last point"
echo "- ENTER key: Start batch processing ALL images"
echo "- Q key: Quit"
echo ""

read -p "Press Enter to start the tool..."

echo ""
echo "Starting Interactive Batch Segmentation Tool..."
echo ""

# 启动工具
python -m synctwin.offline.segmentation.interactive_sam2 \
  --input_dir prepared_images --output_dir masks

echo ""
echo "Batch segmentation completed!"
echo "Results saved in: masks/"
echo ""
echo "Output structure:"
echo "masks/"
echo "├── object_1/"
echo "│   ├── 00000_mask.png"
echo "│   ├── 00001_mask.png"
echo "│   └── ..."
echo "├── object_2/"
echo "│   ├── 00000_mask.png"
echo "│   ├── 00001_mask.png"
echo "│   └── ..."
echo "└── batch_segmentation_config.json"
