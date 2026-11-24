#!/usr/bin/env python3
"""Run SyncTwin's offline object extraction and geometry-cleaning stages."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


STAGE_ROOT = Path(__file__).resolve().parent / "stages"


def require(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def run(command: list[str], stage: str) -> None:
    print(f"\n[{stage}] {' '.join(command)}")
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointcloud", "--input_pointcloud", type=Path, required=True)
    parser.add_argument("--camera-npz", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", "--output_dir", type=Path, required=True)
    parser.add_argument(
        "--object-name",
        default="object_1",
        help="mask subdirectory/output prefix, for example object_1",
    )
    parser.add_argument("--mask-margin", type=int, default=150)
    parser.add_argument(
        "--intrinsics-source",
        default="npz",
        choices=(
            "realsense", "iphone", "npz", "equiv_focal", "corrected_npz",
            "calibrated", "calibrated_corrected",
        ),
    )
    parser.add_argument("--camera-source", choices=("npz", "glb"), default="npz")
    parser.add_argument(
        "--fusion-strategy",
        choices=("union", "intersection"),
        default="intersection",
    )
    parser.add_argument("--rim-method", default="fine")
    parser.add_argument("--shrink-factor", type=float, default=0.7)
    args = parser.parse_args()

    pointcloud = require(args.pointcloud, "point cloud")
    camera_npz = require(args.camera_npz, "camera prediction archive")
    images_dir = require(args.images_dir, "image directory")
    masks_dir = require(args.masks_dir, "mask directory")
    require(masks_dir / args.object_name, f"mask set {args.object_name}")
    output = args.output_dir.expanduser().resolve()
    segmentation_dir = output / "01_segmentation"
    opening_dir = output / "02_opening_detection"
    denoising_dir = output / "03_denoising"
    for directory in (segmentation_dir, opening_dir, denoising_dir):
        directory.mkdir(parents=True, exist_ok=True)

    run(
        [
            sys.executable,
            str(STAGE_ROOT / "projection" / "project_masks.py"),
            "--pointcloud", str(pointcloud),
            "--camera_npz", str(camera_npz),
            "--images_dir", str(images_dir),
            "--masks_dir", str(masks_dir),
            "--output_dir", str(segmentation_dir),
            "--intrinsics_source", args.intrinsics_source,
            "--camera_source", args.camera_source,
            "--fusion_strategy", args.fusion_strategy,
            "--mask_margin", str(args.mask_margin),
        ],
        "1/3 multiview segmentation",
    )

    segmented = require(
        segmentation_dir / f"{args.object_name}_combined_extracted.glb",
        "segmented object cloud",
    )
    run(
        [
            sys.executable,
            str(
                STAGE_ROOT
                / "opening"
                / "detect_opening.py"
            ),
            str(segmented),
            "--output_dir", str(opening_dir),
            "--rim_method", args.rim_method,
        ],
        "2/3 opening/rim detection",
    )
    run(
        [
            sys.executable,
            str(
                STAGE_ROOT
                / "denoising"
                / "clean_pointcloud.py"
            ),
            str(opening_dir),
            "--output_dir", str(denoising_dir),
            "--shrink_factor", str(args.shrink_factor),
        ],
        "3/3 support-plane denoising and cavity fill",
    )
    print(f"\nPipeline complete: {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
