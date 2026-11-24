#!/usr/bin/env python3
"""Hardware-free RGB-D to segmented-point-cloud demo.

The demo mirrors SyncTwin's online projection step: a 2D object mask and an
aligned depth image are unprojected with camera intrinsics, producing a full
scene cloud and an object-only cloud.  Synthetic input keeps the quick start
deterministic and independent of RealSense/SAM 2/model downloads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from synctwin.paths import OUTPUTS_ROOT


def unproject(depth_m: np.ndarray, intrinsics: dict[str, float]):
    height, width = depth_m.shape
    v, u = np.indices((height, width), dtype=np.float32)
    valid = np.isfinite(depth_m) & (depth_m > 0)
    z = depth_m[valid]
    x = (u[valid] - intrinsics["cx"]) * z / intrinsics["fx"]
    y = (v[valid] - intrinsics["cy"]) * z / intrinsics["fy"]
    return np.column_stack((x, y, z)), valid


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = np.clip(colors, 0, 255).astype(np.uint8)
    with path.open("w", encoding="ascii") as output:
        output.write("ply\nformat ascii 1.0\n")
        output.write(f"element vertex {len(points)}\n")
        output.write("property float x\nproperty float y\nproperty float z\n")
        output.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        output.write("end_header\n")
        for point, color in zip(points, colors):
            output.write(
                f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} "
                f"{color[0]} {color[1]} {color[2]}\n"
            )


def generate_scene(width: int, height: int):
    y, x = np.indices((height, width))
    center_x, center_y = width * 0.52, height * 0.52
    radius_x, radius_y = width * 0.17, height * 0.27
    mask = (
        ((x - center_x) / radius_x) ** 2 +
        ((y - center_y) / radius_y) ** 2
    ) <= 1.0

    # A gently sloped background plane and a closer ellipsoidal object.
    depth_m = 1.05 + 0.00025 * (x - width / 2)
    object_relief = 0.035 * (1.0 - ((x - center_x) / radius_x) ** 2)
    depth_m[mask] = 0.72 - object_relief[mask]
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = (72, 92, 116)
    rgb[mask] = (235, 132, 48)
    return rgb, depth_m.astype(np.float32), mask


def run(output_dir: Path, width: int = 160, height: int = 120) -> dict:
    if width < 32 or height < 24:
        raise ValueError("demo resolution is too small")
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb, depth_m, mask = generate_scene(width, height)
    intrinsics = {
        "fx": width * 0.78,
        "fy": width * 0.78,
        "cx": (width - 1) / 2.0,
        "cy": (height - 1) / 2.0,
    }
    points, valid = unproject(depth_m, intrinsics)
    flat_colors = rgb[valid]
    flat_mask = mask[valid]
    object_points = points[flat_mask]
    object_colors = flat_colors[flat_mask]

    write_ply(output_dir / "scene.ply", points, flat_colors)
    write_ply(output_dir / "object_segment.ply", object_points, object_colors)
    Image.fromarray(rgb).save(output_dir / "rgb.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(output_dir / "mask.png")
    depth_visual = np.clip((1.2 - depth_m) / 0.6 * 255, 0, 255).astype(np.uint8)
    Image.fromarray(depth_visual).save(output_dir / "depth.png")

    summary = {
        "schema": "synctwin.pointcloud_demo.v1",
        "resolution": [width, height],
        "intrinsics": intrinsics,
        "scene_points": int(len(points)),
        "segmented_points": int(len(object_points)),
        "segmented_fraction": float(len(object_points) / len(points)),
        "outputs": {
            "scene": "scene.ply",
            "segment": "object_segment.ply",
            "rgb": "rgb.png",
            "depth": "depth.png",
            "mask": "mask.png",
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS_ROOT / "demo_pointcloud_segmentation",
    )
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    args = parser.parse_args()
    summary = run(args.output.expanduser().resolve(), args.width, args.height)
    print(json.dumps(summary, indent=2))
    print(f"Demo complete: {args.output.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
