#!/usr/bin/env python3
"""Multi-view 2D-mask to 3D point-cloud segmentation demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import trimesh

from synctwin.offline.segmentation.segment_pointcloud_with_mask import (
    _vertex_colors,
    export_point_cloud,
)
from synctwin.paths import OUTPUTS_ROOT


DEMO_DATA_ROOT = Path(__file__).resolve().parent / "data" / "offline_multiview"


def iphone_intrinsics(width: int, height: int) -> np.ndarray:
    """Return the 26 mm full-frame-equivalent intrinsics used in SyncTwin."""
    focal_scale = 26.0 / 36.0
    return np.array(
        [
            [focal_scale * width, 0.0, width / 2.0],
            [0.0, focal_scale * height, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def scale_intrinsics(
    matrix: np.ndarray,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    source_width, source_height = source_size
    target_width, target_height = target_size
    scaled = np.asarray(matrix, dtype=np.float64).copy()
    scaled[0, :] *= target_width / source_width
    scaled[1, :] *= target_height / source_height
    scaled[2, :] = (0.0, 0.0, 1.0)
    return scaled


def load_scene_points(
    path: Path,
    geometry_name: str = "geometry_0",
) -> tuple[np.ndarray, np.ndarray | None]:
    scene = trimesh.load(path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        geometry = scene
    elif geometry_name in scene.geometry:
        geometry = scene.geometry[geometry_name]
    elif len(scene.geometry) == 1:
        geometry = next(iter(scene.geometry.values()))
    else:
        raise ValueError(
            f"geometry {geometry_name!r} not found; choices: "
            f"{', '.join(scene.geometry)}"
        )
    points = np.asarray(getattr(geometry, "vertices", ()), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"no point geometry found in {path}")
    return points, _vertex_colors(geometry, len(points))


def dilate_mask_square(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a binary mask with a square window using an integral image."""
    if radius < 0:
        raise ValueError("mask margin must be non-negative")
    if radius == 0:
        return mask
    kernel = radius * 2 + 1
    padded = np.pad(mask.astype(np.uint8), radius)
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(
        axis=0, dtype=np.uint32
    ).cumsum(axis=1, dtype=np.uint32)
    counts = (
        integral[kernel:, kernel:]
        + integral[:-kernel, :-kernel]
        - integral[:-kernel, kernel:]
        - integral[kernel:, :-kernel]
    )
    return counts > 0


def load_masks(mask_dir: Path, margin: int = 0) -> list[tuple[str, np.ndarray]]:
    paths = sorted(
        path
        for path in mask_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not paths:
        raise ValueError(f"no masks found in {mask_dir}")
    result = []
    expected_shape = None
    for path in paths:
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L")) > 127
        if expected_shape is None:
            expected_shape = mask.shape
        elif mask.shape != expected_shape:
            raise ValueError(
                f"mask resolution mismatch: {path} is {mask.shape}, "
                f"expected {expected_shape}"
            )
        result.append((path.name, dilate_mask_square(mask, margin)))
    return result


def project_view(
    points: np.ndarray,
    mask: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
) -> np.ndarray:
    rotation = extrinsic[:3, :3]
    translation = extrinsic[:3, 3]
    camera_points = points @ rotation.T + translation
    depth = camera_points[:, 2]
    positive = np.flatnonzero(np.isfinite(camera_points).all(axis=1) & (depth > 0))
    selected = np.zeros(len(points), dtype=bool)
    if not len(positive):
        return selected

    projected = camera_points[positive] @ intrinsic.T
    pixel_x = (projected[:, 0] / projected[:, 2]).astype(np.int64)
    pixel_y = (projected[:, 1] / projected[:, 2]).astype(np.int64)
    height, width = mask.shape
    in_frame = (
        (pixel_x >= 0)
        & (pixel_x < width)
        & (pixel_y >= 0)
        & (pixel_y < height)
    )
    visible_indices = positive[in_frame]
    selected[visible_indices] = mask[pixel_y[in_frame], pixel_x[in_frame]]
    return selected


def run(
    pointcloud_path: Path,
    cameras_path: Path,
    mask_dir: Path,
    output_path: Path,
    *,
    geometry_name: str = "geometry_0",
    intrinsics_source: str = "iphone",
    fusion: str = "intersection",
    mask_margin: int = 0,
    write_highlight: bool = False,
) -> dict[str, Any]:
    points, colors = load_scene_points(pointcloud_path, geometry_name)
    masks = load_masks(mask_dir, mask_margin)
    height, width = masks[0][1].shape

    with np.load(cameras_path) as camera_data:
        extrinsics = np.asarray(camera_data["extrinsic"], dtype=np.float64)
        stored_intrinsics = np.asarray(camera_data["intrinsic"], dtype=np.float64)
        source_resolution = tuple(
            int(value)
            for value in camera_data.get("source_resolution", (518, 518))
        )
    if extrinsics.ndim != 3 or extrinsics.shape[1:] != (3, 4):
        raise ValueError("camera archive extrinsic must have shape (N, 3, 4)")
    if len(masks) != len(extrinsics):
        raise ValueError(
            f"mask/camera count mismatch: {len(masks)} masks, "
            f"{len(extrinsics)} cameras"
        )

    if intrinsics_source == "iphone":
        intrinsics = np.repeat(
            iphone_intrinsics(width, height)[None, :, :], len(extrinsics), axis=0
        )
    elif intrinsics_source == "npz-scaled":
        if stored_intrinsics.shape != (len(extrinsics), 3, 3):
            raise ValueError("camera archive intrinsic must have shape (N, 3, 3)")
        intrinsics = np.stack(
            [
                scale_intrinsics(matrix, source_resolution, (width, height))
                for matrix in stored_intrinsics
            ]
        )
    else:
        raise ValueError(f"unsupported intrinsics source: {intrinsics_source}")

    combined = (
        np.ones(len(points), dtype=bool)
        if fusion == "intersection"
        else np.zeros(len(points), dtype=bool)
    )
    view_counts: dict[str, int] = {}
    for (mask_name, mask), extrinsic, intrinsic in zip(
        masks, extrinsics, intrinsics
    ):
        view_selection = project_view(points, mask, extrinsic, intrinsic)
        view_counts[mask_name] = int(view_selection.sum())
        if fusion == "intersection":
            combined &= view_selection
        elif fusion == "union":
            combined |= view_selection
        else:
            raise ValueError(f"unsupported fusion strategy: {fusion}")

    if not np.any(combined):
        raise ValueError("multi-view fusion selected no points")
    object_colors = colors[combined] if colors is not None else None
    export_point_cloud(output_path, points[combined], object_colors)

    outputs: dict[str, str] = {"object": str(output_path)}
    if write_highlight:
        highlight_path = output_path.with_name(
            f"{output_path.stem}_highlighted{output_path.suffix}"
        )
        highlight_colors = (
            colors.copy()
            if colors is not None
            else np.full((len(points), 4), (130, 140, 150, 255), dtype=np.uint8)
        )
        highlight_colors[combined] = (255, 80, 40, 255)
        export_point_cloud(highlight_path, points, highlight_colors)
        outputs["highlighted"] = str(highlight_path)

    summary_path = output_path.with_suffix(".json")
    outputs["summary"] = str(summary_path)
    summary = {
        "schema": "synctwin.offline_multiview_segmentation.v1",
        "pointcloud": str(pointcloud_path),
        "cameras": str(cameras_path),
        "mask_dir": str(mask_dir),
        "mask_resolution": [width, height],
        "views": len(masks),
        "intrinsics_source": intrinsics_source,
        "fusion": fusion,
        "mask_margin": mask_margin,
        "input_points": int(len(points)),
        "view_selected_points": view_counts,
        "segmented_points": int(combined.sum()),
        "segmented_fraction": float(combined.mean()),
        "outputs": outputs,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEMO_DATA_ROOT,
        help="directory containing scene.glb, cameras.npz, and masks/",
    )
    parser.add_argument("--pointcloud", type=Path)
    parser.add_argument("--cameras", type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--geometry", default="geometry_0")
    parser.add_argument(
        "--intrinsics-source",
        choices=("iphone", "npz-scaled"),
        default="iphone",
    )
    parser.add_argument(
        "--fusion", choices=("intersection", "union"), default="intersection"
    )
    parser.add_argument("--mask-margin", type=int, default=0)
    parser.add_argument("--highlight", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    pointcloud = (args.pointcloud or data_root / "scene.glb").expanduser().resolve()
    cameras = (args.cameras or data_root / "cameras.npz").expanduser().resolve()
    masks = (args.masks or data_root / "masks" / "object1").expanduser().resolve()
    output = (
        args.output
        or OUTPUTS_ROOT / "offline_multiview_segmentation" / "object1.ply"
    ).expanduser().resolve()
    try:
        summary = run(
            pointcloud,
            cameras,
            masks,
            output,
            geometry_name=args.geometry,
            intrinsics_source=args.intrinsics_source,
            fusion=args.fusion,
            mask_margin=args.mask_margin,
            write_highlight=args.highlight,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {error}")
        return 2
    print(json.dumps(summary, indent=2))
    print(f"Object point cloud: {summary['outputs']['object']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
