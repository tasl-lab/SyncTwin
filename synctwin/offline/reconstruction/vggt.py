#!/usr/bin/env python3
"""Reconstruct a colored scene cloud and cameras with the external VGGT package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="facebook/VGGT-1B")
    parser.add_argument(
        "--confidence-percentile",
        type=float,
        default=25.0,
        help="discard the lowest-confidence depth predictions",
    )
    parser.add_argument("--max-points", type=int, default=1_500_000)
    args = parser.parse_args()
    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    except ImportError as error:
        raise SystemExit(
            "VGGT is not installed. Run scripts/setup_models.sh vggt first."
        ) from error

    image_dir = args.images.expanduser().resolve()
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"No input images found in {image_dir}")
    output = args.output.expanduser().resolve()
    processed_dir = output / "images"
    processed_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device} for {len(image_paths)} views")
    images = load_and_preprocess_images([str(path) for path in image_paths]).to(device)
    model = VGGT.from_pretrained(args.model).to(device).eval()
    autocast_enabled = device == "cuda"
    with torch.inference_mode(), torch.autocast(
        device_type=device,
        dtype=torch.bfloat16,
        enabled=autocast_enabled,
    ):
        predictions = model(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(
            predictions["pose_enc"], images.shape[-2:]
        )
        world_points = unproject_depth_map_to_point_map(
            predictions["depth"], extrinsic, intrinsic
        )

    rgb = np.moveaxis(as_numpy(images), 1, -1)
    rgb = np.clip(rgb, 0.0, 1.0)
    points = as_numpy(world_points)
    depth = as_numpy(predictions["depth"])
    confidence = as_numpy(
        predictions.get("depth_conf", np.ones(depth.shape[:-1], dtype=np.float32))
    )
    if confidence.ndim == 4:
        confidence = confidence[..., 0]
    if points.ndim == 5 and points.shape[0] == 1:
        points = points[0]
    if rgb.ndim == 5 and rgb.shape[0] == 1:
        rgb = rgb[0]
    if depth.ndim == 5 and depth.shape[0] == 1:
        depth = depth[0]
    if confidence.ndim == 4 and confidence.shape[0] == 1:
        confidence = confidence[0]

    cutoff = np.nanpercentile(confidence, args.confidence_percentile)
    keep = (
        np.isfinite(points).all(axis=-1)
        & np.isfinite(confidence)
        & (confidence >= cutoff)
    )
    cloud_points = points[keep]
    cloud_colors = (rgb[keep] * 255).astype(np.uint8)
    if len(cloud_points) > args.max_points:
        indices = np.linspace(
            0, len(cloud_points) - 1, args.max_points, dtype=np.int64
        )
        cloud_points = cloud_points[indices]
        cloud_colors = cloud_colors[indices]

    scene = trimesh.Scene(
        trimesh.points.PointCloud(vertices=cloud_points, colors=cloud_colors)
    )
    scene_path = output / "scene.glb"
    scene.export(scene_path)
    np.savez_compressed(
        output / "predictions.npz",
        extrinsic=as_numpy(extrinsic),
        intrinsic=as_numpy(intrinsic),
        depth=depth,
        depth_conf=confidence,
        source_images=np.asarray([path.name for path in image_paths]),
    )
    for index, image in enumerate(rgb):
        Image.fromarray((image * 255).astype(np.uint8)).save(
            processed_dir / f"{index:05d}.jpg",
            quality=95,
        )
    metadata = {
        "schema": "synctwin.vggt_reconstruction.v1",
        "model": args.model,
        "device": device,
        "source_images": [path.name for path in image_paths],
        "processed_resolution": list(rgb.shape[1:3][::-1]),
        "confidence_percentile": args.confidence_percentile,
        "confidence_cutoff": float(cutoff),
        "exported_points": int(len(cloud_points)),
        "units": "VGGT reconstruction units; calibrate before robot use",
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Scene: {scene_path}")
    print(f"Cameras: {output / 'predictions.npz'}")
    print(f"Processed images: {processed_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
