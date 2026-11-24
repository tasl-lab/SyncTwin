#!/usr/bin/env python3
"""Validate every object path, unit, and cloud/mesh alignment in the memory bank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


ASSET_KEYS = ("pointcloud_path", "downsampled_path", "stl_path", "vhacd_path")


def load_vertices(path: Path) -> np.ndarray:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        geometries = tuple(loaded.geometry.values())
        if not geometries:
            raise ValueError("empty scene")
        vertices = np.vstack([np.asarray(item.vertices) for item in geometries])
    else:
        vertices = np.asarray(loaded.vertices)
    if not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("asset has no finite vertices")
    return vertices.astype(np.float64, copy=False)


def validate_object(root: Path, item: dict) -> list[str]:
    errors: list[str] = []
    paths: dict[str, Path] = {}
    for key in ASSET_KEYS:
        value = item.get(key)
        if not value:
            continue
        path = (root / value).resolve()
        paths[key] = path
        if not path.is_file():
            errors.append(f"{key} missing: {value}")
    if errors:
        return errors

    try:
        cloud = load_vertices(paths["pointcloud_path"])
        mesh = load_vertices(paths["stl_path"])
    except (KeyError, ValueError, OSError) as error:
        return [str(error)]

    cloud_extent = np.ptp(cloud, axis=0)
    mesh_extent = np.ptp(mesh, axis=0)
    if min(cloud_extent) <= 1.0 or max(cloud_extent) >= 5000.0:
        errors.append(f"implausible millimetre cloud extents: {cloud_extent.tolist()}")
    if min(mesh_extent) <= 1.0 or max(mesh_extent) >= 5000.0:
        errors.append(f"implausible millimetre mesh extents: {mesh_extent.tolist()}")

    cloud_center = (cloud.min(axis=0) + cloud.max(axis=0)) / 2.0
    mesh_center = (mesh.min(axis=0) + mesh.max(axis=0)) / 2.0
    center_delta = float(np.linalg.norm(cloud_center - mesh_center))
    object_scale = float(max(np.linalg.norm(cloud_extent), 1.0))
    if center_delta > max(50.0, object_scale * 0.20):
        errors.append(f"cloud/mesh bounding-box centers differ by {center_delta:.2f} mm")
    return errors


def visualize(root: Path, item: dict) -> None:
    try:
        import open3d as o3d
    except ImportError as error:
        raise RuntimeError(
            "Open3D is required only for --visualize-id; install the full "
            "environment from environment.yml"
        ) from error
    cloud = o3d.io.read_point_cloud(str(root / item["pointcloud_path"]))
    mesh = o3d.io.read_triangle_mesh(str(root / item["stl_path"]))
    if cloud.is_empty() or mesh.is_empty():
        raise ValueError("Open3D could not load visualization assets")
    cloud.paint_uniform_color([0.9, 0.3, 0.3])
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.3, 0.5, 0.9])
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=50.0)
    o3d.visualization.draw_geometries(
        [cloud, mesh, frame],
        window_name=f"SyncTwin DB {item['id']}: {item['name']}",
    )


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, default=root / "object_database.json"
    )
    parser.add_argument("--visualize-id", type=int)
    args = parser.parse_args()
    database = args.database.expanduser().resolve()
    root = database.parent
    payload = json.loads(database.read_text(encoding="utf-8"))
    failed = 0
    selected = None
    for item in payload.get("objects", []):
        errors = validate_object(root, item)
        status = "OK" if not errors else "FAILED"
        print(f"[{item['id']}] {item['name']}: {status}")
        for error in errors:
            print(f"  - {error}")
        failed += bool(errors)
        if args.visualize_id == int(item["id"]):
            selected = item
    if args.visualize_id is not None:
        if selected is None:
            raise SystemExit(f"Unknown database ID: {args.visualize_id}")
        visualize(root, selected)
    print(f"Validated {len(payload.get('objects', []))} objects; failures={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
