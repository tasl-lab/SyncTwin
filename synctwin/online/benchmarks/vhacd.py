#!/usr/bin/env python3
"""Benchmark true V-HACD and SyncTwin's current live multi-hull proxy."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import trimesh
from sklearn.cluster import KMeans

from synctwin.paths import MEMORY_BANK_ROOT, OUTPUTS_ROOT

DEFAULT_ASSETS = [
    ("bottle", MEMORY_BANK_ROOT / "objects/bottle/visual_mesh_mm.stl"),
    ("chips_can", MEMORY_BANK_ROOT / "objects/chips_can/visual_mesh_mm.stl"),
    ("cookie_box", MEMORY_BANK_ROOT / "objects/cookie_box/visual_mesh_mm.stl"),
    ("ketchup", MEMORY_BANK_ROOT / "objects/ketchup/visual_mesh_mm.stl"),
    ("large_box", MEMORY_BANK_ROOT / "objects/large_box/visual_mesh_mm.stl"),
    ("shelf", MEMORY_BANK_ROOT / "objects/shelf/visual_mesh_mm.stl"),
]
DEFAULT_POINT_CLOUDS = [
    ("bottle", MEMORY_BANK_ROOT / "objects/bottle/model_3mm.ply"),
    ("chips_can", MEMORY_BANK_ROOT / "objects/chips_can/model_3mm.ply"),
    ("cookie_box", MEMORY_BANK_ROOT / "objects/cookie_box/model_5mm.ply"),
    ("ketchup", MEMORY_BANK_ROOT / "objects/ketchup/model_3mm.ply"),
    ("large_box", MEMORY_BANK_ROOT / "objects/large_box/model_6mm.ply"),
    ("shelf", MEMORY_BANK_ROOT / "objects/shelf/model_12mm.ply"),
]


def stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"no triangle mesh in {path}")
        return trimesh.util.concatenate(meshes)
    return loaded


def current_multihull_proxy(points: np.ndarray, max_hulls: int = 8) -> list[trimesh.Trimesh]:
    """Match IntegratedRealtimePipelineGPU._generate_multiple_convex_hulls."""
    n_points = len(points)
    if n_points < 100:
        n_clusters = 2
    elif n_points < 500:
        n_clusters = min(3, max_hulls)
    elif n_points < 2000:
        n_clusters = min(5, max_hulls)
    else:
        n_clusters = min(max_hulls, 8)
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(points)
    hulls = []
    for index in range(n_clusters):
        cluster = points[labels == index]
        if len(cluster) >= 4:
            hull = trimesh.PointCloud(vertices=cluster).convex_hull
            if len(hull.vertices) >= 4 and len(hull.faces) >= 4:
                hulls.append(hull)
    return hulls


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resolution", type=int, default=400_000)
    parser.add_argument("--max-convex-hulls", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS_ROOT / "benchmarks" / "vhacd.json",
    )
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("repeats must be positive")

    records: dict[str, Any] = {
        "schema_version": 1,
        "configuration": {
            "repeats": args.repeats,
            "vhacd_resolution": args.resolution,
            "max_convex_hulls": args.max_convex_hulls,
        },
        "true_vhacd": {},
        "current_runtime_proxy": {},
    }

    for name, path in DEFAULT_ASSETS:
        mesh = load_mesh(path)
        elapsed: list[float] = []
        hull_counts: list[int] = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            hulls = mesh.convex_decomposition(
                maxConvexHulls=args.max_convex_hulls,
                resolution=args.resolution,
            )
            elapsed.append((time.perf_counter() - started) * 1000.0)
            hull_counts.append(len(hulls))
        records["true_vhacd"][name] = {
            "path": str(path),
            "input_vertices": int(len(mesh.vertices)),
            "input_faces": int(len(mesh.faces)),
            "hulls": hull_counts,
            "samples_ms": elapsed,
            "time_ms": stats(elapsed),
        }
        print(f"V-HACD {name}: {stats(elapsed)['mean']:.1f} ms, hulls={hull_counts}", flush=True)

    for name, path in DEFAULT_POINT_CLOUDS:
        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points)
        elapsed = []
        hull_counts = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            hulls = current_multihull_proxy(points)
            elapsed.append((time.perf_counter() - started) * 1000.0)
            hull_counts.append(len(hulls))
        records["current_runtime_proxy"][name] = {
            "path": str(path),
            "input_points": int(len(points)),
            "hulls": hull_counts,
            "samples_ms": elapsed,
            "time_ms": stats(elapsed),
        }
        print(f"Proxy {name}: {stats(elapsed)['mean']:.1f} ms, hulls={hull_counts}", flush=True)

    true_values = [item["time_ms"]["mean"] for item in records["true_vhacd"].values()]
    proxy_values = [item["time_ms"]["mean"] for item in records["current_runtime_proxy"].values()]
    true_run_values = [
        value for item in records["true_vhacd"].values() for value in item["samples_ms"]
    ]
    proxy_run_values = [
        value
        for item in records["current_runtime_proxy"].values()
        for value in item["samples_ms"]
    ]
    records["across_assets_mean_of_means_ms"] = {
        "true_vhacd": stats(true_values),
        "current_runtime_proxy": stats(proxy_values),
    }
    records["pooled_across_all_runs_ms"] = {
        "true_vhacd": stats(true_run_values),
        "current_runtime_proxy": stats(proxy_run_values),
    }
    records["notes"] = [
        "True V-HACD uses vhacdx through trimesh and runs on CPU.",
        "The current live unseen-object path uses K-means plus convex hulls, not V-HACD.",
        "Mesh and point-cloud inputs differ, so the two rows describe implementation cost rather than algorithmic quality equivalence.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
