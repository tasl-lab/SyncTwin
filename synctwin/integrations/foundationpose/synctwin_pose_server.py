#!/usr/bin/env python3
"""FoundationPose RPC server used by SyncTwin's online pipeline.

Run this file inside the official FoundationPose environment/container.  It
loads one shared scorer/refiner pair, creates an estimator per tracking ID and
accepts framed RGB, aligned-depth and mask observations over TCP.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import struct
import time
import traceback
from pathlib import Path

import nvdiffrast.torch as dr
import numpy as np
import torch
import trimesh

from estimater import FoundationPose
from learning.training.predict_pose_refine import PoseRefinePredictor
from learning.training.predict_score import ScorePredictor


MAGIC = b"FPD1"
REQUEST_PREFIX = struct.Struct("!4sIQQQ")
RESPONSE_PREFIX = struct.Struct("!I")


def read_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    while size:
        chunk = connection.recv(size)
        if not chunk:
            raise EOFError("RGB-D stream closed")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def receive_observation(connection: socket.socket):
    prefix = read_exact(connection, REQUEST_PREFIX.size)
    magic, header_size, rgb_size, depth_size, mask_size = REQUEST_PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ValueError("invalid request magic")
    if header_size > 1_000_000 or max(rgb_size, depth_size, mask_size) > 100_000_000:
        raise ValueError("unreasonable packet size")
    metadata = json.loads(read_exact(connection, header_size))
    height, width = int(metadata["height"]), int(metadata["width"])
    expected = (height * width * 3, height * width * 2, height * width)
    if (rgb_size, depth_size, mask_size) != expected:
        raise ValueError("RGB-D payload sizes do not match metadata")
    rgb = np.frombuffer(read_exact(connection, rgb_size), np.uint8).reshape(height, width, 3).copy()
    depth = np.frombuffer(read_exact(connection, depth_size), np.uint16).reshape(height, width).copy()
    mask = np.frombuffer(read_exact(connection, mask_size), np.uint8).reshape(height, width).copy()
    return metadata, rgb, depth, mask


def send_response(connection: socket.socket, payload: dict) -> None:
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    connection.sendall(RESPONSE_PREFIX.pack(len(encoded)) + encoded)


def torch_memory() -> dict:
    return {
        "allocated_mib": torch.cuda.memory_allocated() / (1024 ** 2),
        "reserved_mib": torch.cuda.memory_reserved() / (1024 ** 2),
        "max_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "max_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
    }


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        meshes = tuple(mesh.geometry.values())
        if not meshes:
            raise ValueError(f"empty mesh: {path}")
        mesh = trimesh.util.concatenate(meshes)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"not a triangle mesh: {path}")
    return mesh


def find_assets(root: Path) -> dict[int, Path]:
    assets = {}
    for path in sorted((root / "assets").glob("*_*/tracking_mesh_m.ply")):
        try:
            assets[int(path.parent.name.split("_", 1)[0])] = path
        except ValueError:
            continue
    return assets


def depth_alignment_metrics(points, pose, depth, intrinsics, threshold_mm, max_points=8000):
    points = points[:: max(1, len(points) // max_points)][:max_points]
    camera_points = points @ pose[:3, :3].T + pose[:3, 3]
    camera_points = camera_points[camera_points[:, 2] > 0.001]
    if not len(camera_points):
        return {"depth_samples": 0, "depth_health": "unavailable"}
    projected = camera_points @ intrinsics.T
    uv = np.rint(projected[:, :2] / projected[:, 2:3]).astype(np.int32)
    height, width = depth.shape
    inside = (
        (uv[:, 0] >= 0) & (uv[:, 0] < width) &
        (uv[:, 1] >= 0) & (uv[:, 1] < height)
    )
    uv, z_values = uv[inside], camera_points[inside, 2]
    if not len(uv):
        return {"depth_samples": 0, "depth_health": "unavailable"}
    linear = uv[:, 1].astype(np.int64) * width + uv[:, 0]
    order = np.argsort(linear)
    linear, z_values = linear[order], z_values[order]
    pixels, first = np.unique(linear, return_index=True)
    rendered = np.minimum.reduceat(z_values, first)
    observed = depth.reshape(-1)[pixels]
    valid = (observed > 0.001) & (observed >= rendered - 0.015)
    residual = np.abs(observed[valid] - rendered[valid]) * 1000.0
    if not len(residual):
        return {"depth_samples": 0, "depth_health": "unavailable"}
    inliers = float(np.mean(residual <= threshold_mm) * 100.0)
    median = float(np.median(residual))
    return {
        "depth_samples": int(len(residual)),
        "depth_median_residual_mm": median,
        "depth_inlier_percent": inliers,
        "depth_health": "good" if median <= threshold_mm and inliers >= 35.0 else "warning",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5011)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--register-iterations", type=int, default=5)
    parser.add_argument("--track-iterations", type=int, default=2)
    parser.add_argument("--depth-threshold-mm", type=float, default=35.0)
    parser.add_argument("--min-mask-pixels", type=int, default=50)
    parser.add_argument("--verbose-model", action="store_true")
    args = parser.parse_args()
    args.asset_root = args.asset_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assets = find_assets(args.asset_root)
    if not assets:
        raise FileNotFoundError(f"no tracking meshes below {args.asset_root}")

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    raster_context = dr.RasterizeCudaContext()
    estimators, estimator_ids, model_points = {}, {}, {}
    quiet_stream = open(os.devnull, "w", encoding="utf-8")

    def model_call(callback):
        if args.verbose_model:
            return callback()
        with contextlib.redirect_stdout(quiet_stream), contextlib.redirect_stderr(quiet_stream):
            return callback()

    def build_estimator(tracking_id: int, database_id: int):
        mesh_path = assets.get(database_id)
        if mesh_path is None:
            raise KeyError(f"database ID {database_id} has no FoundationPose asset")
        mesh = load_mesh(mesh_path)
        estimator = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            glctx=raster_context,
            debug=0,
            debug_dir=str(args.output_dir / f"debug_{tracking_id}"),
        )
        estimator.profile_stages = True
        estimators[tracking_id] = estimator
        estimator_ids[tracking_id] = database_id
        model_points[tracking_id] = np.asarray(mesh.vertices)
        return estimator

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    print(
        f"FOUNDATIONPOSE_RPC_READY tcp://{args.host}:{args.port} assets={sorted(assets)}",
        flush=True,
    )
    while True:
        connection, address = server.accept()
        print(f"FoundationPose client connected: {address}", flush=True)
        with connection:
            while True:
                try:
                    metadata, rgb, raw_depth, mask = receive_observation(connection)
                except EOFError:
                    break
                started = time.perf_counter()
                try:
                    tracking_id = int(metadata["tracking_id"])
                    database_id = int(metadata["database_id"])
                    intrinsics = np.asarray(metadata["K"], dtype=np.float64).reshape(3, 3)
                    depth = raw_depth.astype(np.float32) * float(metadata["depth_scale_m"])
                    mask = (mask > 0).astype(np.uint8)
                    is_new = (
                        tracking_id not in estimators or
                        estimator_ids.get(tracking_id) != database_id
                    )
                    estimator = (
                        model_call(lambda: build_estimator(tracking_id, database_id))
                        if is_new else estimators[tracking_id]
                    )
                    operation = "register" if is_new else str(metadata.get("operation", "track"))
                    if operation == "register":
                        if int(mask.sum()) < args.min_mask_pixels:
                            raise ValueError("registration mask has too few pixels")
                        estimator.pose_last = None
                    torch.cuda.synchronize()
                    pose_started = time.perf_counter()
                    if operation == "register":
                        pose = model_call(lambda: estimator.register(
                            K=intrinsics, rgb=rgb, depth=depth, ob_mask=mask,
                            iteration=args.register_iterations,
                        ))
                    else:
                        pose = model_call(lambda: estimator.track_one(
                            rgb=rgb, depth=depth, K=intrinsics,
                            iteration=args.track_iterations,
                        ))
                    torch.cuda.synchronize()
                    pose_ms = (time.perf_counter() - pose_started) * 1000.0
                    pose = np.asarray(pose, dtype=float)
                    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
                        raise ValueError("FoundationPose returned an invalid pose")
                    health = depth_alignment_metrics(
                        model_points[tracking_id], pose, depth, intrinsics,
                        args.depth_threshold_mm,
                    )
                    send_response(connection, {
                        "ok": True,
                        "tracking_id": tracking_id,
                        "database_id": database_id,
                        "operation": operation,
                        "pose_camera_m": pose.tolist(),
                        "pose_quality": 1.0 if health.get("depth_health") == "good" else 0.5,
                        "foundationpose_ms": pose_ms,
                        "total_ms": (time.perf_counter() - started) * 1000.0,
                        "stage_ms": dict(getattr(estimator, "last_stage_timings", {})),
                        "torch_memory": torch_memory(),
                        **health,
                    })
                except Exception as exc:
                    traceback.print_exc()
                    send_response(connection, {
                        "ok": False,
                        "recoverable": not isinstance(exc, KeyError),
                        "error": f"{type(exc).__name__}: {exc}",
                        "total_ms": (time.perf_counter() - started) * 1000.0,
                    })


if __name__ == "__main__":
    raise SystemExit(main())
