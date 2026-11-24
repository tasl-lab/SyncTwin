#!/usr/bin/env python3
"""TCP client and launcher for the FoundationPose Docker pose backend."""

from __future__ import annotations

import json
import os
import signal
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from synctwin.paths import INTEGRATIONS_ROOT, REPOSITORY_ROOT


MAGIC = b"FPD1"
PREFIX = struct.Struct("!4sIQQQ")
RESPONSE_PREFIX = struct.Struct("!I")


def _read_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise EOFError("FoundationPose backend closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class FoundationPoseBackendClient:
    def __init__(self, host="127.0.0.1", port=5011, timeout=30.0):
        self.host = str(host)
        self.port = int(port)
        self.timeout = float(timeout)
        self.connection: Optional[socket.socket] = None
        self.registered_ids = set()

    def connect(self):
        connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.settimeout(self.timeout)
        connection.connect((self.host, self.port))
        self.connection = connection

    def close(self):
        if self.connection is not None:
            try:
                self.connection.close()
            finally:
                self.connection = None

    def reset(self, tracking_id: int):
        self.registered_ids.discard(int(tracking_id))

    def estimate(
        self,
        tracking_id: int,
        database_id: int,
        rgb: np.ndarray,
        depth_raw: np.ndarray,
        mask: np.ndarray,
        intrinsics: Dict,
        depth_scale_m: float,
        force_register: bool = False,
    ) -> Optional[Dict]:
        if self.connection is None:
            raise ConnectionError("FoundationPose backend is not connected")
        tracking_id = int(tracking_id)
        operation = (
            "register"
            if force_register or tracking_id not in self.registered_ids
            else "track"
        )
        K = [
            [float(intrinsics["fx"]), 0.0, float(intrinsics["ppx"])],
            [0.0, float(intrinsics["fy"]), float(intrinsics["ppy"])],
            [0.0, 0.0, 1.0],
        ]
        metadata = {
            "protocol": "synctwin.foundationpose.rpc.v1",
            "tracking_id": tracking_id,
            "database_id": int(database_id),
            "operation": operation,
            "K": K,
            "depth_scale_m": float(depth_scale_m),
        }
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth_raw = np.ascontiguousarray(depth_raw, dtype=np.uint16)
        if mask is None:
            if operation == "register":
                raise ValueError("FoundationPose register requires a mask")
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        else:
            mask = np.ascontiguousarray(mask > 0, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape HxWx3")
        if depth_raw.shape != rgb.shape[:2] or mask.shape != rgb.shape[:2]:
            raise ValueError("RGB, aligned depth and mask resolutions differ")
        metadata.update({
            "height": int(rgb.shape[0]),
            "width": int(rgb.shape[1]),
        })
        encoded = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        packet = (
            PREFIX.pack(MAGIC, len(encoded), rgb.nbytes, depth_raw.nbytes, mask.nbytes)
            + encoded + rgb.tobytes() + depth_raw.tobytes() + mask.tobytes()
        )
        self.connection.sendall(packet)
        response_size = RESPONSE_PREFIX.unpack(
            _read_exact(self.connection, RESPONSE_PREFIX.size)
        )[0]
        if response_size > 4_000_000:
            raise ValueError("unreasonable FoundationPose response size")
        response = json.loads(_read_exact(self.connection, response_size))
        if not response.get("ok"):
            # A failed track must be followed by a full register.  Keeping the
            # local registered flag would otherwise make every later frame call
            # track again with invalid server-side state.
            self.registered_ids.discard(tracking_id)
            if response.get("recoverable", True):
                return None
            raise RuntimeError(response.get("error", "FoundationPose backend failed"))
        pose_m = np.asarray(response["pose_camera_m"], dtype=float).reshape(4, 4)
        if not np.all(np.isfinite(pose_m)):
            return None
        self.registered_ids.add(tracking_id)
        pose_mm = pose_m.copy()
        pose_mm[:3, 3] *= 1000.0
        return {
            "object_id": tracking_id,
            "T_complete2partial": pose_mm.tolist(),
            "T_partial2complete": np.linalg.inv(pose_mm).tolist(),
            "fitness": float(response.get("pose_quality", 1.0)),
            "rmse": float(response.get("depth_median_residual_mm") or 0.0),
            "algorithm": f"foundationpose_{response.get('operation', operation)}",
            "foundationpose_stage_ms": response.get("stage_ms", {}),
            "foundationpose_torch": response.get("torch_memory", {}),
            "depth_health": response.get("depth_health"),
            "computation_time": float(response.get("total_ms", 0.0)) / 1000.0,
            "sampling": {},
        }


def launch_foundationpose_server(
    root: str | Path,
    data_dir: str | Path,
    host: str,
    port: int,
    output_dir: str | Path,
    timeout: float = 300.0,
):
    root = Path(root).expanduser().resolve()
    data_dir = Path(data_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    runner = REPOSITORY_ROOT / "scripts" / "run_foundationpose_server.sh"
    server_script = (
        INTEGRATIONS_ROOT / "foundationpose" /
        "synctwin_pose_server.py"
    )
    asset_root = data_dir / "synctwin_assets"
    if not root.is_dir():
        raise FileNotFoundError(
            f"FoundationPose checkout not found: {root}; run scripts/setup_models.sh foundationpose"
        )
    if not runner.is_file() or not server_script.is_file():
        raise FileNotFoundError("SyncTwin FoundationPose adapter is incomplete")
    if not any((asset_root / "assets").glob("*_*/tracking_mesh_m.ply")):
        raise FileNotFoundError(
            f"No FoundationPose assets under {asset_root}; run "
            "python -m synctwin.integrations.foundationpose.export_assets first"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "foundationpose_backend.log"
    log_handle = log_path.open("w", encoding="utf-8")
    environment = os.environ.copy()
    environment.update({
        "FOUNDATIONPOSE_CONTAINER": "synctwin-foundationpose-backend",
        "FOUNDATIONPOSE_ROOT": str(root),
        "FOUNDATIONPOSE_DATA_DIR": str(data_dir),
    })
    container_name = environment["FOUNDATIONPOSE_CONTAINER"]
    command = [
        "bash", str(runner),
        "--host", str(host), "--port", str(port),
        "--asset-root", "/data/synctwin_assets",
        "--output-dir", "/data/backend_output",
    ]
    process = subprocess.Popen(
        command,
        cwd=str(REPOSITORY_ROOT),
        env=environment,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )
    deadline = time.monotonic() + float(timeout)
    ready_token = "FOUNDATIONPOSE_RPC_READY"
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                raise RuntimeError(f"FoundationPose server exited:\n{tail}")
            try:
                if ready_token in log_path.read_text(encoding="utf-8", errors="replace"):
                    return {
                        "process": process,
                        "log_handle": log_handle,
                        "log_path": log_path,
                        "container_name": container_name,
                    }
            except OSError:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"FoundationPose startup exceeded {timeout:g}s; log={log_path}")
    except Exception:
        stop_foundationpose_server({
            "process": process,
            "log_handle": log_handle,
            "container_name": container_name,
        })
        raise


def stop_foundationpose_server(handle):
    if not handle:
        return
    process = handle.get("process")
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=15)
        except Exception:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
    container_name = handle.get("container_name")
    if container_name:
        subprocess.run(
            ["docker", "rm", "-f", str(container_name)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    log_handle = handle.get("log_handle")
    if log_handle is not None:
        log_handle.close()
