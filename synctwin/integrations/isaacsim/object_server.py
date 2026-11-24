#!/usr/bin/env python3
"""Display objects streamed by ``synctwin.online.run_pipeline``.

Run this file in the ``isaacsim`` conda environment.  It accepts the client's
newline-delimited TCP messages on port 5007 and performs all USD stage changes
on Isaac Sim's main thread.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5007)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--simulation-hz", type=float, default=60.0)
    parser.add_argument("--render-rate-hz", type=float, default=30.0)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument(
        "--quaternion-order", choices=("wxyz", "xyzw"), default="wxyz",
        help="quaternion order received over TCP",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="validate the environment without starting Isaac Sim",
    )
    parser.add_argument(
        "--enable-curobo", action="store_true",
        help="initialize a cuRobo MotionGen instance inside the Isaac process",
    )
    parser.add_argument(
        "--curobo-robot", default="franka.yml",
        help="cuRobo robot YAML name or path (default: franka.yml)",
    )
    parser.add_argument(
        "--curobo-world", default="collision_table.yml",
        help="cuRobo world YAML name or path (default: collision_table.yml)",
    )
    parser.add_argument(
        "--curobo-no-warmup", action="store_true",
        help="construct MotionGen without CUDA graph warmup",
    )
    parser.add_argument(
        "--curobo-track-objects-as-obstacles", action="store_true",
        help="add streamed object meshes to the cuRobo collision world",
    )
    parser.add_argument("--gpu-profile-output")
    parser.add_argument("--gpu-profile-interval", type=float, default=0.5)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.simulation_hz <= 0 or args.render_rate_hz <= 0:
        parser.error("simulation/render rates must be positive")
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    if args.gpu_profile_interval <= 0:
        parser.error("--gpu-profile-interval must be positive")
    return args


def safe_prim_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"object_{cleaned}"
    return cleaned


def checked_vector(value: Any, length: int, field: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (length,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{field} must contain {length} finite numbers")
    return vector


def quaternion_to_wxyz(value: Any, order: str) -> np.ndarray:
    quaternion = checked_vector(value, 4, "quaternion")
    if order == "xyzw":
        quaternion = quaternion[[3, 0, 1, 2]]
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-8:
        raise ValueError("quaternion must be non-zero")
    return quaternion / norm


def open_server(host: str, port: int) -> socket.socket:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(5)
    server.setblocking(False)
    return server


def process_gpu_memory_mib(pid: int) -> float:
    """Return NVML-accounted memory for a PID without an extra dependency."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        total = 0.0
        for line in completed.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 2 and int(fields[0]) == pid:
                total += float(fields[1])
        return total
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def preflight(args: argparse.Namespace) -> int:
    requirements = {
        "isaacsim": importlib.util.find_spec("isaacsim") is not None,
        "trimesh": importlib.util.find_spec("trimesh") is not None,
        "numpy": importlib.util.find_spec("numpy") is not None,
    }
    if args.enable_curobo:
        requirements["curobo"] = importlib.util.find_spec("curobo") is not None
    print("🔎 Isaac Sim object server environment")
    for name, available in requirements.items():
        print(f"  {'✅' if available else '❌'} {name}")
    return 0 if all(requirements.values()) else 1


def main() -> int:
    args = parse_args()
    if args.check_only:
        return preflight(args)

    # Isaac modules which interact with Kit must be imported after SimulationApp.
    from isaacsim import SimulationApp

    simulation_app = SimulationApp(
        {"headless": args.headless, "width": args.width, "height": args.height}
    )

    import trimesh
    from pxr import Gf, UsdGeom
    from isaacsim.core.api import World

    world = World(
        physics_dt=1.0 / args.simulation_hz,
        rendering_dt=1.0 / args.render_rate_hz,
        stage_units_in_meters=1.0,
    )
    stage = world.stage
    world_prim = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world_prim)
    stage.DefinePrim("/World/TrackedObjects", "Xform")
    world.scene.add_default_ground_plane()
    world.reset()

    isaac_memory_before_curobo = process_gpu_memory_mib(os.getpid())
    torch_memory_baseline_mib = 0.0

    motion_gen = None
    curobo_world = None
    curobo_dynamic_meshes = {}
    if args.enable_curobo:
        import torch
        from curobo.geom.types import Mesh as CuroboMesh, WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose as CuroboPose
        from curobo.util_file import (
            get_world_configs_path, join_path, load_yaml,
        )
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        tensor_args = TensorDeviceType(device=torch.device("cuda:0"))
        torch_memory_baseline_mib = torch.cuda.memory_reserved() / (1024 ** 2)
        world_value = args.curobo_world
        world_path = Path(world_value).expanduser()
        if world_path.is_file():
            world_data = load_yaml(str(world_path.resolve()))
        else:
            world_data = load_yaml(join_path(get_world_configs_path(), world_value))
        curobo_world = WorldConfig.from_dict(world_data)
        print(
            f"🤖 Initializing cuRobo: robot={args.curobo_robot}, "
            f"world={args.curobo_world}",
            flush=True,
        )
        motion_gen_config = MotionGenConfig.load_from_robot_config(
            args.curobo_robot,
            curobo_world,
            tensor_args,
            collision_cache={"obb": 64, "mesh": 128},
        )
        motion_gen = MotionGen(motion_gen_config)
        if not args.curobo_no_warmup:
            print("🔥 Warming up cuRobo MotionGen...", flush=True)
            motion_gen.warmup(enable_graph=True, warmup_js_trajopt=False)
        print("✅ CUROBO_READY", flush=True)

    memory_after_curobo = process_gpu_memory_mib(os.getpid())
    gpu_profile = {
        "pid": os.getpid(),
        "sample_interval_seconds": args.gpu_profile_interval,
        "attribution_note": (
            "Isaac Sim and cuRobo share one CUDA process. cuRobo process_delta is "
            "the NVML increase across initialization; cuRobo torch values are "
            "PyTorch allocator deltas from the post-Isaac baseline. They are useful "
            "estimates, not exact module accounting."
        ),
        "initialization": {
            "isaac_before_curobo_mib": isaac_memory_before_curobo,
            "combined_after_curobo_mib": memory_after_curobo,
            "curobo_process_delta_mib": max(
                0.0, memory_after_curobo - isaac_memory_before_curobo
            ),
            "curobo_enabled": bool(args.enable_curobo),
            "curobo_warmup": bool(args.enable_curobo and not args.curobo_no_warmup),
        },
        "samples": [],
    }

    server = open_server(args.host, args.port)
    clients: dict[socket.socket, bytearray] = {}
    objects: dict[str, tuple[Any, Any, Path]] = {}
    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def remove_client(client: socket.socket) -> None:
        clients.pop(client, None)
        try:
            client.close()
        except OSError:
            pass

    def add_object(message: dict[str, Any]) -> None:
        name = str(message.get("object_name", "")).strip()
        if not name:
            raise ValueError("object_name is required")
        mesh_path = Path(str(message.get("file_path", ""))).expanduser().resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(f"mesh does not exist: {mesh_path}")

        loaded = trimesh.load(mesh_path, process=False, force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.to_mesh()
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
            raise ValueError(f"not a triangle mesh: {mesh_path}")

        scale = checked_vector(message.get("scale", [0.001] * 3), 3, "scale")
        prim_path = f"/World/TrackedObjects/{safe_prim_name(name)}"
        if name in objects:
            stage.RemovePrim(prim_path)

        xform = UsdGeom.Xform.Define(stage, prim_path)
        translate_op = xform.AddTranslateOp()
        orient_op = xform.AddOrientOp()
        mesh_prim = UsdGeom.Mesh.Define(stage, f"{prim_path}/Mesh")

        points = np.asarray(loaded.vertices, dtype=np.float32) * scale
        faces = np.asarray(loaded.faces, dtype=np.int32).reshape(-1, 3)
        mesh_prim.GetPointsAttr().Set(points.tolist())
        mesh_prim.GetFaceVertexCountsAttr().Set([3] * len(faces))
        mesh_prim.GetFaceVertexIndicesAttr().Set(faces.reshape(-1).tolist())
        mesh_prim.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.65, 0.95)])
        mesh_prim.CreateDoubleSidedAttr(True)
        objects[name] = (translate_op, orient_op, mesh_path)
        update_pose(message)
        if motion_gen is not None and args.curobo_track_objects_as_obstacles:
            position = checked_vector(message.get("position"), 3, "position")
            quaternion = quaternion_to_wxyz(
                message.get("quaternion"), args.quaternion_order
            )
            curobo_dynamic_meshes[name] = CuroboMesh(
                name=name,
                pose=[*position.tolist(), *quaternion.tolist()],
                vertices=points.tolist(),
                faces=faces.reshape(-1).tolist(),
            )
            dynamic_world = WorldConfig(
                cuboid=list(curobo_world.cuboid or []),
                sphere=list(curobo_world.sphere or []),
                capsule=list(curobo_world.capsule or []),
                cylinder=list(curobo_world.cylinder or []),
                mesh=list(curobo_world.mesh or []) + list(curobo_dynamic_meshes.values()),
            )
            motion_gen.update_world(dynamic_world)
            print(f"🧱 cuRobo obstacle added: {name}", flush=True)
        print(f"✅ IMPORTED {name}: {mesh_path}", flush=True)

    def update_pose(message: dict[str, Any]) -> None:
        name = str(message.get("object_name", "")).strip()
        if name not in objects:
            raise KeyError(f"object has not been imported: {name}")
        position = checked_vector(message.get("position"), 3, "position")
        quaternion = quaternion_to_wxyz(
            message.get("quaternion"), args.quaternion_order
        )
        translate_op, orient_op, _path = objects[name]
        translate_op.Set(Gf.Vec3d(*position.tolist()))
        orient_op.Set(
            Gf.Quatf(float(quaternion[0]), Gf.Vec3f(*quaternion[1:].tolist()))
        )
        if motion_gen is not None and name in curobo_dynamic_meshes:
            curobo_pose = CuroboPose.from_list(
                [*position.tolist(), *quaternion.tolist()], tensor_args
            )
            motion_gen.world_coll_checker.update_obstacle_pose(
                name=name,
                w_obj_pose=curobo_pose,
                update_cpu_reference=True,
            )

    def process_message(message: dict[str, Any]) -> None:
        message_type = message.get("type")
        if message_type == "import_object":
            add_object(message)
        elif message_type == "update_pose":
            update_pose(message)
        else:
            raise ValueError(f"unknown message type: {message_type!r}")

    started_at = time.monotonic()
    next_gpu_sample_at = started_at
    print(
        f"🌐 ISAAC_OBJECT_SERVER_READY tcp://{args.host}:{args.port} "
        f"quaternion={args.quaternion_order}",
        flush=True,
    )

    try:
        while simulation_app.is_running() and not stop_requested:
            while True:
                try:
                    client, address = server.accept()
                except BlockingIOError:
                    break
                client.setblocking(False)
                clients[client] = bytearray()
                print(f"📡 client connected: {address}", flush=True)

            for client, buffer in list(clients.items()):
                try:
                    chunk = client.recv(65536)
                except BlockingIOError:
                    continue
                except OSError:
                    remove_client(client)
                    continue
                if not chunk:
                    remove_client(client)
                    continue
                buffer.extend(chunk)
                while b"\n" in buffer:
                    raw_message, _, remainder = buffer.partition(b"\n")
                    buffer[:] = remainder
                    if not raw_message.strip():
                        continue
                    try:
                        process_message(json.loads(raw_message.decode("utf-8")))
                    except Exception as e:
                        print(f"❌ rejected message: {e}", flush=True)

            world.step(render=not args.headless)
            now = time.monotonic()
            if args.gpu_profile_output and now >= next_gpu_sample_at:
                torch_allocated_mib = 0.0
                torch_reserved_mib = 0.0
                if args.enable_curobo:
                    torch_allocated_mib = torch.cuda.memory_allocated() / (1024 ** 2)
                    torch_reserved_mib = torch.cuda.memory_reserved() / (1024 ** 2)
                process_memory_mib = process_gpu_memory_mib(os.getpid())
                curobo_reserved_delta = max(
                    0.0, torch_reserved_mib - torch_memory_baseline_mib
                )
                gpu_profile["samples"].append({
                    "elapsed_seconds": now - started_at,
                    "process_memory_mib": process_memory_mib,
                    "curobo_torch_allocated_mib": max(
                        0.0, torch_allocated_mib - torch_memory_baseline_mib
                    ),
                    "curobo_torch_reserved_mib": curobo_reserved_delta,
                    "estimated_isaac_other_mib": max(
                        0.0, process_memory_mib - curobo_reserved_delta
                    ),
                })
                next_gpu_sample_at = now + args.gpu_profile_interval
            if args.max_seconds and time.monotonic() - started_at >= args.max_seconds:
                break
    finally:
        for client in list(clients):
            remove_client(client)
        server.close()
        if args.gpu_profile_output:
            profile_path = Path(args.gpu_profile_output).expanduser().resolve()
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            for key in (
                "process_memory_mib", "curobo_torch_allocated_mib",
                "curobo_torch_reserved_mib", "estimated_isaac_other_mib",
            ):
                values = [sample[key] for sample in gpu_profile["samples"]]
                if values:
                    gpu_profile.setdefault("summary", {})[key] = {
                        "mean": float(np.mean(values)),
                        "p95": float(np.percentile(values, 95)),
                        "max": float(np.max(values)),
                    }
            with profile_path.open("w", encoding="utf-8") as output_file:
                json.dump(gpu_profile, output_file, ensure_ascii=False, indent=2)
            print(f"💾 Isaac/cuRobo GPU统计已保存: {profile_path}", flush=True)
        simulation_app.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
