#!/usr/bin/env python3
"""Automated live-camera benchmark for the SyncTwin paper runtime table."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from synctwin.paths import (
    INTEGRATIONS_ROOT,
    MEMORY_BANK_ROOT,
    OUTPUTS_ROOT,
    REPOSITORY_ROOT,
    THIRD_PARTY_ROOT,
)
from synctwin.online.backends.foundationpose import (
    launch_foundationpose_server,
    stop_foundationpose_server,
)
from synctwin.online.components.profiling import GpuUsageProfiler
from synctwin.online.run_pipeline import IntegratedRealtimePipelineGPUIsaac
from synctwin.online.benchmarks.recovery_smoke import (
    SMALL_CHECKPOINT,
    SMALL_CONFIG,
    _best_database_detection,
    _capture,
    _estimate_pose,
    _valid_mask,
)

def stats(values):
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return None
    return {
        "n": int(array.size),
        "mean_ms": float(np.mean(array)),
        "sd_ms": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
    }


def _port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def launch_isaac_curobo(args, output_dir):
    if _port_open(args.isaac_host, args.isaac_port):
        raise RuntimeError(f"{args.isaac_host}:{args.isaac_port} is already in use")
    log_path = output_dir / f"isaac_curobo_{args.pose_backend}.log"
    profile_path = output_dir / f"isaac_curobo_{args.pose_backend}_gpu.json"
    log_handle = log_path.open("w", encoding="utf-8")
    command = [
        "conda", "run", "--no-capture-output", "-n", args.isaac_env,
        "python", str(INTEGRATIONS_ROOT / "isaacsim" / "object_server.py"),
        "--host", "0.0.0.0", "--port", str(args.isaac_port),
        "--headless", "--enable-curobo",
        "--curobo-robot", args.curobo_robot,
        "--curobo-world", args.curobo_world,
        "--curobo-track-objects-as-obstacles",
        "--gpu-profile-output", str(profile_path),
        "--gpu-profile-interval", str(args.gpu_interval),
    ]
    process = subprocess.Popen(
        command,
        cwd=str(REPOSITORY_ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )
    deadline = time.monotonic() + args.isaac_startup_timeout
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                raise RuntimeError(f"Isaac/cuRobo exited during startup:\n{tail}")
            if _port_open(args.isaac_host, args.isaac_port):
                return {
                    "process": process,
                    "log_handle": log_handle,
                    "log_path": log_path,
                    "profile_path": profile_path,
                }
            time.sleep(0.5)
        raise TimeoutError(f"Isaac/cuRobo startup exceeded {args.isaac_startup_timeout}s")
    except BaseException:
        stop_isaac_curobo({"process": process, "log_handle": log_handle})
        raise


def stop_isaac_curobo(handle):
    if not handle:
        return
    process = handle.get("process")
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    log_handle = handle.get("log_handle")
    if log_handle is not None:
        log_handle.close()


def pose_to_robot(pipeline, pose):
    transform = np.asarray(pose["T_complete2partial"], dtype=float)
    position_mm = transform[:3, 3]
    quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return pipeline.transform_pose_to_robot_frame(position_mm, quaternion)


def send_pose(pipeline, obj_id, database_id, pose):
    if not pipeline.isaac_connected:
        return False
    position, quaternion = pose_to_robot(pipeline, pose)
    mesh = pipeline.object_database[database_id]["stl_path"]
    return pipeline.send_object_to_isaac(
        obj_id, position.tolist(), quaternion.tolist(), mesh
    )


def estimate_foundationpose(pipeline, obj_id, database_id, color, depth, intrinsics, mask):
    """Run FoundationPose directly from RGB-D.

    The mask is consumed only when the backend selects ``register``.  Once the
    object is registered, the server executes ``track_one`` and ignores the
    mask.  In particular, this helper performs neither SAM2 propagation nor
    Open3D point-cloud extraction.
    """
    started = time.perf_counter()
    pose = pipeline.foundationpose_client.estimate(
        tracking_id=obj_id,
        database_id=database_id,
        rgb=color,
        depth_raw=depth,
        mask=mask,
        intrinsics=intrinsics,
        depth_scale_m=pipeline.depth_scale_m,
    )
    return pose, (time.perf_counter() - started) * 1000.0


def phase_gpu_memory(samples, start_time, end_time):
    component_names = {
        "synctwin_client_sam2_yolo",
        "foundationpose",
        "isaacsim+curobo",
        "isaacsim",
        "curobo",
    }
    values = []
    per_component = {}
    for sample in samples:
        if not start_time <= sample["timestamp"] <= end_time:
            continue
        components = sample.get("components", {})
        values.append(sum(components.get(name, 0.0) for name in component_names))
        for name in component_names:
            per_component.setdefault(name, []).append(components.get(name, 0.0))
    if not values:
        return None
    array = np.asarray(values, dtype=float) / 1024.0
    return {
        "n": int(array.size),
        "mean_gib": float(np.mean(array)),
        "sd_gib": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "peak_gib": float(np.max(array)),
        "components_mean_gib": {
            name: float(np.mean(component_values) / 1024.0)
            for name, component_values in sorted(per_component.items())
            if any(component_values)
        },
        "note": "Excludes unrelated GPU processes; GiB = MiB / 1024.",
    }


def run(args):
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gpu_path = output_path.with_name(output_path.stem + "_gpu.json")
    gpu_profiler = GpuUsageProfiler(args.gpu_interval, str(gpu_path))
    gpu_profiler.start()
    gpu_profiler.mark_event("benchmark_start", pose_backend=args.pose_backend)

    isaac_handle = None
    foundationpose_handle = None
    pipeline = None
    raw = {
        "camera_preprocessing_ms": [],
        "sam2_tracking_ms": [],
        "foundationpose_tracking_ms": [],
        "pointcloud_extraction_ms": [],
        "database_match_ms": [],
        "pose_estimation_ms": [],
        "pose_decode_ms": [],
        "digital_twin_client_send_ms": [],
        "e2e_observation_to_pose_publish_ms": [],
        "frame_loop_including_camera_wait_ms": [],
        "detection_initial_recovery_ms": [],
        "segmentation_initial_recovery_ms": [],
        "object_registration_initial_recovery_ms": [],
        "icp_reacquisition_initial_recovery_ms": [],
        "recovery_total_ms": [],
        "recovery_detection_match_ms": [],
    }
    report = {
        "schema": "synctwin.runtime_table_benchmark.v2",
        "pose_backend": args.pose_backend,
        "database_id": args.database_id,
        "tracking_frames_requested": args.tracking_frames,
        "tracking_warmup_frames": args.warmup_frames,
        "recovery_repeats_requested": args.recovery_repeats,
        "isaac_curobo_enabled": not args.no_isaac_curobo,
        "success": False,
        "limitations": [
            "Digital-twin time is client TCP send/enqueue only; the current protocol has no server ACK.",
            "cuRobo MotionGen is initialized and its obstacle world is updated, but no replanning request is implemented.",
            "E2E ends at pose publish, not physical robot action.",
            "Recovery is a reproducible forced-loss test with the object kept visible.",
            "FoundationPose steady tracking calls track_one directly without SAM2 propagation or point-cloud extraction.",
            "Camera preprocessing includes blocking acquisition/frame pacing at the configured 30 FPS.",
        ],
    }
    tracking_start = tracking_end = recovery_start = recovery_end = None
    tracking_failures = 0
    recovery_failures = 0
    try:
        if not args.no_isaac_curobo:
            isaac_handle = launch_isaac_curobo(args, output_path.parent)
            gpu_profiler.mark_event("isaac_curobo_ready")

        if args.pose_backend == "foundationpose":
            foundationpose_handle = launch_foundationpose_server(
                root=args.foundationpose_root,
                data_dir=args.foundationpose_data_dir,
                host=args.foundationpose_host,
                port=args.foundationpose_port,
                output_dir=Path(args.foundationpose_data_dir) / "synctwin_backend_output",
                timeout=args.foundationpose_startup_timeout,
            )
            gpu_profiler.mark_event("foundationpose_ready")

        pipeline = IntegratedRealtimePipelineGPUIsaac(
            camera_width=640,
            camera_height=480,
            camera_fps=30,
            sam2_model=SMALL_CONFIG,
            sam2_checkpoint=str(SMALL_CHECKPOINT),
            object_database_path=str(MEMORY_BANK_ROOT / "object_database.json"),
            isaac_host=args.isaac_host,
            isaac_port=args.isaac_port,
            connect_isaac=not args.no_isaac_curobo,
            cpu_icp_voxel_size_mm=args.icp_voxel_size_mm,
            cpu_icp_mode="colored",
            icp_backend="cpu",
            database_object_id=args.database_id,
            profile_interval=0,
            profile_output=None,
            pose_backend=args.pose_backend,
            recovery_detector="yolo",
            yolo_enabled_database_ids=(1, 3, 4),
            show_yolo_boxes=False,
            foundationpose_host=args.foundationpose_host,
            foundationpose_port=args.foundationpose_port,
            foundationpose_timeout=args.foundationpose_timeout,
            gpu_profiler=gpu_profiler,
        )
        gpu_profiler.mark_event("client_ready")

        initial_detection_errors = []
        for initial_attempt in range(1, 21):
            color, depth, intrinsics = _capture(pipeline)
            try:
                detection, _, initial_yolo_ms, observed = _best_database_detection(
                    pipeline.yolo_detector, color, args.database_id
                )
                report["initial_detection_attempts"] = initial_attempt
                break
            except RuntimeError as exc:
                initial_detection_errors.append(str(exc))
        else:
            raise RuntimeError(
                "YOLO did not produce the requested database class in 20 frames; "
                + initial_detection_errors[-1]
            )
        raw["detection_initial_recovery_ms"].append(initial_yolo_ms)
        report["initial_detections"] = observed

        segmentation_started = time.perf_counter()
        obj_id = pipeline.sam2_wrapper.queue_object(
            points=[detection.center], labels=[1]
        )
        masks = pipeline.sam2_wrapper.process_queued_objects(color)
        initial_mask = masks.get(obj_id)
        raw["segmentation_initial_recovery_ms"].append(
            (time.perf_counter() - segmentation_started) * 1000.0
        )
        if not _valid_mask(initial_mask, args.minimum_mask_pixels):
            raise RuntimeError("initial SAM2 mask is invalid")
        pipeline.current_masks[obj_id] = initial_mask
        pipeline.yolo_detector.register_reference(obj_id, color, initial_mask)

        if args.pose_backend == "foundationpose":
            initial_pose, initial_backend_ms = estimate_foundationpose(
                pipeline,
                obj_id,
                args.database_id,
                color,
                depth,
                intrinsics,
                initial_mask,
            )
            raw["object_registration_initial_recovery_ms"].append(
                initial_backend_ms
            )
        else:
            initial_pose, initial_pose_timing = _estimate_pose(
                pipeline, obj_id, color, depth, intrinsics, output_path.parent
            )
            initial_backend_ms = initial_pose_timing["pose_backend_ms"]
            raw["icp_reacquisition_initial_recovery_ms"].append(
                initial_backend_ms
            )
        if initial_pose is None:
            raise RuntimeError("initial object registration failed")
        if pipeline.isaac_connected:
            send_pose(pipeline, obj_id, args.database_id, initial_pose)
        gpu_profiler.mark_event("initial_registration_complete", sample_now=False)

        total_frames = args.warmup_frames + args.tracking_frames
        gpu_profiler.mark_event("tracking_phase_start", sample_now=False)
        tracking_start = time.time()
        for frame_index in range(total_frames):
            frame_started = time.perf_counter()
            capture_started = time.perf_counter()
            color, depth, intrinsics = _capture(pipeline)
            capture_ms = (time.perf_counter() - capture_started) * 1000.0
            observation_started = time.perf_counter()

            sam2_ms = None
            fp_tracking_ms = None
            pose_timing = None
            if args.pose_backend == "foundationpose":
                # FoundationPose track_one consumes RGB-D and its previous
                # pose.  The initialization mask is passed through the fixed
                # RPC packet but is not evaluated by the server while tracking.
                pose, fp_tracking_ms = estimate_foundationpose(
                    pipeline,
                    obj_id,
                    args.database_id,
                    color,
                    depth,
                    intrinsics,
                    pipeline.current_masks[obj_id],
                )
            else:
                sam2_started = time.perf_counter()
                masks = pipeline.sam2_wrapper.track_objects(color)
                sam2_ms = (time.perf_counter() - sam2_started) * 1000.0
                mask = masks.get(obj_id)
                if not _valid_mask(mask, args.minimum_mask_pixels):
                    tracking_failures += 1
                    continue
                pipeline.current_masks[obj_id] = mask
                pose, pose_timing = _estimate_pose(
                    pipeline, obj_id, color, depth, intrinsics, output_path.parent
                )
            if pose is None:
                tracking_failures += 1
                continue

            decode_started = time.perf_counter()
            pose_to_robot(pipeline, pose)
            decode_ms = (time.perf_counter() - decode_started) * 1000.0
            send_started = time.perf_counter()
            if pipeline.isaac_connected:
                send_pose(pipeline, obj_id, args.database_id, pose)
            send_ms = (time.perf_counter() - send_started) * 1000.0
            e2e_ms = (time.perf_counter() - observation_started) * 1000.0
            frame_loop_ms = (time.perf_counter() - frame_started) * 1000.0

            if frame_index >= args.warmup_frames:
                raw["camera_preprocessing_ms"].append(capture_ms)
                if args.pose_backend == "foundationpose":
                    raw["foundationpose_tracking_ms"].append(fp_tracking_ms)
                else:
                    raw["sam2_tracking_ms"].append(sam2_ms)
                    raw["pointcloud_extraction_ms"].append(
                        pose_timing["pointcloud_segmentation_ms"]
                    )
                    raw["database_match_ms"].append(
                        pose_timing["database_match_ms"]
                    )
                    raw["pose_estimation_ms"].append(
                        pose_timing["pose_backend_ms"]
                    )
                raw["pose_decode_ms"].append(decode_ms)
                raw["digital_twin_client_send_ms"].append(send_ms)
                raw["e2e_observation_to_pose_publish_ms"].append(e2e_ms)
                raw["frame_loop_including_camera_wait_ms"].append(frame_loop_ms)
        tracking_end = time.time()
        gpu_profiler.mark_event("tracking_phase_end", sample_now=False)

        gpu_profiler.mark_event("recovery_phase_start", sample_now=False)
        recovery_start = time.time()
        for recovery_index in range(args.recovery_repeats):
            episode_started = time.perf_counter()
            pipeline.reset_object_pose_state(obj_id)
            if pipeline.foundationpose_client is not None:
                pipeline.foundationpose_client.reset(obj_id)
            color, depth, intrinsics = _capture(pipeline)

            detect_started = time.perf_counter()
            detections = pipeline.yolo_detector.detect(color)
            detection_ms = (time.perf_counter() - detect_started) * 1000.0
            match_started = time.perf_counter()
            recovered_detection, similarity = pipeline.yolo_detector.match_reference(
                detections,
                color,
                obj_id,
                expected_database_id=args.database_id,
                minimum_similarity=args.appearance_threshold,
            )
            match_ms = (time.perf_counter() - match_started) * 1000.0
            if recovered_detection is None:
                recovery_failures += 1
                continue

            reprompt_started = time.perf_counter()
            if args.pose_backend == "foundationpose":
                recovered_mask = pipeline.sam2_wrapper.segment_single_frame(
                    color,
                    obj_id=obj_id,
                    points=[recovered_detection.center],
                    labels=[1],
                )
            else:
                recovered_mask = pipeline.sam2_wrapper.update_object(
                    obj_id,
                    color,
                    points=[recovered_detection.center],
                    labels=[1],
                )
            reprompt_ms = (time.perf_counter() - reprompt_started) * 1000.0
            if not _valid_mask(recovered_mask, args.minimum_mask_pixels):
                recovery_failures += 1
                continue
            pipeline.current_masks[obj_id] = recovered_mask
            if args.pose_backend == "foundationpose":
                pose, recovery_backend_ms = estimate_foundationpose(
                    pipeline,
                    obj_id,
                    args.database_id,
                    color,
                    depth,
                    intrinsics,
                    recovered_mask,
                )
            else:
                pose, timing = _estimate_pose(
                    pipeline, obj_id, color, depth, intrinsics, output_path.parent
                )
                recovery_backend_ms = timing["pose_backend_ms"]
            if pose is None:
                recovery_failures += 1
                continue
            if pipeline.isaac_connected:
                send_pose(pipeline, obj_id, args.database_id, pose)

            raw["detection_initial_recovery_ms"].append(detection_ms)
            raw["recovery_detection_match_ms"].append(match_ms)
            raw["segmentation_initial_recovery_ms"].append(reprompt_ms)
            if args.pose_backend == "foundationpose":
                raw["object_registration_initial_recovery_ms"].append(
                    recovery_backend_ms
                )
            else:
                raw["icp_reacquisition_initial_recovery_ms"].append(
                    recovery_backend_ms
                )
            raw["recovery_total_ms"].append(
                (time.perf_counter() - episode_started) * 1000.0
            )
            print(
                f"recovery {recovery_index + 1}/{args.recovery_repeats}: "
                f"similarity={similarity:.3f}, "
                f"total={raw['recovery_total_ms'][-1]:.1f} ms"
            )
        recovery_end = time.time()
        gpu_profiler.mark_event("recovery_phase_end", sample_now=False)
        time.sleep(max(0.2, args.gpu_interval * 2.0))

        report.update({
            "tracking_failures": tracking_failures,
            "recovery_failures": recovery_failures,
            "successful_tracking_frames": len(
                raw["e2e_observation_to_pose_publish_ms"]
            ),
            "successful_recoveries": len(raw["recovery_total_ms"]),
            "timing": {name: stats(values) for name, values in raw.items()},
            "raw_ms": raw,
            "success": (
                len(raw["e2e_observation_to_pose_publish_ms"])
                == args.tracking_frames
                and len(raw["recovery_total_ms"]) == args.recovery_repeats
            ),
        })
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"benchmark failed: {report['error']}")
    finally:
        if pipeline is not None:
            pipeline.cleanup()
        if foundationpose_handle is not None:
            stop_foundationpose_server(foundationpose_handle)
        if isaac_handle is not None:
            stop_isaac_curobo(isaac_handle)
        gpu_summary = gpu_profiler.stop()
        report["gpu_profile"] = str(gpu_path)
        report["gpu_tracking"] = (
            phase_gpu_memory(gpu_profiler.samples, tracking_start, tracking_end)
            if tracking_start is not None and tracking_end is not None else None
        )
        report["gpu_initialization_recovery"] = (
            phase_gpu_memory(gpu_profiler.samples, recovery_start, recovery_end)
            if recovery_start is not None and recovery_end is not None else None
        )
        report["gpu_summary"] = {
            "components_memory_mib": gpu_summary.get("components_memory_mib"),
            "device_utilization_percent": gpu_summary.get("device_utilization_percent"),
        }
        report["isaac_log"] = (
            str(isaac_handle["log_path"]) if isaac_handle else None
        )
        report["isaac_gpu_profile"] = (
            str(isaac_handle["profile_path"]) if isaac_handle else None
        )
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"benchmark report: {output_path}")
    return 0 if report["success"] else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-backend", choices=("icp", "foundationpose"), required=True)
    parser.add_argument("--database-id", type=int, choices=(1, 3, 4), default=4)
    parser.add_argument("--tracking-frames", type=int, default=50)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--recovery-repeats", type=int, default=10)
    parser.add_argument("--minimum-mask-pixels", type=int, default=100)
    parser.add_argument("--appearance-threshold", type=float, default=0.45)
    parser.add_argument("--icp-voxel-size-mm", type=float, default=10.0)
    parser.add_argument("--gpu-interval", type=float, default=0.1)
    parser.add_argument("--no-isaac-curobo", action="store_true")
    parser.add_argument("--isaac-env", default="isaacsim")
    parser.add_argument("--isaac-host", default="127.0.0.1")
    parser.add_argument("--isaac-port", type=int, default=5007)
    parser.add_argument("--isaac-startup-timeout", type=float, default=600.0)
    parser.add_argument("--curobo-robot", default="franka.yml")
    parser.add_argument("--curobo-world", default="collision_table.yml")
    parser.add_argument("--foundationpose-host", default="127.0.0.1")
    parser.add_argument("--foundationpose-port", type=int, default=5011)
    parser.add_argument("--foundationpose-timeout", type=float, default=30.0)
    parser.add_argument("--foundationpose-startup-timeout", type=float, default=300.0)
    parser.add_argument(
        "--foundationpose-root",
        default=str(THIRD_PARTY_ROOT / "FoundationPose"),
    )
    parser.add_argument(
        "--foundationpose-data-dir",
        default=str(OUTPUTS_ROOT / "foundationpose"),
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUTS_ROOT / "benchmarks" / "runtime_table.json"),
    )
    args = parser.parse_args(argv)
    if min(args.tracking_frames, args.recovery_repeats) < 2:
        parser.error("tracking frames and recovery repeats must both be at least 2")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
