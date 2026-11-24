#!/usr/bin/env python3
"""Headless end-to-end smoke test for SyncTwin's recovery path.

The test uses a live RealSense frame, but deliberately injects one confirmed
loss after the initial pose.  This makes YOLO -> SAM2 re-prompt -> pose
re-acquisition reproducible without requiring a person to move the object at
exactly the right time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from synctwin.paths import MEMORY_BANK_ROOT, OUTPUTS_ROOT, THIRD_PARTY_ROOT, WEIGHTS_ROOT
from synctwin.online.backends.foundationpose import (
    launch_foundationpose_server,
    stop_foundationpose_server,
)
from synctwin.online.components.profiling import GpuUsageProfiler
from synctwin.online.run_pipeline import IntegratedRealtimePipelineGPUIsaac
SMALL_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SMALL_CHECKPOINT = (
    WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_small.pt"
)


def _capture(pipeline, attempts=30):
    for _ in range(attempts):
        color, depth, intrinsics = pipeline.capture_frame()
        if color is not None and depth is not None and intrinsics:
            return color, depth, intrinsics
        time.sleep(0.03)
    raise RuntimeError("RealSense did not return an aligned RGB-D frame")


def _valid_mask(mask, minimum_pixels):
    return mask is not None and int(np.count_nonzero(mask)) >= int(minimum_pixels)


def _estimate_pose(pipeline, obj_id, color, depth, intrinsics, output_dir):
    started = time.perf_counter()
    camera_intrinsics = o3d.camera.PinholeCameraIntrinsic(
        width=intrinsics.get("width", color.shape[1]),
        height=intrinsics.get("height", color.shape[0]),
        fx=intrinsics["fx"],
        fy=intrinsics["fy"],
        cx=intrinsics["ppx"],
        cy=intrinsics["ppy"],
    )
    mask = pipeline.current_masks[obj_id]
    segmented = pipeline.pointcloud_processor.segment_point_cloud_with_single_mask(
        None,
        mask,
        color,
        depth,
        camera_intrinsics,
        depth_scale=1.0,
        voxel_size=pipeline.cpu_icp_voxel_size_mm,
        remove_outliers=True,
        max_points=pipeline.cpu_icp_max_partial_points,
    )
    pointcloud_ms = (time.perf_counter() - started) * 1000.0
    if segmented is None or len(segmented.points) == 0:
        return None, {
            "pointcloud_segmentation_ms": pointcloud_ms,
            "point_count": 0,
            "database_match_ms": 0.0,
            "pose_backend_ms": 0.0,
        }

    match_started = time.perf_counter()
    matched = pipeline._match_object_in_database(segmented, obj_id)
    database_match_ms = (time.perf_counter() - match_started) * 1000.0
    if matched is None:
        return None, {
            "pointcloud_segmentation_ms": pointcloud_ms,
            "point_count": len(segmented.points),
            "database_match_ms": database_match_ms,
            "pose_backend_ms": 0.0,
        }

    pose_started = time.perf_counter()
    if pipeline.pose_backend == "foundationpose":
        pose = pipeline.foundationpose_client.estimate(
            tracking_id=obj_id,
            database_id=matched["id"],
            rgb=color,
            depth_raw=depth,
            mask=mask,
            intrinsics=intrinsics,
            depth_scale_m=pipeline.depth_scale_m,
        )
    else:
        pose = pipeline._estimate_object_pose(
            segmented,
            matched,
            obj_id,
            save_dir=str(output_dir),
            save_temp_files=False,
            partial_voxel_size_mm=getattr(
                pipeline.pointcloud_processor,
                "last_effective_voxel_size_mm",
                pipeline.cpu_icp_voxel_size_mm,
            ),
        )
    pose_backend_ms = (time.perf_counter() - pose_started) * 1000.0
    return pose, {
        "pointcloud_segmentation_ms": pointcloud_ms,
        "point_count": len(segmented.points),
        "database_match_ms": database_match_ms,
        "pose_backend_ms": pose_backend_ms,
        "pose_algorithm": pose.get("algorithm") if pose else None,
        "foundationpose_stage_ms": (
            pose.get("foundationpose_stage_ms", {}) if pose else {}
        ),
        "depth_health": pose.get("depth_health") if pose else None,
    }


def _best_database_detection(detector, frame, database_id):
    started = time.perf_counter()
    detections = detector.detect(frame)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    selected = detector.match_database_id(detections, database_id)
    observed = [
        {
            "database_id": item.database_id,
            "confidence": item.confidence,
            "box": item.xyxy,
        }
        for item in detections
    ]
    if selected is None:
        raise RuntimeError(
            f"YOLO did not detect DB {database_id}; detections={observed}"
        )
    return selected, detections, elapsed_ms, observed


def run(args):
    output_path = Path(args.output).expanduser().resolve()
    gpu_path = Path(args.gpu_output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gpu_profiler = GpuUsageProfiler(args.gpu_interval, str(gpu_path))
    gpu_profiler.start()
    gpu_profiler.mark_event("smoke_start", pose_backend=args.pose_backend)

    launched_foundationpose = None
    pipeline = None
    report = {
        "test_type": "forced-loss live-camera recovery smoke test",
        "pose_backend": args.pose_backend,
        "database_id": args.database_id,
        "success": False,
        "stages_ms": {},
    }
    try:
        if args.pose_backend == "foundationpose" and args.launch_foundationpose:
            launch_started = time.perf_counter()
            launched_foundationpose = launch_foundationpose_server(
                root=args.foundationpose_root,
                data_dir=args.foundationpose_data_dir,
                host=args.foundationpose_host,
                port=args.foundationpose_port,
                output_dir=(
                    Path(args.foundationpose_data_dir) /
                    "synctwin_backend_output"
                ),
                timeout=args.foundationpose_startup_timeout,
            )
            report["stages_ms"]["foundationpose_launch"] = (
                time.perf_counter() - launch_started
            ) * 1000.0
            gpu_profiler.mark_event("foundationpose_server_ready")

        startup = time.perf_counter()
        pipeline = IntegratedRealtimePipelineGPUIsaac(
            camera_width=args.width,
            camera_height=args.height,
            camera_fps=args.fps,
            sam2_model=SMALL_CONFIG,
            sam2_checkpoint=str(SMALL_CHECKPOINT),
            object_database_path=str(
                MEMORY_BANK_ROOT / "object_database.json"
            ),
            connect_isaac=False,
            cpu_icp_voxel_size_mm=args.icp_voxel_size_mm,
            cpu_icp_mode=args.icp_mode,
            icp_backend="cpu",
            database_object_id=args.database_id,
            profile_interval=0,
            profile_output=None,
            recovery_min_mask_pixels=args.minimum_mask_pixels,
            recovery_lost_frames=1,
            recovery_found_frames=1,
            pose_backend=args.pose_backend,
            recovery_detector="yolo",
            yolo_confidence=args.yolo_confidence,
            yolo_appearance_threshold=args.appearance_threshold,
            foundationpose_host=args.foundationpose_host,
            foundationpose_port=args.foundationpose_port,
            foundationpose_timeout=args.foundationpose_timeout,
            gpu_profiler=gpu_profiler,
        )
        report["stages_ms"]["client_startup"] = (
            time.perf_counter() - startup
        ) * 1000.0
        gpu_profiler.mark_event("client_ready")

        color, depth, intrinsics = _capture(pipeline)
        detection, _, initial_yolo_ms, observed = _best_database_detection(
            pipeline.yolo_detector, color, args.database_id
        )
        report["initial_detections"] = observed
        report["selected_initial_detection"] = {
            "database_id": detection.database_id,
            "confidence": detection.confidence,
            "box": detection.xyxy,
            "center": detection.center,
        }
        report["stages_ms"]["initial_yolo"] = initial_yolo_ms

        sam2_started = time.perf_counter()
        obj_id = pipeline.sam2_wrapper.queue_object(
            points=[detection.center], labels=[1]
        )
        masks = pipeline.sam2_wrapper.process_queued_objects(color)
        initial_mask = masks.get(obj_id)
        report["stages_ms"]["initial_sam2_prompt"] = (
            time.perf_counter() - sam2_started
        ) * 1000.0
        initial_pixels = int(np.count_nonzero(initial_mask)) if initial_mask is not None else 0
        report["initial_mask_pixels"] = initial_pixels
        if not _valid_mask(initial_mask, args.minimum_mask_pixels):
            raise RuntimeError(f"initial SAM2 mask is invalid ({initial_pixels} pixels)")

        pipeline.current_masks[obj_id] = initial_mask
        pipeline.recovery_profiler.register([obj_id])
        if not pipeline.yolo_detector.register_reference(obj_id, color, initial_mask):
            raise RuntimeError("could not create the click-time appearance reference")

        color, depth, intrinsics = _capture(pipeline)
        track_started = time.perf_counter()
        tracked_masks = pipeline.sam2_wrapper.track_objects(color)
        report["stages_ms"]["initial_sam2_track"] = (
            time.perf_counter() - track_started
        ) * 1000.0
        tracked_mask = tracked_masks.get(obj_id)
        if not _valid_mask(tracked_mask, args.minimum_mask_pixels):
            raise RuntimeError("SAM2 failed on the first tracking frame")
        pipeline.current_masks[obj_id] = tracked_mask

        pose, initial_pose_timing = _estimate_pose(
            pipeline, obj_id, color, depth, intrinsics, output_path.parent
        )
        report["initial_pose"] = initial_pose_timing
        if pose is None:
            raise RuntimeError(f"initial {args.pose_backend} pose estimation failed")
        gpu_profiler.mark_event("initial_pose_ready", object_id=obj_id)

        # Inject the same state transition produced by an actually missing mask.
        forced_loss_started = time.perf_counter()
        transitions = pipeline.recovery_profiler.observe(
            [obj_id], {}, frame_index=1, observed_at=forced_loss_started
        )
        if (obj_id, "lost", 0) not in transitions:
            raise RuntimeError("forced loss did not enter the recovery state")
        pipeline.current_masks[obj_id] = None
        pipeline.reset_object_pose_state(obj_id)
        pipeline.pose_history.pop(obj_id, None)
        if pipeline.foundationpose_client is not None:
            pipeline.foundationpose_client.reset(obj_id)
        pipeline.recovery_breakdown_profiler.mark_lost(
            obj_id, frame_index=1, lost_at=forced_loss_started
        )
        gpu_profiler.mark_event(
            "tracking_lost", sample_now=False, object_id=obj_id, frame_index=1
        )

        color, depth, intrinsics = _capture(pipeline)
        recovery_yolo_started = time.perf_counter()
        detections = pipeline.yolo_detector.detect(color)
        recovery_yolo_ms = (time.perf_counter() - recovery_yolo_started) * 1000.0
        match_started = time.perf_counter()
        recovered_detection, appearance_similarity = (
            pipeline.yolo_detector.match_reference(
                detections,
                color,
                obj_id,
                expected_database_id=args.database_id,
                minimum_similarity=args.appearance_threshold,
            )
        )
        detection_match_ms = (time.perf_counter() - match_started) * 1000.0
        if recovered_detection is None:
            raise RuntimeError(
                "YOLO candidate did not pass appearance matching; "
                f"best similarity={appearance_similarity}"
            )
        gpu_profiler.mark_event(
            "yolo_recovery_start", sample_now=False, object_ids=[obj_id]
        )

        reprompt_started = time.perf_counter()
        recovered_mask = pipeline.sam2_wrapper.update_object(
            obj_id,
            color,
            points=[recovered_detection.center],
            labels=[1],
        )
        sam2_reprompt_ms = (time.perf_counter() - reprompt_started) * 1000.0
        recovered_pixels = (
            int(np.count_nonzero(recovered_mask)) if recovered_mask is not None else 0
        )
        if not _valid_mask(recovered_mask, args.minimum_mask_pixels):
            raise RuntimeError(
                f"SAM2 recovery mask is invalid ({recovered_pixels} pixels)"
            )
        pipeline.current_masks[obj_id] = recovered_mask
        attempt = {
            "frame_index": 2,
            "expected_database_id": args.database_id,
            "detected_database_id": recovered_detection.database_id,
            "candidate_count": len(detections),
            "appearance_similarity": appearance_similarity,
            "yolo_total_ms": recovery_yolo_ms,
            "yolo_preprocess_ms": pipeline.yolo_detector.last_timing.get(
                "preprocess_ms", 0.0
            ),
            "yolo_inference_ms": pipeline.yolo_detector.last_timing.get(
                "inference_ms", 0.0
            ),
            "yolo_postprocess_ms": pipeline.yolo_detector.last_timing.get(
                "postprocess_ms", 0.0
            ),
            "detection_match_ms": detection_match_ms,
            "sam2_reprompt_ms": sam2_reprompt_ms,
            "recovered_mask_pixels": recovered_pixels,
            "matched": True,
            "sam2_mask_valid": True,
        }
        pipeline.recovery_breakdown_profiler.record_attempt(obj_id, attempt)
        gpu_profiler.mark_event(
            "yolo_recovery_complete", sample_now=False, object_ids=[obj_id]
        )

        pose, recovery_pose_timing = _estimate_pose(
            pipeline, obj_id, color, depth, intrinsics, output_path.parent
        )
        report["recovery_pose"] = recovery_pose_timing
        pipeline.recovery_breakdown_profiler.record_pose_attempt(
            obj_id,
            args.pose_backend,
            recovery_pose_timing["pose_backend_ms"],
            pose is not None,
            frame_index=2,
        )
        if pose is None:
            raise RuntimeError(f"recovery {args.pose_backend} pose estimation failed")
        recovery_event = pipeline.recovery_breakdown_profiler.mark_pose_recovered(
            obj_id,
            frame_index=2,
            pose_backend=pose.get("algorithm", args.pose_backend),
            pose_ms=recovery_pose_timing["pose_backend_ms"],
        )
        pipeline.recovery_profiler.observe(
            [obj_id], {obj_id: recovered_mask}, frame_index=2
        )
        gpu_profiler.mark_event(
            "pose_recovered",
            sample_now=False,
            object_id=obj_id,
            frame_index=2,
            pose_backend=args.pose_backend,
        )

        report.update({
            "tracking_id": obj_id,
            "recovery_detection": {
                "database_id": recovered_detection.database_id,
                "confidence": recovered_detection.confidence,
                "box": recovered_detection.xyxy,
                "center": recovered_detection.center,
                "appearance_similarity": appearance_similarity,
            },
            "recovered_mask_pixels": recovered_pixels,
            "recovery": recovery_event,
            "tracking_recovery": pipeline.recovery_profiler.summarize(),
            "success": True,
        })
        print(
            f"✅ forced-loss recovery smoke passed: DB {args.database_id}, "
            f"{args.pose_backend}, {recovery_event['confirmed_loss_to_pose_ms']:.1f} ms"
        )
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"❌ recovery smoke failed: {report['error']}")
    finally:
        if pipeline is not None:
            pipeline.cleanup()
        if launched_foundationpose is not None:
            stop_foundationpose_server(launched_foundationpose)
        gpu_summary = gpu_profiler.stop()
        report["gpu_summary_file"] = str(gpu_path)
        report["gpu_recovery_episodes"] = gpu_summary.get(
            "recovery_gpu_episodes", []
        )
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(report, output_file, ensure_ascii=False, indent=2)
        print(f"💾 recovery smoke report: {output_path}")
    return 0 if report["success"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Live-camera, headless forced-loss test for YOLO -> SAM2 -> pose recovery"
        )
    )
    parser.add_argument("--pose-backend", choices=("icp", "foundationpose"), default="icp")
    parser.add_argument("--database-id", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--minimum-mask-pixels", type=int, default=100)
    parser.add_argument("--yolo-confidence", type=float, default=0.10)
    parser.add_argument("--appearance-threshold", type=float, default=0.45)
    parser.add_argument("--icp-voxel-size-mm", type=float, default=3.0)
    parser.add_argument("--icp-mode", choices=("colored", "geometry"), default="colored")
    parser.add_argument("--foundationpose-host", default="127.0.0.1")
    parser.add_argument("--foundationpose-port", type=int, default=5011)
    parser.add_argument("--foundationpose-timeout", type=float, default=30.0)
    parser.add_argument("--launch-foundationpose", action="store_true")
    parser.add_argument("--foundationpose-startup-timeout", type=float, default=300.0)
    parser.add_argument(
        "--foundationpose-root",
        default=str(THIRD_PARTY_ROOT / "FoundationPose"),
    )
    parser.add_argument(
        "--foundationpose-data-dir",
        default=str(OUTPUTS_ROOT / "foundationpose"),
    )
    parser.add_argument("--gpu-interval", type=float, default=0.25)
    parser.add_argument(
        "--output",
        default=str(OUTPUTS_ROOT / "benchmarks" / "recovery_smoke.json"),
    )
    parser.add_argument(
        "--gpu-output",
        default=str(OUTPUTS_ROOT / "benchmarks" / "recovery_smoke_gpu.json"),
    )
    args = parser.parse_args(argv)
    if not SMALL_CHECKPOINT.is_file():
        parser.error(f"SAM2 small checkpoint not found: {SMALL_CHECKPOINT}")
    if args.pose_backend == "icp" and args.launch_foundationpose:
        parser.error("--launch-foundationpose requires --pose-backend foundationpose")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
