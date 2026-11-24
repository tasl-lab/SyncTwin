#!/usr/bin/env python3
"""
整合实时分割、物体识别、姿态估计和Isaac Sim环境发送的管道

功能：
1. 实时分割出物体部分点云，给每个物体标上ID
2. 设置相机外姿，获取部分点云在世界坐标系的pose
3. 根据ID和部分点云，从object_database.json找到完整点云和vhacd路径
4. 使用姿态估计算法获取物体vhacd在世界坐标系的pose
5. 发送物体vhacd和pose到Isaac Sim环境

这是公开版本的在线主入口，组合实时分割、姿态后端、恢复和仿真同步。
"""

import sys
import os
import json
import socket
import argparse
import importlib.util
import subprocess
import signal
import numpy as np
import cv2
import open3d as o3d
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging
import time
from scipy.spatial.transform import Rotation


class TrackingRecoveryProfiler:
    """Measure per-ID time from a confirmed missing mask to stable recovery."""

    def __init__(self, min_mask_pixels=50, lost_frames=2, recovered_frames=2):
        if min_mask_pixels < 1 or lost_frames < 1 or recovered_frames < 1:
            raise ValueError("recovery thresholds must be positive")
        self.min_mask_pixels = int(min_mask_pixels)
        self.lost_frames = int(lost_frames)
        self.recovered_frames = int(recovered_frames)
        self.states = {}
        self.events = {}

    def register(self, object_ids):
        for obj_id in object_ids:
            self.states.setdefault(int(obj_id), {
                "status": "visible",
                "invalid_streak": 0,
                "valid_streak": 0,
                "candidate_lost_frame": None,
                "candidate_lost_time": None,
                "candidate_recovered_frame": None,
                "candidate_recovered_time": None,
            })

    def observe(self, object_ids, masks, frame_index, observed_at=None):
        observed_at = float(observed_at if observed_at is not None else time.perf_counter())
        self.register(object_ids)
        transitions = []
        for obj_id in sorted(int(value) for value in object_ids):
            state = self.states[obj_id]
            mask = masks.get(obj_id) if masks else None
            mask_pixels = int(np.count_nonzero(mask)) if mask is not None else 0
            valid = mask_pixels >= self.min_mask_pixels

            if state["status"] == "visible":
                if valid:
                    state["invalid_streak"] = 0
                    state["candidate_lost_frame"] = None
                    state["candidate_lost_time"] = None
                else:
                    if state["invalid_streak"] == 0:
                        state["candidate_lost_frame"] = int(frame_index)
                        state["candidate_lost_time"] = observed_at
                    state["invalid_streak"] += 1
                    if state["invalid_streak"] >= self.lost_frames:
                        state["status"] = "lost"
                        state["valid_streak"] = 0
                        transitions.append((obj_id, "lost", mask_pixels))
            else:
                if valid:
                    if state["valid_streak"] == 0:
                        state["candidate_recovered_frame"] = int(frame_index)
                        state["candidate_recovered_time"] = observed_at
                    state["valid_streak"] += 1
                    if state["valid_streak"] >= self.recovered_frames:
                        event = {
                            "object_id": obj_id,
                            "lost_frame": state["candidate_lost_frame"],
                            "recovered_frame": state["candidate_recovered_frame"],
                            "confirmed_recovered_frame": int(frame_index),
                            "recovery_frames": (
                                state["candidate_recovered_frame"]
                                - state["candidate_lost_frame"]
                            ),
                            "recovery_seconds": (
                                state["candidate_recovered_time"]
                                - state["candidate_lost_time"]
                            ),
                        }
                        self.events.setdefault(obj_id, []).append(event)
                        transitions.append((obj_id, "recovered", mask_pixels))
                        state.update({
                            "status": "visible",
                            "invalid_streak": 0,
                            "valid_streak": 0,
                            "candidate_lost_frame": None,
                            "candidate_lost_time": None,
                            "candidate_recovered_frame": None,
                            "candidate_recovered_time": None,
                        })
                else:
                    state["valid_streak"] = 0
                    state["candidate_recovered_frame"] = None
                    state["candidate_recovered_time"] = None
        return transitions

    @staticmethod
    def _stats(values):
        if not values:
            return None
        array = np.asarray(values, dtype=float)
        return {
            "count": int(array.size),
            "mean": float(np.mean(array)),
            "p50": float(np.percentile(array, 50)),
            "p90": float(np.percentile(array, 90)),
            "p95": float(np.percentile(array, 95)),
            "max": float(np.max(array)),
        }

    def summarize(self):
        objects = {}
        for obj_id in sorted(self.states):
            events = self.events.get(obj_id, [])
            objects[obj_id] = {
                "completed_recoveries": len(events),
                "ongoing_loss": self.states[obj_id]["status"] == "lost",
                "recovery_time_ms": self._stats([
                    event["recovery_seconds"] * 1000.0 for event in events
                ]),
                "recovery_frames": self._stats([
                    event["recovery_frames"] for event in events
                ]),
                "events": events,
            }
        return {
            "definition": (
                f"mask pixels < {self.min_mask_pixels} for {self.lost_frames} "
                f"consecutive frames confirms loss; >= threshold for "
                f"{self.recovered_frames} consecutive frames confirms recovery. "
                "Duration runs from the first invalid observation to the first "
                "valid observation in the confirmed recovery streak."
            ),
            "thresholds": {
                "min_mask_pixels": self.min_mask_pixels,
                "lost_frames": self.lost_frames,
                "recovered_frames": self.recovered_frames,
            },
            "objects": objects,
        }

    def print_report(self):
        summary = self.summarize()
        print("\n" + "-" * 92)
        print("🩹 SAM2 Tracking Recovery Time（逐物体）")
        print(
            f"判定: mask<{self.min_mask_pixels}px 连续 {self.lost_frames} 帧为丢失；"
            f"有效连续 {self.recovered_frames} 帧为恢复"
        )
        print(f"{'ID':>5} {'恢复次数':>10} {'平均(ms)':>12} {'P50':>10} {'P95':>10} {'最大':>10} {'平均帧数':>12} {'当前状态':>10}")
        for obj_id, item in summary["objects"].items():
            timing = item["recovery_time_ms"] or {}
            frames = item["recovery_frames"] or {}
            print(
                f"{obj_id:>5} {item['completed_recoveries']:>10} "
                f"{timing.get('mean', 0.0):>12.1f} {timing.get('p50', 0.0):>10.1f} "
                f"{timing.get('p95', 0.0):>10.1f} {timing.get('max', 0.0):>10.1f} "
                f"{frames.get('mean', 0.0):>12.2f} "
                f"{'仍丢失' if item['ongoing_loss'] else '可见':>10}"
            )
        print("-" * 92)
        return summary


class RecoveryBreakdownProfiler:
    """Record YOLO/SAM2/pose stages from confirmed loss to a usable pose."""

    def __init__(self):
        self.active = {}
        self.events = {}

    def mark_lost(self, obj_id: int, frame_index: int, lost_at: Optional[float] = None):
        obj_id = int(obj_id)
        self.active[obj_id] = {
            "object_id": obj_id,
            "lost_frame": int(frame_index),
            "lost_at_monotonic": float(
                time.perf_counter() if lost_at is None else lost_at
            ),
            "attempts": [],
            "pose_attempts": [],
        }

    def record_attempt(self, obj_id: int, attempt: Dict):
        episode = self.active.get(int(obj_id))
        if episode is not None:
            episode["attempts"].append(dict(attempt))

    def record_pose_attempt(
        self,
        obj_id: int,
        pose_backend: str,
        elapsed_ms: float,
        success: bool,
        frame_index: int,
    ):
        episode = self.active.get(int(obj_id))
        if episode is not None:
            episode["pose_attempts"].append({
                "frame_index": int(frame_index),
                "pose_backend": str(pose_backend),
                "elapsed_ms": float(elapsed_ms),
                "success": bool(success),
            })

    def mark_pose_recovered(
        self,
        obj_id: int,
        frame_index: int,
        pose_backend: str,
        pose_ms: float,
    ):
        obj_id = int(obj_id)
        episode = self.active.pop(obj_id, None)
        if episode is None:
            return None
        now = time.perf_counter()
        attempts = episode["attempts"]
        pose_attempts = episode["pose_attempts"]
        total_recovery_ms = (now - episode["lost_at_monotonic"]) * 1000.0
        event = {
            **episode,
            "recovered_frame": int(frame_index),
            "pose_backend": str(pose_backend),
            "pose_reacquire_ms": float(pose_ms),
            "confirmed_loss_to_pose_ms": total_recovery_ms,
            "attempt_count": len(attempts),
            "pose_attempt_count": len(pose_attempts),
            "breakdown_ms": {
                key: float(sum(float(item.get(key, 0.0)) for item in attempts))
                for key in (
                    "yolo_total_ms", "yolo_preprocess_ms", "yolo_inference_ms",
                    "yolo_postprocess_ms", "detection_match_ms", "sam2_reprompt_ms",
                )
            },
        }
        pose_backend_total_ms = float(sum(
            item["elapsed_ms"] for item in pose_attempts
        ))
        event["breakdown_ms"]["pose_backend_total_ms"] = pose_backend_total_ms
        event["breakdown_ms"]["pose_reacquire_ms"] = float(pose_ms)
        directly_attributed_ms = sum(
            event["breakdown_ms"].get(key, 0.0)
            for key in (
                "yolo_total_ms", "detection_match_ms", "sam2_reprompt_ms",
                "pose_backend_total_ms",
            )
        )
        event["breakdown_ms"]["other_wait_and_pipeline_ms"] = max(
            0.0, total_recovery_ms - directly_attributed_ms
        )
        event["lost_at_monotonic"] = None
        self.events.setdefault(obj_id, []).append(event)
        return event

    @staticmethod
    def _stats(values):
        if not values:
            return None
        array = np.asarray(values, dtype=float)
        return {
            "samples": int(array.size),
            "mean": float(np.mean(array)),
            "p50": float(np.percentile(array, 50)),
            "p95": float(np.percentile(array, 95)),
            "max": float(np.max(array)),
        }

    def summarize(self):
        objects = {}
        for obj_id, events in sorted(self.events.items()):
            stage_names = sorted({
                key for event in events for key in event.get("breakdown_ms", {})
            })
            objects[obj_id] = {
                "completed_recoveries": len(events),
                "total_recovery_ms": self._stats([
                    event["confirmed_loss_to_pose_ms"] for event in events
                ]),
                "breakdown_ms": {
                    stage: self._stats([
                        event["breakdown_ms"].get(stage, 0.0) for event in events
                    ])
                    for stage in stage_names
                },
                "events": events,
            }
        return {
            "definition": (
                "From confirmed tracking loss to the first usable pose. YOLO, "
                "detection matching, SAM2 re-prompt and pose re-acquisition are timed separately."
            ),
            "objects": objects,
            "ongoing": {
                obj_id: {**episode, "lost_at_monotonic": None}
                for obj_id, episode in self.active.items()
            },
        }

    def print_report(self):
        summary = self.summarize()
        if not summary["objects"]:
            return summary
        print("\n" + "-" * 100)
        print("🧰 Recovery 分阶段耗时（确认丢失 -> 首个有效pose）")
        for obj_id, item in summary["objects"].items():
            total = item["total_recovery_ms"] or {}
            print(
                f"ID {obj_id}: n={item['completed_recoveries']}, "
                f"total mean/P95={total.get('mean', 0.0):.1f}/"
                f"{total.get('p95', 0.0):.1f} ms"
            )
            for stage, stats in item["breakdown_ms"].items():
                if stats:
                    print(
                        f"  {stage:<28} mean={stats['mean']:.2f} ms, "
                        f"P95={stats['p95']:.2f} ms"
                    )
        print("-" * 100)
        return summary


class TrackingTimingProfiler:
    """Collect low-overhead per-frame timing statistics for the live pipeline."""

    STAGES = (
        ("capture", "相机取帧"),
        ("display_prepare", "图像转换"),
        ("yolo_visualization", "YOLO检测框"),
        ("sam2_tracking", "SAM2跟踪"),
        ("new_object_modeling", "新物体建模"),
        ("pointcloud_segmentation", "掩膜点云生成"),
        ("database_match", "数据库匹配"),
        ("yolo_recovery", "YOLO恢复检测"),
        ("sam2_reprompt", "SAM2恢复提示"),
        ("icp_pose", "姿态后端"),
        ("pose_decode", "姿态解析"),
        ("pose_filter_output", "坐标变换/滤波"),
        ("isaac_tcp", "Isaac发送"),
        ("visualization_ui", "显示/UI"),
        ("unaccounted", "其他开销"),
    )

    OBJECT_STAGES = (
        ("capture_shared", "相机取帧(共享)"),
        ("sam2_tracking_shared", "SAM2跟踪(共享)"),
        ("yolo_visualization_shared", "YOLO检测框(共享)"),
        ("new_object_modeling", "新物体建模"),
        ("pointcloud_segmentation", "物体点云分割"),
        ("database_match", "数据库匹配"),
        ("yolo_recovery", "YOLO恢复检测"),
        ("sam2_reprompt", "SAM2恢复提示"),
        ("icp_pose", "姿态后端"),
        ("fp_register_depth_preprocess", "FP Register深度预处理"),
        ("fp_register_hypothesis", "FP Register候选位姿"),
        ("fp_register_refine", "FP Register精修"),
        ("fp_register_score", "FP Register评分"),
        ("fp_register_rank_output", "FP Register排名输出"),
        ("fp_register_fallback", "FP Register回退"),
        ("fp_track_depth_xyz", "FP Track深度XYZ"),
        ("fp_track_refine", "FP Track精修"),
        ("fp_track_output", "FP Track输出"),
        ("pose_decode", "姿态解析"),
        ("coordinate_transform", "坐标系转换"),
        ("pose_filter", "姿态滤波"),
        ("isaac_tcp", "Isaac TCP"),
        ("update_total", "Update归属总计"),
    )

    def __init__(self, report_interval: int = 30, output_path: Optional[str] = None):
        if report_interval < 0:
            raise ValueError("profile report interval must be >= 0")
        self.report_interval = int(report_interval)
        self.output_path = Path(output_path).expanduser().resolve() if output_path else None
        self.frames = []
        self.events = {}
        self.object_updates = {}

    def count_event(self, category: str, value: str):
        category_counts = self.events.setdefault(category, {})
        category_counts[value] = category_counts.get(value, 0) + 1

    def record_frame(self, stage_times: Dict[str, float], frame_total: float):
        record = {name: max(0.0, float(value)) for name, value in stage_times.items()}
        accounted = sum(record.values())
        record["unaccounted"] = max(0.0, float(frame_total) - accounted)
        record["frame_total"] = max(0.0, float(frame_total))
        self.frames.append(record)

        if self.report_interval and len(self.frames) % self.report_interval == 0:
            recent = self.frames[-self.report_interval:]
            self.print_report(recent, f"最近 {self.report_interval} 帧耗时统计")
            first_frame = len(self.frames) - self.report_interval + 1
            self.print_object_report(
                min_frame_index=first_frame,
                title=f"最近 {self.report_interval} 帧逐物体 Update 耗时",
            )

    def record_object_update(
        self,
        obj_id: int,
        stage_times: Dict[str, float],
        outcome: str,
        frame_index: int,
        metadata: Optional[Dict] = None,
    ):
        """Record one pose-update attempt for one tracked object."""
        measured_stage_keys = {
            key for key, _ in self.OBJECT_STAGES if key != "update_total"
        }
        record = {
            key: max(0.0, float(value))
            for key, value in stage_times.items()
            if key in measured_stage_keys
        }
        # FoundationPose sub-stages are contained in icp_pose (generic pose
        # backend total), so exclude them from the ownership total.
        record["update_total"] = sum(
            value for key, value in record.items() if not key.startswith("fp_")
        )
        record["frame_index"] = int(frame_index)
        record["observed_at_monotonic"] = time.perf_counter()
        record["outcome"] = str(outcome)
        record["metadata"] = dict(metadata or {})
        self.object_updates.setdefault(int(obj_id), []).append(record)

    @staticmethod
    def _percentile(values, percentile):
        return float(np.percentile(np.asarray(values, dtype=float), percentile)) if values else 0.0

    def summarize(self, records=None):
        records = self.frames if records is None else records
        frame_count = len(records)
        total_seconds = sum(record.get("frame_total", 0.0) for record in records)
        summary = {
            "frame_count": frame_count,
            "total_seconds": total_seconds,
            "effective_hz": frame_count / total_seconds if total_seconds > 0 else 0.0,
            "stages": {},
            "events": self.events,
        }
        for key, label in self.STAGES:
            values = [record[key] for record in records if key in record]
            stage_total = sum(values)
            summary["stages"][key] = {
                "label": label,
                "frames_present": len(values),
                "total_ms": stage_total * 1000.0,
                "mean_per_frame_ms": (
                    stage_total * 1000.0 / frame_count if frame_count else 0.0
                ),
                "mean_when_present_ms": (
                    stage_total * 1000.0 / len(values) if values else 0.0
                ),
                "p95_when_present_ms": self._percentile(values, 95) * 1000.0,
                "max_ms": max(values, default=0.0) * 1000.0,
                "frame_time_percent": (
                    100.0 * stage_total / total_seconds if total_seconds > 0 else 0.0
                ),
            }
        return summary

    @staticmethod
    def _distribution_ms(values):
        """Return execution-time distribution and an approximate mean 95% CI."""
        if not values:
            return None
        milliseconds = np.asarray(values, dtype=float) * 1000.0
        sample_count = int(milliseconds.size)
        mean_ms = float(np.mean(milliseconds))
        std_ms = float(np.std(milliseconds, ddof=1)) if sample_count > 1 else 0.0
        ci_half_width_ms = (
            1.96 * std_ms / np.sqrt(sample_count) if sample_count > 1 else 0.0
        )
        relative_half_width = (
            100.0 * ci_half_width_ms / mean_ms if mean_ms > 0 else 0.0
        )
        if sample_count >= 30 and relative_half_width <= 10.0:
            confidence = "高"
        elif sample_count >= 10 and relative_half_width <= 25.0:
            confidence = "中"
        else:
            confidence = "低"
        return {
            "sample_count": sample_count,
            "mean_when_present_ms": mean_ms,
            "median_ms": float(np.percentile(milliseconds, 50)),
            "std_ms": std_ms,
            "min_ms": float(np.min(milliseconds)),
            "p05_ms": float(np.percentile(milliseconds, 5)),
            "p90_ms": float(np.percentile(milliseconds, 90)),
            "p95_ms": float(np.percentile(milliseconds, 95)),
            "p99_ms": float(np.percentile(milliseconds, 99)),
            "max_ms": float(np.max(milliseconds)),
            "mean_ci95_ms": [
                max(0.0, mean_ms - ci_half_width_ms),
                mean_ms + ci_half_width_ms,
            ],
            "relative_ci95_half_width_percent": relative_half_width,
            "confidence": confidence,
        }

    def summarize_object_updates(self, min_frame_index: Optional[int] = None):
        """Summarize per-ID pose-update timings and execution coverage."""
        summary = {
            "confidence_definition": (
                "均值95%置信区间使用1.96*样本标准差/sqrt(n)近似；"
                "高=样本>=30且相对半宽<=10%，中=样本>=10且相对半宽<=25%，否则低"
            ),
            "shared_stage_note": (
                "capture_shared与sam2_tracking_shared是同一帧的共享耗时，"
                "复制到各活跃ID以表示其update路径，不能跨ID相加"
            ),
            "objects": {},
        }
        for obj_id, all_records in sorted(self.object_updates.items()):
            records = [
                record for record in all_records
                if min_frame_index is None
                or record.get("frame_index", 0) >= min_frame_index
            ]
            if not records:
                continue
            update_count = len(records)
            outcomes = {}
            for record in records:
                outcome = record.get("outcome", "unknown")
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
            latest_metadata = {}
            for record in records:
                latest_metadata.update(record.get("metadata", {}))
            timestamps = [record["observed_at_monotonic"] for record in records]
            duration_seconds = (
                max(timestamps) - min(timestamps) if len(timestamps) > 1 else 0.0
            )
            valid_mask_count = sum(
                bool(record.get("metadata", {}).get("mask_valid")) for record in records
            )
            valid_pose_count = sum(
                bool(record.get("metadata", {}).get("pose_valid")) for record in records
            )
            object_summary = {
                "update_count": update_count,
                "outcomes": outcomes,
                "metadata": latest_metadata,
                "frequency": {
                    "duration_seconds": duration_seconds,
                    "tracking_attempt_hz": (
                        (update_count - 1) / duration_seconds
                        if duration_seconds > 0 and update_count > 1 else 0.0
                    ),
                    "valid_mask_count": valid_mask_count,
                    "valid_mask_hz": (
                        max(0, valid_mask_count - 1) / duration_seconds
                        if duration_seconds > 0 else 0.0
                    ),
                    "valid_pose_count": valid_pose_count,
                    "valid_pose_hz": (
                        max(0, valid_pose_count - 1) / duration_seconds
                        if duration_seconds > 0 else 0.0
                    ),
                },
                "stages": {},
            }
            for key, label in self.OBJECT_STAGES:
                values = [record[key] for record in records if key in record]
                distribution = self._distribution_ms(values)
                if distribution is None:
                    continue
                distribution.update({
                    "label": label,
                    "presence_percent": 100.0 * len(values) / update_count,
                    "mean_per_update_ms": sum(values) * 1000.0 / update_count,
                })
                object_summary["stages"][key] = distribution
            summary["objects"][obj_id] = object_summary
        return summary

    def print_report(self, records=None, title="全过程耗时统计"):
        summary = self.summarize(records)
        print("\n" + "-" * 92)
        print(
            f"📊 {title}: {summary['frame_count']} 帧, "
            f"{summary['total_seconds']:.2f}s, {summary['effective_hz']:.2f} Hz"
        )
        print(f"{'环节':<18} {'总计(ms)':>12} {'平均/帧(ms)':>14} {'P95(ms)':>11} {'最大(ms)':>11} {'占帧时间':>10}")
        for key, _ in self.STAGES:
            stage = summary["stages"][key]
            if stage["frames_present"] == 0:
                continue
            print(
                f"{stage['label']:<18} {stage['total_ms']:>12.1f} "
                f"{stage['mean_per_frame_ms']:>14.2f} "
                f"{stage['p95_when_present_ms']:>11.2f} "
                f"{stage['max_ms']:>11.2f} "
                f"{stage['frame_time_percent']:>9.1f}%"
            )
        if summary["events"].get("pose_backend"):
            backend_text = ", ".join(
                f"{name}={count}次"
                for name, count in sorted(summary["events"]["pose_backend"].items())
            )
            print(f"Pose后端: {backend_text}")
        icp_recovery_counts = summary["events"].get("icp_recovery")
        if icp_recovery_counts:
            print(
                "ICP重新捕获: 质心初值重试成功="
                f"{icp_recovery_counts.get('centroid_retry_success', 0)}次"
            )
        for cloud_name, label in (
            ("partial", "局部点云ICP预处理"),
            ("complete", "完整模型ICP预处理"),
        ):
            sampling_counts = summary["events"].get(f"{cloud_name}_sampling")
            if sampling_counts:
                print(
                    f"{label}采样: 实际降采样={sampling_counts.get('downsampled', 0)}次, "
                    f"缓存命中={sampling_counts.get('cache_hit', 0)}次, "
                    f"无需采样={sampling_counts.get('skipped', 0)}次"
                )
        print("-" * 92)
        return summary

    def print_object_report(
        self,
        min_frame_index: Optional[int] = None,
        title: str = "逐物体 Pose Update 耗时统计",
    ):
        summary = self.summarize_object_updates(min_frame_index)
        if not summary["objects"]:
            return summary
        print("\n" + "-" * 132)
        print(f"📦 {title}")
        print("共享环节会出现在每个活跃ID中；它表示该ID经历的帧级延迟，不能跨ID求和。")
        print("均值/更新将未执行的可选环节按0计；执行均值和分位数只使用真正执行该环节的样本。")
        print("可信度基于均值95%CI：高(n>=30且相对半宽<=10%)，中(n>=10且<=25%)，其余为低。")
        for obj_id, object_summary in summary["objects"].items():
            metadata = object_summary.get("metadata", {})
            database_id = metadata.get("database_object_id")
            database_name = metadata.get("database_object_name", "")
            database_text = (
                f" -> DB {database_id}:{database_name}" if database_id is not None else ""
            )
            outcomes = ", ".join(
                f"{name}={count}"
                for name, count in sorted(object_summary["outcomes"].items())
            )
            print(
                f"\nID {obj_id}{database_text} | "
                f"updates={object_summary['update_count']} | {outcomes}"
            )
            frequency = object_summary["frequency"]
            print(
                f"频率: tracking尝试={frequency['tracking_attempt_hz']:.2f} Hz | "
                f"有效mask={frequency['valid_mask_hz']:.2f} Hz "
                f"({frequency['valid_mask_count']}帧) | "
                f"有效pose={frequency['valid_pose_hz']:.2f} Hz "
                f"({frequency['valid_pose_count']}帧)"
            )
            print(
                f"{'环节':<18} {'样本/更新':>11} {'覆盖率':>8} "
                f"{'均值/更新':>10} {'执行均值':>10} {'P50':>8} "
                f"{'P90':>8} {'P95':>8} {'P99':>8} {'标准差':>9} "
                f"{'均值95%CI(ms)':>20} {'可信度':>7}"
            )
            for key, label in self.OBJECT_STAGES:
                stage = object_summary["stages"].get(key)
                if stage is None:
                    continue
                ci_low, ci_high = stage["mean_ci95_ms"]
                print(
                    f"{label:<18} "
                    f"{stage['sample_count']:>5}/{object_summary['update_count']:<5} "
                    f"{stage['presence_percent']:>7.1f}% "
                    f"{stage['mean_per_update_ms']:>10.2f} "
                    f"{stage['mean_when_present_ms']:>10.2f} "
                    f"{stage['median_ms']:>8.2f} "
                    f"{stage['p90_ms']:>8.2f} "
                    f"{stage['p95_ms']:>8.2f} "
                    f"{stage['p99_ms']:>8.2f} "
                    f"{stage['std_ms']:>9.2f} "
                    f"[{ci_low:>7.2f}, {ci_high:>7.2f}] "
                    f"{stage['confidence']:>7}"
                )
        print("-" * 132)
        return summary

    def write_json(self):
        if self.output_path is None:
            return None
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summarize()
        payload["raw_time_unit"] = "seconds"
        payload["summary_time_unit"] = "milliseconds"
        payload["frames"] = self.frames
        payload["object_update_summary"] = self.summarize_object_updates()
        payload["object_updates"] = self.object_updates
        recovery_profiler = getattr(self, "recovery_profiler", None)
        if recovery_profiler is not None:
            payload["tracking_recovery"] = recovery_profiler.summarize()
        recovery_breakdown = getattr(self, "recovery_breakdown_profiler", None)
        if recovery_breakdown is not None:
            payload["recovery_breakdown"] = recovery_breakdown.summarize()
        yolo_detector = getattr(self, "yolo_detector", None)
        if yolo_detector is not None:
            payload["yolo_startup"] = yolo_detector.startup_telemetry
        payload["pose_backend"] = getattr(self, "pose_backend", "icp")
        with self.output_path.open("w", encoding="utf-8") as output_file:
            json.dump(payload, output_file, ensure_ascii=False, indent=2)
        return self.output_path


#from scipy.spatial.transform import Rotation as R

def _orthonormalize(Rm):
    """用 SVD 纠正数值误差，保证 R ∈ SO(3)"""
    U, _, Vt = np.linalg.svd(Rm)
    R_fix = U @ Vt
    if np.linalg.det(R_fix) < 0:
        U[:, -1] *= -1
        R_fix = U @ Vt
    return R_fix

def _build_link2opt(R_robot_link, axis_mode="desired"):
    """
    根据模式生成 link->optical 的 3x3 旋转：
    - 'desired': 让相机颜色轴在世界系方向为：
        红 x_cam ≈ [0, +1, 0] (world +Y)
        绿 y_cam ≈ (1/sqrt(2))*[+1, 0, -1] (world +X 与 -Z 对角)
        蓝 z_cam ≈ (1/sqrt(2))*[-1, 0, -1] (world -X 与 -Z 对角)
      => R_desired_world 的列即为 (x_cam, y_cam, z_cam) 在世界系中的方向
      link->desired = R_robot_link^T @ R_desired_world
    - 'standard': RealSense/ROS 常用 optical（x右、y下、z前）：
      R_link2opt = Rx(-90deg) @ Rz(-90deg) = [[0,0,1],[-1,0,0],[0,-1,0]]
    """
    if axis_mode == "desired":
        s = 1.0 / np.sqrt(2.0)
        R_desired_world = np.array([
            [0.0,  s,  -s],   # world X 分量
            [1.0, 0.0,  0.0], # world Y 分量（红轴对齐 +Y）
            [0.0, -s,  -s]    # world Z 分量
        ], dtype=float)
        R_link2opt = _orthonormalize(R_robot_link.T @ R_desired_world)
    elif axis_mode == "standard":
        R_link2opt = np.array([
            [0.0,  0.0,  1.0],
            [-1.0, 0.0,  0.0],
            [0.0, -1.0,  0.0]
        ], dtype=float)
    else:
        raise ValueError("axis_mode must be 'desired' or 'standard'")
    return R_link2opt

# Support both ``python -m synctwin.online.run_pipeline`` and direct execution
# from a source checkout.
try:
    from synctwin.paths import (
        INTEGRATIONS_ROOT,
        MEMORY_BANK_ROOT,
        ONLINE_ROOT,
        OUTPUTS_ROOT,
        REPOSITORY_ROOT,
        THIRD_PARTY_ROOT,
        WEIGHTS_ROOT,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from synctwin.paths import (
        INTEGRATIONS_ROOT,
        MEMORY_BANK_ROOT,
        ONLINE_ROOT,
        OUTPUTS_ROOT,
        REPOSITORY_ROOT,
        THIRD_PARTY_ROOT,
        WEIGHTS_ROOT,
    )

current_dir = ONLINE_ROOT
project_root = REPOSITORY_ROOT

from synctwin.online.core.realtime_pipeline import IntegratedRealtimePipelineGPU


class IsaacSimObjectImportClient:
    """Isaac Sim物体导入客户端"""

    def __init__(self, host='localhost', port=5007, timeout=3.0):
        """初始化客户端

        Args:
            host: Isaac Sim服务器地址
            port: Isaac Sim服务器端口
        """
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket = None
        self.logger = logging.getLogger(__name__)

    def connect(self):
        """连接到Isaac Sim服务器"""
        self.disconnect(log=False)
        try:
            self.socket = socket.create_connection(
                (self.host, self.port), timeout=self.timeout
            )
            self.logger.info(f"✅ 已连接到Isaac Sim服务器 {self.host}:{self.port}")
            return True
        except Exception as e:
            self.socket = None
            self.logger.error(f"❌ 连接Isaac Sim服务器失败: {e}")
            return False

    def disconnect(self, log=True):
        """断开连接"""
        sock = self.socket
        self.socket = None
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
            if log:
                self.logger.info("✅ 已断开Isaac Sim连接")

    def _send_message(self, message):
        """Send one newline-delimited JSON message."""
        if self.socket is None:
            self.logger.error("❌ Isaac Sim未连接，无法发送消息")
            return False
        try:
            json_data = json.dumps(message) + '\n'
            self.socket.sendall(json_data.encode('utf-8'))
            return True
        except (OSError, TypeError, ValueError) as e:
            self.logger.error(f"❌ 发送到Isaac Sim失败: {e}")
            self.disconnect(log=False)
            return False

    def import_object(self, object_name, file_path, position, quaternion, scale=None):
        """导入物体到Isaac Sim

        Args:
            object_name: 物体名称
            file_path: STL文件路径
            position: 位置 [x, y, z]
            quaternion: 四元数 [x, y, z, w]
            scale: 缩放 [sx, sy, sz]，默认 [0.001, 0.001, 0.001]
        """
        if scale is None:
            scale = [0.001, 0.001, 0.001]

        message = {
            'type': 'import_object',
            'object_name': object_name,
            'file_path': file_path,
            'position': position,
            'quaternion': quaternion,
            'scale': scale,
        }

        if self._send_message(message):
            self.logger.info(f"✅ 已发送物体导入请求到Isaac Sim: {object_name}")
            return True
        return False

    def update_pose(self, object_name, position, quaternion):
        """更新物体pose（删除原物体并添加新物体）

        Args:
            object_name: 物体名称
            position: 位置 [x, y, z]
            quaternion: 四元数 [x, y, z, w]
        """
        message = {
            'type': 'update_pose',
            'object_name': object_name,
            'position': position,
            'quaternion': quaternion,
        }

        if self._send_message(message):
            self.logger.info(f"✅ 已发送物体更新请求到Isaac Sim: {object_name}")
            return True
        return False


class IntegratedRealtimePipelineGPUIsaac(IntegratedRealtimePipelineGPU):
    """
    整合实时分割、物体识别、姿态估计和Isaac Sim环境发送的管道
    """

    def __init__(self,
                 camera_width: int = 640,
                 camera_height: int = 480,
                 camera_fps: int = 30,
                 sam2_model: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                 sam2_checkpoint: str = "weights/sam2/sam2.1_hiera_large.pt",
                 object_database_path: str = str(
                     MEMORY_BANK_ROOT / "object_database.json"
                 ),
                 isaac_host: str = "localhost",
                 isaac_port: int = 5007,
                 isaac_timeout: float = 3.0,
                 isaac_quaternion_order: str = "wxyz",
                 connect_isaac: bool = True,
                 cpu_icp_voxel_size_mm: float = 3.0,
                 cpu_icp_iterations: Tuple[int, int, int] = (10, 7, 5),
                 cpu_icp_max_partial_points: int = 15000,
                 cpu_icp_mode: str = "colored",
                 icp_backend: str = "cpu",
                 database_object_id: Optional[int] = 1,
                 object_id_map: Optional[Dict[int, int]] = None,
                 profile_interval: int = 30,
                 profile_output: Optional[str] = None,
                 recovery_min_mask_pixels: int = 50,
                 recovery_lost_frames: int = 2,
                 recovery_found_frames: int = 2,
                 pose_backend: str = "icp",
                 recovery_detector: str = "yolo",
                 yolo_model: Optional[str] = None,
                 yolo_device: str = "cuda",
                 yolo_confidence: float = 0.10,
                 yolo_iou: float = 0.45,
                 yolo_image_size: int = 640,
                 yolo_recovery_interval: int = 1,
                 yolo_appearance_threshold: float = 0.45,
                 yolo_auto_assign_id: bool = False,
                 yolo_enabled_database_ids: Tuple[int, ...] = (1, 3, 4),
                 show_yolo_boxes: bool = True,
                 yolo_display_interval: int = 5,
                 foundationpose_host: str = "127.0.0.1",
                 foundationpose_port: int = 5011,
                 foundationpose_timeout: float = 30.0,
                 gpu_profiler=None,
                 verbose: bool = False):
        """
        初始化整合管道（Isaac Sim版本）

        Args:
            camera_width: 相机宽度
            camera_height: 相机高度
            camera_fps: 相机帧率
            sam2_model: SAM2模型配置路径
            sam2_checkpoint: SAM2检查点路径
            object_database_path: 物体数据库路径
            isaac_host: Isaac Sim服务器主机
            isaac_port: Isaac Sim服务器端口
            verbose: 是否打印详细调试信息（默认False）
                    - False: 只打印物体ID和机器人坐标系（滤波后），提高速度
                    - True: 打印所有调试信息（变换矩阵、欧拉角、点云中心等）
        """
        # Set subclass fields first: if parent initialization fails after the
        # camera starts, polymorphic cleanup must still be safe.
        self.isaac_client = IsaacSimObjectImportClient(
            host=isaac_host, port=isaac_port, timeout=isaac_timeout
        )
        self.isaac_connected = False
        if isaac_quaternion_order not in ("xyzw", "wxyz"):
            raise ValueError("isaac_quaternion_order must be 'xyzw' or 'wxyz'")
        self.isaac_quaternion_order = isaac_quaternion_order
        self._cleanup_done = False
        self.timing_profiler = TrackingTimingProfiler(
            report_interval=profile_interval,
            output_path=profile_output,
        )
        self.recovery_profiler = TrackingRecoveryProfiler(
            min_mask_pixels=recovery_min_mask_pixels,
            lost_frames=recovery_lost_frames,
            recovered_frames=recovery_found_frames,
        )
        self.timing_profiler.recovery_profiler = self.recovery_profiler
        self.recovery_breakdown_profiler = RecoveryBreakdownProfiler()
        self.timing_profiler.recovery_breakdown_profiler = (
            self.recovery_breakdown_profiler
        )
        if pose_backend not in ("icp", "foundationpose"):
            raise ValueError("pose_backend must be 'icp' or 'foundationpose'")
        if recovery_detector not in ("yolo", "none"):
            raise ValueError("recovery_detector must be 'yolo' or 'none'")
        if yolo_recovery_interval < 1:
            raise ValueError("yolo_recovery_interval must be positive")
        if yolo_display_interval < 1:
            raise ValueError("yolo_display_interval must be positive")
        self.pose_backend = pose_backend
        self.recovery_detector_name = recovery_detector
        self.yolo_detector = None
        self.yolo_recovery_interval = int(yolo_recovery_interval)
        self.yolo_appearance_threshold = float(yolo_appearance_threshold)
        self.yolo_auto_assign_id = bool(yolo_auto_assign_id)
        self.yolo_enabled_database_ids = tuple(
            int(value) for value in yolo_enabled_database_ids
        )
        self.show_yolo_boxes = bool(show_yolo_boxes)
        self.yolo_display_interval = int(yolo_display_interval)
        self.latest_yolo_detections = []
        self._last_yolo_display_frame = -self.yolo_display_interval
        self._draw_yolo_detections_bgr = None
        self.fixed_object_id_map = set((object_id_map or {}).keys())
        self.queued_yolo_suggestions = {}
        self._lost_object_ids = set()
        self._last_yolo_recovery_frame = {}
        self._gpu_profiled_recovery_ids = set()
        # FoundationPose track_one is independent of SAM2 after registration.
        # Its depth-consistency result drives loss/recovery debouncing instead.
        self._foundationpose_pose_valid = {}
        self.foundationpose_client = None
        self.gpu_profiler = gpu_profiler

        # 调用父类初始化
        super().__init__(
            camera_width=camera_width,
            camera_height=camera_height,
            camera_fps=camera_fps,
            sam2_model=sam2_model,
            sam2_checkpoint=sam2_checkpoint,
            object_database_path=object_database_path,
            simulation_host=isaac_host,
            simulation_port=isaac_port,
            cpu_icp_voxel_size_mm=cpu_icp_voxel_size_mm,
            cpu_icp_iterations=cpu_icp_iterations,
            cpu_icp_max_partial_points=cpu_icp_max_partial_points,
            cpu_icp_mode=cpu_icp_mode,
            icp_backend=icp_backend,
            database_object_id=database_object_id,
            object_id_map=object_id_map,
        )
        if self.gpu_profiler is not None:
            self.gpu_profiler.mark_event("sam2_ready", pose_backend=self.pose_backend)

        if self.recovery_detector_name == "yolo":
            from synctwin.online.components.yolo_recovery import (
                DEFAULT_MODEL,
                YoloRecoveryDetector,
                draw_detections_bgr,
            )

            self.yolo_detector = YoloRecoveryDetector(
                model_path=yolo_model or DEFAULT_MODEL,
                device=yolo_device,
                confidence=yolo_confidence,
                iou=yolo_iou,
                image_size=yolo_image_size,
                enabled_database_ids=self.yolo_enabled_database_ids,
            )
            self._draw_yolo_detections_bgr = draw_detections_bgr
            self.timing_profiler.yolo_detector = self.yolo_detector
            if self.gpu_profiler is not None:
                self.gpu_profiler.mark_event(
                    "yolo_ready", **{
                        "yolo_allocated_delta_mib": self.yolo_detector.startup_telemetry.get(
                            "torch_allocated_delta_mib"
                        )
                    }
                )

        self.depth_scale_m = 0.001
        try:
            active_profile = self.camera.pipeline.get_active_profile()
            self.depth_scale_m = float(
                active_profile.get_device().first_depth_sensor().get_depth_scale()
            )
        except Exception:
            self.logger.warning("Cannot query RealSense depth scale; using 0.001 m/unit")

        if self.pose_backend == "foundationpose":
            from synctwin.online.backends.foundationpose import FoundationPoseBackendClient

            self.foundationpose_client = FoundationPoseBackendClient(
                foundationpose_host, foundationpose_port, foundationpose_timeout
            )
            self.foundationpose_client.connect()
            if self.gpu_profiler is not None:
                self.gpu_profiler.mark_event("foundationpose_connected")

        # 跟踪已导入的物体（避免重复导入）
        self.imported_objects = {}  # {obj_id: object_name}
        self.reference_warning_objects = set()

        # 机器人外参（相机相对于机器人的变换）
        # 默认值：相机相对于机器人的位置和姿态
        self.robot_extrinsics = np.eye(4)  # 4x4变换矩阵
        self.T_robot_link = np.eye(4)
        self.T_robot_optical = np.eye(4)

        # 姿态滤波器：缓存每个物体的历史姿态
        # {obj_id: {'positions': [], 'quaternions': []}}
        self.pose_history = {}
        self.pose_filter_window = 5  # 滤波窗口大小（前5次）
        self.min_poses_before_send = 5  # 至少收集5次姿态后才开始发送

        # 调试信息控制
        self.verbose = verbose

        # 初始化Isaac Sim连接
        if connect_isaac:
            self._initialize_isaac_connection()

    def _overlay_yolo_boxes(self, display_image: np.ndarray) -> np.ndarray:
        if (
            not self.show_yolo_boxes
            or self._draw_yolo_detections_bgr is None
            or not self.latest_yolo_detections
        ):
            return display_image
        return self._draw_yolo_detections_bgr(
            display_image, self.latest_yolo_detections
        )

    def _initialize_isaac_connection(self):
        """初始化Isaac Sim连接"""
        try:
            if self.isaac_client.connect():
                self.isaac_connected = True
                self.logger.info("✅ Isaac Sim连接成功")
            else:
                self.logger.warning("⚠️ 无法连接到Isaac Sim，将继续运行但不发送数据")
                self.isaac_connected = False
        except Exception as e:
            self.logger.error(f"❌ Isaac Sim初始化失败: {e}")
            self.isaac_connected = False


    # =========================
    # 你要的两个成员函数
    # =========================

    def set_robot_extrinsics(self, position, quaternion, frame='optical', axis_mode='standard'):
        """
        设置相机外参（相机相对于机器人/世界的位姿）
        - frame: 'link' 表示传入的是 camera_link；'optical' 表示传入的就是相机最终使用的相机帧。
        - axis_mode:
            'desired'  -> 颜色轴按你的指定方向（红≈+Y，绿≈(+X,-Z)，蓝≈(-X,-Z)）
            'standard' -> RealSense/ROS optical 标准（x右 y下 z前）
        """
        T = np.eye(4, dtype=float)
        R_robot_cam_in = Rotation.from_quat(quaternion).as_matrix()   # xyzw
        R_robot_cam_in = _orthonormalize(R_robot_cam_in)
        T[:3, :3] = R_robot_cam_in
        T[:3, 3]  = np.asarray(position, dtype=float)

        if frame == 'link':
            # 传入的是 camera_link（机械装配），算出 link->optical(desired/standard)
            R_link2opt = _build_link2opt(R_robot_cam_in, axis_mode=axis_mode)
            T_link2opt = np.eye(4)
            T_link2opt[:3, :3] = R_link2opt

            self.T_robot_link    = T
            self.T_robot_optical = T @ T_link2opt

        elif frame == 'optical':
            # 传入的已是期望使用的相机帧（desired/standard 的 optical）
            self.T_robot_optical = T
            # 反推出 link 仅供需要时参考
            if axis_mode == 'standard':
                R_link2opt = _build_link2opt(np.eye(3), axis_mode='standard')  # 固定标准旋转
                T_link2opt = np.eye(4); T_link2opt[:3, :3] = R_link2opt
                self.T_robot_link = T @ np.linalg.inv(T_link2opt)
            else:
                # 在 'desired' 下没有唯一的 link，置空或同光学
                self.T_robot_link = T.copy()
        else:
            raise ValueError("frame must be 'link' or 'optical'")

    def transform_pose_to_robot_frame(self, position_mm, quaternion):
        """
        将物体 pose 从相机帧(光学帧)转换到机器人/世界系
        - position_mm: 物体在相机帧的位置，单位 mm
        - quaternion : 物体在相机帧的四元数 (xyzw)
        说明：
        已假设 self.T_robot_optical 是“相机使用帧”（desired 或 standard optical）
        故不需要任何临时翻轴补丁。
        """
        T_cam_obj = np.eye(4, dtype=float)
        R_cam_obj = Rotation.from_quat(quaternion).as_matrix()
        R_cam_obj = _orthonormalize(R_cam_obj)
        T_cam_obj[:3, :3] = R_cam_obj
        T_cam_obj[:3, 3]  = np.asarray(position_mm, dtype=float) * 1e-3  # mm -> m

        T_robot_obj = self.T_robot_optical @ T_cam_obj

        t = T_robot_obj[:3, 3].copy()
        # Keep scipy/CLI/TCP on one convention: [x, y, z, w].
        q = Rotation.from_matrix(T_robot_obj[:3, :3]).as_quat()
        return t, q




    def add_pose_to_filter(self, obj_id: int, position: np.ndarray, quaternion: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        添加姿态到滤波器，并返回是否应该发送以及滤波后的姿态

        Args:
            obj_id: 物体ID
            position: 位置 [x, y, z]（米）
            quaternion: 四元数 [x, y, z, w]

        Returns:
            (should_send, filtered_position, filtered_quaternion)
            - should_send: 是否应该发送（前5次返回False，之后返回True）
            - filtered_position: 滤波后的位置（前5次返回None）
            - filtered_quaternion: 滤波后的四元数（前5次返回None）
        """
        # 初始化该物体的历史记录
        if obj_id not in self.pose_history:
            self.pose_history[obj_id] = {
                'positions': [],
                'quaternions': []
            }

        history = self.pose_history[obj_id]

        # 添加当前姿态到历史
        history['positions'].append(position.copy())
        history['quaternions'].append(quaternion.copy())

        # 保持滑动窗口大小
        if len(history['positions']) > self.pose_filter_window:
            history['positions'].pop(0)
            history['quaternions'].pop(0)

        # 检查是否收集了足够的姿态
        num_poses = len(history['positions'])

        if num_poses < self.min_poses_before_send:
            # 前5次不发送
            print(f"   🔄 姿态滤波: 收集中 ({num_poses}/{self.min_poses_before_send})")
            return False, None, None

        # 计算平均位置（简单平均）
        positions_array = np.array(history['positions'])
        avg_position = np.mean(positions_array, axis=0)

        # 计算平均四元数（使用SLERP的近似方法）
        quaternions_array = np.array(history['quaternions'])
        avg_quaternion = self._average_quaternions(quaternions_array)

        print(f"   ✅ 姿态滤波: 使用 {num_poses} 次平均")

        return True, avg_position, avg_quaternion

    def _average_quaternions(self, quaternions: np.ndarray) -> np.ndarray:
        """
        计算四元数的平均值

        使用简单的平均后归一化方法（适用于小角度变化）
        对于大角度变化，应该使用更复杂的SLERP方法

        Args:
            quaternions: 四元数数组，形状为 (N, 4)，每行为 [x, y, z, w]

        Returns:
            平均四元数 [x, y, z, w]
        """
        # 确保所有四元数在同一半球（避免平均时抵消）
        # 如果 q 和 -q 表示相同的旋转，我们需要统一符号
        reference = quaternions[0]
        aligned_quaternions = []

        for q in quaternions:
            # 如果点积为负，说明在相反半球，取反
            if np.dot(reference, q) < 0:
                aligned_quaternions.append(-q)
            else:
                aligned_quaternions.append(q)

        # 简单平均
        avg_quat = np.mean(aligned_quaternions, axis=0)

        # 归一化
        avg_quat = avg_quat / np.linalg.norm(avg_quat)

        return avg_quat

    def send_object_to_isaac(self, obj_id: int, position: list, quaternion: list,
                            stl_path: str, scale: list = None):
        """
        发送物体到Isaac Sim

        Args:
            obj_id: 物体ID
            position: 位置 [x, y, z]
            quaternion: 四元数 [x, y, z, w]
            stl_path: STL文件路径
            scale: 缩放 [sx, sy, sz]
        """
        if not self.isaac_connected:
            self.logger.warning("⚠️ Isaac Sim未连接，跳过发送")
            return False

        if scale is None:
            scale = [0.001, 0.001, 0.001]

        try:
            object_name = f"object_{obj_id}"
            # Internally scipy and the pose filter always use xyzw.  Isaac Sim
            # APIs and cuRobo normally use wxyz, so convert only at the network
            # boundary and keep the order configurable for custom servers.
            outgoing_quaternion = list(quaternion)
            if self.isaac_quaternion_order == "wxyz":
                outgoing_quaternion = [
                    quaternion[3], quaternion[0], quaternion[1], quaternion[2]
                ]

            # 检查是否已导入过此物体
            if obj_id in self.imported_objects:
                # 更新已存在的物体
                self.logger.info(f"🔄 更新物体 {obj_id} 的pose到Isaac Sim")
                sent = self.isaac_client.update_pose(object_name, position, outgoing_quaternion)
            else:
                # 导入新物体
                import_message = (
                    f"📤 导入物体 {obj_id} 到Isaac Sim: mesh={Path(stl_path).name}"
                )
                print(import_message)
                self.logger.info(import_message)
                if not Path(stl_path).is_file():
                    self.logger.error(f"❌ STL文件不存在: {stl_path}")
                    return False
                sent = self.isaac_client.import_object(
                    object_name, str(Path(stl_path).resolve()), position, outgoing_quaternion, scale
                )
                if sent:
                    self.imported_objects[obj_id] = object_name

            if not sent:
                self.isaac_connected = False
                return False

            return True
        except Exception as e:
            self.logger.error(f"❌ 发送物体到Isaac Sim失败: {e}")
            return False

    def cleanup(self):
        """清理资源"""
        if getattr(self, '_cleanup_done', False):
            return
        try:
            if getattr(self, 'isaac_client', None):
                self.isaac_client.disconnect()
            if getattr(self, 'foundationpose_client', None):
                self.foundationpose_client.close()
            self.isaac_connected = False
            super().cleanup()
            self._cleanup_done = True
        except Exception as e:
            if getattr(self, 'logger', None):
                self.logger.error(f"❌ 资源清理失败: {e}")

    def __del__(self):
        """析构函数"""
        try:
            self.cleanup()
        except Exception:
            pass

    def run_realtime_benchmark(self):
        """
        运行实时性能测试模式（持续循环计算姿态）并发送到Isaac Sim

        操作逻辑：
        1. 左键点击物体添加前景点
        2. 按空格键排队物体（可以添加多个物体）
        3. 按Enter键开始持续循环计算所有物体的姿态
        4. 每次计算完成后，将物体信息发送到Isaac Sim
        5. 按'q'键退出
        """
        from scipy.spatial.transform import Rotation
        from pathlib import Path

        # Connection/fallback warnings are important during a live run.  Keep
        # normal mode quiet without hiding those warnings.
        logging.getLogger().setLevel(logging.INFO if self.verbose else logging.WARNING)

        print("🚀 启动实时性能测试模式 (Isaac Sim版本)")
        if self.pose_backend == "icp":
            print(
                f"🎨 姿态后端: SAM2 + {self.cpu_icp_mode} ICP "
                f"({self.icp_backend}) | 体素 {self.cpu_icp_voxel_size_mm:g} mm"
            )
        else:
            print("🎨 姿态后端: FoundationPose RPC（SAM2用于初始/recovery mask）")
        print(
            f"🔎 Recovery detector: {self.recovery_detector_name}"
            + (
                f" | interval={self.yolo_recovery_interval} frame(s)"
                if self.yolo_detector is not None else ""
            )
        )
        if self.timing_profiler.report_interval:
            print(
                f"⏱️ 耗时统计: 每 {self.timing_profiler.report_interval} 帧汇总一次，"
                "同时按物体ID输出Update分布与95%置信区间"
            )
        else:
            print("⏱️ 耗时统计: 退出时按帧及物体ID打印全过程汇总")

        # 性能统计
        total_frames = 0

        # 临时目录（用于ICP临时文件）
        temp_dir = self.output_dir / "realtime_temp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        # 添加状态变量
        mouse_points = []
        mouse_labels = []
        tracking_started = False
        computing = False
        visual_frame_index = 0

        # 鼠标回调函数
        def mouse_callback(event, x, y, flags, param):
            nonlocal mouse_points, mouse_labels
            if event == cv2.EVENT_LBUTTONDOWN:
                mouse_points.append((x, y))
                mouse_labels.append(1)
                print(f"🎯 添加前景点在 ({x}, {y})")
            elif event == cv2.EVENT_RBUTTONDOWN:
                mouse_points.append((x, y))
                mouse_labels.append(0)
                print(f"🚫 添加背景点在 ({x}, {y})")

        cv2.namedWindow("Realtime Benchmark (Isaac Sim)", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("Realtime Benchmark (Isaac Sim)", mouse_callback)

        self.is_running = True

        try:
            while self.is_running:
                frame_start = time.perf_counter()
                stage_times = {}
                object_update_times = {}
                object_update_outcomes = {}
                object_update_metadata = {}

                # 捕获帧
                stage_start = time.perf_counter()
                color_image, depth_image, intrinsics = self.capture_frame()
                stage_times["capture"] = time.perf_counter() - stage_start
                if color_image is None:
                    continue
                visual_frame_index += 1

                # 显示图像
                stage_start = time.perf_counter()
                display_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
                stage_times["display_prepare"] = time.perf_counter() - stage_start
                stage_times["yolo_visualization"] = 0.0
                if (
                    self.yolo_detector is not None
                    and self.show_yolo_boxes
                    and visual_frame_index - self._last_yolo_display_frame
                    >= self.yolo_display_interval
                ):
                    yolo_visual_started = time.perf_counter()
                    self.latest_yolo_detections = self.yolo_detector.detect(
                        color_image
                    )
                    stage_times["yolo_visualization"] = (
                        time.perf_counter() - yolo_visual_started
                    )
                    self._last_yolo_display_frame = visual_frame_index

                # 如果还没开始跟踪，等待用户添加物体
                if not tracking_started:
                    display_image = self._overlay_yolo_boxes(display_image)
                    # 绘制提示点
                    for (x, y), label in zip(mouse_points, mouse_labels):
                        color = (0, 255, 0) if label == 1 else (0, 0, 255)
                        cv2.circle(display_image, (x, y), 5, color, -1)

                    # 显示排队物体数量
                    queued_count = self.sam2_wrapper.get_queued_objects_count()
                    status_text = f"Queued: {queued_count} | Points: {len(mouse_points)} | Press SPACE to queue, ENTER to start"
                    cv2.putText(display_image, status_text,
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.imshow("Realtime Benchmark (Isaac Sim)", display_image)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord(' '):
                        # 排队当前物体
                        if mouse_points and mouse_labels:
                            obj_id = self.sam2_wrapper.queue_object(
                                points=mouse_points.copy(),
                                labels=mouse_labels.copy()
                            )
                            if obj_id > 0:
                                if self.yolo_detector is not None:
                                    if self._last_yolo_display_frame == visual_frame_index:
                                        detections = list(self.latest_yolo_detections)
                                    else:
                                        detections = self.yolo_detector.detect(color_image)
                                        self.latest_yolo_detections = list(detections)
                                        self._last_yolo_display_frame = visual_frame_index
                                    positive_points = [
                                        point for point, label in zip(mouse_points, mouse_labels)
                                        if label == 1
                                    ]
                                    suggestion = self.yolo_detector.match_clicked_object(
                                        detections, positive_points, color_image.shape
                                    )
                                    if suggestion is not None:
                                        self.queued_yolo_suggestions[obj_id] = suggestion
                                        print(
                                            f"🔎 YOLO建议: SAM2 ID {obj_id} -> "
                                            f"DB {suggestion.database_id} "
                                            f"{suggestion.database_name} "
                                            f"(conf={suggestion.confidence:.2f})"
                                        )
                                        if (
                                            self.yolo_auto_assign_id
                                            and obj_id not in self.fixed_object_id_map
                                        ):
                                            self.object_id_map[obj_id] = suggestion.database_id
                                            print("✅ 已启用 --yolo-auto-assign-id，采用该映射")
                                    else:
                                        print("⚠️ YOLO未能确认点击物体，保留命令行/默认ID映射")
                                print(f"📋 排队物体 {obj_id} (总计: {self.sam2_wrapper.get_queued_objects_count()})")
                                print("💡 继续添加物体或按Enter开始性能测试")
                                mouse_points.clear()
                                mouse_labels.clear()
                            else:
                                print("⚠️ 无法排队物体（跟踪已开始）")
                        else:
                            print("⚠️ 请先点击物体添加提示点")
                    elif key == 13:  # Enter键
                        # 处理所有排队的物体并开始性能测试
                        queued_count = self.sam2_wrapper.get_queued_objects_count()
                        if queued_count > 0:
                            print(f"\n🚀 处理 {queued_count} 个排队物体...")
                            masks = self.sam2_wrapper.process_queued_objects(color_image)
                            self.current_masks.update(masks)
                            self.recovery_profiler.register(masks.keys())
                            if self.pose_backend == "foundationpose":
                                self._foundationpose_pose_valid.update(
                                    {obj_id: True for obj_id in masks}
                                )
                            if self.yolo_detector is not None:
                                for obj_id, mask in masks.items():
                                    self.yolo_detector.register_reference(
                                        obj_id, color_image, mask
                                    )
                            tracking_started = True
                            print(f"✅ 开始跟踪 {len(masks)} 个物体")
                            print("🔄 开始持续循环计算姿态并发送到Isaac Sim...\n")
                        else:
                            print("⚠️ 没有排队的物体需要处理")
                    continue

                # 如果正在计算，跳过本帧
                if computing:
                    display_image = self._overlay_yolo_boxes(display_image)
                    cv2.imshow("Realtime Benchmark (Isaac Sim)", display_image)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    continue

                # 标记开始计算
                computing = True

                # 更新SAM2跟踪
                stage_start = time.perf_counter()
                sam2_tracking_elapsed = 0.0
                if self.sam2_wrapper and self.current_masks:
                    expected_object_ids = set(self.current_masks)
                    if self.pose_backend == "foundationpose":
                        # No SAM2 propagation in steady FoundationPose mode.
                        # A valid pseudo-observation keeps the existing loss
                        # debounce logic, now driven by track_one depth health.
                        masks = {
                            obj_id: self.current_masks.get(obj_id)
                            for obj_id in expected_object_ids
                            if self._foundationpose_pose_valid.get(obj_id, True)
                        }
                    else:
                        masks = self.sam2_wrapper.track_objects(color_image) or {}
                    if self.pose_backend == "icp":
                        for tracked_obj_id in expected_object_ids:
                            # Do not reuse a stale mask when SAM2 omitted this ID.
                            self.current_masks[tracked_obj_id] = masks.get(
                                tracked_obj_id
                            )
                        for tracked_obj_id, tracked_mask in masks.items():
                            self.current_masks[tracked_obj_id] = tracked_mask
                    transitions = self.recovery_profiler.observe(
                        expected_object_ids,
                        masks,
                        frame_index=total_frames + 1,
                    )
                    if self.pose_backend == "icp":
                        sam2_tracking_elapsed = time.perf_counter() - stage_start
                    for tracked_obj_id, transition, mask_pixels in transitions:
                        if transition == "lost":
                            if self.pose_backend == "foundationpose":
                                # Prevent an automatic register with the stale
                                # initialization mask.  Only a successful YOLO
                                # + single-frame SAM2 recovery may restore it.
                                self.current_masks[tracked_obj_id] = None
                            cleared_icp_states = self.reset_object_pose_state(
                                tracked_obj_id
                            )
                            self.pose_history.pop(tracked_obj_id, None)
                            self._lost_object_ids.add(tracked_obj_id)
                            self._gpu_profiled_recovery_ids.discard(tracked_obj_id)
                            self.recovery_breakdown_profiler.mark_lost(
                                tracked_obj_id, total_frames + 1
                            )
                            if self.foundationpose_client is not None:
                                self.foundationpose_client.reset(tracked_obj_id)
                            if self.gpu_profiler is not None:
                                self.gpu_profiler.mark_event(
                                    "tracking_lost",
                                    sample_now=False,
                                    object_id=tracked_obj_id,
                                    frame_index=total_frames + 1,
                                )
                            if self.pose_backend == "foundationpose":
                                print(
                                    f"🔴 ID {tracked_obj_id} FoundationPose "
                                    "mesh-depth一致性连续异常；已清除pose状态和滤波历史"
                                )
                            else:
                                print(
                                    f"🔴 ID {tracked_obj_id} tracking 丢失 "
                                    f"(mask={mask_pixels}px); 已清除 "
                                    f"{cleared_icp_states} 个ICP初值和姿态滤波历史"
                                )
                        else:
                            self._lost_object_ids.discard(tracked_obj_id)
                            latest_event = self.recovery_profiler.events[tracked_obj_id][-1]
                            if self.gpu_profiler is not None:
                                self.gpu_profiler.mark_event(
                                    (
                                        "foundationpose_health_recovered"
                                        if self.pose_backend == "foundationpose"
                                        else "sam2_mask_recovered"
                                    ),
                                    sample_now=False,
                                    object_id=tracked_obj_id,
                                    frame_index=total_frames + 1,
                                )
                            print(
                                f"🟢 ID {tracked_obj_id} tracking 已恢复: "
                                f"{latest_event['recovery_seconds']*1000.0:.1f} ms, "
                                f"{latest_event['recovery_frames']} 帧"
                            )
                    lost_ids = [
                        obj_id for obj_id, state in self.recovery_profiler.states.items()
                        if state["status"] == "lost"
                        and (
                            total_frames - self._last_yolo_recovery_frame.get(
                                obj_id, -self.yolo_recovery_interval
                            ) >= self.yolo_recovery_interval
                        )
                    ]
                    if self.yolo_detector is not None and lost_ids:
                        unprofiled_recovery_ids = [
                            obj_id for obj_id in lost_ids
                            if obj_id not in self._gpu_profiled_recovery_ids
                        ]
                        if self.gpu_profiler is not None and unprofiled_recovery_ids:
                            self.gpu_profiler.mark_event(
                                "yolo_recovery_start",
                                sample_now=False,
                                object_ids=unprofiled_recovery_ids,
                                frame_index=total_frames + 1,
                            )
                        yolo_started = time.perf_counter()
                        reused_visualization_detections = (
                            self._last_yolo_display_frame == visual_frame_index
                        )
                        if reused_visualization_detections:
                            detections = list(self.latest_yolo_detections)
                            yolo_elapsed = stage_times.get(
                                "yolo_visualization", 0.0
                            )
                        else:
                            detections = self.yolo_detector.detect(color_image)
                            self.latest_yolo_detections = list(detections)
                            self._last_yolo_display_frame = visual_frame_index
                            yolo_elapsed = time.perf_counter() - yolo_started
                        available_detections = list(detections)
                        # If this frame already ran YOLO for visualization, the
                        # same inference is shared with recovery and must not be
                        # counted twice in the frame total.
                        stage_times["yolo_recovery"] = (
                            0.0 if reused_visualization_detections else yolo_elapsed
                        )
                        for tracked_obj_id in lost_ids:
                            self._last_yolo_recovery_frame[tracked_obj_id] = total_frames
                            object_update_times.setdefault(tracked_obj_id, {})[
                                "yolo_recovery"
                            ] = yolo_elapsed
                            expected_database_id = self.object_id_map.get(
                                tracked_obj_id, self.database_object_id or 1
                            )
                            match_started = time.perf_counter()
                            detection, appearance_similarity = (
                                self.yolo_detector.match_reference(
                                    available_detections,
                                    color_image,
                                    tracked_obj_id,
                                    expected_database_id=expected_database_id,
                                    minimum_similarity=self.yolo_appearance_threshold,
                                )
                            )
                            detection_match_ms = (
                                time.perf_counter() - match_started
                            ) * 1000.0
                            attempt = {
                                "frame_index": total_frames + 1,
                                "expected_database_id": expected_database_id,
                                "candidate_count": len(available_detections),
                                "appearance_similarity": appearance_similarity,
                                "yolo_total_ms": yolo_elapsed * 1000.0,
                                "yolo_preprocess_ms": self.yolo_detector.last_timing.get(
                                    "preprocess_ms", 0.0
                                ),
                                "yolo_inference_ms": self.yolo_detector.last_timing.get(
                                    "inference_ms", 0.0
                                ),
                                "yolo_postprocess_ms": self.yolo_detector.last_timing.get(
                                    "postprocess_ms", 0.0
                                ),
                                "detection_match_ms": detection_match_ms,
                                "sam2_reprompt_ms": 0.0,
                                "matched": detection is not None,
                            }
                            if detection is not None:
                                available_detections.remove(detection)
                                reprompt_started = time.perf_counter()
                                if self.pose_backend == "foundationpose":
                                    recovered_mask = (
                                        self.sam2_wrapper.segment_single_frame(
                                            color_image,
                                            obj_id=tracked_obj_id,
                                            points=[detection.center],
                                            labels=[1],
                                        )
                                    )
                                else:
                                    recovered_mask = self.sam2_wrapper.update_object(
                                        tracked_obj_id,
                                        color_image,
                                        points=[detection.center],
                                        labels=[1],
                                    )
                                reprompt_elapsed = time.perf_counter() - reprompt_started
                                stage_times["sam2_reprompt"] = (
                                    stage_times.get("sam2_reprompt", 0.0)
                                    + reprompt_elapsed
                                )
                                object_update_times.setdefault(tracked_obj_id, {})[
                                    "sam2_reprompt"
                                ] = reprompt_elapsed
                                mask_pixels = (
                                    int(np.count_nonzero(recovered_mask))
                                    if recovered_mask is not None else 0
                                )
                                attempt.update({
                                    "detected_database_id": detection.database_id,
                                    "detected_prompt": detection.prompt,
                                    "detection_confidence": detection.confidence,
                                    "detection_box": detection.xyxy,
                                    "sam2_reprompt_ms": reprompt_elapsed * 1000.0,
                                    "recovered_mask_pixels": mask_pixels,
                                    "sam2_mask_valid": (
                                        mask_pixels
                                        >= self.recovery_profiler.min_mask_pixels
                                    ),
                                })
                                if attempt["sam2_mask_valid"]:
                                    self.current_masks[tracked_obj_id] = recovered_mask
                                    if self.pose_backend == "foundationpose":
                                        self._foundationpose_pose_valid[
                                            tracked_obj_id
                                        ] = True
                                    print(
                                        f"🔄 ID {tracked_obj_id} YOLO recovery: "
                                        f"DB {detection.database_id}, "
                                        f"conf={detection.confidence:.2f}, "
                                        f"appearance={appearance_similarity}, "
                                        f"SAM2 mask={mask_pixels}px"
                                    )
                            self.recovery_breakdown_profiler.record_attempt(
                                tracked_obj_id, attempt
                            )
                        if self.gpu_profiler is not None and unprofiled_recovery_ids:
                            self.gpu_profiler.mark_event(
                                "yolo_recovery_complete",
                                sample_now=False,
                                object_ids=unprofiled_recovery_ids,
                                frame_index=total_frames + 1,
                            )
                            self._gpu_profiled_recovery_ids.update(
                                unprofiled_recovery_ids
                            )
                stage_times["sam2_tracking"] = sam2_tracking_elapsed

                # Capture and SAM2 are frame-level operations shared by every
                # active object.  Copy them into each object's path statistics,
                # but label them as shared so they are never summed across IDs.
                for obj_id in self.current_masks:
                    object_update_times.setdefault(obj_id, {}).update({
                        "capture_shared": stage_times["capture"],
                        "sam2_tracking_shared": stage_times["sam2_tracking"],
                        "yolo_visualization_shared": stage_times.get(
                            "yolo_visualization", 0.0
                        ),
                    })
                    object_update_outcomes.setdefault(obj_id, "started")
                    object_update_metadata.setdefault(obj_id, {})["is_new_object"] = (
                        obj_id in self.new_object_ids
                    )

                # 为所有新物体添加帧数据（生成多凸包）
                stage_start = time.perf_counter()
                for obj_id in self.new_object_ids:
                    if obj_id in self.current_masks:
                        mask = self.current_masks[obj_id]
                        if mask is not None:
                            object_stage_start = time.perf_counter()
                            self.add_new_object_frame(obj_id, color_image, depth_image, mask, intrinsics)
                            object_update_times.setdefault(obj_id, {})[
                                "new_object_modeling"
                            ] = time.perf_counter() - object_stage_start
                stage_times["new_object_modeling"] = time.perf_counter() - stage_start

                # 如果没有masks，跳过
                if not self.current_masks:
                    computing = False
                    stage_start = time.perf_counter()
                    display_image = self._overlay_yolo_boxes(display_image)
                    cv2.imshow("Realtime Benchmark (Isaac Sim)", display_image)
                    key = cv2.waitKey(1) & 0xFF
                    stage_times["visualization_ui"] = time.perf_counter() - stage_start
                    frame_time = time.perf_counter() - frame_start
                    total_frames += 1
                    self.timing_profiler.record_frame(stage_times, frame_time)
                    if key == ord('q'):
                        break
                    continue

                # FoundationPose consumes RGB-D directly.  Only ICP needs an
                # Open3D camera model and a mask-derived partial point cloud.
                stage_start = time.perf_counter()
                segmented_clouds = {}
                segmented_voxel_sizes = {}
                if self.pose_backend == "foundationpose":
                    segmented_clouds = {
                        obj_id: None
                        for obj_id, mask in self.current_masks.items()
                        if mask is not None
                    }
                else:
                    camera_intrinsics_o3d = o3d.camera.PinholeCameraIntrinsic(
                        width=intrinsics.get('width', 640),
                        height=intrinsics.get('height', 480),
                        fx=intrinsics.get('fx', 387.0),
                        fy=intrinsics.get('fy', 387.0),
                        cx=intrinsics.get('ppx', 320.0),
                        cy=intrinsics.get('ppy', 240.0)
                    )
                    for obj_id, mask in self.current_masks.items():
                        object_stage_start = time.perf_counter()
                        if mask is not None and np.any(mask > 0):
                            segmented_cloud = self.pointcloud_processor.segment_point_cloud_with_single_mask(
                                None,
                                mask,
                                color_image,
                                depth_image,
                                camera_intrinsics_o3d,
                                depth_scale=1.0,
                                voxel_size=self.cpu_icp_voxel_size_mm,
                                remove_outliers=True,
                                max_points=self.cpu_icp_max_partial_points,
                            )
                            if segmented_cloud and len(segmented_cloud.points) > 0:
                                segmented_clouds[obj_id] = segmented_cloud
                                segmented_voxel_sizes[obj_id] = getattr(
                                    self.pointcloud_processor,
                                    "last_effective_voxel_size_mm",
                                    self.cpu_icp_voxel_size_mm,
                                )
                                object_update_metadata.setdefault(obj_id, {})[
                                    "point_count"
                                ] = len(segmented_cloud.points)
                            else:
                                object_update_outcomes[obj_id] = "segmentation_empty"
                        else:
                            object_update_outcomes[obj_id] = "invalid_mask"
                        object_update_times.setdefault(obj_id, {})[
                            "pointcloud_segmentation"
                        ] = time.perf_counter() - object_stage_start
                stage_times["pointcloud_segmentation"] = (
                    0.0
                    if self.pose_backend == "foundationpose"
                    else time.perf_counter() - stage_start
                )

                # 处理每个物体并计算姿态
                results = {}
                for obj_id, segmented_cloud in segmented_clouds.items():
                    if (
                        self.pose_backend == "foundationpose"
                        or (segmented_cloud and len(segmented_cloud.points) > 0)
                    ):
                        # 检查是否为新物体
                        if obj_id in self.new_object_ids:
                            if segmented_cloud is None:
                                object_update_outcomes[obj_id] = (
                                    "foundationpose_new_object_unsupported"
                                )
                                continue
                            # 新物体：只显示位置信息
                            object_stage_start = time.perf_counter()
                            points = np.asarray(segmented_cloud.points)
                            center = np.mean(points, axis=0)

                            results[obj_id] = {
                                'position': center.tolist(),
                                'quaternion': [0, 0, 0, 1],
                                'fitness': 1.0,
                                'rmse': 0.0,
                                'num_points': len(points),
                                'is_new_object': True,
                                'vhacd_path': None
                            }
                            object_update_times[obj_id]["pose_decode"] = (
                                time.perf_counter() - object_stage_start
                            )
                            object_update_outcomes[obj_id] = "new_pose_ready"

                            print(f"🆕 新物体 {obj_id}: 中心=[{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}], 点数={len(points)}")
                            continue

                        # 原有物体：进行ICP匹配
                        num_points = (
                            0 if segmented_cloud is None
                            else len(segmented_cloud.points)
                        )

                        # 匹配物体
                        object_stage_start = time.perf_counter()
                        if self.pose_backend == "foundationpose":
                            matched_object = self._database_object_for_tracking_id(
                                obj_id, require_pointcloud=False
                            )
                        else:
                            matched_object = self._match_object_in_database(
                                segmented_cloud, obj_id
                            )
                        object_elapsed = time.perf_counter() - object_stage_start
                        object_update_times[obj_id]["database_match"] = object_elapsed
                        stage_times["database_match"] = (
                            stage_times.get("database_match", 0.0)
                            + object_elapsed
                        )

                        if matched_object:
                            object_update_metadata[obj_id].update({
                                "database_object_id": matched_object.get('id'),
                                "database_object_name": matched_object.get('name', ''),
                            })
                            # 估计姿态
                            object_stage_start = time.perf_counter()
                            if self.pose_backend == "foundationpose":
                                pose_info = self.foundationpose_client.estimate(
                                    tracking_id=obj_id,
                                    database_id=matched_object["id"],
                                    rgb=color_image,
                                    depth_raw=depth_image,
                                    mask=self.current_masks[obj_id],
                                    intrinsics=intrinsics,
                                    depth_scale_m=self.depth_scale_m,
                                )
                            else:
                                pose_info = self._estimate_object_pose(
                                    segmented_cloud,
                                    matched_object,
                                    obj_id,
                                    save_dir=str(temp_dir),
                                    save_temp_files=False,
                                    partial_voxel_size_mm=segmented_voxel_sizes.get(obj_id),
                                )
                            object_elapsed = time.perf_counter() - object_stage_start
                            object_update_times[obj_id]["icp_pose"] = object_elapsed
                            stage_times["icp_pose"] = (
                                stage_times.get("icp_pose", 0.0)
                                + object_elapsed
                            )
                            self.recovery_breakdown_profiler.record_pose_attempt(
                                obj_id=obj_id,
                                pose_backend=self.pose_backend,
                                elapsed_ms=object_elapsed * 1000.0,
                                success=bool(pose_info),
                                frame_index=total_frames + 1,
                            )

                            if self.pose_backend == "foundationpose":
                                self._foundationpose_pose_valid[obj_id] = bool(
                                    pose_info
                                    and pose_info.get("depth_health") == "good"
                                )

                            if pose_info:
                                pose_algorithm = pose_info.get("algorithm", "unknown")
                                self.timing_profiler.count_event(
                                    "pose_backend", pose_algorithm
                                )
                                if self.pose_backend == "icp":
                                    self.timing_profiler.count_event(
                                        "icp_backend", pose_algorithm
                                    )
                                if pose_info.get("reinitialized_from_centroid"):
                                    self.timing_profiler.count_event(
                                        "icp_recovery", "centroid_retry_success"
                                    )
                                    print(
                                        f"🟡 ID {obj_id} ICP旧初值失效，"
                                        "已从当前点云质心重新配准"
                                    )
                                for fp_stage, fp_ms in pose_info.get(
                                    "foundationpose_stage_ms", {}
                                ).items():
                                    normalized_stage = fp_stage.removesuffix("_ms")
                                    if normalized_stage.endswith("_total"):
                                        continue
                                    object_update_times[obj_id][
                                        f"fp_{normalized_stage}"
                                    ] = float(fp_ms) / 1000.0
                                recovery_event = (
                                    self.recovery_breakdown_profiler.mark_pose_recovered(
                                        obj_id,
                                        total_frames + 1,
                                        pose_info.get("algorithm", self.pose_backend),
                                        object_elapsed * 1000.0,
                                    )
                                )
                                if recovery_event is not None:
                                    self._gpu_profiled_recovery_ids.discard(obj_id)
                                    if self.gpu_profiler is not None:
                                        self.gpu_profiler.mark_event(
                                            "pose_recovered",
                                            sample_now=False,
                                            object_id=obj_id,
                                            frame_index=total_frames + 1,
                                            pose_backend=self.pose_backend,
                                        )
                                    print(
                                        f"✅ ID {obj_id} recovery完成: "
                                        f"{recovery_event['confirmed_loss_to_pose_ms']:.1f} ms "
                                        f"({self.pose_backend})"
                                    )
                                for cloud_name, sampling_info in pose_info.get("sampling", {}).items():
                                    if sampling_info.get("cache_hit"):
                                        action = "cache_hit"
                                    elif sampling_info.get("performed_this_update"):
                                        action = "downsampled"
                                    else:
                                        action = "skipped"
                                    self.timing_profiler.count_event(
                                        f"{cloud_name}_sampling", action
                                    )
                                object_stage_start = time.perf_counter()
                                # 【关键修复】使用 T_complete2partial 而不是 T_partial2complete
                                # 原因：VHACD/STL 在数据库坐标系（完整点云坐标系），需要变换到世界坐标系（部分点云坐标系/相机坐标系）
                                # T_complete2partial 将完整点云坐标系变换到部分点云坐标系（相机坐标系）
                                T_complete2partial = np.array(pose_info.get('T_complete2partial', np.eye(4)))

                                # 【调试】打印ICP质量指标（仅在verbose模式下）
                                fitness = pose_info.get('fitness', 0.0)
                                rmse = pose_info.get('rmse', 0.0)
                                if self.verbose:
                                    print(f"   ICP质量: fitness={fitness:.4f}, rmse={rmse:.2f}mm")

                                # 从变换矩阵提取位置和姿态（相机坐标系）
                                position = T_complete2partial[:3, 3].tolist()  # 单位：mm
                                rotation_matrix = T_complete2partial[:3, :3]

                                # 转换为四元数
                                r = Rotation.from_matrix(rotation_matrix)
                                quaternion = r.as_quat().tolist()  # [x, y, z, w]

                                results[obj_id] = {
                                    'position': position,
                                    'quaternion': quaternion,
                                    'fitness': pose_info.get('fitness', 0.0),
                                    'rmse': pose_info.get('rmse', 0.0),
                                    'num_points': num_points,
                                    'is_new_object': False,
                                    'stl_path': matched_object.get('stl_path', ''),
                                    'database_object_id': matched_object.get('id'),
                                    'database_object_name': matched_object.get('name', ''),
                                    'reference_check': matched_object.get('reference_check', {})
                                }
                                object_update_metadata[obj_id].update({
                                    "fitness": pose_info.get('fitness', 0.0),
                                    "rmse_mm": pose_info.get('rmse', 0.0),
                                    "pose_algorithm": pose_algorithm,
                                    # Retained for compatibility with older profiles.
                                    "icp_backend": pose_algorithm,
                                })
                                object_elapsed = time.perf_counter() - object_stage_start
                                object_update_times[obj_id]["pose_decode"] = object_elapsed
                                stage_times["pose_decode"] = (
                                    stage_times.get("pose_decode", 0.0)
                                    + object_elapsed
                                )
                                object_update_outcomes[obj_id] = "pose_ready"
                            else:
                                object_update_outcomes[obj_id] = "pose_estimation_failed"
                        else:
                            object_update_outcomes[obj_id] = "database_match_failed"

                # 更新帧计数
                total_frames += 1

                # 打印结果并发送到Isaac Sim
                stage_start = time.perf_counter()
                isaac_send_time = 0.0
                if results:
                    for obj_id, pose_data in results.items():
                        pos = pose_data['position']  # 相机坐标系，单位：mm
                        quat = pose_data['quaternion']  # 相机坐标系，四元数 [x, y, z, w]
                        fitness = pose_data['fitness']
                        rmse = pose_data['rmse']
                        num_points = pose_data.get('num_points', 0)
                        is_new_object = pose_data.get('is_new_object', False)

                        # 只在verbose模式下打印相机坐标系信息
                        if self.verbose:
                            if is_new_object:
                                print(f"🆕 新物体 {obj_id}: 中心=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]mm (相机坐标系), 点数={num_points}")
                            else:
                                is_abnormal = fitness < 0.5 or rmse > 10.0

                                if is_abnormal:
                                    print(f"⚠️  物体 {obj_id} (相机坐标系): pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]mm, "
                                          f"quat=[{quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f}], "
                                          f"fitness={fitness:.4f}, rmse={rmse:.2f}mm, pts={num_points}")
                                else:
                                    print(f"✅ 物体 {obj_id} (相机坐标系): pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]mm, "
                                          f"quat=[{quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f}]")

                        # 处理新物体和已知物体
                        if is_new_object:
                            # 新物体：获取生成的多凸包STL文件
                            if self.isaac_connected and obj_id in self.new_object_vhacd_paths:
                                # 【修改】直接获取STL路径（不再是列表）
                                stl_path = self.new_object_vhacd_paths[obj_id]

                                if stl_path:
                                    # 转换为绝对路径
                                    stl_path_abs = str(Path(stl_path).resolve())

                                    # 检查文件是否存在
                                    if not Path(stl_path_abs).exists():
                                        self.logger.error(f"❌ STL文件不存在: {stl_path_abs}")
                                        object_update_outcomes[obj_id] = "mesh_missing"
                                        continue

                                    # 只在verbose模式下打印详细信息
                                    if self.verbose:
                                        print(f"\n📤 新物体 {obj_id} 发送到Isaac Sim:")
                                        print(f"   STL文件: {stl_path_abs}")
                                        print(f"   相机坐标系中心: pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]mm")

                                    # 【关键】新物体的STL模型是在相机坐标系下生成的
                                    # 所以初始pose应该是(0,0,0)，让Isaac Sim直接使用STL模型的坐标
                                    # 然后通过机器人外参变换到机器人坐标系
                                    initial_pos = np.array([0.0, 0.0, 0.0])  # 米
                                    initial_quat = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, z, w]

                                    # 转换坐标系：相机坐标系 -> 机器人坐标系
                                    object_stage_start = time.perf_counter()
                                    robot_pos, robot_quat = self.transform_pose_to_robot_frame(
                                        initial_pos, initial_quat
                                    )
                                    object_update_times[obj_id]["coordinate_transform"] = (
                                        time.perf_counter() - object_stage_start
                                    )

                                    # 新物体不使用姿态滤波，直接发送
                                    if self.verbose:
                                        robot_euler = Rotation.from_quat(robot_quat).as_euler('xyz', degrees=True)
                                        print(f"   机器人坐标系: pos=[{robot_pos[0]:.5f}, {robot_pos[1]:.5f}, {robot_pos[2]:.5f}]m")
                                        print(f"   机器人坐标系: quat=[{robot_quat[0]:.4f}, {robot_quat[1]:.4f}, {robot_quat[2]:.4f}, {robot_quat[3]:.4f}]")
                                        print(f"   机器人欧拉角: [{robot_euler[0]:.2f}, {robot_euler[1]:.2f}, {robot_euler[2]:.2f}]度")
                                    else:
                                        # 简洁模式：只打印物体ID和STL文件
                                        print(f"🆕 新物体 {obj_id}: STL={Path(stl_path_abs).name}, "
                                              f"pos=[{robot_pos[0]:.5f}, {robot_pos[1]:.5f}, {robot_pos[2]:.5f}]m")

                                    # 发送到Isaac Sim（使用绝对路径）
                                    send_start = time.perf_counter()
                                    sent = self.send_object_to_isaac(
                                        obj_id,
                                        robot_pos.tolist(),
                                        robot_quat.tolist(),
                                        stl_path_abs,
                                    )
                                    object_elapsed = time.perf_counter() - send_start
                                    object_update_times[obj_id]["isaac_tcp"] = object_elapsed
                                    isaac_send_time += object_elapsed
                                    object_update_outcomes[obj_id] = (
                                        "pose_sent" if sent else "send_failed"
                                    )
                                else:
                                    object_update_outcomes[obj_id] = "new_mesh_pending"
                                    if self.verbose:
                                        print(f"⚠️ 新物体 {obj_id} 还没有生成多凸包STL文件")
                            elif not self.isaac_connected:
                                object_update_outcomes[obj_id] = "isaac_disconnected"
                                self.logger.debug(f"⚠️ Isaac Sim未连接，跳过发送新物体 {obj_id}")
                            else:
                                object_update_outcomes[obj_id] = "new_mesh_pending"
                                if self.verbose:
                                    print(f"⚠️ 新物体 {obj_id} 还没有生成多凸包文件")
                        else:
                            # 已知物体：使用实际匹配到的数据库条目。SAM2的
                            # obj_id 不一定等于数据库ID。
                            stl_path = pose_data.get('stl_path', '')

                            if self.verbose:
                                print(f"\n📤 物体 {obj_id} 坐标系转换:")
                                print(f"   相机坐标系: pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]mm")
                                print(f"   相机坐标系: quat=[{quat[0]:.4f}, {quat[1]:.4f}, {quat[2]:.4f}, {quat[3]:.4f}]")

                            # Pose conversion/filtering must continue even when
                            # Isaac Sim is offline; only the network send is optional.
                            object_stage_start = time.perf_counter()
                            robot_pos, robot_quat = self.transform_pose_to_robot_frame(
                                np.array(pos), np.array(quat)
                            )
                            object_update_times[obj_id]["coordinate_transform"] = (
                                time.perf_counter() - object_stage_start
                            )

                            if self.verbose:
                                camera_euler = Rotation.from_quat(quat).as_euler('xyz', degrees=True)
                                robot_euler = Rotation.from_quat(robot_quat).as_euler('xyz', degrees=True)
                                print(f"   机器人坐标系（原始）: pos=[{robot_pos[0]:.5f}, {robot_pos[1]:.5f}, {robot_pos[2]:.5f}]m")
                                print(f"   机器人坐标系（原始）: quat=[{robot_quat[0]:.4f}, {robot_quat[1]:.4f}, {robot_quat[2]:.4f}, {robot_quat[3]:.4f}]")
                                print(f"   相机欧拉角: [{camera_euler[0]:.2f}, {camera_euler[1]:.2f}, {camera_euler[2]:.2f}]度")
                                print(f"   机器人欧拉角（原始）: [{robot_euler[0]:.2f}, {robot_euler[1]:.2f}, {robot_euler[2]:.2f}]度")

                            object_stage_start = time.perf_counter()
                            should_send, filtered_pos, filtered_quat = self.add_pose_to_filter(
                                obj_id, robot_pos, robot_quat
                            )
                            object_update_times[obj_id]["pose_filter"] = (
                                time.perf_counter() - object_stage_start
                            )

                            if should_send:
                                if self.verbose:
                                    filtered_euler = Rotation.from_quat(filtered_quat).as_euler('xyz', degrees=True)
                                    print(f"   机器人坐标系（滤波后）: pos=[{filtered_pos[0]:.5f}, {filtered_pos[1]:.5f}, {filtered_pos[2]:.5f}]m")
                                    print(f"   机器人坐标系（滤波后）: quat=[{filtered_quat[0]:.4f}, {filtered_quat[1]:.4f}, {filtered_quat[2]:.4f}, {filtered_quat[3]:.4f}]")
                                    print(f"   机器人欧拉角（滤波后）: [{filtered_euler[0]:.2f}, {filtered_euler[1]:.2f}, {filtered_euler[2]:.2f}]度")
                                else:
                                    database_label = (
                                        f"DB {pose_data.get('database_object_id')}:"
                                        f"{pose_data.get('database_object_name', '<unnamed>')}"
                                    )
                                    print(f"✅ 物体 {obj_id} ({database_label}): pos=[{filtered_pos[0]:.5f}, {filtered_pos[1]:.5f}, {filtered_pos[2]:.5f}]m, "
                                          f"quat=[{filtered_quat[0]:.4f}, {filtered_quat[1]:.4f}, {filtered_quat[2]:.4f}, {filtered_quat[3]:.4f}]")

                                if self.isaac_connected:
                                    mesh_aligned = pose_data.get('reference_check', {}).get(
                                        'mesh_aligned_with_pointcloud', True
                                    )
                                    if not mesh_aligned:
                                        object_update_outcomes[obj_id] = "mesh_not_aligned"
                                        if obj_id not in self.reference_warning_objects:
                                            self.logger.error(
                                                f"❌ 物体 {obj_id} 的mesh与点云原点未对齐，"
                                                "为避免Isaac中错位，已跳过发送"
                                            )
                                            self.reference_warning_objects.add(obj_id)
                                    elif stl_path and Path(stl_path).is_file():
                                        send_start = time.perf_counter()
                                        sent = self.send_object_to_isaac(
                                            obj_id, filtered_pos.tolist(), filtered_quat.tolist(), stl_path
                                        )
                                        object_elapsed = time.perf_counter() - send_start
                                        object_update_times[obj_id]["isaac_tcp"] = object_elapsed
                                        isaac_send_time += object_elapsed
                                        object_update_outcomes[obj_id] = (
                                            "pose_sent" if sent else "send_failed"
                                        )
                                    else:
                                        object_update_outcomes[obj_id] = "mesh_missing"
                                        self.logger.warning(f"⚠️ 物体 {obj_id} 的STL文件不存在: {stl_path or '<empty>'}")
                                else:
                                    object_update_outcomes[obj_id] = "isaac_disconnected"
                            else:
                                object_update_outcomes[obj_id] = "filter_warmup"
                                print(f"   ⏸️  暂不发送，等待收集更多姿态数据")

                else:
                    print(f"⚠️  帧 #{total_frames}: 未检测到物体或姿态估计失败")

                output_elapsed = time.perf_counter() - stage_start
                stage_times["isaac_tcp"] = isaac_send_time
                stage_times["pose_filter_output"] = max(0.0, output_elapsed - isaac_send_time)

                # Finalize one record per active object, including failed or
                # skipped updates so stage coverage and outcome rates are visible.
                for obj_id, per_object_times in object_update_times.items():
                    current_mask = self.current_masks.get(obj_id)
                    object_update_metadata.setdefault(obj_id, {}).update({
                        "pose_backend": self.pose_backend,
                        "mask_valid": bool(
                            self._foundationpose_pose_valid.get(obj_id, False)
                            if self.pose_backend == "foundationpose"
                            else (
                                current_mask is not None
                                and int(np.count_nonzero(current_mask))
                                >= self.recovery_profiler.min_mask_pixels
                            )
                        ),
                        "pose_valid": obj_id in results,
                    })
                    self.timing_profiler.record_object_update(
                        obj_id=obj_id,
                        stage_times=per_object_times,
                        outcome=object_update_outcomes.get(obj_id, "not_processed"),
                        frame_index=total_frames,
                        metadata=object_update_metadata.get(obj_id),
                    )

                # 计算完成，重置标志
                computing = False

                # 显示图像
                stage_start = time.perf_counter()
                display_image = self._overlay_yolo_boxes(display_image)
                if self.current_masks and self.pose_backend == "icp":
                    display_image = self._overlay_masks_on_frame(display_image, self.current_masks)

                cv2.putText(display_image, f"Frame: {total_frames}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_image, "Isaac Sim: " + ("Connected" if self.isaac_connected else "Disconnected"),
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if self.isaac_connected else (0, 0, 255), 1)
                cv2.imshow("Realtime Benchmark (Isaac Sim)", display_image)

                key = cv2.waitKey(1) & 0xFF
                stage_times["visualization_ui"] = time.perf_counter() - stage_start
                frame_time = time.perf_counter() - frame_start
                self.timing_profiler.record_frame(stage_times, frame_time)
                print(
                    f"⏱️ 帧 #{total_frames}: 总计 {frame_time*1000:.1f}ms "
                    f"| 取帧 {stage_times.get('capture', 0.0)*1000:.1f} "
                    f"| SAM2 {stage_times.get('sam2_tracking', 0.0)*1000:.1f} "
                    f"| YOLO-V {stage_times.get('yolo_visualization', 0.0)*1000:.1f} "
                    f"| 点云 {stage_times.get('pointcloud_segmentation', 0.0)*1000:.1f} "
                    f"| YOLO-R {stage_times.get('yolo_recovery', 0.0)*1000:.1f} "
                    f"| SAM2-R {stage_times.get('sam2_reprompt', 0.0)*1000:.1f} "
                    f"| Pose {stage_times.get('icp_pose', 0.0)*1000:.1f} "
                    f"| 输出 {stage_times.get('pose_filter_output', 0.0)*1000:.1f} "
                    f"| 显示 {stage_times.get('visualization_ui', 0.0)*1000:.1f} ms "
                    f"| {1.0/frame_time:.1f} Hz"
                )
                if key == ord('q'):
                    break
                elif key == ord('a') or key == ord('A'):  # A键 - 在跟踪过程中添加新物体
                    # 暂停基准测试，进入添加物体模式
                    print("\n🆕 进入添加新物体模式...")
                    print("   左键点击物体添加前景点")
                    print("   右键点击背景添加背景点")
                    print("   按Enter确认添加，按ESC取消")

                    # 临时变量
                    temp_mouse_points = []
                    temp_mouse_labels = []

                    def temp_mouse_callback(event, x, y, flags, param):
                        if event == cv2.EVENT_LBUTTONDOWN:
                            temp_mouse_points.append((x, y))
                            temp_mouse_labels.append(1)  # 前景点
                            print(f"🎯 添加前景点在 ({x}, {y})")
                        elif event == cv2.EVENT_RBUTTONDOWN:
                            temp_mouse_points.append((x, y))
                            temp_mouse_labels.append(0)  # 背景点
                            print(f"🎯 添加背景点在 ({x}, {y})")

                    cv2.setMouseCallback("Realtime Benchmark (Isaac Sim)", temp_mouse_callback)

                    # 等待用户添加点并确认
                    while True:
                        # 显示当前帧和提示点
                        temp_display = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
                        temp_display = self._overlay_yolo_boxes(temp_display)
                        for i, (px, py) in enumerate(temp_mouse_points):
                            color = (0, 255, 0) if temp_mouse_labels[i] == 1 else (0, 0, 255)
                            cv2.circle(temp_display, (px, py), 5, color, -1)

                        cv2.putText(temp_display, f"Points: {len(temp_mouse_points)} | Press ENTER to add, ESC to cancel",
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.imshow("Realtime Benchmark (Isaac Sim)", temp_display)

                        temp_key = cv2.waitKey(1) & 0xFF
                        if temp_key == 13:  # Enter键 - 确认添加
                            if temp_mouse_points:
                                try:
                                    obj_id, mask = self.sam2_wrapper.add_object_during_tracking(
                                        frame=color_image,
                                        points=temp_mouse_points.copy(),
                                        labels=temp_mouse_labels.copy()
                                    )

                                    if mask is not None:
                                        latest_masks = self.sam2_wrapper.get_latest_masks()
                                        self.current_masks = latest_masks or {obj_id: mask}
                                        self.new_object_ids.add(obj_id)
                                        self.recovery_profiler.register([obj_id])
                                        if self.yolo_detector is not None:
                                            self.yolo_detector.register_reference(
                                                obj_id, color_image, mask
                                            )
                                        print(f"✅ 成功添加新物体 {obj_id}")
                                        print(f"📊 当前新物体ID集合: {self.new_object_ids}")

                                        # 为新物体添加第一帧数据
                                        self.add_new_object_frame(obj_id, color_image, depth_image, mask, intrinsics)
                                        print(f"📁 新物体 {obj_id} 第一帧数据已添加")
                                    else:
                                        print(f"❌ 添加新物体失败")
                                except Exception as e:
                                    print(f"❌ 添加新物体时出错: {e}")
                                    import traceback
                                    traceback.print_exc()
                            else:
                                print("⚠️ 请先点击物体添加提示点")
                            break
                        elif temp_key == 27:  # ESC取消
                            print("⚠️ 取消添加新物体")
                            break
                        elif temp_key == ord('q'):
                            # 退出整个程序
                            print("⚠️ 退出程序")
                            cv2.setMouseCallback("Realtime Benchmark (Isaac Sim)", mouse_callback)
                            raise KeyboardInterrupt()

                    # 恢复原来的鼠标回调
                    cv2.setMouseCallback("Realtime Benchmark (Isaac Sim)", mouse_callback)

                    print("🔄 继续基准测试...")
                    computing = False  # 重置计算标志

        except KeyboardInterrupt:
            print("\n\n⚠️ 用户中断")

        finally:
            # 清理
            cv2.destroyAllWindows()

            # 打印最终统计
            print("\n" + "=" * 60)
            if self.timing_profiler.frames:
                self.timing_profiler.print_report(title="整个 Tracking 过程耗时统计")
                self.timing_profiler.print_object_report(
                    title="整个 Tracking 过程逐物体 Pose Update 耗时"
                )
                self.recovery_profiler.print_report()
                self.recovery_breakdown_profiler.print_report()
                profile_path = self.timing_profiler.write_json()
                if profile_path is not None:
                    print(f"💾 逐帧及逐物体耗时已保存: {profile_path}")
            else:
                print(f"📊 性能测试完成: {total_frames} 帧")
            print("=" * 60)


def _preflight_check(args) -> bool:
    """Check local runtime resources without opening the camera stream."""
    import pyrealsense2 as rs
    import torch

    checkpoint = Path(args.sam2_checkpoint).expanduser().resolve()
    database = Path(args.object_database).expanduser().resolve()

    checks = {
        "SAM2 package": importlib.util.find_spec("sam2") is not None,
        "SAM2 checkpoint": checkpoint.is_file(),
        "object database": database.is_file(),
        "CUDA": torch.cuda.is_available(),
        "OpenCV GUI": "GUI:" in cv2.getBuildInformation(),
    }
    missing_foundationpose_ids = []
    if args.recovery_detector == "yolo":
        checks["Ultralytics"] = importlib.util.find_spec("ultralytics") is not None
        checks["YOLO model"] = Path(args.yolo_model).expanduser().is_file()
    if args.pose_backend == "foundationpose":
        foundationpose_root = Path(args.foundationpose_root).expanduser().resolve()
        foundationpose_asset_root = (
            Path(args.foundationpose_data_dir).expanduser().resolve()
            / "synctwin_assets" / "assets"
        )
        checks["FoundationPose RPC server"] = (
            INTEGRATIONS_ROOT / "foundationpose" /
            "synctwin_pose_server.py"
        ).is_file()
        foundationpose_image = os.environ.get("FOUNDATIONPOSE_IMAGE", "foundationpose")
        checks["FoundationPose Docker image"] = (
            subprocess.run(
                ["docker", "image", "inspect", foundationpose_image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode == 0
        )
        selected_database_ids = set(args.object_id_map.values()) if args.object_id_map else {
            int(args.database_object_id or 1)
        }
        missing_foundationpose_ids = [
            database_id for database_id in sorted(selected_database_ids)
            if not list(
                foundationpose_asset_root.glob(
                    f"{database_id:02d}_*/tracking_mesh_m.ply"
                )
            )
        ]
        checks["FoundationPose selected meshes"] = not missing_foundationpose_ids

    print("🔎 SyncTwin / Isaac 实时管道检查")
    for name, ok in checks.items():
        print(f"  {'✅' if ok else '❌'} {name}")
    if missing_foundationpose_ids:
        print(
            "     missing DB IDs: "
            + ", ".join(map(str, missing_foundationpose_ids))
        )

    try:
        devices = list(rs.context().query_devices())
        print(f"  {'✅' if devices else '❌'} RealSense: {len(devices)} 台")
        for device in devices:
            print(f"     - {device.get_info(rs.camera_info.name)}")
        checks["RealSense"] = bool(devices)
    except Exception as e:
        print(f"  ❌ RealSense检查失败: {e}")
        checks["RealSense"] = False

    cupoch_available = importlib.util.find_spec("cupoch") is not None
    if args.pose_backend == "foundationpose":
        print("  ✅ FoundationPose pose backend selected")
    elif args.icp_backend == "cpu" or args.icp_mode == "geometry":
        print("  ✅ Open3D CPU ICP selected")
    elif cupoch_available:
        print("  ✅ Cupoch GPU ICP")
    elif args.icp_backend == "gpu":
        print("  ❌ Cupoch未安装，但已强制选择GPU ICP")
        checks["Cupoch GPU ICP"] = False
    else:
        print("  ⚠️ Cupoch未安装：姿态配准将自动使用Open3D CPU")

    if database.is_file():
        try:
            with database.open('r', encoding='utf-8') as database_file:
                data = json.load(database_file)
            missing_assets = []
            reference_warnings = []
            for obj in data.get('objects', []):
                for key in ('pointcloud_path', 'vhacd_path', 'downsampled_path', 'stl_path'):
                    raw = obj.get(key)
                    if not raw:
                        continue
                    asset = Path(raw).expanduser()
                    if not asset.is_absolute():
                        asset = database.parent / asset
                    if not asset.is_file():
                        # Also recognize legacy absolute paths from another host.
                        repaired = database.parent / 'data' / asset.name
                        if not repaired.is_file():
                            missing_assets.append(f"{obj.get('id')}:{key}={raw}")
                reference_status = obj.get('reference_check', {}).get('status')
                if reference_status in (
                    'not_centered', 'pointcloud_centered_mesh_not_aligned'
                ):
                    reference_warnings.append(
                        f"ID {obj.get('id')} {obj.get('name')}: {reference_status}"
                    )
            if missing_assets:
                checks["database assets"] = False
                print("  ❌ 数据库缺失资源: " + ", ".join(missing_assets))
            else:
                checks["database assets"] = True
                print("  ✅ database assets")
            for warning in reference_warnings:
                print(f"  ⚠️ reference: {warning}")
        except Exception as e:
            checks["database assets"] = False
            print(f"  ❌ 数据库内容无效: {e}")

    if not args.no_isaac:
        client = IsaacSimObjectImportClient(
            args.isaac_host, args.isaac_port, timeout=args.isaac_timeout
        )
        isaac_connected = client.connect()
        client.disconnect(log=False)
        print(
            f"  {'✅' if isaac_connected else '⚠️'} Isaac TCP: "
            f"{args.isaac_host}:{args.isaac_port} "
            f"{'available' if isaac_connected else 'not listening (tracking can still run)'}"
        )

    required = (
        checks.get("SAM2 config"), checks.get("SAM2 checkpoint"),
        checks.get("object database"), checks.get("CUDA"),
        checks.get("OpenCV GUI"), checks.get("RealSense"),
        checks.get("database assets", True),
        checks.get("Cupoch GPU ICP", True),
        checks.get("Ultralytics", True), checks.get("YOLO model", True),
        checks.get("FoundationPose RPC server", True),
        checks.get("FoundationPose Docker image", True),
        checks.get("FoundationPose selected meshes", True),
    )
    return all(required)


def _parse_object_id_map(entries):
    """Parse ``SAM2_ID:DATABASE_ID`` CLI pairs into an integer mapping."""
    mapping = {}
    for raw_entry in entries or []:
        for entry in raw_entry.split(','):
            entry = entry.strip()
            if not entry:
                continue
            try:
                tracking_id_text, database_id_text = entry.split(':', 1)
                tracking_id = int(tracking_id_text)
                database_id = int(database_id_text)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"无效ID映射 {entry!r}；格式应为 SAM2_ID:DATABASE_ID，例如 1:3"
                ) from exc
            if tracking_id <= 0 or database_id <= 0:
                raise ValueError(f"ID必须为正整数: {entry!r}")
            if tracking_id in mapping:
                raise ValueError(f"SAM2目标ID {tracking_id} 被重复映射")
            mapping[tracking_id] = database_id
    return mapping


def _tcp_port_is_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _launch_isaac_server(args):
    """Launch the Isaac/curobo server in its dedicated conda environment."""
    if _tcp_port_is_open(args.isaac_host, args.isaac_port):
        raise RuntimeError(
            f"{args.isaac_host}:{args.isaac_port} 已有服务监听；"
            "请去掉 --launch-isaac-server 或更换端口"
        )
    server_script = INTEGRATIONS_ROOT / "isaacsim" / "object_server.py"
    command = [
        "conda", "run", "--no-capture-output", "-n", args.isaac_env,
        "python", str(server_script),
        "--host", "0.0.0.0",
        "--port", str(args.isaac_port),
        "--quaternion-order", args.isaac_quaternion_order,
    ]
    if args.isaac_headless:
        command.append("--headless")
    if args.gpu_profile:
        client_profile_path = Path(args.gpu_profile_output).expanduser().resolve()
        server_profile_path = client_profile_path.with_name(
            client_profile_path.stem + "_isaac_curobo" + client_profile_path.suffix
        )
        command.extend([
            "--gpu-profile-output", str(server_profile_path),
            "--gpu-profile-interval", str(args.gpu_profile_interval),
        ])
    if args.enable_curobo:
        command.extend([
            "--enable-curobo",
            "--curobo-robot", args.curobo_robot,
            "--curobo-world", args.curobo_world,
        ])
        if args.curobo_no_warmup:
            command.append("--curobo-no-warmup")
        if args.curobo_track_objects_as_obstacles:
            command.append("--curobo-track-objects-as-obstacles")
    print("🚀 正在启动 Isaac Sim" + (" + cuRobo" if args.enable_curobo else "") + "...")
    process = subprocess.Popen(command, start_new_session=True)
    try:
        deadline = time.monotonic() + args.isaac_startup_timeout
        while time.monotonic() < deadline:
            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(f"Isaac服务端提前退出，exit code={return_code}")
            if _tcp_port_is_open(args.isaac_host, args.isaac_port):
                print(f"✅ Isaac服务端已监听 {args.isaac_host}:{args.isaac_port}")
                return process
            time.sleep(0.5)
        raise TimeoutError(
            f"等待Isaac服务端超过 {args.isaac_startup_timeout:g}s；"
            "cuRobo首次warmup可能较慢，可增大 --isaac-startup-timeout"
        )
    except BaseException:
        _stop_launched_server(process)
        raise


def _stop_launched_server(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="SAM2 + RealSense + pose estimation + Isaac Sim TCP client"
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--sam2-model", default="configs/sam2.1/sam2.1_hiera_l.yaml"
    )
    parser.add_argument(
        "--sam2-checkpoint",
        default=str(WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_large.pt"),
    )
    parser.add_argument(
        "--object-database",
        default=str(MEMORY_BANK_ROOT / "object_database.json"),
    )
    parser.add_argument("--small-model", action="store_true")
    parser.add_argument(
        "--pose-backend", choices=("icp", "foundationpose"), default="icp",
        help="replaceable 6D pose backend (default: icp)",
    )
    parser.add_argument(
        "--recovery-detector", choices=("yolo", "none"), default="yolo",
        help="detector used after a tracked object disappears (default: yolo)",
    )
    parser.add_argument(
        "--yolo-model",
        default=str(WEIGHTS_ROOT / "yolo" / "yolov8s-worldv2.pt"),
    )
    parser.add_argument("--yolo-device", default="cuda")
    parser.add_argument("--yolo-confidence", type=float, default=0.10)
    parser.add_argument("--yolo-iou", type=float, default=0.45)
    parser.add_argument("--yolo-image-size", type=int, default=640)
    parser.add_argument(
        "--yolo-enabled-database-ids",
        type=int,
        nargs="+",
        choices=(1, 2, 3, 4),
        default=[1, 3, 4],
        help="YOLO classes to detect (default: 1 3 4; Chips Can DB 2 disabled)",
    )
    parser.add_argument(
        "--show-yolo-boxes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="draw YOLO DB ID/name boxes in the tracking window (default: on)",
    )
    parser.add_argument(
        "--yolo-display-interval",
        type=int,
        default=5,
        help="refresh visualization detections every N camera frames (default: 5)",
    )
    parser.add_argument("--yolo-recovery-interval", type=int, default=1)
    parser.add_argument("--yolo-appearance-threshold", type=float, default=0.45)
    parser.add_argument(
        "--yolo-auto-assign-id", action="store_true",
        help=(
            "accept YOLO's click-time database-ID suggestion; disabled by default "
            "because zero-shot product-class accuracy must first be validated"
        ),
    )
    parser.add_argument("--foundationpose-host", default="127.0.0.1")
    parser.add_argument("--foundationpose-port", type=int, default=5011)
    parser.add_argument("--foundationpose-timeout", type=float, default=30.0)
    parser.add_argument(
        "--launch-foundationpose", action="store_true",
        help="launch the FoundationPose Docker RPC backend",
    )
    parser.add_argument("--foundationpose-startup-timeout", type=float, default=300.0)
    parser.add_argument(
        "--foundationpose-root",
        default=os.environ.get(
            "FOUNDATIONPOSE_ROOT", str(THIRD_PARTY_ROOT / "FoundationPose")
        ),
    )
    parser.add_argument(
        "--foundationpose-data-dir",
        default=os.environ.get(
            "FOUNDATIONPOSE_DATA_DIR", str(OUTPUTS_ROOT / "foundationpose")
        ),
    )
    parser.add_argument("--isaac-host", default="localhost")
    parser.add_argument("--isaac-port", type=int, default=5007)
    parser.add_argument("--isaac-timeout", type=float, default=3.0)
    parser.add_argument(
        "--isaac-quaternion-order", choices=("wxyz", "xyzw"), default="wxyz",
        help="outgoing TCP quaternion order (Isaac Sim/cuRobo normally use wxyz)",
    )
    parser.add_argument("--no-isaac", action="store_true")
    parser.add_argument(
        "--launch-isaac-server", action="store_true",
        help="launch synctwin.integrations.isaacsim.object_server in a separate environment",
    )
    parser.add_argument("--isaac-env", default="isaacsim")
    parser.add_argument("--isaac-headless", action="store_true")
    parser.add_argument("--isaac-startup-timeout", type=float, default=300.0)
    parser.add_argument(
        "--enable-curobo", action="store_true",
        help="with --launch-isaac-server, initialize cuRobo MotionGen",
    )
    parser.add_argument(
        "--curobo-robot", default="franka.yml",
        help="cuRobo robot config name/path (default: franka.yml)",
    )
    parser.add_argument(
        "--curobo-world", default="collision_table.yml",
        help="cuRobo static world config name/path",
    )
    parser.add_argument(
        "--curobo-no-warmup", action="store_true",
        help="skip MotionGen CUDA graph warmup (faster startup, slower first plan)",
    )
    parser.add_argument(
        "--curobo-track-objects-as-obstacles", action="store_true",
        help="synchronize streamed meshes/poses into cuRobo's collision world",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--database-object-id", type=int,
        help=(
            "force every tracked object to use one database model; default is "
            "database ID 1 when --object-id-map is not set"
        ),
    )
    parser.add_argument(
        "--object-id-map", nargs='+', metavar="SAM2_ID:DATABASE_ID",
        help=(
            "per-object mesh routing, e.g. --object-id-map 1:3 2:5; "
            "without it, every SAM2 ID uses database ID 1"
        ),
    )
    parser.add_argument(
        "--list-objects", action="store_true",
        help="list database IDs and exit",
    )
    parser.add_argument(
        "--icp-voxel-size-mm", type=float, default=3.0,
        help=(
            "target voxel size for both partial and complete clouds; "
            "skip a cloud when it is already equally or more sparse"
        ),
    )
    parser.add_argument(
        "--icp-iterations", type=int, nargs=3, default=[10, 7, 5],
        metavar=("COARSE", "MEDIUM", "FINE"),
        help="CPU ICP iteration counts for 60/30/15 mm correspondence stages",
    )
    parser.add_argument(
        "--icp-max-partial-points", type=int, default=15000,
        help="hard cap after partial-cloud voxel downsampling",
    )
    parser.add_argument(
        "--icp-mode", choices=("colored", "geometry"), default="colored",
        help="colored is safer for symmetric objects; geometry is faster",
    )
    parser.add_argument(
        "--icp-backend", choices=("auto", "gpu", "cpu"), default="cpu",
        help=(
            "ICP execution backend (default: cpu): cpu uses Open3D; auto "
            "prefers Cupoch GPU and falls back to CPU; gpu requires Cupoch"
        ),
    )
    parser.add_argument(
        "--profile-interval", type=int, default=30,
        help=(
            "print frame and per-object update distributions every N tracking "
            "frames (0: final only)"
        ),
    )
    parser.add_argument(
        "--profile-output",
        default=str(OUTPUTS_ROOT / "online" / "tracking_profile.json"),
        help=(
            "JSON output for frame/per-ID summaries and raw timings "
            "(default: outputs/online/tracking_profile.json)"
        ),
    )
    parser.add_argument(
        "--gpu-profile", action="store_true",
        help="sample GPU utilization and per-component process VRAM with nvidia-smi",
    )
    parser.add_argument("--gpu-profile-interval", type=float, default=0.5)
    parser.add_argument(
        "--gpu-profile-output",
        default=str(OUTPUTS_ROOT / "online" / "gpu_profile.json"),
    )
    parser.add_argument(
        "--recovery-min-mask-pixels", type=int, default=50,
        help="minimum nonzero mask area considered tracked (default: 50)",
    )
    parser.add_argument(
        "--recovery-lost-frames", type=int, default=2,
        help="consecutive invalid-mask frames that confirm loss (default: 2)",
    )
    parser.add_argument(
        "--recovery-found-frames", type=int, default=2,
        help="consecutive valid-mask frames that confirm recovery (default: 2)",
    )
    parser.add_argument(
        "--camera-position", type=float, nargs=3,
        default=[1.2907, -0.032, 0.7674], metavar=("X", "Y", "Z"),
        help="camera position in robot/world coordinates, metres",
    )
    parser.add_argument(
        "--camera-quaternion", type=float, nargs=4,
        default=[0.642145, 0.627429, -0.294170, -0.327808],
        metavar=("X", "Y", "Z", "W"),
        help="camera quaternion in scipy/Isaac TCP xyzw order",
    )
    parser.add_argument("--camera-frame", choices=("optical", "link"), default="optical")
    parser.add_argument("--axis-mode", choices=("standard", "desired"), default="standard")
    args = parser.parse_args(argv)

    database_object_id_explicit = args.database_object_id is not None
    try:
        args.object_id_map = _parse_object_id_map(args.object_id_map)
    except ValueError as exc:
        parser.error(str(exc))
    if args.database_object_id is not None and args.object_id_map:
        parser.error("--database-object-id 与 --object-id-map 不能同时使用")
    if args.database_object_id is None and not args.object_id_map:
        args.database_object_id = 1
    if args.icp_backend == "gpu" and args.icp_mode != "colored":
        parser.error("--icp-backend gpu 目前只支持 --icp-mode colored")
    if args.no_isaac and args.launch_isaac_server:
        parser.error("--no-isaac 与 --launch-isaac-server 不能同时使用")
    if args.enable_curobo and not args.launch_isaac_server:
        parser.error("客户端的 --enable-curobo 必须与 --launch-isaac-server 一起使用")
    if args.curobo_track_objects_as_obstacles and not args.enable_curobo:
        parser.error("--curobo-track-objects-as-obstacles 需要 --enable-curobo")
    if args.launch_foundationpose and args.pose_backend != "foundationpose":
        parser.error("--launch-foundationpose 需要 --pose-backend foundationpose")
    if not 0.0 < args.yolo_confidence <= 1.0 or not 0.0 < args.yolo_iou <= 1.0:
        parser.error("YOLO confidence/IoU 必须在 (0, 1] 范围")
    if not 0.0 <= args.yolo_appearance_threshold <= 1.0:
        parser.error("--yolo-appearance-threshold 必须在 [0, 1] 范围")
    if args.yolo_recovery_interval < 1 or args.yolo_display_interval < 1:
        parser.error("YOLO recovery/display interval 必须为正整数")
    if args.isaac_startup_timeout <= 0 or args.gpu_profile_interval <= 0:
        parser.error("startup timeout 和 GPU profile interval 必须为正数")
    if min(
        args.recovery_min_mask_pixels,
        args.recovery_lost_frames,
        args.recovery_found_frames,
    ) < 1:
        parser.error("recovery 阈值必须为正整数")

    if args.small_model:
        args.sam2_model = "configs/sam2.1/sam2.1_hiera_s.yaml"
        args.sam2_checkpoint = str(
            WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_small.pt"
        )

    if args.list_objects:
        database_path = Path(args.object_database).expanduser().resolve()
        with database_path.open('r', encoding='utf-8') as database_file:
            database = json.load(database_file)
        for obj in database.get('objects', []):
            status = obj.get('reference_check', {}).get('status', 'not_checked')
            print(f"{obj['id']}: {obj['name']} [{status}]")
        return 0

    if args.check_only:
        return 0 if _preflight_check(args) else 1

    pipeline = None
    launched_server = None
    launched_foundationpose = None
    gpu_profiler = None
    try:
        print("🤖 SAM2 + RealSense + Isaac Sim 实时管道")
        print(f"📷 Camera: {args.width}x{args.height}@{args.fps}fps")
        print(f"💾 Checkpoint: {args.sam2_checkpoint}")
        print(f"🌐 Isaac: {'disabled' if args.no_isaac else f'{args.isaac_host}:{args.isaac_port}'}")
        if args.object_id_map:
            mapping_text = ', '.join(
                f"SAM2 {tracking_id} -> DB {database_id}"
                for tracking_id, database_id in sorted(args.object_id_map.items())
            )
            print(f"🔗 物体ID映射: {mapping_text}")
        elif database_object_id_explicit:
            print(f"🔗 所有SAM2目标 -> DB {args.database_object_id}（单物体覆盖）")
        else:
            print("🔗 所有SAM2目标 -> DB 1（默认单物体模型）")
        cupoch_available = importlib.util.find_spec("cupoch") is not None
        if args.pose_backend == "foundationpose":
            backend_text = "FoundationPose Docker RPC"
        elif args.icp_backend == "cpu" or args.icp_mode == "geometry":
            backend_text = "Open3D CPU（强制）" if args.icp_backend == "cpu" else "Open3D CPU"
        elif args.icp_backend == "gpu":
            backend_text = "Cupoch GPU（强制，无CPU回退）"
        else:
            backend_text = (
                "Cupoch GPU（auto，失败时回退CPU）"
                if cupoch_available else "Open3D CPU（auto，Cupoch不可用）"
            )
        print(f"🎨 Pose backend: {backend_text}")
        if args.recovery_detector == "yolo":
            print(
                "🔎 YOLO enabled DB IDs: "
                + ", ".join(map(str, args.yolo_enabled_database_ids))
                + (f" | boxes every {args.yolo_display_interval} frame(s)"
                   if args.show_yolo_boxes else " | boxes hidden")
            )

        if args.gpu_profile:
            from synctwin.online.components.profiling import GpuUsageProfiler
            gpu_profiler = GpuUsageProfiler(
                interval=args.gpu_profile_interval,
                output_path=args.gpu_profile_output,
            )
            gpu_profiler.start()
            gpu_profiler.mark_event("startup_begin", pose_backend=args.pose_backend)
            print(
                f"🖥️ GPU统计已启用: interval={args.gpu_profile_interval:g}s, "
                f"output={Path(args.gpu_profile_output).expanduser().resolve()}"
            )

        if args.launch_isaac_server:
            launched_server = _launch_isaac_server(args)
            if gpu_profiler is not None:
                gpu_profiler.mark_event("isaac_server_ready")

        if args.launch_foundationpose:
            from synctwin.online.backends.foundationpose import launch_foundationpose_server

            print("🚀 正在启动 FoundationPose Docker RPC backend...")
            launched_foundationpose = launch_foundationpose_server(
                root=args.foundationpose_root,
                data_dir=args.foundationpose_data_dir,
                host=args.foundationpose_host,
                port=args.foundationpose_port,
                output_dir=Path(args.foundationpose_data_dir) / "synctwin_backend_output",
                timeout=args.foundationpose_startup_timeout,
            )
            print(
                f"✅ FoundationPose backend已监听 "
                f"{args.foundationpose_host}:{args.foundationpose_port}"
            )
            if gpu_profiler is not None:
                gpu_profiler.mark_event("foundationpose_server_ready")

        pipeline = IntegratedRealtimePipelineGPUIsaac(
            camera_width=args.width,
            camera_height=args.height,
            camera_fps=args.fps,
            sam2_model=args.sam2_model,
            sam2_checkpoint=args.sam2_checkpoint,
            object_database_path=args.object_database,
            isaac_host=args.isaac_host,
            isaac_port=args.isaac_port,
            isaac_timeout=args.isaac_timeout,
            isaac_quaternion_order=args.isaac_quaternion_order,
            connect_isaac=not args.no_isaac,
            cpu_icp_voxel_size_mm=args.icp_voxel_size_mm,
            cpu_icp_iterations=tuple(args.icp_iterations),
            cpu_icp_max_partial_points=args.icp_max_partial_points,
            cpu_icp_mode=args.icp_mode,
            icp_backend=args.icp_backend,
            database_object_id=args.database_object_id,
            object_id_map=args.object_id_map,
            profile_interval=args.profile_interval,
            profile_output=args.profile_output,
            recovery_min_mask_pixels=args.recovery_min_mask_pixels,
            recovery_lost_frames=args.recovery_lost_frames,
            recovery_found_frames=args.recovery_found_frames,
            pose_backend=args.pose_backend,
            recovery_detector=args.recovery_detector,
            yolo_model=args.yolo_model,
            yolo_device=args.yolo_device,
            yolo_confidence=args.yolo_confidence,
            yolo_iou=args.yolo_iou,
            yolo_image_size=args.yolo_image_size,
            yolo_enabled_database_ids=tuple(args.yolo_enabled_database_ids),
            show_yolo_boxes=args.show_yolo_boxes,
            yolo_display_interval=args.yolo_display_interval,
            yolo_recovery_interval=args.yolo_recovery_interval,
            yolo_appearance_threshold=args.yolo_appearance_threshold,
            yolo_auto_assign_id=args.yolo_auto_assign_id,
            foundationpose_host=args.foundationpose_host,
            foundationpose_port=args.foundationpose_port,
            foundationpose_timeout=args.foundationpose_timeout,
            gpu_profiler=gpu_profiler,
            verbose=args.verbose,
        )
        pipeline.set_robot_extrinsics(
            np.asarray(args.camera_position),
            np.asarray(args.camera_quaternion),
            frame=args.camera_frame,
            axis_mode=args.axis_mode,
        )
        if gpu_profiler is not None:
            gpu_profiler.mark_event("runtime_ready", pose_backend=args.pose_backend)
        pipeline.run_realtime_benchmark()
        return 0
    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")
        return 130
    except Exception as e:
        logging.getLogger(__name__).exception(f"❌ 管道运行失败: {e}")
        return 1
    finally:
        if pipeline is not None:
            pipeline.cleanup()
        if launched_foundationpose is not None:
            from synctwin.online.backends.foundationpose import stop_foundationpose_server

            stop_foundationpose_server(launched_foundationpose)
        _stop_launched_server(launched_server)
        if gpu_profiler is not None:
            gpu_profiler.stop()


if __name__ == "__main__":
    raise SystemExit(main())
