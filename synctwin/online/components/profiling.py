#!/usr/bin/env python3
"""Low-overhead NVIDIA GPU/process memory sampling for SyncTwin runs."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np


class GpuUsageProfiler:
    """Sample device utilization and attribute process VRAM by command line."""

    def __init__(self, interval: float, output_path: str, own_pid: Optional[int] = None):
        if interval <= 0:
            raise ValueError("GPU profile interval must be positive")
        self.interval = float(interval)
        self.output_path = Path(output_path).expanduser().resolve()
        self.own_pid = int(own_pid or os.getpid())
        self.samples = []
        self.events = []
        self.errors = []
        self.started_wall_time = None
        self._stop_event = threading.Event()
        self._sample_request_event = threading.Event()
        self._thread = None
        self._sample_lock = threading.RLock()
        self._pid_components = {}

    @staticmethod
    def _run_query(arguments):
        completed = subprocess.run(
            ["nvidia-smi", *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()]

    @staticmethod
    def _cmdline(pid: int) -> str:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    def _component(self, pid: int, command: str) -> str:
        command_lower = command.lower()
        if pid == self.own_pid or "online-run/run_pipeline.py" in command_lower:
            return "synctwin_client_sam2_yolo"
        if "synctwin_pose_server.py" in command_lower or "run_realsense_live.py" in command_lower:
            return "foundationpose"
        if "integrations/isaacsim/object_server.py" in command_lower:
            return "isaacsim+curobo" if "--enable-curobo" in command_lower else "isaacsim"
        if "curobo" in command_lower:
            return "curobo"
        return "other_gpu_processes"

    @staticmethod
    def _number(value: str) -> float:
        value = value.strip()
        if value in ("", "N/A", "[Not Supported]"):
            return 0.0
        return float(value)

    def sample_once(self):
        timestamp = time.time()
        gpu_lines = self._run_query([
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        process_lines = self._run_query([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        devices = []
        for line in gpu_lines:
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 5:
                continue
            devices.append({
                "index": int(fields[0]),
                "name": fields[1],
                "memory_total_mib": self._number(fields[2]),
                "memory_used_mib": self._number(fields[3]),
                "utilization_percent": self._number(fields[4]),
            })

        processes = []
        components = {}
        for line in process_lines:
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 2:
                continue
            try:
                pid = int(fields[0])
                memory_mib = self._number(fields[1])
            except ValueError:
                continue
            command = self._cmdline(pid)
            if command:
                component = self._component(pid, command)
                self._pid_components[pid] = component
            else:
                # A Docker process can disappear between the nvidia-smi query
                # and /proc lookup during shutdown.  Keep its last known owner
                # instead of briefly charging its VRAM to "other".
                component = self._pid_components.get(
                    pid, self._component(pid, command)
                )
            components[component] = components.get(component, 0.0) + memory_mib
            processes.append({
                "pid": pid,
                "component": component,
                "memory_mib": memory_mib,
                "command": command,
            })

        torch_memory = None
        try:
            import torch
            if torch.cuda.is_available():
                torch_memory = {
                    "allocated_mib": torch.cuda.memory_allocated() / (1024 ** 2),
                    "reserved_mib": torch.cuda.memory_reserved() / (1024 ** 2),
                    "max_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
                    "max_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
                }
        except Exception:
            pass

        sample = {
            "timestamp": timestamp,
            "elapsed_seconds": timestamp - (self.started_wall_time or timestamp),
            "devices": devices,
            "components": components,
            "processes": processes,
            "client_torch": torch_memory,
            # Legacy key retained for older analysis scripts. The client now
            # contains both SAM2 and YOLO.
            "sam2_torch": torch_memory,
        }
        with self._sample_lock:
            self.samples.append(sample)
        return sample

    def mark_event(self, name: str, *, sample_now: bool = True, **metadata):
        """Record a named boundary with an optional synchronous GPU query.

        Startup events use ``sample_now=True`` because their latency is outside
        the tracking loop and an exact snapshot is useful.  Recovery events use
        ``sample_now=False``: they reuse the latest periodic sample and wake the
        sampler thread, so two ``nvidia-smi`` subprocesses do not become part of
        the measured recovery latency.
        """
        try:
            if sample_now:
                sample = self.sample_once()
            else:
                with self._sample_lock:
                    sample = self.samples[-1] if self.samples else None
                if sample is None:
                    # This only occurs if an event is recorded before start() or
                    # before its initial sample has completed.
                    sample = self.sample_once()
                self._sample_request_event.set()
            with self._sample_lock:
                sample_index = next(
                    (
                        index for index in range(len(self.samples) - 1, -1, -1)
                        if self.samples[index] is sample
                    ),
                    len(self.samples) - 1,
                )
            event_timestamp = time.time()
            event = {
                "name": str(name),
                "timestamp": event_timestamp,
                "elapsed_seconds": event_timestamp - (
                    self.started_wall_time or event_timestamp
                ),
                "sample_timestamp": sample["timestamp"],
                "sample_age_ms": max(
                    0.0, (event_timestamp - sample["timestamp"]) * 1000.0
                ),
                "snapshot_mode": "synchronous" if sample_now else "latest_periodic",
                "sample_index": sample_index,
                "components": dict(sample["components"]),
                "devices": [dict(item) for item in sample["devices"]],
                "client_torch": (
                    dict(sample["client_torch"])
                    if sample.get("client_torch") else None
                ),
                "metadata": metadata,
            }
            with self._sample_lock:
                self.events.append(event)
            return event
        except Exception as exc:
            if len(self.errors) < 20:
                self.errors.append(f"event {name}: {type(exc).__name__}: {exc}")
            return None

    def _run(self):
        while not self._stop_event.is_set():
            try:
                self.sample_once()
            except Exception as exc:
                if len(self.errors) < 20:
                    self.errors.append(f"{type(exc).__name__}: {exc}")
            self._sample_request_event.wait(self.interval)
            self._sample_request_event.clear()

    def start(self):
        if self._thread is not None:
            return
        self.started_wall_time = time.time()
        self._thread = threading.Thread(target=self._run, name="gpu-profiler", daemon=True)
        self._thread.start()

    @staticmethod
    def _distribution(values):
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
        component_names = sorted({
            name for sample in self.samples for name in sample.get("components", {})
        })
        components = {}
        for name in component_names:
            # Missing means the process had no CUDA context in this sample, i.e. 0 MiB.
            values = [sample.get("components", {}).get(name, 0.0) for sample in self.samples]
            components[name] = self._distribution(values)

        device_memory = []
        device_utilization = []
        torch_allocated = []
        torch_reserved = []
        for sample in self.samples:
            device_memory.extend(device["memory_used_mib"] for device in sample["devices"])
            device_utilization.extend(device["utilization_percent"] for device in sample["devices"])
            client_torch = sample.get("client_torch") or sample.get("sam2_torch")
            if client_torch:
                torch_allocated.append(client_torch["allocated_mib"])
                torch_reserved.append(client_torch["reserved_mib"])

        event_changes = []
        previous_event = None
        for event in self.events:
            if previous_event is not None:
                component_names_for_pair = sorted(
                    set(previous_event.get("components", {}))
                    | set(event.get("components", {}))
                )
                event_changes.append({
                    "from": previous_event["name"],
                    "to": event["name"],
                    "elapsed_ms": (
                        event["timestamp"] - previous_event["timestamp"]
                    ) * 1000.0,
                    "component_memory_delta_mib": {
                        name: (
                            event.get("components", {}).get(name, 0.0)
                            - previous_event.get("components", {}).get(name, 0.0)
                        )
                        for name in component_names_for_pair
                    },
                    "device_memory_delta_mib": (
                        sum(item["memory_used_mib"] for item in event.get("devices", []))
                        - sum(item["memory_used_mib"] for item in previous_event.get("devices", []))
                    ),
                    "device_utilization_delta_percent": (
                        sum(item["utilization_percent"] for item in event.get("devices", []))
                        - sum(item["utilization_percent"] for item in previous_event.get("devices", []))
                    ),
                })
            previous_event = event

        recovery_episodes = []
        active_losses = {}
        for event in self.events:
            metadata = event.get("metadata", {})
            if event["name"] == "tracking_lost":
                object_id = metadata.get("object_id")
                if object_id is not None:
                    active_losses[int(object_id)] = event
            elif event["name"] == "pose_recovered":
                object_id = metadata.get("object_id")
                baseline = active_losses.pop(int(object_id), None) if object_id is not None else None
                if baseline is None:
                    continue
                names = sorted(
                    set(baseline.get("components", {}))
                    | set(event.get("components", {}))
                )
                interval_samples = [
                    sample for sample in self.samples
                    if baseline["timestamp"] <= sample["timestamp"] <= event["timestamp"]
                ]
                baseline_device_memory = sum(
                    item["memory_used_mib"] for item in baseline.get("devices", [])
                )
                recovery_episodes.append({
                    "object_id": int(object_id),
                    "lost_frame": baseline.get("metadata", {}).get("frame_index"),
                    "recovered_frame": metadata.get("frame_index"),
                    "duration_ms": (event["timestamp"] - baseline["timestamp"]) * 1000.0,
                    "component_memory_delta_mib": {
                        name: (
                            event.get("components", {}).get(name, 0.0)
                            - baseline.get("components", {}).get(name, 0.0)
                        )
                        for name in names
                    },
                    "device_memory_delta_mib": (
                        sum(item["memory_used_mib"] for item in event.get("devices", []))
                        - baseline_device_memory
                    ),
                    "periodic_samples_during_recovery": len(interval_samples),
                    "component_memory_peak_delta_mib": {
                        name: max(
                            [
                                sample.get("components", {}).get(name, 0.0)
                                - baseline.get("components", {}).get(name, 0.0)
                                for sample in interval_samples
                            ]
                            or [0.0]
                        )
                        for name in names
                    },
                    "device_memory_peak_delta_mib": max(
                        [
                            sum(
                                item["memory_used_mib"]
                                for item in sample.get("devices", [])
                            ) - baseline_device_memory
                            for sample in interval_samples
                        ]
                        or [0.0]
                    ),
                    "device_utilization_peak_percent": max(
                        [
                            sum(
                                item["utilization_percent"]
                                for item in sample.get("devices", [])
                            )
                            for sample in interval_samples
                        ]
                        or [0.0]
                    ),
                })
        return {
            "sample_interval_seconds": self.interval,
            "sample_count": len(self.samples),
            "duration_seconds": (
                self.samples[-1]["elapsed_seconds"] if self.samples else 0.0
            ),
            "units": {"memory": "MiB", "utilization": "percent"},
            "device_memory_used_mib": self._distribution(device_memory),
            "device_utilization_percent": self._distribution(device_utilization),
            "components_memory_mib": components,
            "client_torch_allocated_mib": self._distribution(torch_allocated),
            "client_torch_reserved_mib": self._distribution(torch_reserved),
            # Backward-compatible aliases; values are combined SAM2 + YOLO.
            "sam2_torch_allocated_mib": self._distribution(torch_allocated),
            "sam2_torch_reserved_mib": self._distribution(torch_reserved),
            "events": list(self.events),
            "event_changes": event_changes,
            "recovery_gpu_episodes": recovery_episodes,
            "attribution_note": (
                "NVML/nvidia-smi reports memory per process. SAM2 and YOLO share the "
                "SyncTwin client process, so their steady-state NVML memory is combined; "
                "the YOLO initialization delta is recorded separately in the tracking profile. "
                "When cuRobo is embedded in "
                "integrations/isaacsim/object_server.py, its process memory is reported as "
                "isaacsim+curobo and cannot be exactly split by NVML. Combined client "
                "SAM2+YOLO allocated/reserved memory is also recorded from PyTorch."
            ),
            "errors": self.errors,
        }

    def print_report(self):
        summary = self.summarize()
        print("\n" + "-" * 92)
        print(
            f"🖥️ GPU 使用统计: {summary['sample_count']} samples, "
            f"{summary['duration_seconds']:.1f}s, interval={self.interval:g}s"
        )
        print(f"{'组件':<28} {'平均显存(MiB)':>16} {'P95':>12} {'最大':>12}")
        for name, stats in summary["components_memory_mib"].items():
            print(f"{name:<28} {stats['mean']:>16.1f} {stats['p95']:>12.1f} {stats['max']:>12.1f}")
        torch_stats = summary.get("client_torch_allocated_mib")
        if torch_stats:
            print(
                f"{'Client PyTorch allocated':<28} {torch_stats['mean']:>16.1f} "
                f"{torch_stats['p95']:>12.1f} {torch_stats['max']:>12.1f}"
            )
        utilization = summary.get("device_utilization_percent")
        if utilization:
            print(
                f"整卡利用率: mean={utilization['mean']:.1f}%, "
                f"P95={utilization['p95']:.1f}%, max={utilization['max']:.1f}%"
            )
        episodes = summary.get("recovery_gpu_episodes", [])
        for episode in episodes:
            client_delta = episode["component_memory_delta_mib"].get(
                "synctwin_client_sam2_yolo", 0.0
            )
            foundationpose_delta = episode["component_memory_delta_mib"].get(
                "foundationpose", 0.0
            )
            client_peak_delta = episode.get(
                "component_memory_peak_delta_mib", {}
            ).get("synctwin_client_sam2_yolo", 0.0)
            foundationpose_peak_delta = episode.get(
                "component_memory_peak_delta_mib", {}
            ).get("foundationpose", 0.0)
            print(
                f"Recovery ID {episode['object_id']}: {episode['duration_ms']:.1f} ms, "
                f"client end/peak Δ{client_delta:+.1f}/{client_peak_delta:+.1f} MiB, "
                f"FoundationPose end/peak Δ{foundationpose_delta:+.1f}/"
                f"{foundationpose_peak_delta:+.1f} MiB, "
                f"整卡 end/peak Δ{episode['device_memory_delta_mib']:+.1f}/"
                f"{episode.get('device_memory_peak_delta_mib', 0.0):+.1f} MiB, "
                f"samples={episode.get('periodic_samples_during_recovery', 0)}"
            )
        print("注：Isaac Sim 与嵌入式 cuRobo 同进程时，NVML 只能给出组合显存。")
        print("-" * 92)
        return summary

    def stop(self):
        if self._thread is None:
            return self.summarize()
        self._stop_event.set()
        self._sample_request_event.set()
        self._thread.join(timeout=max(2.0, self.interval * 2.0))
        self._thread = None
        summary = self.print_report()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(summary)
        payload["samples"] = self.samples
        with self.output_path.open("w", encoding="utf-8") as output_file:
            json.dump(payload, output_file, ensure_ascii=False, indent=2)
        print(f"💾 GPU 使用统计已保存: {self.output_path}")
        return summary
