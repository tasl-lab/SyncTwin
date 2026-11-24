#!/usr/bin/env python3
"""Measure real cuRobo ``plan_single`` latency at a fixed request rate.

Run this file in the ``isaacsim`` environment.  The benchmark intentionally
uses the same Franka/world configuration and warm-up mode as the
Isaac Sim object server.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from synctwin.paths import OUTPUTS_ROOT


MIB = 1024.0 * 1024.0


def process_gpu_memory_mib(pid: int) -> float:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    total = 0.0
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            continue
        try:
            if int(fields[0]) == pid:
                total += float(fields[1])
        except ValueError:
            continue
    return total


def gpu_description() -> dict[str, Any]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    fields = [field.strip() for field in result.stdout.splitlines()[0].split(",")]
    return {
        "name": fields[0],
        "driver_version": fields[1],
        "memory_total_mib": float(fields[2]),
    }


def scalar(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except (TypeError, ValueError, RuntimeError):
        return None


def stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "sd": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = (len(ordered) - 1) * fraction
        lower = int(index)
        upper = min(lower + 1, len(ordered) - 1)
        weight = index - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "max": max(values),
    }


class MemorySampler:
    def __init__(self, pid: int, interval_seconds: float) -> None:
        self.pid = pid
        self.interval_seconds = interval_seconds
        self.phase = "startup"
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.time()
            self.samples.append(
                {
                    "timestamp": started,
                    "phase": self.phase,
                    "process_memory_mib": process_gpu_memory_mib(self.pid),
                }
            )
            elapsed = time.time() - started
            self._stop.wait(max(0.0, self.interval_seconds - elapsed))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="franka.yml")
    parser.add_argument("--world", default="collision_table.yml")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--warmup-plans", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--sample-interval", type=float, default=0.05)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS_ROOT / "benchmarks" / "curobo_10hz.json",
    )
    args = parser.parse_args()
    if args.rate_hz <= 0 or args.iterations <= 0 or args.warmup_plans < 0:
        parser.error("rate, iterations and warmup-plans must be positive")

    pid = os.getpid()
    sampler = MemorySampler(pid, args.sample_interval)
    sampler.start()
    checkpoints: dict[str, dict[str, float]] = {}

    def checkpoint(name: str, torch_module: Any | None = None) -> None:
        entry = {"process_memory_mib": process_gpu_memory_mib(pid)}
        if torch_module is not None and torch_module.cuda.is_available():
            entry.update(
                {
                    "torch_allocated_mib": torch_module.cuda.memory_allocated() / MIB,
                    "torch_reserved_mib": torch_module.cuda.memory_reserved() / MIB,
                    "torch_max_allocated_mib": torch_module.cuda.max_memory_allocated() / MIB,
                    "torch_max_reserved_mib": torch_module.cuda.max_memory_reserved() / MIB,
                }
            )
        checkpoints[name] = entry

    checkpoint("process_start")

    import torch
    from curobo.types.base import TensorDeviceType
    from curobo.types.math import Pose
    from curobo.types.robot import JointState
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

    tensor_args = TensorDeviceType(device=torch.device("cuda:0"))
    tensor_args.to_device([0.0])
    torch.cuda.synchronize()
    checkpoint("cuda_context_ready", torch)

    sampler.phase = "motiongen_initialization"
    init_started = time.perf_counter()
    config = MotionGenConfig.load_from_robot_config(
        args.robot,
        args.world,
        tensor_args,
        collision_cache={"obb": 64, "mesh": 128},
    )
    motion_gen = MotionGen(config)
    torch.cuda.synchronize()
    init_ms = (time.perf_counter() - init_started) * 1000.0
    checkpoint("motiongen_initialized", torch)

    sampler.phase = "motiongen_warmup"
    warmup_started = time.perf_counter()
    motion_gen.warmup(enable_graph=True, warmup_js_trajopt=False)
    torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - warmup_started) * 1000.0
    checkpoint("motiongen_warmed", torch)

    retract = motion_gen.get_retract_config()
    kinematics = motion_gen.compute_kinematics(JointState.from_position(retract.view(1, -1)))
    goal_pose = Pose(kinematics.ee_pos_seq.squeeze(), quaternion=kinematics.ee_quat_seq.squeeze())
    start_position = retract.view(1, -1).clone()
    start_position[0, 0] += 0.25
    start_state = JointState.from_position(start_position)
    plan_config = MotionGenPlanConfig(max_attempts=1, timeout=5.0)

    # Untimed query warm-up verifies that the chosen start/goal pair is valid.
    warmup_query_ms: list[float] = []
    for _ in range(args.warmup_plans):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = motion_gen.plan_single(start_state, goal_pose, plan_config)
        torch.cuda.synchronize()
        warmup_query_ms.append((time.perf_counter() - started) * 1000.0)
        if not bool(result.success.item()):
            raise RuntimeError(f"cuRobo warm-up plan failed: {result.status}")

    torch.cuda.reset_peak_memory_stats()
    sampler.phase = "planning_10hz"
    period = 1.0 / args.rate_hz
    query_wall_ms: list[float] = []
    reported_solve_ms: list[float] = []
    start_intervals_ms: list[float] = []
    successes = 0
    deadline_misses = 0
    query_records: list[dict[str, Any]] = []
    last_start: float | None = None
    next_start = time.perf_counter()

    for index in range(args.iterations):
        now = time.perf_counter()
        if now < next_start:
            time.sleep(next_start - now)
        actual_start = time.perf_counter()
        if last_start is not None:
            start_intervals_ms.append((actual_start - last_start) * 1000.0)
        last_start = actual_start

        torch.cuda.synchronize()
        plan_started = time.perf_counter()
        result = motion_gen.plan_single(start_state, goal_pose, plan_config)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - plan_started) * 1000.0
        solve_ms_value = scalar(result.solve_time)
        solve_ms = solve_ms_value * 1000.0 if solve_ms_value is not None else None
        success = bool(result.success.item())
        successes += int(success)
        deadline_misses += int(wall_ms > period * 1000.0)
        query_wall_ms.append(wall_ms)
        if solve_ms is not None:
            reported_solve_ms.append(solve_ms)
        query_records.append(
            {
                "index": index,
                "success": success,
                "wall_ms": wall_ms,
                "reported_solve_ms": solve_ms,
                "status": str(result.status),
            }
        )
        next_start += period
        if actual_start > next_start:
            next_start = actual_start + period

    checkpoint("planning_complete", torch)
    sampler.stop()
    planning_memory = [
        item["process_memory_mib"]
        for item in sampler.samples
        if item["phase"] == "planning_10hz"
    ]

    output = {
        "schema_version": 1,
        "hardware": gpu_description(),
        "configuration": {
            "robot": args.robot,
            "world": args.world,
            "rate_hz": args.rate_hz,
            "period_ms": period * 1000.0,
            "warmup_plans": args.warmup_plans,
            "iterations": args.iterations,
            "plan_config": {"max_attempts": 1, "timeout_seconds": 5.0},
            "query": "Franka retract pose; start joint 1 offset by +0.25 rad",
            "memory_sample_interval_seconds": args.sample_interval,
        },
        "initialization": {"motiongen_init_ms": init_ms, "motiongen_warmup_ms": warmup_ms},
        "planning": {
            "successes": successes,
            "success_rate": successes / args.iterations,
            "deadline_misses": deadline_misses,
            "deadline_miss_rate": deadline_misses / args.iterations,
            "wall_ms": stats(query_wall_ms),
            "curobo_reported_solve_ms": stats(reported_solve_ms),
            "request_start_interval_ms": stats(start_intervals_ms),
            "warmup_query_wall_ms": stats(warmup_query_ms),
        },
        "gpu_memory": {
            "checkpoints": checkpoints,
            "planning_process_mib": stats(planning_memory),
            "attribution_note": (
                "Standalone cuRobo process memory from nvidia-smi. The delta from "
                "cuda_context_ready removes most CUDA/PyTorch context overhead."
            ),
        },
        "queries": query_records,
        "gpu_samples": sampler.samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), **output["planning"], "gpu_memory": output["gpu_memory"]}, indent=2))
    return 0 if successes == args.iterations else 2


if __name__ == "__main__":
    raise SystemExit(main())
