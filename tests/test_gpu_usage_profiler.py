import tempfile
import unittest
from pathlib import Path

from synctwin.online.components.profiling import GpuUsageProfiler


def event(name, timestamp, object_id, client_mib, foundationpose_mib, device_mib):
    return {
        "name": name,
        "timestamp": timestamp,
        "elapsed_seconds": timestamp,
        "components": {
            "synctwin_client_sam2_yolo": client_mib,
            "foundationpose": foundationpose_mib,
        },
        "devices": [{
            "memory_used_mib": device_mib,
            "utilization_percent": 20.0,
        }],
        "metadata": {"object_id": object_id, "frame_index": int(timestamp)},
    }


class GpuProfilerSummaryTests(unittest.TestCase):
    def test_recovery_event_delta_is_grouped_by_object(self):
        with tempfile.TemporaryDirectory() as directory:
            profiler = GpuUsageProfiler(0.5, str(Path(directory) / "gpu.json"))
            profiler.events = [
                event("tracking_lost", 1.0, 3, 1000.0, 2000.0, 4000.0),
                event("yolo_recovery_start", 1.1, 3, 1100.0, 2000.0, 4100.0),
                event("pose_recovered", 1.4, 3, 1200.0, 2300.0, 4500.0),
            ]
            summary = profiler.summarize()

        episode = summary["recovery_gpu_episodes"][0]
        self.assertEqual(episode["object_id"], 3)
        self.assertAlmostEqual(episode["duration_ms"], 400.0)
        self.assertEqual(
            episode["component_memory_delta_mib"]["synctwin_client_sam2_yolo"],
            200.0,
        )
        self.assertEqual(episode["component_memory_delta_mib"]["foundationpose"], 300.0)
        self.assertEqual(episode["device_memory_delta_mib"], 500.0)

    def test_nonblocking_event_reuses_latest_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            profiler = GpuUsageProfiler(0.5, str(Path(directory) / "gpu.json"))
            profiler.started_wall_time = 1.0
            profiler.samples = [{
                "timestamp": 2.0,
                "elapsed_seconds": 1.0,
                "components": {"synctwin_client_sam2_yolo": 123.0},
                "devices": [{
                    "memory_used_mib": 456.0,
                    "utilization_percent": 12.0,
                }],
                "client_torch": None,
            }]
            recorded = profiler.mark_event("tracking_lost", sample_now=False)

        self.assertEqual(recorded["snapshot_mode"], "latest_periodic")
        self.assertEqual(
            recorded["components"]["synctwin_client_sam2_yolo"], 123.0
        )
        self.assertEqual(len(profiler.samples), 1)


if __name__ == "__main__":
    unittest.main()
