import unittest
from unittest.mock import patch

import numpy as np


from synctwin.online.run_pipeline import (
    RecoveryBreakdownProfiler,
    TrackingRecoveryProfiler,
)


class TrackingRecoveryProfilerTests(unittest.TestCase):
    @staticmethod
    def mask(pixels):
        result = np.zeros((10, 10), dtype=np.uint8)
        result.flat[:pixels] = 1
        return result

    def test_debounces_single_invalid_frame(self):
        profiler = TrackingRecoveryProfiler(10, lost_frames=2, recovered_frames=2)
        profiler.register([1])
        profiler.observe([1], {1: self.mask(0)}, 1, 1.0)
        profiler.observe([1], {1: self.mask(20)}, 2, 2.0)
        summary = profiler.summarize()["objects"][1]
        self.assertFalse(summary["ongoing_loss"])
        self.assertEqual(summary["completed_recoveries"], 0)

    def test_records_first_missing_to_first_stable_recovery_frame(self):
        profiler = TrackingRecoveryProfiler(10, lost_frames=2, recovered_frames=2)
        profiler.register([3])
        profiler.observe([3], {}, 10, 10.0)
        transitions = profiler.observe([3], {}, 11, 11.0)
        self.assertEqual(transitions[0][:2], (3, "lost"))
        profiler.observe([3], {3: self.mask(20)}, 12, 12.5)
        transitions = profiler.observe([3], {3: self.mask(20)}, 13, 13.0)
        self.assertEqual(transitions[0][:2], (3, "recovered"))
        event = profiler.summarize()["objects"][3]["events"][0]
        self.assertEqual(event["lost_frame"], 10)
        self.assertEqual(event["recovered_frame"], 12)
        self.assertEqual(event["confirmed_recovered_frame"], 13)
        self.assertEqual(event["recovery_frames"], 2)
        self.assertAlmostEqual(event["recovery_seconds"], 2.5)

    def test_pose_recovery_breakdown_is_persisted(self):
        profiler = RecoveryBreakdownProfiler()
        profiler.mark_lost(4, 100, lost_at=10.0)
        profiler.record_attempt(4, {
            "yolo_total_ms": 8.0,
            "yolo_preprocess_ms": 0.5,
            "yolo_inference_ms": 6.0,
            "yolo_postprocess_ms": 1.0,
            "detection_match_ms": 0.2,
            "sam2_reprompt_ms": 12.0,
        })
        profiler.record_pose_attempt(4, "foundationpose", 7.0, False, 101)
        profiler.record_pose_attempt(4, "foundationpose", 45.0, True, 102)
        with patch(
            "synctwin.online.run_pipeline.time.perf_counter",
            return_value=10.050,
        ):
            event = profiler.mark_pose_recovered(4, 102, "foundationpose_register", 45.0)

        self.assertIsNotNone(event)
        self.assertAlmostEqual(event["confirmed_loss_to_pose_ms"], 50.0)
        self.assertEqual(event["breakdown_ms"]["pose_reacquire_ms"], 45.0)
        self.assertEqual(event["breakdown_ms"]["pose_backend_total_ms"], 52.0)
        self.assertEqual(event["pose_attempt_count"], 2)
        summary = profiler.summarize()["objects"][4]
        self.assertEqual(summary["completed_recoveries"], 1)
        self.assertEqual(summary["breakdown_ms"]["yolo_inference_ms"]["mean"], 6.0)


if __name__ == "__main__":
    unittest.main()
