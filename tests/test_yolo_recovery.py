import unittest

import numpy as np


from synctwin.online.components.yolo_recovery import (
    DEFAULT_ENABLED_DATABASE_IDS,
    YoloDetection,
    YoloRecoveryDetector,
)


def detection(database_id, confidence, xyxy):
    x1, y1, x2, y2 = xyxy
    return YoloDetection(
        database_id=database_id,
        database_name=f"object-{database_id}",
        prompt=f"prompt-{database_id}",
        confidence=confidence,
        xyxy=xyxy,
        center=((x1 + x2) // 2, (y1 + y2) // 2),
    )


class YoloRecoveryLogicTests(unittest.TestCase):
    def detector_stub(self):
        detector = YoloRecoveryDetector.__new__(YoloRecoveryDetector)
        detector.reference_appearances = {}
        return detector

    def test_click_prefers_box_containing_positive_point(self):
        candidates = [
            detection(1, 0.7, (5, 5, 25, 25)),
            detection(3, 0.9, (60, 50, 90, 90)),
        ]
        matched = YoloRecoveryDetector.match_clicked_object(
            candidates, [(10, 10)], (100, 100, 3)
        )
        self.assertEqual(matched.database_id, 1)

    def test_masked_appearance_can_override_wrong_zero_shot_class(self):
        detector = self.detector_stub()
        reference = np.zeros((100, 120, 3), dtype=np.uint8)
        reference[20:70, 10:50] = (230, 20, 20)
        mask = np.zeros(reference.shape[:2], dtype=np.uint8)
        mask[20:70, 10:50] = 1
        self.assertTrue(detector.register_reference(7, reference, mask))

        recovery_frame = np.zeros_like(reference)
        recovery_frame[15:75, 8:52] = (230, 20, 20)
        recovery_frame[15:75, 65:110] = (20, 230, 20)
        candidates = [
            # Semantic DB ID is deliberately wrong, as observed with zero-shot YOLO-World.
            detection(4, 0.8, (8, 15, 52, 75)),
            detection(1, 0.8, (65, 15, 110, 75)),
        ]
        matched, similarity = detector.match_reference(
            candidates,
            recovery_frame,
            tracking_id=7,
            expected_database_id=1,
            minimum_similarity=0.4,
        )
        self.assertIsNotNone(matched)
        self.assertEqual(matched.xyxy, (8, 15, 52, 75))
        self.assertGreater(similarity, 0.9)

    def test_alias_boxes_are_deduplicated_class_agnostically(self):
        candidates = [
            detection(1, 0.9, (10, 10, 50, 50)),
            detection(4, 0.8, (11, 11, 49, 49)),
            detection(3, 0.7, (70, 10, 100, 50)),
        ]
        kept = YoloRecoveryDetector._deduplicate(candidates)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0].database_id, 1)

    def test_chips_can_is_disabled_from_default_vocabulary(self):
        self.assertNotIn(2, DEFAULT_ENABLED_DATABASE_IDS)
        enabled = YoloRecoveryDetector._normalize_enabled_database_ids(
            DEFAULT_ENABLED_DATABASE_IDS
        )
        self.assertEqual(enabled, (1, 3, 4))


if __name__ == "__main__":
    unittest.main()
