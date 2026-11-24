import logging
import unittest

import numpy as np
import torch


from synctwin.online.realtime_segmentation.core.sam2_camera_wrapper import (
    SAM2CameraWrapper,
)


class FakePredictor:
    def __init__(self):
        self.frame_idx = 0
        self.condition_state = {}
        self.masks = {}
        self.added_masks = {}
        self.fail_prompts = 0
        self.reset_calls = 0

    def reset_state(self):
        self.reset_calls += 1
        self.masks = {}

    def load_first_frame(self, frame):
        self.frame_idx = 0
        self.frame_shape = frame.shape[:2]

    def _result(self):
        object_ids = list(self.masks)
        logits = torch.stack(
            [torch.from_numpy(self.masks[obj_id]).float().unsqueeze(0) * 2 - 1
             for obj_id in object_ids]
        )
        return object_ids, logits

    def add_new_mask(self, frame_idx, obj_id, mask):
        self.added_masks[obj_id] = np.asarray(mask).copy()
        self.masks[obj_id] = np.asarray(mask, dtype=np.uint8).copy()
        object_ids, logits = self._result()
        return frame_idx, object_ids, logits

    def add_new_prompt(self, frame_idx, obj_id, points=None, labels=None, bbox=None):
        if self.fail_prompts:
            self.fail_prompts -= 1
            raise RuntimeError("synthetic prompt failure")

        mask = np.zeros(self.frame_shape, dtype=np.uint8)
        if bbox is not None:
            (x1, y1), (x2, y2) = np.asarray(bbox, dtype=int)
            mask[y1:y2 + 1, x1:x2 + 1] = 1
        elif points is not None:
            for (x, y), label in zip(np.asarray(points, dtype=int), labels):
                if label:
                    mask[y, x] = 1
        self.masks[obj_id] = mask
        object_ids, logits = self._result()
        return frame_idx, object_ids, logits

    def track(self, frame):
        self.frame_idx += 1
        object_ids, logits = self._result()
        return object_ids, logits


def make_wrapper(predictor=None):
    wrapper = SAM2CameraWrapper.__new__(SAM2CameraWrapper)
    wrapper.model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
    wrapper.checkpoint = "unused"
    wrapper.device = "cpu"
    wrapper.predictor = predictor or FakePredictor()
    wrapper.is_initialized = True
    wrapper.frame_idx = 4
    wrapper.objects = {}
    wrapper.next_obj_id = 1
    wrapper.is_first_frame = False
    wrapper.current_frame = None
    wrapper.tracking_started = False
    wrapper.pending_objects = []
    wrapper.queued_objects = []
    wrapper.latest_masks = {}
    wrapper.last_tracking_successful = False
    wrapper.logger = logging.getLogger("test-runtime-tracking")
    return wrapper


class RuntimeTrackingTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((12, 16, 3), dtype=np.uint8)

    def test_runtime_add_restores_existing_object_from_current_mask(self):
        wrapper = make_wrapper()
        current_mask = np.zeros(self.frame.shape[:2], dtype=np.uint8)
        current_mask[5:8, 7:10] = 1
        wrapper.objects = {
            1: {"points": np.array([[1, 1]]), "labels": np.array([1]),
                "bbox": None, "frame_idx": 0}
        }
        wrapper.latest_masks = {1: current_mask}
        wrapper.next_obj_id = 2
        wrapper.tracking_started = True
        wrapper.last_tracking_successful = True

        obj_id, new_mask = wrapper.add_object_during_tracking(
            self.frame, points=[(13, 9)], labels=[1]
        )

        self.assertEqual(obj_id, 2)
        np.testing.assert_array_equal(wrapper.predictor.added_masks[1], current_mask)
        self.assertEqual(set(wrapper.objects), {1, 2})
        self.assertEqual(set(wrapper.get_latest_masks()), {1, 2})
        self.assertEqual(new_mask[9, 13], 1)
        self.assertFalse(wrapper.tracking_started)

    def test_failed_runtime_add_restores_previous_objects_and_reuses_id(self):
        predictor = FakePredictor()
        predictor.fail_prompts = 1
        wrapper = make_wrapper(predictor)
        current_mask = np.zeros(self.frame.shape[:2], dtype=np.uint8)
        current_mask[2:4, 3:5] = 1
        wrapper.objects = {1: {"points": None, "labels": None, "bbox": None, "frame_idx": 4}}
        wrapper.latest_masks = {1: current_mask}
        wrapper.next_obj_id = 2
        wrapper.tracking_started = True
        wrapper.last_tracking_successful = True

        obj_id, new_mask = wrapper.add_object_during_tracking(
            self.frame, points=[(10, 8)], labels=[1]
        )

        self.assertEqual(obj_id, 2)
        self.assertIsNone(new_mask)
        self.assertEqual(set(wrapper.objects), {1})
        np.testing.assert_array_equal(wrapper.get_latest_masks()[1], current_mask)
        self.assertEqual(wrapper.next_obj_id, 2)

    def test_batch_masks_are_matched_by_object_id(self):
        wrapper = make_wrapper()
        wrapper.is_first_frame = True
        wrapper.frame_idx = 0
        wrapper.queue_object(points=[(2, 3)], labels=[1])
        wrapper.queue_object(points=[(11, 7)], labels=[1])

        masks = wrapper.process_queued_objects(self.frame)

        self.assertEqual(masks[1][3, 2], 1)
        self.assertEqual(masks[2][7, 11], 1)
        self.assertEqual(masks[1][7, 11], 0)

    def test_tracking_updates_frame_index_and_latest_masks(self):
        predictor = FakePredictor()
        predictor.frame_shape = self.frame.shape[:2]
        predictor.masks[1] = np.ones(self.frame.shape[:2], dtype=np.uint8)
        wrapper = make_wrapper(predictor)
        wrapper.objects = {1: {}}

        masks = wrapper.track_objects(self.frame)

        self.assertEqual(wrapper.frame_idx, 1)
        self.assertTrue(wrapper.tracking_started)
        np.testing.assert_array_equal(masks[1], wrapper.get_latest_masks()[1])

    def test_tracking_failure_does_not_return_stale_mask_as_current(self):
        class FailingPredictor(FakePredictor):
            def track(self, frame):
                raise RuntimeError("synthetic inference failure")

        predictor = FailingPredictor()
        wrapper = make_wrapper(predictor)
        stale_mask = np.ones(self.frame.shape[:2], dtype=np.uint8)
        wrapper.objects = {1: {}}
        wrapper.latest_masks = {1: stale_mask}

        masks = wrapper.track_objects(self.frame)

        self.assertEqual(masks, {})
        np.testing.assert_array_equal(wrapper.get_latest_masks()[1], stale_mask)
        self.assertFalse(wrapper.last_tracking_successful)

    def test_independent_segmentation_reloads_frame_without_tracking(self):
        predictor = FakePredictor()
        wrapper = make_wrapper(predictor)
        wrapper.objects = {1: {}, 2: {}}
        wrapper.next_obj_id = 3
        wrapper.tracking_started = True

        mask = wrapper.segment_single_frame(
            self.frame, obj_id=2, points=[(9, 6)], labels=[1]
        )

        self.assertEqual(mask[6, 9], 1)
        self.assertEqual(set(wrapper.objects), {1, 2})
        self.assertEqual(wrapper.next_obj_id, 3)
        self.assertFalse(wrapper.tracking_started)
        self.assertEqual(wrapper.frame_idx, 0)
        np.testing.assert_array_equal(wrapper.latest_masks[2], mask)


if __name__ == "__main__":
    unittest.main()
