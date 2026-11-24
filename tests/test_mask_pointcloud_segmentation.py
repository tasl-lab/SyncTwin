import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from synctwin.demos import pointcloud_segmentation_demo as DEMO
from synctwin.offline.segmentation import segment_pointcloud_with_mask as SEGMENT


class MaskPointCloudSegmentationTests(unittest.TestCase):
    def test_organized_demo_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            demo_summary = DEMO.run(root, width=64, height=48)
            result = SEGMENT.run(
                root / "scene.ply",
                root / "mask.png",
                root / "round_trip.ply",
            )
            self.assertEqual(result["mode"], "organized")
            self.assertEqual(
                result["segmented_points"], demo_summary["segmented_points"]
            )
            self.assertTrue((root / "round_trip.ply").is_file())
            self.assertTrue((root / "round_trip.json").is_file())

    def test_projection_mode_and_transform(self):
        mask = np.zeros((3, 4), dtype=np.uint8)
        mask[1, 1:3] = 255
        points_camera = np.array(
            [
                [-1.0, 0.0, 2.0],
                [0.0, 0.0, 2.0],
                [1.0, 0.0, 2.0],
                [0.0, 1.0, 2.0],
            ]
        )
        intrinsics = SEGMENT.CameraIntrinsics(
            fx=2.0, fy=2.0, cx=2.0, cy=1.0, width=4, height=3
        )
        selected = SEGMENT.select_projected_points(
            points_camera, mask > 0, intrinsics
        )
        np.testing.assert_array_equal(selected, [True, True, False, False])

        world_to_camera = np.eye(4)
        world_to_camera[0, 3] = -1.0
        shifted = points_camera.copy()
        shifted[:, 0] += 1.0
        np.testing.assert_allclose(
            SEGMENT.transform_points(shifted, world_to_camera), points_camera
        )

    def test_intrinsics_json_variants(self):
        nested = {
            "resolution": [640, 480],
            "intrinsics": {
                "fx": 400,
                "fy": 401,
                "cx": 320,
                "cy": 240,
            },
        }
        intrinsics = SEGMENT.intrinsics_from_mapping(nested)
        self.assertEqual(intrinsics.fx, 400)
        self.assertEqual(intrinsics.cy, 240)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(path)
            with self.assertRaisesRegex(ValueError, "no foreground"):
                SEGMENT.load_mask(path)

        # Ensure the mapping remains JSON-serializable for CLI summaries.
        json.dumps(SEGMENT.asdict(intrinsics))


if __name__ == "__main__":
    unittest.main()
