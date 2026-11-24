import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from synctwin.demos import offline_multiview_segmentation_demo as DEMO


class OfflineMultiviewDemoTests(unittest.TestCase):
    def test_multiview_intersection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask_dir = root / "masks"
            mask_dir.mkdir()
            mask = np.zeros((3, 4), dtype=np.uint8)
            mask[1, 1:3] = 255
            Image.fromarray(mask).save(mask_dir / "00000_mask.png")
            Image.fromarray(mask).save(mask_dir / "00001_mask.png")

            points = np.array(
                [
                    [-1.0, 0.0, 2.0],
                    [0.0, 0.0, 2.0],
                    [1.0, 0.0, 2.0],
                    [0.0, 1.0, 2.0],
                ]
            )
            scene = trimesh.Scene(
                trimesh.points.PointCloud(vertices=points),
            )
            scene.export(root / "scene.glb")
            extrinsic = np.repeat(np.eye(4)[None, :3, :], 2, axis=0)
            intrinsic = np.repeat(
                np.array(
                    [[[2.0, 0.0, 2.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]]
                ),
                2,
                axis=0,
            )
            np.savez_compressed(
                root / "cameras.npz",
                extrinsic=extrinsic,
                intrinsic=intrinsic,
                source_resolution=np.array([4, 3]),
            )

            result = DEMO.run(
                root / "scene.glb",
                root / "cameras.npz",
                mask_dir,
                root / "object.ply",
                geometry_name="geometry_0",
                intrinsics_source="npz-scaled",
            )
            self.assertEqual(result["views"], 2)
            self.assertEqual(result["segmented_points"], 2)
            self.assertTrue((root / "object.ply").is_file())

    def test_square_mask_dilation(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        dilated = DEMO.dilate_mask_square(mask, 1)
        self.assertEqual(int(dilated.sum()), 9)


if __name__ == "__main__":
    unittest.main()
