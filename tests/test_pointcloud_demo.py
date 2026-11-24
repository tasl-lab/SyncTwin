import tempfile
import unittest
from pathlib import Path

from synctwin.demos import pointcloud_segmentation_demo as DEMO


class PointCloudDemoTests(unittest.TestCase):
    def test_demo_creates_nonempty_scene_and_segment(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summary = DEMO.run(output, width=64, height=48)
            self.assertGreater(summary["scene_points"], 0)
            self.assertGreater(summary["segmented_points"], 0)
            self.assertLess(
                summary["segmented_points"], summary["scene_points"]
            )
            for relative in summary["outputs"].values():
                self.assertTrue((output / relative).is_file())
            self.assertTrue((output / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
