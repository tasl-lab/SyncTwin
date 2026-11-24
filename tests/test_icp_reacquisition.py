import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import open3d as o3d


from synctwin.online.core.realtime_pipeline import IntegratedRealtimePipelineGPU


def make_cloud(offset=(0.0, 0.0, 0.0)):
    points = np.asarray(
        [
            [0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0],
            [0, 0, 10], [10, 0, 10], [0, 10, 10], [10, 10, 10],
        ],
        dtype=float,
    )
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points + np.asarray(offset))
    cloud.colors = o3d.utility.Vector3dVector(
        np.tile(np.asarray([[0.2, 0.5, 0.8]]), (len(points), 1))
    )
    return cloud


class IcpReacquisitionTests(unittest.TestCase):
    def make_pipeline_stub(self, output_dir):
        pipeline = IntegratedRealtimePipelineGPU.__new__(
            IntegratedRealtimePipelineGPU
        )
        pipeline.logger = logging.getLogger(__name__)
        pipeline.output_dir = Path(output_dir)
        pipeline.cpu_icp_voxel_size_mm = 3.0
        pipeline.cpu_icp_iterations = (2, 2, 2)
        pipeline.cpu_icp_distances_mm = (60.0, 30.0, 15.0)
        pipeline.cpu_icp_max_partial_points = 15000
        pipeline.cpu_icp_mode = "colored"
        pipeline.cpu_model_pcd_cache = {}
        pipeline.cpu_model_sampling_info_cache = {}
        pipeline.icp_previous_transform = {}
        return pipeline

    def test_default_database_id_is_one_and_explicit_map_wins(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.ply"
            model_path.touch()
            pipeline = self.make_pipeline_stub(temp_dir)
            pipeline.object_database = {
                1: {"id": 1, "name": "Bottle", "pointcloud_path": str(model_path)},
                2: {"id": 2, "name": "Box", "pointcloud_path": str(model_path)},
            }
            pipeline.database_object_id = 1
            pipeline.object_id_map = {}
            pipeline._logged_database_matches = set()

            matched = pipeline._match_object_in_database(make_cloud(), 9)
            self.assertEqual(matched["id"], 1)

            pipeline.object_id_map = {9: 2}
            matched = pipeline._match_object_in_database(make_cloud(), 9)
            self.assertEqual(matched["id"], 2)

            # FoundationPose routes by tracking/database ID directly and must
            # not need a partial cloud merely to select its mesh.
            matched = pipeline._database_object_for_tracking_id(
                9, require_pointcloud=False
            )
            self.assertEqual(matched["id"], 2)

    def test_lost_object_only_clears_its_cached_initial_poses(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = self.make_pipeline_stub(temp_dir)
            pipeline.icp_previous_transform = {
                (1, ("bottle.ply", 3.0)): np.eye(4),
                (1, ("bottle.ply", 10.0)): np.eye(4),
                (2, ("box.ply", 3.0)): np.eye(4),
            }

            self.assertEqual(pipeline.reset_object_pose_state(1), 2)
            self.assertEqual(list(pipeline.icp_previous_transform), [
                (2, ("box.ply", 3.0))
            ])

    def test_no_correspondence_with_cached_pose_retries_from_centroid(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.ply"
            o3d.io.write_point_cloud(str(model_path), make_cloud())
            pipeline = self.make_pipeline_stub(temp_dir)
            partial = make_cloud(offset=(100.0, 0.0, 0.0))
            cache_key = (str(model_path.resolve()), 3.0)
            stale_transform = np.eye(4)
            stale_transform[0, 3] = 10000.0
            pipeline.icp_previous_transform[(7, cache_key)] = stale_transform

            calls = []

            def fake_colored_icp(*args, **kwargs):
                calls.append(np.asarray(kwargs["init"]).copy())
                if len(calls) == 1:
                    raise RuntimeError("No correspondences found between source and target pointcloud.")
                return SimpleNamespace(
                    fitness=0.9,
                    inlier_rmse=1.0,
                    transformation=np.asarray(kwargs["init"]).copy(),
                )

            with patch.object(
                o3d.pipelines.registration,
                "registration_colored_icp",
                side_effect=fake_colored_icp,
            ):
                pose = pipeline._run_pose_estimation_cpu_direct(
                    partial,
                    str(model_path),
                    "",
                    obj_id=7,
                    save_dir=temp_dir,
                    partial_voxel_size_mm=10.0,
                )

            self.assertIsNotNone(pose)
            self.assertTrue(pose["reinitialized_from_centroid"])
            self.assertEqual(len(calls), 4)
            np.testing.assert_allclose(calls[0], stale_transform)
            expected_centered = np.eye(4)
            expected_centered[0, 3] = -100.0
            np.testing.assert_allclose(calls[1], expected_centered)
            np.testing.assert_allclose(
                pipeline.icp_previous_transform[(7, cache_key)], expected_centered
            )


if __name__ == "__main__":
    unittest.main()
