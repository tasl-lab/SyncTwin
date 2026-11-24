#!/usr/bin/env python3
"""
Point Cloud Processor for SAM2 + RealSense Integration
Handles point cloud generation, segmentation, and visualization
"""

import numpy as np
import cv2
import logging
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import open3d as o3d


class PointCloudProcessor:
    """
    Point cloud processor for SAM2 segmentation integration
    """

    def __init__(self):
        """Initialize point cloud processor"""
        self.logger = logging.getLogger(__name__)
        self.last_effective_voxel_size_mm = None

        # Color palette for different objects (RGB format)
        self.colors = [
            [1.0, 0.0, 0.0],    # Red
            [0.0, 1.0, 0.0],    # Green
            [0.0, 0.0, 1.0],    # Blue
            [1.0, 1.0, 0.0],    # Yellow
            [1.0, 0.0, 1.0],    # Magenta
            [0.0, 1.0, 1.0],    # Cyan
            [1.0, 0.5, 0.0],    # Orange
            [0.5, 0.0, 1.0],    # Purple
            [0.0, 0.5, 1.0],    # Light Blue
            [1.0, 0.5, 0.5],    # Pink
            [0.5, 1.0, 0.5],    # Light Green
            [0.5, 0.5, 1.0],    # Light Purple
        ]

    def create_point_cloud_from_rgbd(self,
                                   color_image: np.ndarray,
                                   depth_image: np.ndarray,
                                   camera_intrinsics: Dict[str, float],
                                   depth_scale: float = 1.0) -> o3d.geometry.PointCloud:
        """
        Create point cloud from RGB-D images

        Args:
            color_image: RGB image (H, W, 3)
            depth_image: Depth image (H, W)
            camera_intrinsics: Camera intrinsic parameters
            depth_scale: Depth scale factor (default: 1.0 to keep mm units)

        Returns:
            Open3D point cloud
        """
        try:
            height, width = depth_image.shape

            # Create Open3D images
            color_o3d = o3d.geometry.Image(color_image.astype(np.uint8))
            depth_o3d = o3d.geometry.Image(depth_image.astype(np.uint16))

            # Create RGBD image
            rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d, depth_o3d,
                depth_scale=depth_scale,
                depth_trunc=3000.0,  # 3000mm (3 meters) max depth
                convert_rgb_to_intensity=False
            )

            # Create camera intrinsic matrix
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                width=width,
                height=height,
                fx=camera_intrinsics['fx'],
                fy=camera_intrinsics['fy'],
                cx=camera_intrinsics['ppx'],
                cy=camera_intrinsics['ppy']
            )

            # Create point cloud
            point_cloud = o3d.geometry.PointCloud.create_from_rgbd_image(
                rgbd_image, intrinsic
            )

            # Remove statistical outliers
            point_cloud, _ = point_cloud.remove_statistical_outlier(
                nb_neighbors=20, std_ratio=2.0
            )

            self.logger.info(f"Created point cloud with {len(point_cloud.points)} points")
            return point_cloud

        except Exception as e:
            self.logger.error(f"Failed to create point cloud: {e}")
            raise

    def segment_point_cloud_with_single_mask(self,
                                            point_cloud: o3d.geometry.PointCloud,
                                            mask: np.ndarray,
                                            color_image: np.ndarray,
                                            depth_image: np.ndarray,
                                            camera_intrinsics: o3d.camera.PinholeCameraIntrinsic,
                                            depth_scale: float = 1.0,
                                            voxel_size: float = None,
                                            remove_outliers: bool = True,
                                            max_points: int = None) -> o3d.geometry.PointCloud:
        """
        使用单个mask分割点云

        Args:
            point_cloud: 输入点云
            mask: 分割mask (H, W)
            color_image: RGB图像
            depth_image: 深度图像
            camera_intrinsics: 相机内参
            depth_scale: 深度缩放因子 (default: 1.0 to keep mm units)

        Returns:
            分割后的点云
        """
        try:
            self.last_effective_voxel_size_mm = None
            if mask is None or not np.any(mask > 0):
                self.logger.warning("Empty mask provided")
                return o3d.geometry.PointCloud()

            # np.nonzero directly returns (row, column), avoiding two full-size
            # meshgrid arrays for every tracked object.
            v_mask, u_mask = np.nonzero(mask > 0)
            if len(v_mask) == 0:
                self.logger.warning("No valid pixels in mask")
                return o3d.geometry.PointCloud()

            depth_mask = depth_image[v_mask, u_mask]

            # 过滤无效深度
            valid_depth = depth_mask > 0
            if not np.any(valid_depth):
                self.logger.warning("No valid depth values in mask region")
                return o3d.geometry.PointCloud()

            u_valid = u_mask[valid_depth]
            v_valid = v_mask[valid_depth]
            depth_valid = depth_mask[valid_depth]

            # 转换为3D坐标
            fx = camera_intrinsics.intrinsic_matrix[0, 0]
            fy = camera_intrinsics.intrinsic_matrix[1, 1]
            cx = camera_intrinsics.intrinsic_matrix[0, 2]
            cy = camera_intrinsics.intrinsic_matrix[1, 2]

            # 应用深度缩放因子，保持毫米单位（与完整点云保持一致）
            depth_scaled = depth_valid / depth_scale

            # 计算3D点
            x = (u_valid - cx) * depth_scaled / fx
            y = (v_valid - cy) * depth_scaled / fy
            z = depth_scaled

            # 创建点云
            points = np.column_stack((x, y, z))

            # 获取对应的颜色
            colors = color_image[v_valid, u_valid] / 255.0

            # 创建Open3D点云
            segmented_cloud = o3d.geometry.PointCloud()
            segmented_cloud.points = o3d.utility.Vector3dVector(points)
            segmented_cloud.colors = o3d.utility.Vector3dVector(colors)

            # Estimate the native point spacing from the pinhole projection.
            # At long range the RealSense cloud can already be sparser than the
            # requested voxel grid; in that case voxel processing only adds
            # overhead and is intentionally skipped.
            if voxel_size is not None and voxel_size > 0:
                sample_step = max(1, len(depth_scaled) // 512)
                median_depth = float(np.median(depth_scaled[::sample_step]))
                native_spacing = median_depth / np.sqrt(float(fx) * float(fy))
                if native_spacing + 1e-6 < float(voxel_size):
                    segmented_cloud = segmented_cloud.voxel_down_sample(float(voxel_size))
                    self.last_effective_voxel_size_mm = float(voxel_size)
                    self.logger.debug(
                        "Voxel-downsampled partial cloud: native spacing %.2f mm < %.2f mm",
                        native_spacing, voxel_size,
                    )
                else:
                    self.last_effective_voxel_size_mm = native_spacing
                    self.logger.debug(
                        "Skipped partial voxel downsampling: native spacing %.2f mm >= %.2f mm",
                        native_spacing, voxel_size,
                    )

            if max_points is not None and max_points > 0 and len(segmented_cloud.points) > max_points:
                # Deterministic uniform sampling avoids frame-to-frame pose
                # jitter caused by a new random subset on every iteration.
                indices = np.linspace(
                    0, len(segmented_cloud.points) - 1, int(max_points), dtype=np.int64
                )
                segmented_cloud = segmented_cloud.select_by_index(indices.tolist())

            # 移除离群点
            if remove_outliers and len(segmented_cloud.points) > 20:
                segmented_cloud, _ = segmented_cloud.remove_statistical_outlier(
                    nb_neighbors=20, std_ratio=2.0
                )

            self.logger.info(f"Segmented point cloud with {len(segmented_cloud.points)} points")
            return segmented_cloud

        except Exception as e:
            self.logger.error(f"Failed to segment point cloud with single mask: {e}")
            return o3d.geometry.PointCloud()

    def segment_point_cloud_with_masks(self,
                                     point_cloud: o3d.geometry.PointCloud,
                                     masks: Dict[int, np.ndarray],
                                     color_image: np.ndarray,
                                     depth_image: np.ndarray,
                                     camera_intrinsics: Dict[str, float]) -> Tuple[o3d.geometry.PointCloud, Dict[int, o3d.geometry.PointCloud]]:
        """
        Segment point cloud using SAM2 masks

        Args:
            point_cloud: Original point cloud
            masks: Dictionary of object_id -> mask
            color_image: RGB image
            depth_image: Depth image
            camera_intrinsics: Camera intrinsic parameters

        Returns:
            Tuple of (colored_point_cloud, segmented_point_clouds)
        """
        try:
            if not masks:
                return point_cloud, {}

            height, width = color_image.shape[:2]

            # Convert point cloud to numpy arrays
            points = np.asarray(point_cloud.points)
            colors = np.asarray(point_cloud.colors)

            if len(points) == 0:
                self.logger.warning("Empty point cloud")
                return point_cloud, {}

            # Project 3D points back to 2D image coordinates
            fx, fy = camera_intrinsics['fx'], camera_intrinsics['fy']
            cx, cy = camera_intrinsics['ppx'], camera_intrinsics['ppy']

            # Project points to image plane
            x_2d = (points[:, 0] * fx / points[:, 2] + cx).astype(int)
            y_2d = (points[:, 1] * fy / points[:, 2] + cy).astype(int)

            # Filter points within image bounds
            valid_mask = (
                (x_2d >= 0) & (x_2d < width) &
                (y_2d >= 0) & (y_2d < height) &
                (points[:, 2] > 0)  # Valid depth
            )

            valid_points = points[valid_mask]
            valid_colors = colors[valid_mask]
            valid_x_2d = x_2d[valid_mask]
            valid_y_2d = y_2d[valid_mask]

            # Create colored point cloud
            colored_points = valid_points.copy()
            colored_colors = valid_colors.copy()

            # Dictionary to store segmented point clouds
            segmented_clouds = {}

            # Process each mask
            for obj_id, mask in masks.items():
                if mask is None or not np.any(mask > 0):
                    continue

                # Find points that fall within this mask
                mask_indices = []
                for i, (x, y) in enumerate(zip(valid_x_2d, valid_y_2d)):
                    if mask[y, x] > 0:
                        mask_indices.append(i)

                if not mask_indices:
                    continue

                mask_indices = np.array(mask_indices)

                # Get color for this object
                color_idx = (obj_id - 1) % len(self.colors)
                obj_color = self.colors[color_idx]

                # Color the points in the main point cloud
                colored_colors[mask_indices] = obj_color

                # Create segmented point cloud for this object
                obj_points = valid_points[mask_indices]
                obj_colors = np.tile(obj_color, (len(obj_points), 1))

                obj_cloud = o3d.geometry.PointCloud()
                obj_cloud.points = o3d.utility.Vector3dVector(obj_points)
                obj_cloud.colors = o3d.utility.Vector3dVector(obj_colors)

                segmented_clouds[obj_id] = obj_cloud

                self.logger.info(f"Segmented object {obj_id}: {len(obj_points)} points")

            # Create final colored point cloud
            colored_cloud = o3d.geometry.PointCloud()
            colored_cloud.points = o3d.utility.Vector3dVector(colored_points)
            colored_cloud.colors = o3d.utility.Vector3dVector(colored_colors)

            self.logger.info(f"Created colored point cloud with {len(colored_points)} points")
            self.logger.info(f"Segmented {len(segmented_clouds)} objects")

            return colored_cloud, segmented_clouds

        except Exception as e:
            self.logger.error(f"Failed to segment point cloud: {e}")
            raise

    def save_point_clouds(self,
                         output_dir: Path,
                         timestamp: str,
                         original_cloud: o3d.geometry.PointCloud,
                         colored_cloud: o3d.geometry.PointCloud,
                         segmented_clouds: Dict[int, o3d.geometry.PointCloud]) -> Dict[str, str]:
        """
        Save point clouds to files

        Args:
            output_dir: Output directory
            timestamp: Timestamp string
            original_cloud: Original point cloud
            colored_cloud: Colored point cloud with segmentation
            segmented_clouds: Individual segmented point clouds

        Returns:
            Dictionary of saved file paths
        """
        try:
            # Create point clouds subdirectory
            pc_dir = output_dir / "pointclouds"
            pc_dir.mkdir(exist_ok=True)

            saved_files = {}

            # Save original point cloud
            original_file = pc_dir / f"original_{timestamp}.ply"
            o3d.io.write_point_cloud(str(original_file), original_cloud)
            saved_files['original'] = str(original_file)

            # Save colored point cloud
            colored_file = pc_dir / f"segmented_{timestamp}.ply"
            o3d.io.write_point_cloud(str(colored_file), colored_cloud)
            saved_files['segmented'] = str(colored_file)

            # Save individual object point clouds
            for obj_id, obj_cloud in segmented_clouds.items():
                obj_file = pc_dir / f"object_{obj_id}_{timestamp}.ply"
                o3d.io.write_point_cloud(str(obj_file), obj_cloud)
                saved_files[f'object_{obj_id}'] = str(obj_file)

            self.logger.info(f"Saved {len(saved_files)} point cloud files to {pc_dir}")
            return saved_files

        except Exception as e:
            self.logger.error(f"Failed to save point clouds: {e}")
            raise

    def visualize_point_clouds_non_blocking(self,
                                           original_cloud: o3d.geometry.PointCloud,
                                           colored_cloud: o3d.geometry.PointCloud,
                                           segmented_clouds: Dict[int, o3d.geometry.PointCloud]):
        """
        Non-blocking visualization of point clouds using Open3D
        Opens in a new window that can be closed independently

        Args:
            original_cloud: Original point cloud
            colored_cloud: Colored point cloud
            segmented_clouds: Individual segmented point clouds
        """
        try:
            # 使用主线程进行可视化，避免Qt线程问题
            self.logger.info("🎨 Starting 3D visualization in main thread...")

            # 选择要显示的点云
            if len(colored_cloud.points) > 0:
                display_cloud = colored_cloud
                self.logger.info("Displaying segmented point cloud")
            else:
                display_cloud = original_cloud
                self.logger.info("Displaying original point cloud")

            # 使用简单的阻塞式可视化，避免线程问题
            self.logger.info("3D Visualization controls:")
            self.logger.info("  • Rotate: Left mouse drag")
            self.logger.info("  • Zoom: Mouse wheel")
            self.logger.info("  • Pan: Right mouse drag")
            self.logger.info("  • Close window to continue")

            # 直接在主线程中运行可视化
            o3d.visualization.draw_geometries(
                [display_cloud],
                window_name="SAM2 Point Cloud Segmentation",
                width=1024,
                height=768
            )

            self.logger.info("3D visualization window closed")

        except Exception as e:
            self.logger.error(f"Failed to start visualization: {e}")

    def visualize_point_clouds(self,
                             original_cloud: o3d.geometry.PointCloud,
                             colored_cloud: o3d.geometry.PointCloud,
                             segmented_clouds: Dict[int, o3d.geometry.PointCloud]):
        """
        Interactive visualization of point clouds using Open3D (blocking)
        Used for demos and testing

        Args:
            original_cloud: Original point cloud
            colored_cloud: Colored point cloud
            segmented_clouds: Individual segmented point clouds
        """
        try:
            print("\n🎨 Point Cloud Visualization")
            print("1. Original point cloud")
            print("2. Segmented point cloud (all objects)")
            print("3. Individual objects")

            choice = input("Choose visualization (1-3): ").strip()

            if choice == "1":
                print("Showing original point cloud...")
                o3d.visualization.draw_geometries([original_cloud],
                                                window_name="Original Point Cloud")

            elif choice == "2":
                print("Showing segmented point cloud...")
                o3d.visualization.draw_geometries([colored_cloud],
                                                window_name="Segmented Point Cloud")

            elif choice == "3":
                if segmented_clouds:
                    print("Showing individual objects...")
                    geometries = list(segmented_clouds.values())
                    o3d.visualization.draw_geometries(geometries,
                                                    window_name="Individual Objects")
                else:
                    print("No segmented objects to display")

            else:
                print("Invalid choice")

        except Exception as e:
            self.logger.error(f"Failed to visualize point clouds: {e}")

    def get_point_cloud_statistics(self,
                                 original_cloud: o3d.geometry.PointCloud,
                                 segmented_clouds: Dict[int, o3d.geometry.PointCloud]) -> Dict[str, Any]:
        """
        Get statistics about point clouds

        Args:
            original_cloud: Original point cloud
            segmented_clouds: Segmented point clouds

        Returns:
            Dictionary with statistics
        """
        try:
            stats = {
                'original_points': len(original_cloud.points),
                'total_segmented_points': sum(len(cloud.points) for cloud in segmented_clouds.values()),
                'objects': {}
            }

            for obj_id, cloud in segmented_clouds.items():
                points = np.asarray(cloud.points)
                if len(points) > 0:
                    stats['objects'][obj_id] = {
                        'point_count': len(points),
                        'centroid': points.mean(axis=0).tolist(),
                        'bbox_min': points.min(axis=0).tolist(),
                        'bbox_max': points.max(axis=0).tolist(),
                        'volume': cloud.get_axis_aligned_bounding_box().volume()
                    }

            return stats

        except Exception as e:
            self.logger.error(f"Failed to get point cloud statistics: {e}")
            return {}
