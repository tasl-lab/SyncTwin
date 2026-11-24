#!/usr/bin/env python3
"""
整合实时分割、物体识别、姿态估计和仿真环境发送的管道

功能：
1. 实时分割出物体部分点云，给每个物体标上ID
2. 设置相机外姿，获取部分点云在世界坐标系的pose
3. 根据ID和部分点云，从object_database.json找到完整点云和vhacd路径
4. 使用姿态估计算法获取物体vhacd在世界坐标系的pose
5. 发送物体vhacd和pose到仿真环境

Reference modules live under ``synctwin.online`` and the object registry under
``synctwin.memory_bank``.
"""

import sys
import os
import json
import time

# OpenCV in the SyncTwin environment is built with Qt5 (not GTK).  These
# variables must be set before importing cv2, otherwise they have no effect.
os.environ.setdefault('QT_LOGGING_RULES', '*.debug=false;qt.qpa.*=false')
os.environ.setdefault('QT_THREAD_POOL_MAX_THREAD_COUNT', '1')

import numpy as np
import open3d as o3d
import trimesh as tm
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import argparse
import logging
from datetime import datetime
import cv2
import copy

from synctwin.paths import (
    MEMORY_BANK_ROOT,
    ONLINE_ROOT,
    OUTPUTS_ROOT,
    REPOSITORY_ROOT,
    WEIGHTS_ROOT,
)

module_dir = Path(__file__).resolve().parent
current_dir = ONLINE_ROOT
project_root = REPOSITORY_ROOT
sam2_weights_root = WEIGHTS_ROOT / "sam2"

# 导入相关模块
try:
    from synctwin.online.realtime_segmentation.core.realsense_interface import RealSenseInterface
    from synctwin.online.realtime_segmentation.core.sam2_camera_wrapper import SAM2CameraWrapper
    from synctwin.online.realtime_segmentation.core.pointcloud_processor import PointCloudProcessor

    # 配置OpenCV以避免Qt线程问题
    import cv2
    # 设置OpenCV使用单线程模式
    cv2.setNumThreads(1)

except ImportError as e:
    print(f"❌ 模块导入失败: {e}")
    print("请确保所有必要的模块都在正确的路径下")
    sys.exit(1)


class _UseCpuIcp(Exception):
    """Internal control flow for modes not implemented by the Cupoch wrapper."""


class IntegratedRealtimePipelineGPU:
    """
    整合实时分割、物体识别、姿态估计和仿真环境发送的管道
    """

    def __init__(self,
                 camera_width: int = 640,
                 camera_height: int = 480,
                 camera_fps: int = 30,
                 sam2_model: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                 sam2_checkpoint: str = "weights/sam2/sam2.1_hiera_large.pt",
                 object_database_path: str = str(
                     MEMORY_BANK_ROOT / "object_database.json"
                 ),
                 simulation_host: str = "localhost",
                 simulation_port: int = 8888,
                 cpu_icp_voxel_size_mm: float = 3.0,
                 cpu_icp_iterations: Tuple[int, int, int] = (10, 7, 5),
                 cpu_icp_max_partial_points: int = 15000,
                 cpu_icp_mode: str = "colored",
                 icp_backend: str = "cpu",
                 database_object_id: Optional[int] = 1,
                 object_id_map: Optional[Dict[int, int]] = None):
        """
        初始化整合管道

        Args:
            camera_width: 相机宽度
            camera_height: 相机高度
            camera_fps: 相机帧率
            sam2_model: SAM2模型配置路径
            sam2_checkpoint: SAM2检查点路径
            object_database_path: 物体数据库路径
            simulation_host: 仿真服务器主机
            simulation_port: 仿真服务器端口
        """
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps

        # 设置路径
        self.sam2_model = sam2_model
        self.sam2_checkpoint = str(self._resolve_project_path(
            sam2_checkpoint,
            extra_bases=(sam2_weights_root,),
        ))
        self.object_database_path = str(self._resolve_project_path(
            object_database_path,
            extra_bases=(current_dir,),
        ))
        self.database_object_id = database_object_id
        self.object_id_map = {
            int(tracking_id): int(database_id)
            for tracking_id, database_id in (object_id_map or {}).items()
        }
        if any(tracking_id <= 0 or database_id <= 0
               for tracking_id, database_id in self.object_id_map.items()):
            raise ValueError("object_id_map IDs must be positive integers")
        self._logged_database_matches = set()

        # 仿真客户端配置
        self.simulation_host = simulation_host
        self.simulation_port = simulation_port

        # 相机外姿（相对于世界坐标系）
        # 这里设置一个默认的相机外姿，可以根据实际情况调整
        self.camera_extrinsics = np.array([
            [1.0, 0.0, 0.0, 0.0],  # 相机位置在世界坐标系原点
            [0.0, 1.0, 0.0, 0.0],  # 无旋转
            [0.0, 0.0, 1.0, 0.5],  # Z轴向上偏移0.5米
            [0.0, 0.0, 0.0, 1.0]
        ])

        # 初始化组件
        self.camera = None
        self.sam2_wrapper = None
        self.pointcloud_processor = None

        # 应用状态
        self.is_running = False
        self.current_frame = None
        self.current_depth = None
        self.current_masks = {}
        self.object_counter = 0  # 物体ID计数器

        # 物体数据库
        self.object_database = {}

        # 输出目录（不再创建固定目录，每次按Enter时动态创建）
        # self.output_dir 仅用作后备，实际使用时会传入 save_dir
        self.output_dir = OUTPUTS_ROOT / "online"

        # 缓存完整模型点云（GPU版本优化）
        # 现在缓存的是downsampled版本，以节省GPU内存
        self.model_pcd_cache = {}  # {(model_path, target_voxel): Cupoch point cloud}
        self.cpu_model_pcd_cache = {}  # {(model_path, target_voxel): Open3D point cloud}
        self.model_sampling_info_cache = {}
        self.cpu_model_sampling_info_cache = {}
        self.gpu_icp_available = None
        self.downsampled_voxel_size = 1.0  # 1mm体素下采样（毫米单位）
        if cpu_icp_voxel_size_mm <= 0:
            raise ValueError("cpu_icp_voxel_size_mm must be positive")
        if len(cpu_icp_iterations) != 3 or any(value <= 0 for value in cpu_icp_iterations):
            raise ValueError("cpu_icp_iterations must contain three positive values")
        if cpu_icp_max_partial_points < 1000:
            raise ValueError("cpu_icp_max_partial_points must be at least 1000")
        if cpu_icp_mode not in ('colored', 'geometry'):
            raise ValueError("cpu_icp_mode must be 'colored' or 'geometry'")
        if icp_backend not in ('auto', 'gpu', 'cpu'):
            raise ValueError("icp_backend must be 'auto', 'gpu', or 'cpu'")
        if icp_backend == 'gpu' and cpu_icp_mode != 'colored':
            raise ValueError("GPU backend currently supports only colored ICP")
        self.cpu_icp_voxel_size_mm = float(cpu_icp_voxel_size_mm)
        self.cpu_icp_iterations = tuple(int(value) for value in cpu_icp_iterations)
        self.cpu_icp_max_partial_points = int(cpu_icp_max_partial_points)
        self.cpu_icp_mode = cpu_icp_mode
        self.icp_backend = icp_backend
        self.cpu_icp_distances_mm = (60.0, 30.0, 15.0)
        self.icp_previous_transform = {}
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 点云保存开关（默认禁用，由子类或外部设置）
        self.save_pointcloud = True

        # 新物体vhacd生成和管理
        self.new_object_frames = {}  # {obj_id: [frame1_data, frame2_data, frame3_data]}
        self.new_object_vhacd_paths = {}  # {obj_id: [path1, path2, path3]} - 循环覆盖的3个文件
        self.max_frames_per_object = 3  # 每个新物体保留3帧数据
        self.max_vhacd_files_per_object = 3  # 每个新物体保留3个多凸包文件
        self.new_object_ids = set()  # 跟踪哪些是新添加的物体

        # 调试信息控制（默认False，由子类设置）
        self.verbose = False

        # 设置日志
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # 初始化所有组件
        try:
            self._initialize_components()
        except Exception:
            # Camera initialization may have succeeded before SAM2 (or another
            # component) failed.  Do not leave the RealSense device locked.
            self.cleanup()
            raise

    def reset_object_pose_state(self, obj_id: int):
        """Drop cached ICP initial poses for one SAM2 tracking ID."""
        obj_id = int(obj_id)
        stale_keys = [key for key in self.icp_previous_transform if key[0] == obj_id]
        for key in stale_keys:
            self.icp_previous_transform.pop(key, None)
        return len(stale_keys)

    @staticmethod
    def _resolve_project_path(path_value, extra_bases=()) -> Path:
        """Resolve paths independently of the shell's current directory."""
        path = Path(path_value).expanduser()
        if path.is_absolute():
            return path.resolve()

        candidates = [Path.cwd() / path]
        candidates.extend(Path(base) / path for base in extra_bases)
        candidates.extend((project_root / path, current_dir / path))
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        # Return a deterministic path so any later error is actionable.
        return (project_root / path).resolve()

    def _resolve_database_asset(self, path_value: str) -> Path:
        """Resolve an asset path stored in object_database.json."""
        raw_path = Path(path_value).expanduser()
        database_dir = Path(self.object_database_path).resolve().parent

        candidates = []
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.extend((database_dir / raw_path, project_root / raw_path))

        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0].resolve() if candidates else raw_path.resolve()

    def _initialize_components(self):
        """初始化所有组件"""
        self._load_object_database()
        self._initialize_camera()
        self._initialize_sam2()
        self._initialize_pointcloud_processor()

    def _load_object_database(self):
        """加载物体数据库"""
        try:
            with open(self.object_database_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                objects = {}
                for source_object in data['objects']:
                    obj = source_object.copy()
                    for path_key in ('pointcloud_path', 'vhacd_path', 'downsampled_path', 'stl_path'):
                        if obj.get(path_key):
                            obj[path_key] = str(self._resolve_database_asset(obj[path_key]))
                    objects[obj['id']] = obj
                self.object_database = objects
            self.logger.info(f"✅ 加载物体数据库: {len(self.object_database)} 个物体")
        except Exception as e:
            self.logger.error(f"❌ 加载物体数据库失败: {e}")
            self.object_database = {}

    def _initialize_camera(self):
        """初始化RealSense相机"""
        try:
            self.camera = RealSenseInterface(
                width=self.camera_width,
                height=self.camera_height,
                fps=self.camera_fps
            )

            if self.camera.start_streaming():
                self.logger.info("✅ RealSense相机初始化成功")
            else:
                raise RuntimeError("相机流启动失败")

        except Exception as e:
            self.logger.error(f"❌ 相机初始化失败: {e}")
            raise

    def _initialize_sam2(self):
        """初始化SAM2包装器"""
        try:
            self.sam2_wrapper = SAM2CameraWrapper(
                model_cfg=self.sam2_model,
                checkpoint=self.sam2_checkpoint
            )
            self.logger.info("✅ SAM2包装器初始化成功")

        except Exception as e:
            self.logger.error(f"❌ SAM2初始化失败: {e}")
            raise

    def _initialize_pointcloud_processor(self):
        """初始化点云处理器"""
        try:
            self.pointcloud_processor = PointCloudProcessor()
            self.logger.info("✅ 点云处理器初始化成功")
        except Exception as e:
            self.logger.error(f"❌ 点云处理器初始化失败: {e}")
            raise



    def set_camera_extrinsics(self, extrinsics: np.ndarray):
        """
        设置相机外姿

        Args:
            extrinsics: 4x4变换矩阵，表示相机相对于世界坐标系的姿态
        """
        self.camera_extrinsics = extrinsics.copy()
        self.logger.info("✅ 相机外姿已更新")

    def transform_pointcloud_to_world(self, pointcloud: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        """
        将点云从相机坐标系转换到世界坐标系

        Args:
            pointcloud: 相机坐标系下的点云

        Returns:
            世界坐标系下的点云
        """
        world_pointcloud = copy.deepcopy(pointcloud)
        world_pointcloud.transform(self.camera_extrinsics)
        return world_pointcloud

    def add_new_object_frame(self, obj_id: int, color_image: np.ndarray, depth_image: np.ndarray,
                           mask: np.ndarray, camera_intrinsics: Dict):
        """
        为新物体添加一帧数据，用于生成vhacd

        Args:
            obj_id: 物体ID
            color_image: RGB图像
            depth_image: 深度图像
            mask: 物体mask
            camera_intrinsics: 相机内参
        """
        try:
            # 创建该帧的点云
            full_pointcloud = self.pointcloud_processor.create_point_cloud_from_rgbd(
                color_image, depth_image, camera_intrinsics, depth_scale=1.0
            )

            # 转换相机内参为Open3D格式
            camera_intrinsics_o3d = o3d.camera.PinholeCameraIntrinsic(
                width=camera_intrinsics.get('width', 640),
                height=camera_intrinsics.get('height', 480),
                fx=camera_intrinsics.get('fx', 387.0),
                fy=camera_intrinsics.get('fy', 387.0),
                cx=camera_intrinsics.get('ppx', 320.0),
                cy=camera_intrinsics.get('ppy', 240.0)
            )

            # 分割出该物体的点云
            segmented_cloud = self.pointcloud_processor.segment_point_cloud_with_single_mask(
                full_pointcloud, mask, color_image, depth_image, camera_intrinsics_o3d, depth_scale=1.0
            )

            if segmented_cloud and len(segmented_cloud.points) > 100:
                # 存储帧数据
                frame_data = {
                    'pointcloud': segmented_cloud,
                    'timestamp': time.time()
                }

                # 初始化或更新物体的帧列表
                if obj_id not in self.new_object_frames:
                    self.new_object_frames[obj_id] = []

                # 添加新帧，保持最多3帧（循环覆盖）
                if len(self.new_object_frames[obj_id]) >= self.max_frames_per_object:
                    self.new_object_frames[obj_id].pop(0)  # 移除最老的帧

                self.new_object_frames[obj_id].append(frame_data)

                current_frame_count = len(self.new_object_frames[obj_id])
                self.logger.info(f"🆕 为新物体 {obj_id} 添加第 {current_frame_count} 帧数据")
                print(f"📊 新物体 {obj_id} 当前帧数: {current_frame_count}/{self.max_frames_per_object}")

                # 从第二帧开始生成多凸包（第一帧不生成）
                if current_frame_count >= 2:
                    print(f"🔧 新物体 {obj_id} 第 {current_frame_count} 帧，开始生成多凸包...")
                    self._generate_multiconvex_for_new_object(obj_id, current_frame_count)
                elif current_frame_count == 1:
                    print(f"⏭️ 新物体 {obj_id} 第1帧，跳过多凸包生成")

        except Exception as e:
            self.logger.error(f"❌ 为新物体 {obj_id} 添加帧数据失败: {e}")

    def _generate_multiconvex_for_new_object(self, obj_id: int, frame_count: int):
        """
        为新物体生成多凸包文件（每个物体只维护一个STL文件，每帧更新）

        Args:
            obj_id: 物体ID
            frame_count: 当前帧数
        """
        try:
            if obj_id not in self.new_object_frames or len(self.new_object_frames[obj_id]) < 2:
                return

            # 获取当前帧的点云数据
            current_frame = self.new_object_frames[obj_id][-1]  # 最新的帧
            current_pcd = current_frame['pointcloud']

            # 转换点云为numpy数组
            points = np.asarray(current_pcd.points)

            if len(points) < 10:  # 点太少，跳过
                print(f"⚠️ 新物体 {obj_id} 第 {frame_count} 帧点数太少 ({len(points)})，跳过多凸包生成")
                return

            # 【修改】每个新物体只维护一个STL文件
            # 生成固定的文件名（不再循环覆盖）
            stl_path = self.output_dir / f"new_object_multiconvex_{obj_id}.stl"

            if self.verbose:
                print(f"🔧 从 {len(points)} 个点生成多凸包STL...")

            # 生成多凸包
            convex_hulls = self._generate_multiple_convex_hulls(points, max_hulls=8)

            if convex_hulls is None or len(convex_hulls) == 0:
                print(f"❌ 新物体 {obj_id} 多凸包生成失败")
                return

            # 合并多个凸包为单个STL文件
            import trimesh as tm

            if len(convex_hulls) == 1:
                combined_mesh = convex_hulls[0]
            else:
                combined_mesh = tm.util.concatenate(convex_hulls)

            # 删除旧文件（如果存在）
            if stl_path.exists():
                stl_path.unlink()
                if self.verbose:
                    print(f"🗑️ 更新文件: {stl_path.name}")

            # 导出为STL格式
            combined_mesh.export(str(stl_path))

            # 【修改】更新路径记录（只存储一个路径）
            self.new_object_vhacd_paths[obj_id] = str(stl_path)

            # 计算统计信息
            total_volume = sum(hull.volume for hull in convex_hulls)
            total_vertices = sum(len(hull.vertices) for hull in convex_hulls)
            total_faces = sum(len(hull.faces) for hull in convex_hulls)

            if self.verbose:
                print(f"✅ STL多凸包生成成功: {stl_path.name}")
                print(f"   帧数: {frame_count}")
                print(f"   凸包数量: {len(convex_hulls)}")
                print(f"   总顶点数: {total_vertices}")
                print(f"   总面数: {total_faces}")
                print(f"   总体积: {total_volume:.2f}")
                print(f"   文件大小: {stl_path.stat().st_size} 字节")
            else:
                print(f"✅ 新物体 {obj_id} STL更新: {stl_path.name} (帧#{frame_count}, {len(convex_hulls)}个凸包, {len(points)}点)")

        except Exception as e:
            print(f"❌ 新物体 {obj_id} 多凸包生成失败: {e}")
            import traceback
            traceback.print_exc()

    def _generate_vhacd_for_new_object(self, obj_id: int):
        """
        为新物体生成vhacd文件

        Args:
            obj_id: 物体ID
        """
        try:
            if obj_id not in self.new_object_frames or len(self.new_object_frames[obj_id]) < 3:
                return

            # 合并3帧点云
            combined_points = []
            combined_colors = []

            for frame_data in self.new_object_frames[obj_id]:
                pcd = frame_data['pointcloud']
                combined_points.extend(np.asarray(pcd.points))
                if pcd.has_colors():
                    combined_colors.extend(np.asarray(pcd.colors))

            # 创建合并的点云
            combined_pcd = o3d.geometry.PointCloud()
            combined_pcd.points = o3d.utility.Vector3dVector(combined_points)
            if combined_colors:
                combined_pcd.colors = o3d.utility.Vector3dVector(combined_colors)

            # 去重和清理
            combined_pcd = combined_pcd.voxel_down_sample(voxel_size=1.0)  # 1mm体素下采样
            combined_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

            # 保存点云
            timestamp = int(time.time() * 1000)
            pcd_path = self.output_dir / f"new_object_{obj_id}_{timestamp}.ply"
            print(f"💾 保存新物体 {obj_id} 点云到: {pcd_path}")
            success = o3d.io.write_point_cloud(str(pcd_path), combined_pcd)
            if success:
                print(f"✅ 点云保存成功: {pcd_path}")
            else:
                print(f"❌ 点云保存失败: {pcd_path}")

            # 生成STL格式的多凸包文件
            vhacd_path = self._generate_vhacd_stl_from_pointcloud(combined_pcd, obj_id, timestamp)

            if vhacd_path:
                self.new_object_vhacd_paths[obj_id] = vhacd_path
                self.logger.info(f"✅ 为新物体 {obj_id} 生成STL多凸包: {vhacd_path}")
                print(f"📁 新物体 {obj_id} STL文件已保存: {vhacd_path}")
            else:
                self.logger.warning(f"⚠️ 为新物体 {obj_id} 生成STL多凸包失败")

        except Exception as e:
            self.logger.error(f"❌ 为新物体 {obj_id} 生成vhacd失败: {e}")

    def _generate_vhacd_stl_from_pointcloud(self, pointcloud: o3d.geometry.PointCloud,
                                          obj_id: int, timestamp: int) -> Optional[str]:
        """
        从点云生成STL格式的多凸包文件（专门用于新物体）

        Args:
            pointcloud: 输入点云
            obj_id: 物体ID
            timestamp: 时间戳

        Returns:
            STL文件路径，失败时返回None
        """
        try:
            # 使用简化的方法生成STL文件
            import trimesh as tm
            from scipy.spatial import ConvexHull

            # 转换点云为numpy数组
            points = np.asarray(pointcloud.points)
            colors = np.asarray(pointcloud.colors) if pointcloud.has_colors() else None

            print(f"🔧 从 {len(points)} 个点生成多凸包STL...")

            # 生成多凸包的策略
            convex_hulls = self._generate_multiple_convex_hulls(points, max_hulls=8)

            if convex_hulls is None or len(convex_hulls) == 0:
                print("❌ 多凸包生成失败")
                return None

            print(f"✅ 多凸包生成完成: {len(convex_hulls)} 个凸包")

            # 保存STL格式的多凸包结果
            stl_path = self.output_dir / f"new_object_multiconvex_{obj_id}_{timestamp}.stl"

            # 合并多个凸包为单个STL文件
            try:
                if len(convex_hulls) == 1:
                    combined_mesh = convex_hulls[0]
                else:
                    # 合并多个凸包
                    combined_mesh = tm.util.concatenate(convex_hulls)

                # 导出为STL格式
                combined_mesh.export(str(stl_path))

                # 计算总体积
                total_volume = sum(hull.volume for hull in convex_hulls)
                total_vertices = sum(len(hull.vertices) for hull in convex_hulls)
                total_faces = sum(len(hull.faces) for hull in convex_hulls)

                print(f"✅ STL多凸包生成成功: {stl_path}")
                print(f"   凸包数量: {len(convex_hulls)}")
                print(f"   总顶点数: {total_vertices}")
                print(f"   总面数: {total_faces}")
                print(f"   总体积: {total_volume:.2f}")
                print(f"   文件大小: {stl_path.stat().st_size} 字节")

                return str(stl_path)

            except Exception as export_error:
                print(f"❌ STL导出失败: {export_error}")
                return None

        except Exception as e:
            print(f"❌ STL多凸包生成失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _generate_multiple_convex_hulls(self, points: np.ndarray, max_hulls: int = 8) -> List:
        """
        生成多个凸包来近似复杂形状

        Args:
            points: 输入点云
            max_hulls: 最大凸包数量

        Returns:
            凸包列表
        """
        import trimesh as tm
        from sklearn.cluster import KMeans

        try:
            # 方法1：使用K-means聚类分割点云，然后为每个簇生成凸包
            print(f"🔧 使用K-means聚类生成最多 {max_hulls} 个凸包...")

            # 确定聚类数量（基于点云复杂度）
            n_points = len(points)
            if n_points < 100:
                n_clusters = 2
            elif n_points < 500:
                n_clusters = min(3, max_hulls)
            elif n_points < 2000:
                n_clusters = min(5, max_hulls)
            else:
                n_clusters = min(max_hulls, 8)

            print(f"📊 点云有 {n_points} 个点，使用 {n_clusters} 个聚类")

            # K-means聚类
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(points)

            convex_hulls = []

            for i in range(n_clusters):
                cluster_points = points[labels == i]

                if len(cluster_points) < 4:  # 至少需要4个点形成四面体
                    print(f"⚠️ 簇 {i} 只有 {len(cluster_points)} 个点，跳过")
                    continue

                try:
                    # 为每个簇生成凸包
                    cluster_hull = tm.PointCloud(vertices=cluster_points).convex_hull

                    # 检查凸包是否有效
                    if len(cluster_hull.vertices) >= 4 and len(cluster_hull.faces) >= 4:
                        convex_hulls.append(cluster_hull)
                        print(f"✅ 簇 {i}: {len(cluster_points)} 点 → {len(cluster_hull.vertices)} 顶点, {len(cluster_hull.faces)} 面")
                    else:
                        print(f"⚠️ 簇 {i} 生成的凸包无效，跳过")

                except Exception as e:
                    print(f"⚠️ 簇 {i} 凸包生成失败: {e}")
                    continue

            if len(convex_hulls) == 0:
                print("⚠️ K-means方法失败，尝试备选方案...")
                return self._generate_fallback_convex_hulls(points, max_hulls)

            print(f"✅ K-means方法成功生成 {len(convex_hulls)} 个凸包")
            return convex_hulls

        except Exception as e:
            print(f"❌ K-means多凸包生成失败: {e}")
            return self._generate_fallback_convex_hulls(points, max_hulls)

    def _generate_fallback_convex_hulls(self, points: np.ndarray, max_hulls: int) -> List:
        """
        备选的多凸包生成方法
        """
        import trimesh as tm

        try:
            print("🔄 使用备选方法：空间分割")

            # 方法：按空间坐标分割
            convex_hulls = []

            # 计算点云的边界框
            min_coords = np.min(points, axis=0)
            max_coords = np.max(points, axis=0)

            # 根据最大变化维度进行分割
            ranges = max_coords - min_coords
            split_dim = np.argmax(ranges)  # 选择变化最大的维度

            # 将点云沿该维度分成几部分
            n_splits = min(max_hulls, 4)  # 最多分成4部分
            split_values = np.linspace(min_coords[split_dim], max_coords[split_dim], n_splits + 1)

            for i in range(n_splits):
                # 选择在该范围内的点
                mask = (points[:, split_dim] >= split_values[i]) & (points[:, split_dim] <= split_values[i + 1])
                segment_points = points[mask]

                if len(segment_points) < 4:
                    continue

                try:
                    segment_hull = tm.PointCloud(vertices=segment_points).convex_hull
                    if len(segment_hull.vertices) >= 4:
                        convex_hulls.append(segment_hull)
                        print(f"✅ 分段 {i}: {len(segment_points)} 点 → 凸包")
                except:
                    continue

            if len(convex_hulls) == 0:
                # 最后的备选方案：单个凸包
                print("🔄 所有方法失败，生成单个凸包")
                single_hull = tm.PointCloud(vertices=points).convex_hull
                return [single_hull]

            print(f"✅ 空间分割方法生成 {len(convex_hulls)} 个凸包")
            return convex_hulls

        except Exception as e:
            print(f"❌ 备选方法也失败: {e}")
            # 最终备选：单个凸包
            try:
                single_hull = tm.PointCloud(vertices=points).convex_hull
                return [single_hull]
            except:
                return None

    def _generate_vhacd_from_pointcloud(self, pointcloud: o3d.geometry.PointCloud,
                                      obj_id: int, timestamp: int) -> Optional[str]:
        """
        从点云生成vhacd文件

        Args:
            pointcloud: 输入点云
            obj_id: 物体ID
            timestamp: 时间戳

        Returns:
            生成的vhacd文件路径，失败返回None
        """
        try:
            # 生成mesh（使用泊松重建）
            # 注意：GPU版本的Open3D可能没有泊松重建，使用CPU版本
            import open3d as o3d_cpu

            # 转换为CPU版本的点云
            cpu_pcd = o3d_cpu.geometry.PointCloud()
            cpu_pcd.points = o3d_cpu.utility.Vector3dVector(np.asarray(pointcloud.points))
            if pointcloud.has_colors():
                cpu_pcd.colors = o3d_cpu.utility.Vector3dVector(np.asarray(pointcloud.colors))

            # 使用CPU版本进行泊松重建
            mesh, _ = cpu_pcd.create_mesh_poisson(depth=9)
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_triangles()
            mesh.remove_duplicated_vertices()
            mesh.remove_non_manifold_edges()

            # 保存mesh
            mesh_path = self.output_dir / f"new_object_mesh_{obj_id}_{timestamp}.obj"
            o3d.io.write_triangle_mesh(str(mesh_path), mesh)

            # 使用trimesh进行vhacd分解
            import trimesh as tm

            # 加载mesh
            tm_mesh = tm.load(str(mesh_path))

            # 执行vhacd分解
            # trimesh 4.x forwards the official V-HACD keyword names to
            # vhacdx.  ``maxhulls`` was accepted by older wrappers but is not
            # a vhacdx parameter.
            convex_hulls = tm_mesh.convex_decomposition(maxConvexHulls=32)

            # 保存vhacd结果
            vhacd_path = self.output_dir / f"new_object_vhacd_{obj_id}_{timestamp}.obj"

            if isinstance(convex_hulls, list):
                # 多个凸包
                combined_mesh = tm.util.concatenate(convex_hulls)
            else:
                # 单个凸包
                combined_mesh = convex_hulls

            combined_mesh.export(str(vhacd_path))

            return str(vhacd_path)

        except Exception as e:
            self.logger.error(f"❌ 从点云生成vhacd失败: {e}")
            return None

    def capture_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        """
        捕获一帧数据

        Returns:
            (color_image, depth_image, camera_intrinsics)
        """
        try:
            if not self.camera:
                return None, None, None

            frames = self.camera.get_frames()
            if frames is None:
                return None, None, None

            # 检查是否所有帧都为None
            if all(frame is None for frame in frames):
                return None, None, None

            color_image, depth_image, aligned_depth_image = frames
            # 使用对齐的深度图像，如果可用的话
            if aligned_depth_image is not None and hasattr(aligned_depth_image, 'shape'):
                depth_image = aligned_depth_image

            camera_info = self.camera.get_camera_info()
            intrinsics = dict(camera_info.get('color_intrinsics', {}))
            intrinsics.setdefault('width', camera_info.get('width', self.camera_width))
            intrinsics.setdefault('height', camera_info.get('height', self.camera_height))

            self.current_frame = color_image
            self.current_depth = depth_image

            return color_image, depth_image, intrinsics

        except Exception as e:
            self.logger.error(f"❌ 捕获帧失败: {e}")
            return None, None, None

    def segment_objects(self, color_image: np.ndarray) -> Dict[int, np.ndarray]:
        """
        分割图像中的物体

        Args:
            color_image: RGB图像

        Returns:
            物体ID到mask的字典
        """
        try:
            if not self.sam2_wrapper:
                return {}

            # 这里需要实现自动分割逻辑
            # 由于原始代码需要手动点击，我们可以实现一个自动检测的版本
            # 或者提供一个简化的接口

            # 暂时返回空字典，实际使用时需要根据具体需求实现
            return {}

        except Exception as e:
            self.logger.error(f"❌ 物体分割失败: {e}")
            return {}

    def add_object_with_click(self, x: int, y: int, label: int = 1) -> Optional[int]:
        """
        通过点击添加物体

        Args:
            x: 点击的x坐标
            y: 点击的y坐标
            label: 标签（1为前景，0为背景）

        Returns:
            物体ID，如果失败返回None
        """
        try:
            if self.current_frame is None or not self.sam2_wrapper:
                return None

            # 增加物体计数器
            self.object_counter += 1
            obj_id = self.object_counter

            # 添加物体
            mask_id, mask = self.sam2_wrapper.add_object(
                frame=self.current_frame,
                points=[(x, y)],
                labels=[label]
            )

            if mask is not None:
                self.current_masks[obj_id] = mask
                self.logger.info(f"✅ 添加物体 {obj_id} (SAM2 ID: {mask_id})")
                return obj_id
            else:
                self.logger.warning(f"⚠️ 物体 {obj_id} 已排队等待处理")
                return obj_id

        except Exception as e:
            self.logger.error(f"❌ 添加物体失败: {e}")
            return None

    def process_segmented_objects(self,
                                color_image: np.ndarray,
                                depth_image: np.ndarray,
                                camera_intrinsics: Dict) -> Dict[int, Dict]:
        """
        处理分割的物体，生成点云并进行姿态估计

        Args:
            color_image: RGB图像
            depth_image: 深度图像
            camera_intrinsics: 相机内参

        Returns:
            物体信息字典，包含点云、姿态等信息
        """
        try:
            if not self.current_masks:
                return {}

            # 创建完整点云（保持毫米单位）
            full_pointcloud = self.pointcloud_processor.create_point_cloud_from_rgbd(
                color_image, depth_image, camera_intrinsics, depth_scale=1.0
            )

            # 分割点云
            colored_cloud, segmented_clouds = self.pointcloud_processor.segment_point_cloud_with_masks(
                full_pointcloud, self.current_masks, color_image, depth_image, camera_intrinsics
            )

            object_info = {}

            for obj_id, obj_cloud in segmented_clouds.items():
                if len(obj_cloud.points) < 100:  # 过滤太小的点云
                    continue

                # 转换到世界坐标系
                world_cloud = self.transform_pointcloud_to_world(obj_cloud)

                # 保存部分点云
                partial_cloud_path = self.output_dir / f"object_{obj_id}_partial.ply"
                o3d.io.write_point_cloud(str(partial_cloud_path), world_cloud)

                # 尝试匹配数据库中的物体
                matched_object = self._match_object_in_database(world_cloud, obj_id)

                if matched_object:
                    # 进行姿态估计
                    pose_info = self._estimate_object_pose(world_cloud, matched_object, obj_id)

                    object_info[obj_id] = {
                        'partial_cloud': world_cloud,
                        'partial_cloud_path': str(partial_cloud_path),
                        'matched_object': matched_object,
                        'pose_info': pose_info
                    }

                    self.logger.info(f"✅ 处理物体 {obj_id}: 匹配到 {matched_object['name']}")
                else:
                    self.logger.warning(f"⚠️ 物体 {obj_id}: 未找到匹配的数据库物体")

            return object_info

        except Exception as e:
            self.logger.error(f"❌ 处理分割物体失败: {e}")
            return {}

    def _process_and_save_objects(self, color_image: np.ndarray, depth_image: np.ndarray,
                                 intrinsics: Dict, confirmed_objects: List[int], save_dir: str) -> Dict[int, Dict]:
        """
        处理并保存所有确认的物体
        """
        try:
            # 创建保存目录
            os.makedirs(save_dir, exist_ok=True)

            # 获取相机内参
            camera_intrinsics = o3d.camera.PinholeCameraIntrinsic(
                width=intrinsics.get('width', 640),
                height=intrinsics.get('height', 480),
                fx=intrinsics.get('fx', 387.0),
                fy=intrinsics.get('fy', 387.0),
                cx=intrinsics.get('ppx', 320.0),
                cy=intrinsics.get('ppy', 240.0)
            )

            # 生成完整点云（保持毫米单位）
            full_pointcloud = self.pointcloud_processor.create_point_cloud_from_rgbd(
                color_image, depth_image, intrinsics, depth_scale=1.0
            )

            # 应用相机外姿变换
            full_pointcloud.transform(self.camera_extrinsics)

            # 保存完整点云
            full_cloud_path = os.path.join(save_dir, "full_pointcloud.ply")
            o3d.io.write_point_cloud(full_cloud_path, full_pointcloud)
            print(f"💾 保存完整点云: {full_cloud_path}")

            # 处理每个物体
            object_info = {}

            for obj_id in confirmed_objects:
                if obj_id not in self.current_masks:
                    print(f"⚠️ 物体 {obj_id} 没有有效的mask")
                    continue

                mask = self.current_masks[obj_id]
                if mask is None or not np.any(mask > 0):
                    print(f"⚠️ 物体 {obj_id} mask为空")
                    continue

                # 保存mask
                mask_path = os.path.join(save_dir, f"object_{obj_id}_mask.png")
                cv2.imwrite(mask_path, (mask * 255).astype(np.uint8))
                print(f"💾 保存物体 {obj_id} mask: {mask_path}")

                # 分割点云 - 保持毫米单位
                segmented_cloud = self.pointcloud_processor.segment_point_cloud_with_single_mask(
                    full_pointcloud, mask, color_image, depth_image, camera_intrinsics, depth_scale=1.0
                )

                if segmented_cloud and len(segmented_cloud.points) > 0:
                    # 保存分割后的点云
                    segmented_path = os.path.join(save_dir, f"object_{obj_id}_segmented.ply")
                    o3d.io.write_point_cloud(segmented_path, segmented_cloud)
                    print(f"💾 保存物体 {obj_id} 分割点云: {segmented_path}")

                    # 在数据库中匹配物体
                    matched_object = self._match_object_in_database(segmented_cloud, obj_id)

                    if matched_object:
                        # 估计姿态（传入save_dir以便每次保存到不同目录）
                        pose_info = self._estimate_object_pose(segmented_cloud, matched_object, obj_id, save_dir=save_dir)
                    else:
                        # 如果没有匹配到物体，创建默认姿态信息
                        pose_info = {
                            'object_id': obj_id,
                            'matched_object': None,
                            'pose': {
                                'position': [0.0, 0.0, 0.0],
                                'orientation': [0.0, 0.0, 0.0, 1.0]
                            },
                            'confidence': 0.0,
                            'fitness': 0.0,
                            'quality': 'no_match'
                        }

                    # 保存姿态信息
                    pose_path = os.path.join(save_dir, f"object_{obj_id}_pose.json")
                    with open(pose_path, 'w') as f:
                        json.dump(pose_info, f, indent=2)
                    print(f"💾 保存物体 {obj_id} 姿态: {pose_path}")

                    # 只有成功的姿态估计才添加到object_info
                    if pose_info and pose_info.get('pose'):
                        object_info[obj_id] = pose_info
                else:
                    print(f"⚠️ 物体 {obj_id} 分割点云为空")

            # 创建带分割标记的完整点云
            if object_info:
                labeled_cloud = self._create_labeled_pointcloud(full_pointcloud, confirmed_objects)
                labeled_path = os.path.join(save_dir, "labeled_pointcloud.ply")
                o3d.io.write_point_cloud(labeled_path, labeled_cloud)
                print(f"💾 保存标记点云: {labeled_path}")

            return object_info

        except Exception as e:
            print(f"❌ 处理和保存物体失败: {e}")
            return {}

    def _create_labeled_pointcloud(self, full_pointcloud: o3d.geometry.PointCloud,
                                  object_ids: List[int]) -> o3d.geometry.PointCloud:
        """
        创建带分割标记的完整点云
        """
        try:
            labeled_cloud = o3d.geometry.PointCloud()
            labeled_cloud.points = full_pointcloud.points

            # 创建颜色数组，默认为灰色
            colors = np.array([[0.5, 0.5, 0.5]] * len(full_pointcloud.points))

            # 为每个物体分配不同颜色
            object_colors = [
                [1.0, 0.0, 0.0],  # 红色
                [0.0, 1.0, 0.0],  # 绿色
                [0.0, 0.0, 1.0],  # 蓝色
                [1.0, 1.0, 0.0],  # 黄色
                [1.0, 0.0, 1.0],  # 紫色
                [0.0, 1.0, 1.0],  # 青色
            ]

            for i, obj_id in enumerate(object_ids):
                if obj_id in self.current_masks:
                    color = object_colors[i % len(object_colors)]
                    # 这里可以根据mask给点云着色，但需要更复杂的映射
                    # 暂时使用简单的颜色标记

            labeled_cloud.colors = o3d.utility.Vector3dVector(colors)
            return labeled_cloud

        except Exception as e:
            print(f"❌ 创建标记点云失败: {e}")
            return full_pointcloud

    def _match_object_in_database(
        self,
        partial_cloud: o3d.geometry.PointCloud,
        tracking_object_id: Optional[int] = None,
    ) -> Optional[Dict]:
        """
        在数据库中匹配物体

        Args:
            partial_cloud: 部分点云
            tracking_object_id: SAM2分配的目标ID。object_id_map 优先；
                未显式配置时使用 database_object_id（默认为1）。

        Returns:
            匹配的物体信息，如果没有匹配返回None
        """
        try:
            # 检查点云是否有效
            if not partial_cloud or len(partial_cloud.points) == 0:
                self.logger.warning("部分点云为空，无法匹配")
                return None
            return self._database_object_for_tracking_id(
                tracking_object_id, require_pointcloud=True
            )

        except Exception as e:
            self.logger.error(f"❌ 物体匹配失败: {e}")
            return None

    def _database_object_for_tracking_id(
        self,
        tracking_object_id: Optional[int],
        require_pointcloud: bool = False,
    ) -> Optional[Dict]:
        """Resolve a configured tracking ID without requiring a live cloud.

        ICP calls this through :meth:`_match_object_in_database` and requires a
        reference point cloud.  FoundationPose already knows the mesh/database
        mapping after the initial click, so its steady ``track_one`` path must
        not construct a partial point cloud merely to perform ID routing.
        """
        if not self.object_database:
            return None
        selected_id = self.object_id_map.get(tracking_object_id)
        selection_mode = "object-id-map"
        if selected_id is None and self.database_object_id is not None:
            selected_id = self.database_object_id
            selection_mode = "database-object-id"
        if selected_id is None and len(self.object_database) == 1:
            selected_id = next(iter(self.object_database))
            selection_mode = "only-database-object"
        if selected_id is None:
            self.logger.error(
                "无法选择数据库物体：缺少tracking目标ID；可用数据库ID: %s",
                sorted(self.object_database),
            )
            return None
        if selected_id not in self.object_database:
            self.logger.error(
                "Tracking目标ID %s 映射到数据库ID %s，但该ID不存在；可用ID: %s",
                tracking_object_id,
                selected_id,
                sorted(self.object_database),
            )
            return None
        matched_object = self.object_database[selected_id].copy()
        if require_pointcloud:
            pointcloud_path = matched_object.get("pointcloud_path", "")
            if not pointcloud_path or not Path(pointcloud_path).is_file():
                self.logger.warning(
                    "点云文件不存在: %s", pointcloud_path or "<empty>"
                )
                return None

        match_key = (tracking_object_id, selected_id)
        if match_key not in self._logged_database_matches:
            self.logger.info(
                "🔗 Tracking目标ID %s -> 数据库ID %s (%s), mesh=%s [%s]",
                tracking_object_id,
                selected_id,
                matched_object.get("name", "<unnamed>"),
                matched_object.get("stl_path", "<empty>"),
                selection_mode,
            )
            self._logged_database_matches.add(match_key)
        return matched_object

    @staticmethod
    def _estimate_point_spacing_mm(
        point_cloud: o3d.geometry.PointCloud, max_samples: int = 512
    ) -> float:
        """Estimate median nearest-neighbour spacing without scanning every query."""
        points = np.asarray(point_cloud.points)
        if len(points) < 2:
            return float("inf")
        from scipy.spatial import cKDTree

        sample_indices = np.linspace(
            0, len(points) - 1, min(max_samples, len(points)), dtype=np.int64
        )
        distances, _ = cKDTree(points).query(points[sample_indices], k=2, workers=1)
        nearest = distances[:, 1]
        nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
        return float(np.median(nearest)) if len(nearest) else float("inf")

    def _prepare_open3d_cloud_for_icp(
        self,
        point_cloud: o3d.geometry.PointCloud,
        target_voxel_mm: float,
        known_voxel_mm: Optional[float] = None,
    ) -> Tuple[o3d.geometry.PointCloud, Dict]:
        """Conditionally downsample a cloud and describe the decision.

        A known existing voxel size (for database models and live segmented
        clouds) avoids an unnecessary nearest-neighbour density estimate.  If
        density is unknown, a small deterministic sample is used; clouds whose
        median spacing is already at least the requested voxel size are kept.
        """
        input_points = len(point_cloud.points)
        info = {
            "input_points": input_points,
            "output_points": input_points,
            "target_voxel_mm": float(target_voxel_mm),
            "known_input_voxel_mm": (
                float(known_voxel_mm) if known_voxel_mm is not None else None
            ),
            "estimated_spacing_mm": None,
            "downsampled": False,
            "reason": "already_at_or_below_target_density",
        }
        if input_points < 2:
            info["reason"] = "too_few_points"
            return point_cloud, info

        needs_downsample = True
        if known_voxel_mm is not None:
            needs_downsample = float(known_voxel_mm) + 1e-6 < target_voxel_mm
        else:
            spacing = self._estimate_point_spacing_mm(point_cloud)
            info["estimated_spacing_mm"] = spacing if np.isfinite(spacing) else None
            needs_downsample = spacing + 1e-6 < target_voxel_mm

        if not needs_downsample:
            return point_cloud, info

        prepared = point_cloud.voxel_down_sample(float(target_voxel_mm))
        info.update({
            "output_points": len(prepared.points),
            "downsampled": True,
            "reason": "input_density_higher_than_target",
        })
        return prepared, info

    def _estimate_object_pose(
        self,
        partial_cloud: o3d.geometry.PointCloud,
        matched_object: Dict,
        obj_id: int = 1,
        save_dir: str = None,
        save_temp_files: bool = True,
        partial_voxel_size_mm: Optional[float] = None,
    ) -> Optional[Dict]:
        """
        估计物体姿态

        Args:
            partial_cloud: 部分点云
            matched_object: 匹配的物体信息
            obj_id: 物体ID
            save_dir: 保存目录（如果为None，使用self.output_dir）
            save_temp_files: 是否保存临时文件（默认True，用于调试）
            partial_voxel_size_mm: 已知的局部点云体素大小；用于跳过重复采样

        Returns:
            姿态信息字典
        """
        try:
            # 获取完整模型点云路径
            model_pcd_path = matched_object['pointcloud_path']
            vhacd_path = matched_object['vhacd_path']

            # 确定保存目录
            output_dir = Path(save_dir) if save_dir else self.output_dir

            # 尝试使用直接GPU配准（无文件I/O）
            # Prefer Cupoch GPU colored ICP.  If import or execution fails,
            # remember the failure and use the Open3D CPU fallback.
            try:
                if self.icp_backend == 'cpu' or self.cpu_icp_mode != 'colored':
                    raise _UseCpuIcp()
                if self.gpu_icp_available is False:
                    raise ModuleNotFoundError("cupoch is unavailable")
                from synctwin.online.backends.cupoch_icp import gpu_align_direct

                # 加载或从缓存获取downsampled完整模型点云
                import cupoch as cph
                self.gpu_icp_available = True

                # 优先使用数据库中的downsampled_path，如果不存在则使用原始点云。
                # 两边使用相同的目标体素；已有密度等于或更低时跳过处理。
                downsampled_path = matched_object.get('downsampled_path', None)
                using_preprocessed_model = bool(
                    downsampled_path and os.path.exists(downsampled_path)
                )
                model_file = Path(downsampled_path if using_preprocessed_model else model_pcd_path)
                model_input_voxel = (
                    matched_object.get('model_voxel_size_mm')
                    if using_preprocessed_model else None
                )
                cache_key = (str(model_file.resolve()), self.cpu_icp_voxel_size_mm)
                complete_cache_hit = cache_key in self.model_pcd_cache
                if not complete_cache_hit:
                    complete_o3d = o3d.io.read_point_cloud(str(model_file))
                    if len(complete_o3d.points) == 0:
                        raise ValueError(f"完整模型点云为空: {model_file}")
                    complete_o3d, complete_sampling = self._prepare_open3d_cloud_for_icp(
                        complete_o3d,
                        self.cpu_icp_voxel_size_mm,
                        known_voxel_mm=model_input_voxel,
                    )
                    complete_pcd_cupoch = cph.geometry.PointCloud()
                    complete_pcd_cupoch.points = cph.utility.Vector3fVector(
                        np.asarray(complete_o3d.points, dtype=np.float32)
                    )
                    if complete_o3d.has_colors():
                        complete_pcd_cupoch.colors = cph.utility.Vector3fVector(
                            np.asarray(complete_o3d.colors, dtype=np.float32)
                        )
                    self.model_pcd_cache[cache_key] = complete_pcd_cupoch
                    self.model_sampling_info_cache[cache_key] = complete_sampling

                complete_pcd_cupoch = self.model_pcd_cache[cache_key]
                complete_sampling = dict(self.model_sampling_info_cache[cache_key])
                complete_sampling["cache_hit"] = complete_cache_hit
                complete_sampling["performed_this_update"] = (
                    not complete_cache_hit and complete_sampling.get("downsampled", False)
                )

                partial_prepared, partial_sampling = self._prepare_open3d_cloud_for_icp(
                    partial_cloud,
                    self.cpu_icp_voxel_size_mm,
                    known_voxel_mm=partial_voxel_size_mm,
                )
                partial_sampling["cache_hit"] = False
                partial_sampling["performed_this_update"] = partial_sampling.get(
                    "downsampled", False
                )
                if len(partial_prepared.points) > self.cpu_icp_max_partial_points:
                    indices = np.linspace(
                        0, len(partial_prepared.points) - 1,
                        self.cpu_icp_max_partial_points, dtype=np.int64,
                    )
                    partial_prepared = partial_prepared.select_by_index(indices.tolist())
                    partial_sampling["output_points"] = len(partial_prepared.points)
                    partial_sampling["point_cap_applied"] = True

                # Convert the already density-matched partial cloud to Cupoch.
                partial_points = np.asarray(partial_prepared.points).astype(np.float32)
                partial_colors = np.asarray(partial_prepared.colors).astype(np.float32) if partial_prepared.has_colors() else None

                partial_pcd_cupoch = cph.geometry.PointCloud()
                partial_pcd_cupoch.points = cph.utility.Vector3fVector(partial_points)
                if partial_colors is not None:
                    partial_pcd_cupoch.colors = cph.utility.Vector3fVector(partial_colors)

                def effective_voxel(sampling_info):
                    if sampling_info.get("downsampled"):
                        return self.cpu_icp_voxel_size_mm
                    return float(
                        sampling_info.get("known_input_voxel_mm")
                        or sampling_info.get("estimated_spacing_mm")
                        or self.cpu_icp_voxel_size_mm
                    )

                registration_voxel_mm = max(
                    self.cpu_icp_voxel_size_mm,
                    effective_voxel(partial_sampling),
                    effective_voxel(complete_sampling),
                )

                # 直接GPU配准（无文件I/O）
                pose_result = self._run_pose_estimation_direct(
                    partial_pcd_cupoch,
                    complete_pcd_cupoch,
                    model_pcd_path,
                    vhacd_path,
                    obj_id,
                    save_dir=str(output_dir),
                    save_temp_files=save_temp_files,
                    downsampled_path_used=str(model_file),
                    registration_voxel_mm=registration_voxel_mm,
                )

                if pose_result:
                    pose_result['sampling'] = {
                        'partial': partial_sampling,
                        'complete': complete_sampling,
                    }
                    return pose_result

            except _UseCpuIcp:
                pass
            except (ImportError, ModuleNotFoundError) as e:
                if self.gpu_icp_available is not False:
                    fallback_text = (
                        "不回退CPU" if self.icp_backend == 'gpu'
                        else "改用Open3D CPU ICP"
                    )
                    self.logger.warning(f"⚠️ Cupoch GPU ICP不可用，{fallback_text}: {e}")
                self.gpu_icp_available = False
            except Exception as e:
                fallback_text = (
                    "不回退CPU" if self.icp_backend == 'gpu'
                    else "改用Open3D CPU ICP"
                )
                self.logger.warning(f"⚠️ 直接GPU配准失败，{fallback_text}: {e}")

            if self.icp_backend == 'gpu':
                self.logger.error("❌ 已强制选择GPU ICP，但Cupoch配准未成功")
                return None

            pose_result = self._run_pose_estimation_cpu_direct(
                partial_cloud,
                model_pcd_path,
                vhacd_path,
                obj_id=obj_id,
                save_dir=str(output_dir),
                save_temp_files=save_temp_files,
                downsampled_path=matched_object.get('downsampled_path'),
                model_voxel_size_mm=matched_object.get('model_voxel_size_mm'),
                partial_voxel_size_mm=partial_voxel_size_mm,
            )
            if pose_result:
                return pose_result

            if self.icp_backend == 'cpu' or self.cpu_icp_mode != 'colored':
                self.logger.error("❌ Open3D CPU ICP未能生成有效姿态")
                return None

            # 最后回退：使用原有文件方式
            # 保存部分点云到临时文件
            temp_partial_path = output_dir / f"temp_partial_obj_{obj_id}.ply"
            o3d.io.write_point_cloud(str(temp_partial_path), partial_cloud)

            # 调用姿态估计算法
            pose_result = self._run_pose_estimation(
                str(temp_partial_path),
                model_pcd_path,
                vhacd_path,
                obj_id,
                save_dir=str(output_dir),
                save_temp_files=save_temp_files
            )

            # 删除临时点云文件
            if temp_partial_path.exists():
                temp_partial_path.unlink()

            return pose_result

        except Exception as e:
            self.logger.error(f"❌ 姿态估计失败: {e}")
            return None

    def _run_pose_estimation_cpu_direct(
        self,
        partial_cloud: o3d.geometry.PointCloud,
        model_path: str,
        vhacd_path: str,
        obj_id: int = 1,
        save_dir: str = None,
        save_temp_files: bool = False,
        downsampled_path: str = None,
        model_voxel_size_mm: float = None,
        partial_voxel_size_mm: float = None,
    ) -> Optional[Dict]:
        """Run a no-temporary-file Open3D ICP fallback.

        SAM2 still runs on CUDA.  This method only replaces the Cupoch ICP
        stage on systems where a compatible Cupoch wheel is unavailable.
        """
        try:
            started_at = time.time()
            output_dir = Path(save_dir) if save_dir else self.output_dir
            output_dir.mkdir(parents=True, exist_ok=True)

            using_preprocessed_model = bool(
                downsampled_path and Path(downsampled_path).is_file()
            )
            candidate = downsampled_path if using_preprocessed_model else model_path
            model_file = Path(candidate)
            if not model_file.is_file():
                raise FileNotFoundError(f"完整模型点云不存在: {model_file}")

            cache_key = (str(model_file.resolve()), self.cpu_icp_voxel_size_mm)
            complete_cache_hit = cache_key in self.cpu_model_pcd_cache
            if not complete_cache_hit:
                complete_raw = o3d.io.read_point_cloud(str(model_file))
                if len(complete_raw.points) == 0:
                    raise ValueError(f"完整模型点云为空: {model_file}")
                complete, complete_sampling = self._prepare_open3d_cloud_for_icp(
                    complete_raw,
                    self.cpu_icp_voxel_size_mm,
                    known_voxel_mm=(
                        model_voxel_size_mm if using_preprocessed_model else None
                    ),
                )
                self.cpu_model_pcd_cache[cache_key] = complete
                self.cpu_model_sampling_info_cache[cache_key] = complete_sampling

            complete = self.cpu_model_pcd_cache[cache_key]
            complete_sampling = dict(self.cpu_model_sampling_info_cache[cache_key])
            complete_sampling["cache_hit"] = complete_cache_hit
            complete_sampling["performed_this_update"] = (
                not complete_cache_hit and complete_sampling.get("downsampled", False)
            )
            partial, partial_sampling = self._prepare_open3d_cloud_for_icp(
                partial_cloud,
                self.cpu_icp_voxel_size_mm,
                known_voxel_mm=partial_voxel_size_mm,
            )
            partial_sampling["cache_hit"] = False
            partial_sampling["performed_this_update"] = partial_sampling.get(
                "downsampled", False
            )
            if len(partial.points) > self.cpu_icp_max_partial_points:
                indices = np.linspace(
                    0,
                    len(partial.points) - 1,
                    self.cpu_icp_max_partial_points,
                    dtype=np.int64,
                )
                partial = partial.select_by_index(indices.tolist())
                partial_sampling["output_points"] = len(partial.points)
                partial_sampling["point_cap_applied"] = True
            if len(partial.points) < 10:
                partial = copy.deepcopy(partial_cloud)
                partial_sampling["output_points"] = len(partial.points)
                partial_sampling["reason"] = "downsampling_left_too_few_points"
            if len(partial.points) < 4:
                raise ValueError(f"分割点云点数不足: {len(partial.points)}")

            # The transformation maps partial -> complete; invert it before
            # returning because the rest of the pipeline consumes
            # complete -> partial.
            partial_center = np.mean(np.asarray(partial.points), axis=0)
            complete_center = np.mean(np.asarray(complete.points), axis=0)
            transform_key = (obj_id, cache_key)
            transform = self.icp_previous_transform.get(transform_key)
            if transform is None:
                transform = np.eye(4)
                transform[:3, 3] = complete_center - partial_center
            else:
                transform = transform.copy()

            model_voxel = max(
                float(model_voxel_size_mm or 0.0), self.cpu_icp_voxel_size_mm
            )
            radius = max(5.0, 2.5 * self.cpu_icp_voxel_size_mm, 2.5 * model_voxel)
            normal_search = o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
            partial.estimate_normals(normal_search)
            if not complete.has_normals():
                complete.estimate_normals(normal_search)

            result = None
            centered_transform = np.eye(4)
            centered_transform[:3, 3] = complete_center - partial_center

            def run_icp(initial_transform):
                """Run all scales, retaining the last scale that had correspondences."""
                current_transform = initial_transform.copy()
                current_result = None
                for max_distance, iterations in zip(
                    self.cpu_icp_distances_mm, self.cpu_icp_iterations
                ):
                    try:
                        if (
                            self.cpu_icp_mode == 'colored'
                            and partial.has_colors()
                            and complete.has_colors()
                        ):
                            stage_result = o3d.pipelines.registration.registration_colored_icp(
                                partial,
                                complete,
                                max_correspondence_distance=max_distance,
                                init=current_transform,
                                estimation_method=o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                                    max_iteration=iterations
                                ),
                            )
                        else:
                            stage_result = o3d.pipelines.registration.registration_icp(
                                partial,
                                complete,
                                max_correspondence_distance=max_distance,
                                init=current_transform,
                                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                                    max_iteration=iterations
                                ),
                            )
                    except RuntimeError as exc:
                        if "No correspondences found" not in str(exc):
                            raise
                        # A finer scale can legitimately lose correspondences;
                        # preserve the valid coarser result rather than failing
                        # the entire pose update.
                        break
                    if stage_result.fitness <= 0.0:
                        break
                    current_result = stage_result
                    current_transform = stage_result.transformation
                return current_result

            result = run_icp(transform)
            used_cached_transform = transform_key in self.icp_previous_transform
            reinitialized_from_centroid = False
            if result is None or result.fitness < 0.1:
                # The object may have moved while occluded.  A cached temporal
                # transform then has no overlap, so reacquire from aligned
                # centroids.  This retry is also safe for a poor first frame.
                if used_cached_transform or not np.allclose(transform, centered_transform):
                    result = run_icp(centered_transform)
                    reinitialized_from_centroid = True

            if result is None:
                self.icp_previous_transform.pop(transform_key, None)
                return None

            if result.fitness >= 0.1:
                self.icp_previous_transform[transform_key] = result.transformation.copy()
            else:
                # A poor match should not become the next frame's initial pose.
                self.icp_previous_transform.pop(transform_key, None)

            complete_to_partial = np.linalg.inv(result.transformation)
            world_vhacd_path = None
            if save_temp_files:
                np.save(output_dir / f"pose_estimation_obj_{obj_id}_complete2partial.npy", complete_to_partial)
                np.save(output_dir / f"pose_estimation_obj_{obj_id}_partial2complete.npy", result.transformation)
                world_vhacd_path = self._transform_vhacd_to_world(
                    vhacd_path, complete_to_partial, save_dir=str(output_dir), obj_id=obj_id
                )

            return {
                'object_id': obj_id,
                'T_complete2partial': complete_to_partial.tolist(),
                'T_partial2complete': result.transformation.tolist(),
                'world_vhacd_path': world_vhacd_path,
                'fitness': float(result.fitness),
                'rmse': float(result.inlier_rmse),
                'algorithm': 'cpu_open3d_icp',
                'reinitialized_from_centroid': reinitialized_from_centroid,
                'computation_time': time.time() - started_at,
                'comparison_cloud_path': None,
                'downsampled_path_used': str(model_file.resolve()),
                'sampling': {
                    'partial': partial_sampling,
                    'complete': complete_sampling,
                },
            }
        except Exception as e:
            self.logger.error(f"❌ Open3D CPU ICP姿态估计失败: {e}")
            return None

    def _run_pose_estimation_direct(
        self,
        partial_pcd_cupoch,
        complete_pcd_cupoch,
        model_path: str,
        vhacd_path: str,
        obj_id: int = 1,
        save_dir: str = None,
        save_temp_files: bool = True,
        downsampled_path_used: str = None,
        registration_voxel_mm: Optional[float] = None,
    ) -> Optional[Dict]:
        """
        直接GPU加速Color-ICP姿态估计（无文件I/O）

        Args:
            partial_pcd_cupoch: Cupoch点云对象（部分点云）
            complete_pcd_cupoch: Cupoch点云对象（完整点云）
            model_path: 完整模型点云路径（用于缓存）
            vhacd_path: VHACD文件路径
            obj_id: 物体ID
            save_dir: 保存目录
            save_temp_files: 是否保存临时文件
            downsampled_path_used: 实际使用的点云路径（可能是downsampled_path或model_path）
            registration_voxel_mm: 配准法线/尺度使用的有效体素大小

        Returns:
            姿态估计结果
        """
        try:
            from synctwin.online.backends.cupoch_icp import gpu_align_direct
            import cupoch as cph

            output_dir = Path(save_dir) if save_dir else self.output_dir

            self.logger.debug(f"🚀 使用直接GPU Color-ICP算法进行姿态估计（无文件I/O）...")
            self.logger.debug(f"   部分点云: {len(partial_pcd_cupoch.points)} 点, 完整点云: {len(complete_pcd_cupoch.points)} 点")

            # 计算部分点云和完整点云的中心（用于初始化）
            partial_points = np.asarray(partial_pcd_cupoch.points.cpu())
            partial_center = partial_points.mean(axis=0)

            complete_points = np.asarray(complete_pcd_cupoch.points.cpu())
            complete_center = complete_points.mean(axis=0)

            # 构建初始变换矩阵：将部分点云的中心移动到完整点云的中心
            # ICP 是 source (partial) -> target (complete)
            # 所以初始变换应该是：T_init @ partial_center = complete_center
            init_transformation = np.eye(4)
            init_transformation[:3, 3] = complete_center - partial_center

            self.logger.debug(f"   部分点云中心: [{partial_center[0]:.2f}, {partial_center[1]:.2f}, {partial_center[2]:.2f}]")
            self.logger.debug(f"   完整点云中心: [{complete_center[0]:.2f}, {complete_center[1]:.2f}, {complete_center[2]:.2f}]")
            self.logger.debug(f"   初始平移: [{init_transformation[0,3]:.2f}, {init_transformation[1,3]:.2f}, {init_transformation[2,3]:.2f}]")

            # 直接调用GPU Color-ICP算法（快速模式）
            registration_voxel_mm = float(
                registration_voxel_mm or self.cpu_icp_voxel_size_mm
            )
            result = gpu_align_direct(
                partial_pcd=partial_pcd_cupoch,
                complete_pcd=complete_pcd_cupoch,
                voxel_size=registration_voxel_mm,
                # Keep the three correspondence thresholds at 60/30/15 mm
                # even when a coarser database model skips downsampling.
                distance_scale=15.0 / registration_voxel_mm,
                aim_high_fitness=False,  # 快速模式：不追求高fitness
                lambda_geometric=0.5,
                fast_mode=True,
                init_transformation=init_transformation,
                match_density=False,
            )

            if result is None:
                self.logger.error("❌ 直接GPU Color-ICP算法返回None")
                return None

            # 解析结果
            T_complete2partial = result['transformation']
            T_partial2complete = np.linalg.inv(T_complete2partial)
            fitness = result['fitness']
            rmse = result['rmse']

            self.logger.info(f"✅ GPU Color-ICP配准完成:")
            self.logger.info(f"  - Fitness: {fitness:.4f}")
            self.logger.info(f"  - RMSE: {rmse:.4f} mm")
            self.logger.info(f"  - 计算时间: {result['computation_time']:.4f} 秒")

            # 生成对比点云（用于可视化调试）
            comparison_cloud_path = None
            try:
                # 只在verbose模式下打印详细变换矩阵信息
                if self.verbose:
                    print("=" * 60)
                    print(f"📐 物体 {obj_id} - 完整点云变换参数 (Complete → Partial):")
                    print("=" * 60)

                    # 显示使用的点云文件
                    if downsampled_path_used:
                        if 'downsampled' in downsampled_path_used:
                            print(f"📁 使用预下采样点云: {os.path.basename(downsampled_path_used)}")
                        else:
                            print(f"📁 使用原始点云（运行时下采样）: {os.path.basename(downsampled_path_used)}")
                    else:
                        print(f"📁 使用原始点云（运行时下采样）: {os.path.basename(model_path)}")

                    print("\n变换矩阵 T_complete2partial (4x4):")
                    print(f"{T_complete2partial}")

                    # 提取旋转矩阵和平移向量
                    rotation_matrix = T_complete2partial[:3, :3]
                    translation_vector = T_complete2partial[:3, 3]

                    print("\n旋转矩阵 (3x3):")
                    print(f"{rotation_matrix}")

                    print(f"\n平移向量 (x, y, z) [mm]:")
                    print(f"  x: {translation_vector[0]:>10.4f} mm")
                    print(f"  y: {translation_vector[1]:>10.4f} mm")
                    print(f"  z: {translation_vector[2]:>10.4f} mm")

                    # 转换为欧拉角（Roll, Pitch, Yaw）
                    try:
                        from scipy.spatial.transform import Rotation
                        r = Rotation.from_matrix(rotation_matrix)
                        euler_xyz = r.as_euler('xyz', degrees=True)  # 内旋顺序 XYZ
                        euler_zyx = r.as_euler('zyx', degrees=True)  # 外旋顺序 ZYX (常用)

                        print(f"\n欧拉角 (内旋XYZ) [度]:")
                        print(f"  Roll  (X): {euler_xyz[0]:>10.4f}°")
                        print(f"  Pitch (Y): {euler_xyz[1]:>10.4f}°")
                        print(f"  Yaw   (Z): {euler_xyz[2]:>10.4f}°")

                        print(f"\n欧拉角 (外旋ZYX) [度]:")
                        print(f"  Yaw   (Z): {euler_zyx[0]:>10.4f}°")
                        print(f"  Pitch (Y): {euler_zyx[1]:>10.4f}°")
                        print(f"  Roll  (X): {euler_zyx[2]:>10.4f}°")

                        # 四元数表示
                        quaternion = r.as_quat()  # [x, y, z, w]
                        print(f"\n四元数 (x, y, z, w):")
                        print(f"  x: {quaternion[0]:>10.6f}")
                        print(f"  y: {quaternion[1]:>10.6f}")
                        print(f"  z: {quaternion[2]:>10.6f}")
                        print(f"  w: {quaternion[3]:>10.6f}")
                    except ImportError:
                        print("⚠️ scipy未安装，无法计算欧拉角和四元数")

                    print("=" * 60)

                # 只在verbose模式下计算和打印点云中心信息
                if self.verbose:
                    # 获取完整点云原始数据（变换前）
                    # 重要：使用深拷贝避免修改缓存中的点云
                    complete_original_points = np.asarray(complete_pcd_cupoch.points.cpu())

                    # 计算完整点云的中心（应该是原点0,0,0如果点云已中心化）
                    complete_center_original = np.mean(complete_original_points, axis=0)

                    # 分析变换矩阵：检查旋转是否围绕原点还是围绕点云中心
                    # 如果变换矩阵直接应用，旋转是围绕世界坐标系原点(0,0,0)进行的
                    print(f"\n🔍 变换分析:")
                    print(f"   完整点云原始中心: ({complete_center_original[0]:.2f}, {complete_center_original[1]:.2f}, {complete_center_original[2]:.2f})")

                    # 创建旋转中间态：只应用旋转，不应用平移
                    # 这将显示如果只旋转（围绕原点）会发生什么
                    rotation_matrix = T_complete2partial[:3, :3]
                    T_rotation_only = np.eye(4)
                    T_rotation_only[:3, :3] = rotation_matrix
                    complete_rotated_only = copy.deepcopy(complete_pcd_cupoch)
                    complete_rotated_only.transform(T_rotation_only)
                    complete_rotated_only_points = np.asarray(complete_rotated_only.points.cpu())

                    # 完整变换（旋转+平移）
                    # 重要：使用深拷贝避免修改缓存中的点云
                    complete_aligned = copy.deepcopy(complete_pcd_cupoch)
                    complete_aligned.transform(T_complete2partial)
                    complete_aligned_points = np.asarray(complete_aligned.points.cpu())

                    # 计算旋转后的中心位置
                    complete_center_rotated = np.mean(complete_rotated_only_points, axis=0)
                    complete_center_final = np.mean(complete_aligned_points, axis=0)

                    print(f"   完整点云旋转后中心（仅旋转）: ({complete_center_rotated[0]:.2f}, {complete_center_rotated[1]:.2f}, {complete_center_rotated[2]:.2f})")
                    print(f"   完整点云最终中心（旋转+平移）: ({complete_center_final[0]:.2f}, {complete_center_final[1]:.2f}, {complete_center_final[2]:.2f})")
                    print(f"   旋转参考点（世界坐标系原点）: (0.00, 0.00, 0.00)")

                    # 获取部分点云数据
                    partial_points = np.asarray(partial_pcd_cupoch.points.cpu())
                    partial_center = np.mean(partial_points, axis=0)

                    # 合并点云：使用不同颜色区分各个状态
                    def get_colors_or_default(pcd, rgb_default):
                        if pcd.has_colors():
                            colors = np.asarray(pcd.colors.cpu())
                            if colors.shape[0] == np.asarray(pcd.points.cpu()).shape[0]:
                                return colors
                        return np.tile(rgb_default, (len(pcd.points), 1))

                    # 创建标记点（使用小球体来表示，每个标记用多个点表示）
                    def create_marker_sphere(center, color, radius=5.0, num_points=50):
                        """创建球形标记点"""
                        # 在球面上均匀采样点
                        phi = np.random.uniform(0, 2*np.pi, num_points)
                        theta = np.random.uniform(0, np.pi, num_points)

                        x = center[0] + radius * np.sin(theta) * np.cos(phi)
                        y = center[1] + radius * np.sin(theta) * np.sin(phi)
                        z = center[2] + radius * np.cos(theta)

                        points = np.column_stack([x, y, z])
                        colors = np.tile(color, (num_points, 1))
                        return points, colors

                    # 创建标记点 - 使用更大的球体以便清晰可见
                    # 1. 红色：世界坐标系原点 (0,0,0) - 旋转参考点
                    origin_marker_points, origin_marker_colors = create_marker_sphere(
                        np.array([0.0, 0.0, 0.0]), [1.0, 0.0, 0.0], radius=8.0, num_points=150)

                    # 2. 白色：完整点云原始中心（变换前）
                    complete_original_center_marker_points, complete_original_center_marker_colors = create_marker_sphere(
                        complete_center_original, [1.0, 1.0, 1.0], radius=8.0, num_points=150)

                    # 3. 粉色：完整点云旋转后中心（仅旋转，未平移）
                    complete_rotated_center_marker_points, complete_rotated_center_marker_colors = create_marker_sphere(
                        complete_center_rotated, [1.0, 0.4, 0.8], radius=8.0, num_points=150)

                    # 4. 黄色：完整点云最终中心（旋转+平移）
                    complete_final_center_marker_points, complete_final_center_marker_colors = create_marker_sphere(
                        complete_center_final, [1.0, 1.0, 0.0], radius=8.0, num_points=150)

                    # 5. 绿色：部分点云中心
                    partial_center_marker_points, partial_center_marker_colors = create_marker_sphere(
                        partial_center, [0.0, 1.0, 0.0], radius=8.0, num_points=150)

                    # 合并所有点云和标记点
                    comparison_points = np.vstack([
                        complete_original_points,      # 完整点云原始状态
                        complete_rotated_only_points,  # 完整点云旋转中间态
                        complete_aligned_points,       # 完整点云最终状态
                        partial_points,                # 部分点云
                        origin_marker_points,                          # 红色：原点标记
                        complete_original_center_marker_points,        # 白色：完整点云原始中心
                        complete_rotated_center_marker_points,         # 粉色：完整点云旋转后中心
                        complete_final_center_marker_points,           # 黄色：完整点云最终中心
                        partial_center_marker_points,                  # 绿色：部分点云中心
                    ])
                    comparison_colors = np.vstack([
                        get_colors_or_default(complete_pcd_cupoch, [0.5, 0.0, 0.5]),      # 紫色：完整点云原始状态
                        get_colors_or_default(complete_rotated_only, [1.0, 0.4, 0.8]),    # 粉色：完整点云旋转中间态
                        get_colors_or_default(complete_aligned, [0.0, 0.8, 1.0]),         # 青色：完整点云最终状态
                        get_colors_or_default(partial_pcd_cupoch, [1.0, 0.5, 0.0]),       # 橙色：部分点云
                        origin_marker_colors,                          # 红色：原点标记
                        complete_original_center_marker_colors,        # 白色：完整点云原始中心
                        complete_rotated_center_marker_colors,         # 粉色：完整点云旋转后中心
                        complete_final_center_marker_colors,           # 黄色：完整点云最终中心
                        partial_center_marker_colors,                  # 绿色：部分点云中心
                    ])

                    comparison = cph.geometry.PointCloud()
                    comparison.points = cph.utility.Vector3fVector(comparison_points)
                    comparison.colors = cph.utility.Vector3fVector(comparison_colors)

                    comparison_cloud_path = output_dir / f"gpu_color_icp_obj_{obj_id}_alignment_comparison.ply"
                    cph.io.write_point_cloud(str(comparison_cloud_path), comparison)
                    print(f"\n💾 配准对比点云已保存: {comparison_cloud_path}")
                    print(f"\n📊 点云颜色说明:")
                    print(f"   🟣 紫色点云: 完整点云原始状态（变换前）")
                    print(f"   🩷 粉色点云: 完整点云旋转中间态（仅旋转，未平移）")
                    print(f"   🩵 青色点云: 完整点云最终状态（旋转+平移）")
                    print(f"   🟠 橙色点云: 部分点云（目标）")
                    print(f"\n📍 标记点说明:")
                    print(f"   🔴 红色球: 世界坐标系原点 (0, 0, 0) - 旋转参考点")
                    print(f"   ⚪ 白色球: 完整点云原始中心 ({complete_center_original[0]:.2f}, {complete_center_original[1]:.2f}, {complete_center_original[2]:.2f})")
                    print(f"   🩷 粉色球: 完整点云旋转后中心 ({complete_center_rotated[0]:.2f}, {complete_center_rotated[1]:.2f}, {complete_center_rotated[2]:.2f})")
                    print(f"   🟡 黄色球: 完整点云最终中心 ({complete_center_final[0]:.2f}, {complete_center_final[1]:.2f}, {complete_center_final[2]:.2f})")
                    print(f"   🟢 绿色球: 部分点云中心 ({partial_center[0]:.2f}, {partial_center[1]:.2f}, {partial_center[2]:.2f})")
            except Exception as e:
                print(f"⚠️ 保存对比点云失败: {e}")

            # 构建返回结果
            pose_result = {
                'object_id': obj_id,
                'T_complete2partial': T_complete2partial.tolist(),
                'T_partial2complete': T_partial2complete.tolist(),
                'fitness': float(fitness),
                'rmse': float(rmse),
                'algorithm': 'gpu_color_icp_direct',
                'registration_voxel_mm': registration_voxel_mm,
                'computation_time': result.get('computation_time', 0.0),
                'comparison_cloud_path': str(comparison_cloud_path) if comparison_cloud_path else None,
                'downsampled_path_used': downsampled_path_used  # 记录实际使用的点云路径
            }

            # 如果需要保存临时文件，则进行VHACD变换
            if save_temp_files:
                # 变换VHACD到世界坐标系
                world_vhacd_path = self._transform_vhacd_to_world(vhacd_path, T_complete2partial, save_dir=str(output_dir), obj_id=obj_id)
                pose_result['world_vhacd_path'] = world_vhacd_path

            return pose_result

        except Exception as e:
            self.logger.error(f"❌ 直接GPU Color-ICP姿态估计失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _run_pose_estimation(self, partial_path: str, model_path: str, vhacd_path: str, obj_id: int = 1, save_dir: str = None, save_temp_files: bool = True) -> Optional[Dict]:
        """
        运行GPU加速的Color-ICP姿态估计算法

        Args:
            partial_path: 部分点云路径
            model_path: 完整模型点云路径
            vhacd_path: VHACD文件路径
            obj_id: 物体ID，用于生成输出文件名
            save_dir: 保存目录（如果为None，使用self.output_dir）
            save_temp_files: 是否保存临时文件（默认True，用于调试）

        Returns:
            姿态估计结果
        """
        try:
            # 导入GPU加速Color-ICP姿态估计模块
            try:
                from synctwin.online.backends.cupoch_icp import gpu_align_with_details
            except ImportError as e:
                self.logger.error(f"❌ 无法导入GPU Color-ICP模块: {e}")
                return None

            # 确定保存目录
            output_dir = Path(save_dir) if save_dir else self.output_dir

            # 使用GPU加速Color-ICP算法进行姿态估计
            # 创建临时输出路径
            temp_output = output_dir / f"gpu_color_icp_obj_{obj_id}"

            self.logger.info(f"🚀 使用GPU加速Color-ICP算法进行姿态估计...")
            self.logger.info(f"  - 部分点云: {partial_path}")
            self.logger.info(f"  - 完整点云: {model_path}")
            self.logger.info(f"  - 输出前缀: {temp_output}")

            # 调用GPU Color-ICP算法
            try:
                result = gpu_align_with_details(
                    partial_path=partial_path,
                    complete_path=model_path,
                    output_prefix=str(temp_output),
                    voxel_size=1.0,  # 毫米单位：1mm体素大小
                    distance_scale=15.0,  # 增大阈值以提高部分点云的fitness
                    aim_high_fitness=True,
                    lambda_geometric=0.5,  # 几何和颜色权重均衡
                    save_comparison_cloud=True  # 总是保存对比点云（用于调试和可视化）
                )

                if result is None:
                    self.logger.error("❌ GPU Color-ICP算法返回None")
                    return None

                # 解析结果
                T_complete2partial = result['transformation']
                fitness = result['fitness']
                rmse = result['rmse']

                self.logger.info(f"✅ ICP配准完成:")
                self.logger.info(f"  - Fitness: {fitness:.4f}")
                self.logger.info(f"  - RMSE: {rmse:.4f} mm")

                # 计算逆变换 (partial -> complete)
                T_partial2complete = np.linalg.inv(T_complete2partial)

                # 总是保存配准对比点云（用于调试）
                comparison_cloud_path = result.get('comparison_cloud_path', None)
                if comparison_cloud_path:
                    self.logger.info(f"💾 配准对比点云已保存: {comparison_cloud_path}")
                    self.logger.info(f"   (青色=变换后完整点云, 橙色=部分点云)")

                # 根据 save_temp_files 参数决定是否保存其他文件
                world_vhacd_path = None
                combined_obj_path = None

                if save_temp_files:
                    # 保存变换矩阵（仅保存 npy 格式）
                    T_prefix = output_dir / f"pose_estimation_obj_{obj_id}"
                    try:
                        np.save(f"{T_prefix}_complete2partial.npy", T_complete2partial)
                        np.save(f"{T_prefix}_partial2complete.npy", T_partial2complete)
                        self.logger.info(f"💾 变换矩阵已保存: {T_prefix}_*.npy")
                    except Exception as e:
                        self.logger.warning(f"⚠️ 保存变换矩阵失败: {e}")

                    # 变换VHACD到世界坐标系（部分点云坐标系）
                    # 【关键修复】VHACD 和完整点云在同一坐标系，所以应该使用 T_complete2partial
                    # 将 VHACD 从完整点云坐标系变换到部分点云坐标系（世界坐标系）
                    world_vhacd_path = self._transform_vhacd_to_world(vhacd_path, T_complete2partial, save_dir=str(output_dir), obj_id=obj_id)

                    # 保存合并文件（部分点云 + 变换后的VHACD）
                    if world_vhacd_path:
                        partial_cloud = o3d.io.read_point_cloud(partial_path)
                        combined_obj_path = self._save_combined_pointcloud_and_vhacd(
                            partial_cloud, world_vhacd_path, save_dir=str(output_dir), obj_id=obj_id
                        )
                else:
                    self.logger.debug(f"⏭️  跳过保存变换矩阵和VHACD文件（save_temp_files=False）")

                # 返回结果
                return {
                    'T_complete2partial': T_complete2partial.tolist(),
                    'T_partial2complete': T_partial2complete.tolist(),
                    'world_vhacd_path': world_vhacd_path,
                    'combined_obj_path': combined_obj_path,  # 新增：合并文件路径（点云+VHACD）
                    'fitness': float(fitness),
                    'rmse': float(rmse),
                    'algorithm': 'gpu_color_icp',
                    'comparison_cloud_path': comparison_cloud_path,  # 配准对比点云路径
                    'computation_time': result.get('computation_time', 0.0)  # GPU计算时间
                }

            except Exception as e:
                self.logger.error(f"❌ GPU Color-ICP算法执行失败: {e}")
                import traceback
                traceback.print_exc()
                return None

        except Exception as e:
            self.logger.error(f"❌ 姿态估计流程失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _transform_vhacd_to_world(self, vhacd_path: str, transform_matrix: np.ndarray, save_dir: str = None, obj_id: int = 1) -> str:
        """
        将VHACD变换到世界坐标系

        Args:
            vhacd_path: VHACD文件路径
            transform_matrix: 变换矩阵
            save_dir: 保存目录（如果为None，使用self.output_dir）
            obj_id: 物体ID

        Returns:
            变换后的VHACD文件路径
        """
        try:
            if not os.path.exists(vhacd_path):
                raise FileNotFoundError(f"VHACD文件不存在: {vhacd_path}")

            # 确定保存目录
            output_dir = Path(save_dir) if save_dir else self.output_dir

            # 加载VHACD
            scene = tm.load(vhacd_path, force='scene')
            geoms = [g for g in scene.geometry.values()] if hasattr(scene, 'geometry') else [scene]

            # 应用变换
            aligned = []
            for g in geoms:
                gg = g.copy()
                gg.apply_transform(transform_matrix)
                aligned.append(gg)

            # 保存变换后的VHACD
            output_path = output_dir / f"world_vhacd_obj_{obj_id}.obj"
            tm.util.concatenate(aligned).export(str(output_path))

            return str(output_path)

        except Exception as e:
            self.logger.error(f"❌ VHACD变换失败: {e}")
            return vhacd_path

    def _save_combined_pointcloud_and_vhacd(self, partial_cloud: o3d.geometry.PointCloud,
                                           vhacd_path: str, save_dir: str = None, obj_id: int = 1) -> str:
        """
        将部分点云和变换后的VHACD保存到同一个OBJ文件中

        Args:
            partial_cloud: 部分点云（Open3D格式）
            vhacd_path: 变换后的VHACD文件路径
            save_dir: 保存目录（如果为None，使用self.output_dir）
            obj_id: 物体ID

        Returns:
            合并后的OBJ文件路径
        """
        try:
            # 确定保存目录
            output_dir = Path(save_dir) if save_dir else self.output_dir
            output_path = output_dir / f"combined_obj_{obj_id}.obj"

            # 1. 将点云转换为 trimesh 点云
            points = np.asarray(partial_cloud.points)
            colors = np.asarray(partial_cloud.colors) if partial_cloud.has_colors() else None

            # 创建点云的 trimesh 表示（使用小球体）
            point_meshes = []
            sphere_radius = 2.0  # 2mm 半径的小球

            for i, point in enumerate(points):
                sphere = tm.creation.icosphere(subdivisions=1, radius=sphere_radius)
                sphere.apply_translation(point)

                # 如果有颜色，设置球体颜色
                if colors is not None:
                    color_rgba = np.append(colors[i] * 255, 255).astype(np.uint8)
                    sphere.visual.vertex_colors = color_rgba

                point_meshes.append(sphere)

            # 2. 加载 VHACD mesh
            if os.path.exists(vhacd_path):
                vhacd_mesh = tm.load(vhacd_path, force='scene')
                vhacd_geoms = [g for g in vhacd_mesh.geometry.values()] if hasattr(vhacd_mesh, 'geometry') else [vhacd_mesh]

                # 设置 VHACD 为半透明绿色
                for geom in vhacd_geoms:
                    geom.visual.vertex_colors = [0, 255, 0, 128]  # 绿色半透明
            else:
                self.logger.warning(f"⚠️ VHACD文件不存在: {vhacd_path}")
                vhacd_geoms = []

            # 3. 合并所有几何体
            all_meshes = point_meshes + vhacd_geoms
            combined_mesh = tm.util.concatenate(all_meshes)

            # 4. 保存为 OBJ 文件
            combined_mesh.export(str(output_path))

            self.logger.info(f"💾 保存合并文件: {output_path}")
            self.logger.info(f"   - 点云: {len(points)} 点")
            self.logger.info(f"   - VHACD: {len(vhacd_geoms)} 个凸包")

            return str(output_path)

        except Exception as e:
            self.logger.error(f"❌ 保存合并文件失败: {e}")
            return None



    def _rotation_matrix_to_quaternion(self, R: np.ndarray) -> List[float]:
        """
        将旋转矩阵转换为四元数

        Args:
            R: 3x3旋转矩阵

        Returns:
            四元数 [x, y, z, w]
        """
        try:
            # 使用Shepperd方法转换旋转矩阵到四元数
            trace = np.trace(R)

            if trace > 0:
                s = np.sqrt(trace + 1.0) * 2  # s = 4 * qw
                qw = 0.25 * s
                qx = (R[2, 1] - R[1, 2]) / s
                qy = (R[0, 2] - R[2, 0]) / s
                qz = (R[1, 0] - R[0, 1]) / s
            elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2  # s = 4 * qx
                qw = (R[2, 1] - R[1, 2]) / s
                qx = 0.25 * s
                qy = (R[0, 1] + R[1, 0]) / s
                qz = (R[0, 2] + R[2, 0]) / s
            elif R[1, 1] > R[2, 2]:
                s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2  # s = 4 * qy
                qw = (R[0, 2] - R[2, 0]) / s
                qx = (R[0, 1] + R[1, 0]) / s
                qy = 0.25 * s
                qz = (R[1, 2] + R[2, 1]) / s
            else:
                s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2  # s = 4 * qz
                qw = (R[1, 0] - R[0, 1]) / s
                qx = (R[0, 2] + R[2, 0]) / s
                qy = (R[1, 2] + R[2, 1]) / s
                qz = 0.25 * s

            return [qx, qy, qz, qw]

        except Exception as e:
            self.logger.error(f"❌ 四元数转换失败: {e}")
            return [0, 0, 0, 1]

    def process_single_frame(self) -> bool:
        """
        处理单帧数据的完整流程

        Returns:
            是否成功处理
        """
        try:
            # 1. 捕获帧
            color_image, depth_image, intrinsics = self.capture_frame()
            if color_image is None:
                return False

            # 2. 更新SAM2跟踪
            if self.sam2_wrapper:
                masks = self.sam2_wrapper.track_objects(color_image)
                if masks:
                    self.current_masks.update(masks)

            # 3. 处理分割的物体
            if self.current_masks:
                object_info = self.process_segmented_objects(color_image, depth_image, intrinsics)

            return True

        except Exception as e:
            self.logger.error(f"❌ 处理单帧失败: {e}")
            return False

    def run_interactive_mode(self):
        """
        运行交互模式，允许用户点击添加物体
        """
        self.logger.info("🎮 启动交互模式")
        self.logger.info("操作说明:")
        self.logger.info("  - 左键点击: 添加前景点")
        self.logger.info("  - 右键点击: 添加背景点")
        self.logger.info("  - 空格键: 排队当前物体（批量处理）")
        self.logger.info("  - Enter键: 处理排队物体/计算当前帧姿态")
        self.logger.info("  - 'c'键: 清除提示点")
        self.logger.info("  - 'r'键: 重置SAM2会话")
        self.logger.info("  - 'q'键: 退出")

        # 添加状态变量
        mouse_points = []  # 鼠标点击点
        mouse_labels = []  # 点击标签（1=前景，0=背景）
        tracking_started = False  # 是否已开始跟踪

        # 鼠标回调函数
        def mouse_callback(event, x, y, flags, param):
            nonlocal mouse_points, mouse_labels
            if event == cv2.EVENT_LBUTTONDOWN:
                if flags & cv2.EVENT_FLAG_CTRLKEY:
                    # Ctrl+左键：添加背景点
                    mouse_points.append((x, y))
                    mouse_labels.append(0)
                    print(f"🚫 添加背景点在 ({x}, {y})")
                else:
                    # 左键：添加前景点
                    mouse_points.append((x, y))
                    mouse_labels.append(1)
                    print(f"🎯 添加前景点在 ({x}, {y})")
            elif event == cv2.EVENT_RBUTTONDOWN:
                # 右键：添加背景点
                mouse_points.append((x, y))
                mouse_labels.append(0)
                print(f"🚫 添加背景点在 ({x}, {y})")

        cv2.namedWindow("Integrated Pipeline", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("Integrated Pipeline", mouse_callback)

        self.is_running = True

        try:
            while self.is_running:
                # 捕获帧
                color_image, depth_image, intrinsics = self.capture_frame()
                if color_image is None:
                    continue

                # 显示图像
                # 注意: color_image 现在是 RGB 格式 (修复后)
                # 但 cv2.imshow() 期望 BGR 格式，所以需要转换
                display_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)

                # 叠加mask
                if self.current_masks:
                    # 更新跟踪 (SAM2 期望 RGB)
                    if self.sam2_wrapper:
                        masks = self.sam2_wrapper.track_objects(color_image)  # 传入 RGB
                        if masks:
                            self.current_masks.update(masks)

                            # 为新物体添加帧数据（用于生成vhacd）
                            if tracking_started:
                                for obj_id, mask in masks.items():
                                    if obj_id in self.new_object_ids and mask is not None:
                                        print(f"🔄 为新物体 {obj_id} 添加跟踪帧数据")
                                        self.add_new_object_frame(obj_id, color_image, depth_image, mask, intrinsics)

                    # 叠加显示 (在 BGR 图像上)
                    display_image = self._overlay_masks_on_frame(display_image, self.current_masks)

                # 显示状态信息
                queued_count = self.sam2_wrapper.get_queued_objects_count() if self.sam2_wrapper else 0
                status_text = f"Objects: {len(self.current_masks)} | Queued: {queued_count} | Points: {len(mouse_points)}"
                cv2.putText(display_image, status_text,
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 绘制提示点
                display_image = self._draw_prompts(display_image, mouse_points, mouse_labels)

                cv2.imshow("Integrated Pipeline", display_image)  # 显示 BGR 图像

                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    # 排队当前物体
                    if mouse_points and mouse_labels:
                        obj_id = self.sam2_wrapper.queue_object(
                            points=mouse_points.copy(),
                            labels=mouse_labels.copy()
                        )
                        if obj_id > 0:
                            print(f"📋 排队物体 {obj_id} (总计: {self.sam2_wrapper.get_queued_objects_count()})")
                            print("💡 继续添加物体或按Enter处理所有排队物体")
                            # 清除当前提示点
                            mouse_points.clear()
                            mouse_labels.clear()
                        else:
                            print("⚠️ 无法排队物体（跟踪已开始）")
                    else:
                        print("⚠️ 请先点击物体添加提示点")
                elif key == ord('a') or key == ord('A'):  # A键 - 在跟踪过程中添加新物体
                    if tracking_started and mouse_points and mouse_labels:
                        try:
                            obj_id, mask = self.sam2_wrapper.add_object_during_tracking(
                                frame=color_image,
                                points=mouse_points.copy(),
                                labels=mouse_labels.copy()
                            )

                            if mask is not None:
                                self.current_masks[obj_id] = mask
                                self.new_object_ids.add(obj_id)  # 标记为新物体
                                print(f"🆕 在跟踪中添加新物体 {obj_id}")
                                print(f"📊 当前新物体ID集合: {self.new_object_ids}")

                                # 为新物体添加第一帧数据
                                self.add_new_object_frame(obj_id, color_image, depth_image, mask, intrinsics)
                                print(f"📁 新物体 {obj_id} 第一帧数据已添加")

                                # 清除提示点
                                mouse_points.clear()
                                mouse_labels.clear()
                            else:
                                print(f"⚠️ 添加新物体失败")
                        except Exception as e:
                            print(f"❌ 添加新物体时出错: {e}")
                    elif not tracking_started:
                        print("⚠️ 请先开始跟踪（按Enter键）")
                    else:
                        print("⚠️ 请先点击物体添加提示点")
                elif key == 13:  # Enter键
                    if not tracking_started:
                        # 第一次按Enter：处理所有排队的物体
                        queued_count = self.sam2_wrapper.get_queued_objects_count()
                        if queued_count > 0:
                            print(f"🚀 处理 {queued_count} 个排队物体...")
                            masks = self.sam2_wrapper.process_queued_objects(color_image)
                            self.current_masks.update(masks)
                            tracking_started = True
                            print(f"✅ 开始跟踪 {len(masks)} 个物体")
                        else:
                            print("⚠️ 没有排队的物体需要处理")
                    else:
                        # 后续按Enter：计算当前帧姿态
                        if self.current_masks:
                            print(f"🔄 计算 {len(self.current_masks)} 个物体的姿态...")

                            # 保存和处理当前帧的所有物体
                            timestamp = int(time.time() * 1000)
                            save_dir = f"output/frame_{timestamp}"
                            os.makedirs(save_dir, exist_ok=True)

                            object_info = self._process_and_save_objects(
                                color_image, depth_image, intrinsics,
                                list(self.current_masks.keys()), save_dir
                            )

                            if object_info:
                                # 打印预测结果
                                print("\n" + "="*50)
                                print("🎯 物体识别和姿态估计结果:")
                                print("="*50)
                                for obj_id, info in object_info.items():
                                    pose = info.get('pose', {})
                                    position = pose.get('position', [0, 0, 0])
                                    orientation = pose.get('orientation', [0, 0, 0, 1])
                                    print(f"物体ID: {obj_id}")
                                    print(f"  位置: [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]")
                                    print(f"  姿态: [{orientation[0]:.3f}, {orientation[1]:.3f}, {orientation[2]:.3f}, {orientation[3]:.3f}]")
                                    print(f"  保存目录: {save_dir}")
                                    print("-" * 30)
                                print("="*50)
                            print("🔄 姿态计算完成，可以继续按Enter重新计算")
                        else:
                            print("⚠️ 没有跟踪的物体")
                elif key == ord('c'):
                    # 清除提示点
                    mouse_points.clear()
                    mouse_labels.clear()
                    print("🧹 清除提示点")
                elif key == ord('r'):
                    # 重置SAM2会话
                    if self.sam2_wrapper:
                        self.sam2_wrapper.reset_session()
                    self.current_masks.clear()
                    mouse_points.clear()
                    mouse_labels.clear()
                    tracking_started = False
                    print("🔄 重置SAM2会话")

        except KeyboardInterrupt:
            self.logger.info("⚠️ 用户中断")
        finally:
            cv2.destroyAllWindows()
            self.is_running = False

    def _draw_prompts(self, frame: np.ndarray, points: List[Tuple[int, int]],
                     labels: List[int]) -> np.ndarray:
        """
        在帧上绘制提示点
        """
        display_frame = frame.copy()

        for i, ((x, y), label) in enumerate(zip(points, labels)):
            if label == 1:  # 前景点
                color = (0, 255, 0)  # 绿色
                marker = cv2.MARKER_CROSS
            else:  # 背景点
                color = (0, 0, 255)  # 红色
                marker = cv2.MARKER_TILTED_CROSS

            cv2.drawMarker(display_frame, (x, y), color, marker, 10, 2)

        return display_frame

    def _overlay_masks_on_frame(self, frame: np.ndarray, masks: Dict[int, np.ndarray], alpha: float = 0.6) -> np.ndarray:
        """在帧上叠加mask"""
        if not masks:
            return frame.copy()

        result = frame.copy()
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255)
        ]

        for i, (obj_id, mask) in enumerate(masks.items()):
            if mask is not None and np.any(mask > 0):
                color = colors[i % len(colors)]
                colored_mask = np.zeros_like(frame, dtype=np.uint8)
                colored_mask[mask > 0] = color
                mask_area = mask > 0
                result[mask_area] = (alpha * colored_mask[mask_area] + (1 - alpha) * frame[mask_area]).astype(np.uint8)

        return result

    def cleanup(self):
        """清理资源"""
        try:
            self.is_running = False
            sam2_wrapper = getattr(self, 'sam2_wrapper', None)
            if sam2_wrapper:
                sam2_wrapper.cleanup()
                self.sam2_wrapper = None

            if getattr(self, 'camera', None):
                self.camera.stop_streaming()
                self.camera = None

            if getattr(self, 'logger', None):
                self.logger.info("✅ 资源清理完成")

        except Exception as e:
            if getattr(self, 'logger', None):
                self.logger.error(f"❌ 资源清理失败: {e}")

    def __del__(self):
        """析构函数"""
        self.cleanup()

    def run_realtime_benchmark(self):
        """
        运行实时性能测试模式（持续循环计算姿态）

        操作逻辑：
        1. 左键点击物体添加前景点
        2. 按空格键排队物体（可以添加多个物体）
        3. 按Enter键开始持续循环计算所有物体的姿态
        4. 按'q'键退出
        """
        from collections import deque
        from scipy.spatial.transform import Rotation
        import logging

        # 设置所有日志为ERROR级别（只显示错误）
        logging.getLogger().setLevel(logging.ERROR)
        logging.getLogger('core.realtime_pipeline').setLevel(logging.ERROR)
        logging.getLogger('pointcloud_processor').setLevel(logging.ERROR)
        logging.getLogger('fast_icp_alignment').setLevel(logging.ERROR)
        logging.getLogger('sam2_camera_wrapper').setLevel(logging.ERROR)
        logging.getLogger('realsense_interface').setLevel(logging.ERROR)

        print("🚀 启动实时性能测试模式")

        # 性能统计
        total_frames = 0
        total_time = 0.0

        # 临时目录（用于ICP临时文件）
        temp_dir = self.output_dir / "realtime_temp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        # 添加状态变量
        mouse_points = []
        mouse_labels = []
        tracking_started = False
        benchmark_started = False  # 是否开始性能测试（持续循环）
        computing = False  # 是否正在计算姿态（防止重复计算）

        # 鼠标回调函数
        def mouse_callback(event, x, y, flags, param):
            nonlocal mouse_points, mouse_labels
            if event == cv2.EVENT_LBUTTONDOWN:
                mouse_points.append((x, y))
                mouse_labels.append(1)
                print(f"🎯 添加前景点在 ({x}, {y})")
            elif event == cv2.EVENT_RBUTTONDOWN:
                mouse_points.append((x, y))
                mouse_labels.append(0)
                print(f"🚫 添加背景点在 ({x}, {y})")

        cv2.namedWindow("Realtime Benchmark", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("Realtime Benchmark", mouse_callback)

        self.is_running = True
        start_time = time.time()

        try:
            while self.is_running:
                frame_start = time.time()

                # 捕获帧
                color_image, depth_image, intrinsics = self.capture_frame()
                if color_image is None:
                    continue

                # 显示图像
                display_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)

                # 如果还没开始跟踪，等待用户添加物体
                if not tracking_started:
                    # 绘制提示点
                    for (x, y), label in zip(mouse_points, mouse_labels):
                        color = (0, 255, 0) if label == 1 else (0, 0, 255)
                        cv2.circle(display_image, (x, y), 5, color, -1)

                    # 显示排队物体数量
                    queued_count = self.sam2_wrapper.get_queued_objects_count()
                    status_text = f"Queued: {queued_count} | Points: {len(mouse_points)} | Press SPACE to queue, ENTER to start"
                    cv2.putText(display_image, status_text,
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.imshow("Realtime Benchmark", display_image)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord(' '):
                        # 排队当前物体
                        if mouse_points and mouse_labels:
                            obj_id = self.sam2_wrapper.queue_object(
                                points=mouse_points.copy(),
                                labels=mouse_labels.copy()
                            )
                            if obj_id > 0:
                                print(f"📋 排队物体 {obj_id} (总计: {self.sam2_wrapper.get_queued_objects_count()})")
                                print("💡 继续添加物体或按Enter开始性能测试")
                                # 清除当前提示点
                                mouse_points.clear()
                                mouse_labels.clear()
                            else:
                                print("⚠️ 无法排队物体（跟踪已开始）")
                        else:
                            print("⚠️ 请先点击物体添加提示点")
                    elif key == 13:  # Enter键
                        # 处理所有排队的物体并开始性能测试
                        queued_count = self.sam2_wrapper.get_queued_objects_count()
                        if queued_count > 0:
                            print(f"\n🚀 处理 {queued_count} 个排队物体...")
                            masks = self.sam2_wrapper.process_queued_objects(color_image)
                            self.current_masks.update(masks)
                            tracking_started = True
                            benchmark_started = True
                            print(f"✅ 开始跟踪 {len(masks)} 个物体")
                            print("🔄 开始持续循环计算姿态...\n")
                            start_time = time.time()  # 重置开始时间
                        else:
                            print("⚠️ 没有排队的物体需要处理")
                    continue

                # 如果正在计算，跳过本帧
                if computing:
                    cv2.imshow("Realtime Benchmark", display_image)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    continue

                # 标记开始计算
                computing = True

                # 性能分析：记录各步骤耗时
                step_times = {}
                step_start = time.time()

                # 更新SAM2跟踪
                if self.sam2_wrapper and self.current_masks:
                    masks = self.sam2_wrapper.track_objects(color_image)
                    if masks:
                        self.current_masks.update(masks)

                        # 为新物体添加帧数据（用于生成vhacd）
                        for obj_id, mask in masks.items():
                            if obj_id in self.new_object_ids and mask is not None:
                                self.add_new_object_frame(obj_id, color_image, depth_image, mask, intrinsics)

                step_times['SAM2跟踪'] = time.time() - step_start

                # 如果没有masks，跳过
                if not self.current_masks:
                    computing = False  # 重置计算标志
                    cv2.imshow("Realtime Benchmark", display_image)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    continue

                # 创建完整点云（相机坐标系）
                step_start = time.time()
                # intrinsics 已经是字典格式
                camera_intrinsics_dict = intrinsics

                full_pointcloud = self.pointcloud_processor.create_point_cloud_from_rgbd(
                    color_image, depth_image, camera_intrinsics_dict, depth_scale=1.0
                )

                # 【关键修复】先转换完整点云到世界坐标系，再分割
                # 这与 Enter 模式的流程一致（_process_and_save_objects 第 440 行）
                full_pointcloud.transform(self.camera_extrinsics)
                step_times['点云生成'] = time.time() - step_start

                # 创建 Open3D 相机内参对象（用于 segment_point_cloud_with_single_mask）
                step_start = time.time()
                camera_intrinsics_o3d = o3d.camera.PinholeCameraIntrinsic(
                    width=intrinsics.get('width', 640),
                    height=intrinsics.get('height', 480),
                    fx=intrinsics.get('fx', 387.0),
                    fy=intrinsics.get('fy', 387.0),
                    cx=intrinsics.get('ppx', 320.0),
                    cy=intrinsics.get('ppy', 240.0)
                )

                # 【关键修复】使用与 Enter 模式相同的分割方法
                # 使用 segment_point_cloud_with_single_mask 而不是 segment_point_cloud_with_masks
                segmented_clouds = {}
                for obj_id, mask in self.current_masks.items():
                    if mask is not None and np.any(mask > 0):
                        # 使用与 Enter 模式完全相同的分割方法
                        segmented_cloud = self.pointcloud_processor.segment_point_cloud_with_single_mask(
                            full_pointcloud, mask, color_image, depth_image, camera_intrinsics_o3d, depth_scale=1.0
                        )
                        if segmented_cloud and len(segmented_cloud.points) > 0:
                            segmented_clouds[obj_id] = segmented_cloud
                step_times['点云分割'] = time.time() - step_start

                # 处理每个物体并计算姿态
                step_start = time.time()
                results = {}
                for obj_id, segmented_cloud in segmented_clouds.items():
                    if segmented_cloud and len(segmented_cloud.points) > 0:
                        # 检查是否为新物体（跳过ICP匹配）
                        if obj_id in self.new_object_ids:
                            # 新物体：只显示位置信息，不做ICP匹配
                            # 计算点云中心作为位置
                            points = np.asarray(segmented_cloud.points)
                            center = np.mean(points, axis=0)

                            results[obj_id] = {
                                'position': center.tolist(),
                                'quaternion': [0, 0, 0, 1],  # 单位四元数
                                'fitness': 1.0,
                                'rmse': 0.0,
                                'num_points': len(points),
                                'is_new_object': True
                            }

                            print(f"🆕 新物体 {obj_id}: 中心位置=[{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}], 点数={len(points)}")
                            continue

                        # 原有物体：进行ICP匹配
                        # 记录点云点数（用于诊断）
                        num_points = len(segmented_cloud.points)

                        # 计算部分点云的中心坐标（世界坐标系）
                        partial_points = np.asarray(segmented_cloud.points)
                        partial_center = partial_points.mean(axis=0)

                        # segmented_cloud 已经在世界坐标系了（因为完整点云已经转换过）
                        # 不需要再调用 transform_pointcloud_to_world

                        # 保存部分点云（用于调试，仅当启用时）
                        timestamp = int(time.time() * 1000)
                        partial_cloud_path = None
                        if self.save_pointcloud:
                            partial_cloud_path = temp_dir / f"partial_obj_{obj_id}_frame_{timestamp}.ply"
                            o3d.io.write_point_cloud(str(partial_cloud_path), segmented_cloud)
                            #print(f"💾 部分点云已保存: {partial_cloud_path}")

                        # 匹配物体（使用世界坐标系点云）
                        matched_object = self._match_object_in_database(segmented_cloud, obj_id)

                        if matched_object:
                            # 估计姿态（使用世界坐标系点云）
                            icp_start = time.time()
                            pose_info = self._estimate_object_pose(
                                segmented_cloud, matched_object, obj_id, save_dir=str(temp_dir), save_temp_files=True
                            )
                            icp_time = time.time() - icp_start
                            step_times[f'ICP姿态估计_物体{obj_id}'] = icp_time

                            if pose_info:
                                # 提取变换矩阵
                                # T_complete2partial: 将完整点云（中心化后）变换到世界坐标系
                                # 这个变换的平移部分就是物体在世界坐标系中的位置
                                T_complete2partial = np.array(pose_info.get('T_complete2partial', np.eye(4)))

                                # 从变换矩阵提取位置和姿态
                                # 使用 T_complete2partial 的平移部分作为物体在世界坐标系中的位置
                                position = T_complete2partial[:3, 3].tolist()
                                rotation_matrix = T_complete2partial[:3, :3]

                                # 转换为四元数
                                r = Rotation.from_matrix(rotation_matrix)
                                quaternion = r.as_quat().tolist()  # [x, y, z, w]

                                # 计算变换后的完整点云的中心（用于调试）
                                # 完整点云原点变换到世界坐标系后的位置
                                complete_origin_in_world = T_complete2partial[:3, 3]
                                # 如果完整点云已经中心化，这个就是物体中心在世界坐标系中的位置
                                complete_center_in_world = complete_origin_in_world

                                # 保存对比点云（部分点云 + 完整点云，仅当启用时）
                                new_comparison_path = None
                                if self.save_pointcloud:
                                    comparison_cloud_path = pose_info.get('comparison_cloud_path', '')
                                    #print(f"🔍 调试信息 - comparison_cloud_path: {comparison_cloud_path}")
                                    if comparison_cloud_path:
                                        #print(f"🔍 文件是否存在: {os.path.exists(comparison_cloud_path)}")
                                        if os.path.exists(comparison_cloud_path):
                                            # 重命名为带时间戳的文件
                                            new_comparison_path = temp_dir / f"comparison_obj_{obj_id}_frame_{timestamp}.ply"
                                            import shutil
                                            shutil.copy(comparison_cloud_path, str(new_comparison_path))
                                            #print(f"✅ 对比点云已复制到: {new_comparison_path}")
                                        else:
                                            print(f"⚠️ 对比点云文件不存在: {comparison_cloud_path}")
                                    else:
                                        print(f"⚠️ pose_info 中没有 comparison_cloud_path")
                                else:
                                    print(f"⚠️ self.save_pointcloud = False，跳过保存对比点云")

                                results[obj_id] = {
                                    'position': position,
                                    'quaternion': quaternion,
                                    'fitness': pose_info.get('fitness', 0.0),
                                    'rmse': pose_info.get('rmse', 0.0),
                                    'num_points': num_points,  # 添加点数信息
                                    'partial_center': partial_center.tolist(),  # 添加部分点云中心
                                    'complete_center': complete_center_in_world.tolist(),  # 添加变换后的完整点云中心
                                    'partial_cloud_path': str(partial_cloud_path) if partial_cloud_path else '',
                                    'comparison_cloud_path': str(new_comparison_path) if new_comparison_path else ''
                                }

                # 更新帧计数
                total_frames += 1
                frame_time = time.time() - frame_start
                total_time = time.time() - start_time

                # 打印结果（简洁模式 + 性能分析）
                if results:
                    # 正常情况：只打印物体ID和姿态
                    for obj_id, pose_data in results.items():
                        pos = pose_data['position']
                        quat = pose_data['quaternion']
                        fitness = pose_data['fitness']
                        rmse = pose_data['rmse']
                        num_points = pose_data.get('num_points', 0)
                        partial_center = pose_data.get('partial_center', [0, 0, 0])
                        complete_center = pose_data.get('complete_center', [0, 0, 0])
                        is_new_object = pose_data.get('is_new_object', False)

                        if is_new_object:
                            # 新物体：显示中心位置和点数
                            print(f"🆕 新物体 {obj_id}: 中心=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}], 点数={num_points}")
                        else:
                            # 原有物体：检查质量是否异常
                            is_abnormal = fitness < 0.5 or rmse > 10.0

                            if is_abnormal:
                                # 异常情况：打印详细信息（包括点数）
                                print(f"⚠️  物体 {obj_id}: pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}], "
                                      f"quat=[{quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f}], "
                                      f"fitness={fitness:.4f}, rmse={rmse:.2f}mm, pts={num_points}")
                            else:
                                # 正常情况：打印完整点云中心（物体中心）和部分点云中心
                                print(f"✅ 物体 {obj_id}: 完整中心=[{complete_center[0]:.2f}, {complete_center[1]:.2f}, {complete_center[2]:.2f}], "
                                      f"部分中心=[{partial_center[0]:.2f}, {partial_center[1]:.2f}, {partial_center[2]:.2f}]")

                    # 打印性能分析（每帧）
                    print(f"⏱️  帧 #{total_frames} 耗时: {frame_time*1000:.1f}ms | ", end="")
                    for step_name, step_time in step_times.items():
                        print(f"{step_name}:{step_time*1000:.1f}ms ", end="")
                    print(f"| FPS: {1.0/frame_time:.1f}")
                else:
                    # 异常情况：未检测到物体
                    print(f"⚠️  帧 #{total_frames}: 未检测到物体或姿态估计失败")

                # 计算完成，重置标志
                computing = False

                # 显示图像
                if self.current_masks:
                    # 叠加mask
                    display_image = self._overlay_masks_on_frame(display_image, self.current_masks)

                cv2.putText(display_image, f"Frame: {total_frames}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_image, "Press 'A' to add new object during tracking",
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.imshow("Realtime Benchmark", display_image)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('a') or key == ord('A'):  # A键 - 在跟踪过程中添加新物体
                    # 暂停基准测试，进入添加物体模式
                    print("\n🆕 进入添加新物体模式...")
                    print("   点击物体，然后按空格键确认")

                    # 临时变量
                    temp_mouse_points = []
                    temp_mouse_labels = []

                    def temp_mouse_callback(event, x, y, flags, param):
                        if event == cv2.EVENT_LBUTTONDOWN:
                            temp_mouse_points.append((x, y))
                            temp_mouse_labels.append(1)
                            print(f"🎯 添加前景点在 ({x}, {y})")

                    cv2.setMouseCallback("Realtime Benchmark", temp_mouse_callback)

                    # 等待用户添加点并确认
                    while True:
                        # 显示当前帧和提示点
                        temp_display = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
                        for (px, py) in temp_mouse_points:
                            cv2.circle(temp_display, (px, py), 5, (0, 255, 0), -1)

                        cv2.putText(temp_display, "Click object, then press SPACE to confirm, ESC to cancel",
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.imshow("Realtime Benchmark", temp_display)

                        temp_key = cv2.waitKey(1) & 0xFF
                        if temp_key == ord(' ') and temp_mouse_points:  # 空格确认
                            try:
                                obj_id, mask = self.sam2_wrapper.add_object_during_tracking(
                                    frame=color_image,
                                    points=temp_mouse_points.copy(),
                                    labels=temp_mouse_labels.copy()
                                )

                                if mask is not None:
                                    self.current_masks[obj_id] = mask
                                    self.new_object_ids.add(obj_id)
                                    print(f"✅ 成功添加新物体 {obj_id}")

                                    # 为新物体添加第一帧数据
                                    self.add_new_object_frame(obj_id, color_image, depth_image, mask, intrinsics)
                                else:
                                    print(f"❌ 添加新物体失败")
                            except Exception as e:
                                print(f"❌ 添加新物体时出错: {e}")
                            break
                        elif temp_key == 27:  # ESC取消
                            print("⚠️ 取消添加新物体")
                            break
                        elif temp_key == ord('q'):
                            # 退出整个程序
                            self.is_running = False
                            break

                    # 恢复原来的鼠标回调
                    cv2.setMouseCallback("Realtime Benchmark", mouse_callback)

                    if not self.is_running:
                        break

                    print("🔄 继续基准测试...")
                    computing = False  # 重置计算标志

        except KeyboardInterrupt:
            print("\n\n⚠️ 用户中断")

        finally:
            # 清理
            cv2.destroyAllWindows()

            # 打印最终统计（简洁）
            print("\n" + "=" * 60)
            if total_time > 0 and total_frames > 0:
                final_fps = total_frames / total_time
                print(f"📊 性能测试完成: {total_frames} 帧, {total_time:.2f} 秒, {final_fps:.2f} Hz")
            else:
                print(f"📊 性能测试完成: {total_frames} 帧")
            print("=" * 60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="整合实时分割、物体识别、姿态估计和仿真环境发送的管道")

    # 相机参数
    parser.add_argument("--width", type=int, default=640, help="相机宽度 (默认: 640)")
    parser.add_argument("--height", type=int, default=480, help="相机高度 (默认: 480)")
    parser.add_argument("--fps", type=int, default=30, help="相机帧率 (默认: 30)")

    # SAM2参数
    parser.add_argument("--sam2-model", type=str,
                       default="configs/sam2.1/sam2.1_hiera_l.yaml",
                       help="SAM2模型配置路径")
    parser.add_argument("--sam2-checkpoint", type=str,
                       default=str(sam2_weights_root / "sam2.1_hiera_large.pt"),
                       help="SAM2检查点路径")

    # 数据库参数
    parser.add_argument("--object-database", type=str,
                       default=str(MEMORY_BANK_ROOT / "object_database.json"),
                       help="物体数据库路径")

    # 仿真参数
    parser.add_argument("--sim-host", type=str, default="localhost",
                       help="仿真服务器主机 (默认: localhost)")
    parser.add_argument("--sim-port", type=int, default=8888,
                       help="仿真服务器端口 (默认: 8888)")

    # 相机外姿参数
    parser.add_argument("--camera-x", type=float, default=0.0,
                       help="相机X位置 (默认: 0.0)")
    parser.add_argument("--camera-y", type=float, default=0.0,
                       help="相机Y位置 (默认: 0.0)")
    parser.add_argument("--camera-z", type=float, default=0.5,
                       help="相机Z位置 (默认: 0.5)")
    parser.add_argument("--camera-rx", type=float, default=0.0,
                       help="相机X轴旋转角度(度) (默认: 0.0)")
    parser.add_argument("--camera-ry", type=float, default=0.0,
                       help="相机Y轴旋转角度(度) (默认: 0.0)")
    parser.add_argument("--camera-rz", type=float, default=0.0,
                       help="相机Z轴旋转角度(度) (默认: 0.0)")

    # 运行模式
    parser.add_argument("--mode", type=str, choices=["interactive", "auto"], default="interactive",
                       help="运行模式: interactive(交互式) 或 auto(自动) (默认: interactive)")

    args = parser.parse_args()

    print("🎯 整合实时分割管道")
    print("=" * 60)
    print(f"📷 相机: {args.width}x{args.height}@{args.fps}fps")
    print(f"🤖 SAM2模型: {args.sam2_model}")
    print(f"💾 SAM2检查点: {args.sam2_checkpoint}")
    print(f"📊 物体数据库: {args.object_database}")
    print(f"🌐 仿真服务器: {args.sim_host}:{args.sim_port}")
    print(f"📍 相机位置: ({args.camera_x}, {args.camera_y}, {args.camera_z})")
    print(f"🔄 相机旋转: ({args.camera_rx}°, {args.camera_ry}°, {args.camera_rz}°)")
    print(f"🎮 运行模式: {args.mode}")
    print()

    try:
        # 创建相机外姿矩阵
        # 先旋转后平移
        rx, ry, rz = np.radians([args.camera_rx, args.camera_ry, args.camera_rz])

        # 旋转矩阵
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx

        # 构建4x4变换矩阵
        camera_extrinsics = np.eye(4)
        camera_extrinsics[:3, :3] = R
        camera_extrinsics[:3, 3] = [args.camera_x, args.camera_y, args.camera_z]

        # 初始化管道
        pipeline = IntegratedRealtimePipelineGPU(
            camera_width=args.width,
            camera_height=args.height,
            camera_fps=args.fps,
            sam2_model=args.sam2_model,
            sam2_checkpoint=args.sam2_checkpoint,
            object_database_path=args.object_database,
            simulation_host=args.sim_host,
            simulation_port=args.sim_port
        )

        # 设置相机外姿
        pipeline.set_camera_extrinsics(camera_extrinsics)

        # 根据模式运行
        if args.mode == "interactive":
            pipeline.run_interactive_mode()
        elif args.mode == "auto":
            print("🤖 自动模式暂未实现，请使用交互模式")
            return 1

        return 0

    except KeyboardInterrupt:
        print("\n⚠️ 程序被用户中断")
        return 1
    except Exception as e:
        print(f"❌ 程序运行失败: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
