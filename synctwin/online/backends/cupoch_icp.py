"""
GPU加速Color-ICP配准的包装函数
提供与fast_icp_alignment.py兼容的接口
"""

import cupoch as cph
import numpy as np
import copy
import logging
import time
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# 缓存完整点云的密度（因为完整点云通常是固定的）
_density_cache = {}


def gpu_align_direct(
    partial_pcd,
    complete_pcd,
    voxel_size: float = 1.0,
    distance_scale: float = 6.0,
    aim_high_fitness: bool = False,
    lambda_geometric: float = 0.5,
    fast_mode: bool = True,
    init_transformation: Optional[np.ndarray] = None,
    match_density: bool = True,
) -> Optional[Dict]:
    """
    GPU加速Color-ICP对齐 - 直接接受Cupoch点云对象（无文件I/O）

    这个版本用于实时处理，避免文件加载和保存的开销

    Args:
        partial_pcd: Cupoch点云对象（部分点云）
        complete_pcd: Cupoch点云对象（完整点云）
        voxel_size: 体素大小
        distance_scale: 距离阈值比例
        aim_high_fitness: 是否追求高fitness
        lambda_geometric: 几何权重参数
        fast_mode: 是否使用快速模式（减少迭代次数）
        init_transformation: 初始变换矩阵（4x4），如果为None则自动计算质心对齐
        match_density: 是否执行旧的随机密度匹配；输入已统一体素采样时应为False

    Returns:
        Dict包含: transformation, fitness, rmse等
    """
    try:
        overall_start = time.time()

        p = partial_pcd
        c = complete_pcd

        p_used = p
        c_used = c
        density_time = 0.0
        sampling_time = 0.0
        if match_density:
            # Legacy behavior for callers that have not preprocessed both
            # inputs.  The realtime pipeline passes match_density=False after
            # conditionally voxel-downsampling both clouds.
            density_start = time.time()
            d_p = estimate_knn_avg_distance(p, k=10, max_samples=100)

            c_id = id(c)
            if c_id in _density_cache:
                d_c = _density_cache[c_id]
            else:
                d_c = estimate_knn_avg_distance(c, k=10, max_samples=100)
                _density_cache[c_id] = d_c
            density_time = time.time() - density_start

            sampling_start = time.time()
            min_ratio = 0.01
            if d_p > d_c:
                ratio = max((d_c / d_p) ** 3.0, min_ratio)
                c_used = random_sample_to_ratio(c, ratio)
            elif d_c > d_p:
                ratio = max((d_p / d_c) ** 3.0, min_ratio)
                p_used = random_sample_to_ratio(p, ratio)
            sampling_time = time.time() - sampling_start

        # 初始变换矩阵
        init_start = time.time()
        if init_transformation is not None:
            # 使用传入的初始变换
            T_init = init_transformation.copy()
        else:
            # 质心平移对齐
            p_cent = np.mean(np.asarray(p_used.points.cpu()), axis=0)
            c_cent = np.mean(np.asarray(c_used.points.cpu()), axis=0)
            T_init = np.eye(4)
            T_init[:3, 3] = c_cent - p_cent
        init_time = time.time() - init_start

        # 执行Color-ICP（快速模式：减少迭代次数）
        if fast_mode:
            reg_result, icp_time = execute_multiscale_color_icp_fast(
                source=p_used,
                target=c_used,
                voxel_size=voxel_size,
                distance_scale=distance_scale,
                init_transformation=T_init,
                lambda_geometric=lambda_geometric
            )
        else:
            reg_result, icp_time = execute_multiscale_color_icp(
                source=p_used,
                target=c_used,
                voxel_size=voxel_size,
                distance_scale=distance_scale,
                init_transformation=T_init,
                aim_high_fitness=aim_high_fitness,
                lambda_geometric=lambda_geometric
            )

        # 获取变换矩阵
        T_p2c = reg_result.transformation
        T_c2p = np.linalg.inv(T_p2c)

        # 使用Cupoch的结果中的fitness和rmse
        fitness = reg_result.fitness
        rmse = reg_result.inlier_rmse

        total_time = time.time() - overall_start

        return {
            'transformation': T_c2p,
            'fitness': fitness,
            'rmse': rmse,
            'computation_time': icp_time,  # 只返回ICP的时间
            'total_time': total_time,  # 返回总时间用于调试
            'breakdown': {
                'density_estimation': density_time,
                'sampling': sampling_time,
                'initialization': init_time,
                'icp': icp_time
            }
        }

    except Exception as e:
        logger.error(f"❌ GPU Color-ICP直接配准失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def estimate_knn_avg_distance(pcd, k=10, max_samples=800):
    """估计K近邻平均距离"""
    points = np.asarray(pcd.points.cpu())
    num_points = points.shape[0]

    if num_points == 0:
        return float('inf')

    pcd_tree = cph.geometry.KDTreeFlann(pcd)
    distances = []
    sample_size = min(max_samples, num_points)
    sample_indices = np.random.choice(num_points, sample_size, replace=False)

    for idx in sample_indices:
        query_point = points[idx]
        [k_found, idx_neighbors, dist_neighbors] = pcd_tree.search_knn_vector_3f(
            query_point, k + 1
        )
        if k_found > 1:
            dist_array = np.array(dist_neighbors)
            d = np.sqrt(np.mean(dist_array[1:]))
            distances.append(d)

    return float(np.mean(distances)) if distances else float('inf')


def random_sample_to_ratio(pcd, ratio):
    """按比例随机采样点云"""
    ratio = float(np.clip(ratio, 0.0, 1.0))
    points = np.asarray(pcd.points.cpu())
    n = points.shape[0]

    if ratio >= 0.999 or n == 0:
        return copy.deepcopy(pcd)

    m = max(1, int(round(n * ratio)))
    idx = np.random.choice(n, m, replace=False)

    out = cph.geometry.PointCloud()
    pts = points[idx]
    out.points = cph.utility.Vector3fVector(pts)

    if pcd.has_colors():
        colors = np.asarray(pcd.colors.cpu())
        cols = colors[idx]
        out.colors = cph.utility.Vector3fVector(cols)

    return out


def execute_multiscale_color_icp_fast(source, target, voxel_size, distance_scale=6.0,
                                       init_transformation=None, lambda_geometric=0.5,
                                       early_stop_fitness=0.99, early_stop_rmse_improve=0.01):
    """执行快速多尺度Color-ICP配准（用于实时处理）

    参考原始color_icp_registration_gpu.py的多尺度策略和提前停止逻辑
    """
    import time

    start_time = time.time()

    # 初始变换矩阵
    if init_transformation is None:
        init_transformation = np.eye(4)

    # 估计法线（只做一次）
    for pc in [source, target]:
        if not pc.has_normals():
            pc.estimate_normals(
                search_param=cph.geometry.KDTreeSearchParamRadius(
                    radius=float(voxel_size * 2.0),
                    max_nn=30
                )
            )

    # 快速模式：使用3个尺度，有提前停止策略
    # 原始: [8x:50, 6x:50, 4x:40, 2x:30, 1x:20]
    # 快速: [4x:20, 2x:15, 1x:10]（减少尺度和迭代次数）
    radii = [voxel_size * 4.0, voxel_size * 2.0, voxel_size * 1.0]
    iters = [20, 15, 10]

    T = init_transformation.copy()
    result = None
    best_result = None
    best_fitness = 0.0
    best_rmse = float('inf')
    prev_rmse = float('inf')

    for i, (r, it) in enumerate(zip(radii, iters)):
        max_corr_dist = r * distance_scale

        result = cph.registration.registration_colored_icp(
            source, target,
            max_corr_dist,
            T,
            cph.registration.ICPConvergenceCriteria(
                relative_fitness=1e-6,
                relative_rmse=1e-6,
                max_iteration=it
            ),
            lambda_geometric=lambda_geometric
        )

        T = result.transformation

        # 保存最佳结果
        if result.fitness > best_fitness:
            best_fitness = result.fitness
            best_rmse = result.inlier_rmse
            best_result = result
        elif result.fitness == best_fitness and result.inlier_rmse < best_rmse:
            best_rmse = result.inlier_rmse
            best_result = result

        # 提前停止策略（参考原始脚本）
        if i > 0:  # 至少运行2个尺度
            rmse_improve = abs(prev_rmse - result.inlier_rmse)
            # 如果fitness已经很高，且RMSE改善很小，则停止
            if result.fitness >= early_stop_fitness and rmse_improve < early_stop_rmse_improve:
                result = best_result
                break

            # 如果fitness开始下降超过5%，使用最佳结果
            if best_fitness > 0.95 and result.fitness < best_fitness - 0.05:
                result = best_result
                break

        prev_rmse = result.inlier_rmse

    computation_time = time.time() - start_time
    return result, computation_time


def execute_multiscale_color_icp(source, target, voxel_size, distance_scale=6.0,
                                  init_transformation=None, aim_high_fitness=True,
                                  lambda_geometric=0.5):
    """执行多尺度Color-ICP配准"""
    import time

    start_time = time.time()

    # 估计法线
    for pc in [source, target]:
        pc.estimate_normals(
            search_param=cph.geometry.KDTreeSearchParamRadius(
                radius=float(voxel_size * 2.0),
                max_nn=30
            )
        )

    # 多尺度配准
    voxel_sizes = [voxel_size * 4, voxel_size * 2, voxel_size] if aim_high_fitness else [voxel_size * 2, voxel_size]

    result = None
    for vs in voxel_sizes:
        criteria = cph.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6,
            relative_rmse=1e-6,
            max_iteration=50
        )

        if result is None:
            result = cph.registration.registration_colored_icp(
                source, target,
                max_correspondence_distance=vs * distance_scale,
                init=init_transformation if init_transformation is not None else np.eye(4),
                criteria=criteria,
                lambda_geometric=lambda_geometric
            )
        else:
            result = cph.registration.registration_colored_icp(
                source, target,
                max_correspondence_distance=vs * distance_scale,
                init=result.transformation,
                criteria=criteria,
                lambda_geometric=lambda_geometric
            )

    computation_time = time.time() - start_time
    return result, computation_time


def gpu_align_with_details(
    partial_path: str,
    complete_path: str,
    output_prefix: str,
    voxel_size: float = 1.0,
    distance_scale: float = 6.0,
    aim_high_fitness: bool = False,
    lambda_geometric: float = 0.5,
    save_comparison_cloud: bool = True
) -> Optional[Dict]:
    """
    GPU加速Color-ICP对齐，返回详细信息字典

    Args:
        partial_path: 部分点云路径
        complete_path: 完整点云路径
        output_prefix: 输出文件前缀
        voxel_size: 体素大小
        distance_scale: 距离阈值比例
        aim_high_fitness: 是否追求高fitness
        lambda_geometric: 几何权重参数
        save_comparison_cloud: 是否保存对比点云文件（默认True，设为False可加速）

    Returns:
        Dict包含: transformation, fitness, rmse, comparison_cloud_path等
    """
    try:
        logger.info("🚀 使用GPU加速Color-ICP进行配准...")
        start_time = time.time()

        # 加载点云
        logger.info(f"加载部分点云: {partial_path}")
        p = cph.io.read_point_cloud(partial_path)

        logger.info(f"加载完整点云: {complete_path}")
        c = cph.io.read_point_cloud(complete_path)

        p_count = np.asarray(p.points.cpu()).shape[0]
        c_count = np.asarray(c.points.cpu()).shape[0]
        logger.info(f"部分点云: {p_count} 点")
        logger.info(f"完整点云: {c_count} 点")

        # 密度估计
        d_p = estimate_knn_avg_distance(p, k=10, max_samples=800)
        d_c = estimate_knn_avg_distance(c, k=10, max_samples=800)
        logger.info(f"部分点云KNN均距: {d_p:.3f}")
        logger.info(f"完整点云KNN均距: {d_c:.3f}")

        # 密度匹配采样
        p_used = p
        c_used = c
        min_ratio = 0.01

        if d_p > d_c:
            ratio = max((d_c / d_p) ** 3.0, min_ratio)
            c_used = random_sample_to_ratio(c, ratio)
            logger.info(f"采样完整点云: ratio={ratio:.3f}")
        elif d_c > d_p:
            ratio = max((d_p / d_c) ** 3.0, min_ratio)
            p_used = random_sample_to_ratio(p, ratio)
            logger.info(f"采样部分点云: ratio={ratio:.3f}")

        # 质心平移对齐
        p_cent = np.mean(np.asarray(p_used.points.cpu()), axis=0)
        c_cent = np.mean(np.asarray(c_used.points.cpu()), axis=0)
        T_init = np.eye(4)
        T_init[:3, 3] = c_cent - p_cent

        # 执行Color-ICP
        reg_result, computation_time = execute_multiscale_color_icp(
            source=p_used,
            target=c_used,
            voxel_size=voxel_size,
            distance_scale=distance_scale,
            init_transformation=T_init,
            aim_high_fitness=aim_high_fitness,
            lambda_geometric=lambda_geometric
        )

        # 获取变换矩阵
        T_p2c = reg_result.transformation
        T_c2p = np.linalg.inv(T_p2c)

        # 应用变换
        c_aligned = copy.deepcopy(c)
        c_aligned.transform(T_c2p)

        # 计算质量指标 - 使用Cupoch的registration结果中的fitness和rmse
        # 注意：Cupoch的registration_colored_icp返回的fitness和inlier_rmse已经是我们需要的
        # 直接使用这些值，避免重复计算距离（这是性能瓶颈）
        fitness = reg_result.fitness
        rmse = reg_result.inlier_rmse

        total_time = time.time() - start_time

        logger.info(f"✅ GPU Color-ICP配准完成:")
        logger.info(f"  - Fitness: {fitness:.4f}")
        logger.info(f"  - RMSE: {rmse:.4f} mm")
        logger.info(f"  - Color-ICP计算时间: {computation_time:.4f} 秒")
        logger.info(f"  - 总耗时: {total_time:.4f} 秒")

        # 保存配准对比点云（可选，用于调试）
        comparison_path = None
        if save_comparison_cloud:
            # 打印变换矩阵信息（使用print以便在ERROR日志级别下也能显示）
            print("=" * 60)
            print("📐 完整点云变换参数 (Complete → Partial):")
            print("=" * 60)
            print("变换矩阵 T_c2p (4x4):")
            print(f"{T_c2p}")

            # 提取旋转矩阵和平移向量
            rotation_matrix = T_c2p[:3, :3]
            translation_vector = T_c2p[:3, 3]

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

            # 获取完整点云原始数据（变换前）
            c_original_points = np.asarray(c.points.cpu())

            # 计算完整点云的中心（这是旋转参考点）
            c_center_original = np.mean(c_original_points, axis=0)

            # 分析变换矩阵：检查旋转是否围绕原点还是围绕点云中心
            print(f"\n🔍 变换分析:")
            print(f"   完整点云原始中心: ({c_center_original[0]:.2f}, {c_center_original[1]:.2f}, {c_center_original[2]:.2f})")

            # 创建旋转中间态：只应用旋转，不应用平移
            T_rotation_only = np.eye(4)
            T_rotation_only[:3, :3] = rotation_matrix
            c_rotated_only = copy.deepcopy(c)
            c_rotated_only.transform(T_rotation_only)
            c_rotated_only_points = np.asarray(c_rotated_only.points.cpu())

            # 完整变换（旋转+平移）
            c_aligned_points = np.asarray(c_aligned.points.cpu())

            # 获取部分点云数据
            p_points = np.asarray(p.points.cpu())

            # 计算各个状态的中心位置
            c_center_rotated = np.mean(c_rotated_only_points, axis=0)
            c_center_final = np.mean(c_aligned_points, axis=0)
            p_center = np.mean(p_points, axis=0)

            print(f"   完整点云旋转后中心（仅旋转）: ({c_center_rotated[0]:.2f}, {c_center_rotated[1]:.2f}, {c_center_rotated[2]:.2f})")
            print(f"   完整点云最终中心（旋转+平移）: ({c_center_final[0]:.2f}, {c_center_final[1]:.2f}, {c_center_final[2]:.2f})")
            print(f"   旋转参考点（世界坐标系原点）: (0.00, 0.00, 0.00)")

            def get_colors_or_default(pcd, rgb_default):
                if pcd.has_colors():
                    colors = np.asarray(pcd.colors.cpu())
                    if colors.shape[0] == np.asarray(pcd.points.cpu()).shape[0]:
                        return colors
                points_count = np.asarray(pcd.points.cpu()).shape[0]
                return np.tile(np.array(rgb_default, dtype=float), (points_count, 1))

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
            c_original_center_marker_points, c_original_center_marker_colors = create_marker_sphere(
                c_center_original, [1.0, 1.0, 1.0], radius=8.0, num_points=150)

            # 3. 粉色：完整点云旋转后中心（仅旋转，未平移）
            c_rotated_center_marker_points, c_rotated_center_marker_colors = create_marker_sphere(
                c_center_rotated, [1.0, 0.4, 0.8], radius=8.0, num_points=150)

            # 4. 黄色：完整点云最终中心（旋转+平移）
            c_final_center_marker_points, c_final_center_marker_colors = create_marker_sphere(
                c_center_final, [1.0, 1.0, 0.0], radius=8.0, num_points=150)

            # 5. 绿色：部分点云中心
            p_center_marker_points, p_center_marker_colors = create_marker_sphere(
                p_center, [0.0, 1.0, 0.0], radius=8.0, num_points=150)

            # 合并所有点云和标记点
            comparison_points = np.vstack([
                c_original_points,      # 完整点云原始状态
                c_rotated_only_points,  # 完整点云旋转中间态
                c_aligned_points,       # 完整点云最终状态
                p_points,               # 部分点云
                origin_marker_points,                   # 红色：原点标记
                c_original_center_marker_points,        # 白色：完整点云原始中心
                c_rotated_center_marker_points,         # 粉色：完整点云旋转后中心
                c_final_center_marker_points,           # 黄色：完整点云最终中心
                p_center_marker_points,                 # 绿色：部分点云中心
            ])
            comparison_colors = np.vstack([
                get_colors_or_default(c, [0.5, 0.0, 0.5]),              # 紫色：完整点云原始状态
                get_colors_or_default(c_rotated_only, [1.0, 0.4, 0.8]), # 粉色：完整点云旋转中间态
                get_colors_or_default(c_aligned, [0.0, 0.8, 1.0]),      # 青色：完整点云最终状态
                get_colors_or_default(p, [1.0, 0.5, 0.0]),              # 橙色：部分点云
                origin_marker_colors,                   # 红色：原点标记
                c_original_center_marker_colors,        # 白色：完整点云原始中心
                c_rotated_center_marker_colors,         # 粉色：完整点云旋转后中心
                c_final_center_marker_colors,           # 黄色：完整点云最终中心
                p_center_marker_colors,                 # 绿色：部分点云中心
            ])

            comparison = cph.geometry.PointCloud()
            comparison.points = cph.utility.Vector3fVector(comparison_points)
            comparison.colors = cph.utility.Vector3fVector(comparison_colors)

            comparison_path = f"{output_prefix}_alignment_comparison.ply"
            cph.io.write_point_cloud(comparison_path, comparison)
            print(f"\n💾 配准对比点云已保存: {comparison_path}")
            print(f"\n📊 点云颜色说明:")
            print(f"   🟣 紫色点云: 完整点云原始状态（变换前）")
            print(f"   🩷 粉色点云: 完整点云旋转中间态（仅旋转，未平移）")
            print(f"   🩵 青色点云: 完整点云最终状态（旋转+平移）")
            print(f"   🟠 橙色点云: 部分点云（目标）")
            print(f"\n📍 标记点说明:")
            print(f"   🔴 红色球: 世界坐标系原点 (0, 0, 0) - 旋转参考点")
            print(f"   ⚪ 白色球: 完整点云原始中心 ({c_center_original[0]:.2f}, {c_center_original[1]:.2f}, {c_center_original[2]:.2f})")
            print(f"   🩷 粉色球: 完整点云旋转后中心 ({c_center_rotated[0]:.2f}, {c_center_rotated[1]:.2f}, {c_center_rotated[2]:.2f})")
            print(f"   🟡 黄色球: 完整点云最终中心 ({c_center_final[0]:.2f}, {c_center_final[1]:.2f}, {c_center_final[2]:.2f})")
            print(f"   🟢 绿色球: 部分点云中心 ({p_center[0]:.2f}, {p_center[1]:.2f}, {p_center[2]:.2f})")
        else:
            logger.debug("⏭️  跳过保存对比点云（save_comparison_cloud=False）")

        return {
            'transformation': T_c2p,
            'fitness': fitness,
            'rmse': rmse,
            'comparison_cloud_path': comparison_path,
            'computation_time': total_time
        }

    except Exception as e:
        logger.error(f"❌ GPU Color-ICP配准失败: {e}")
        import traceback
        traceback.print_exc()
        return None
