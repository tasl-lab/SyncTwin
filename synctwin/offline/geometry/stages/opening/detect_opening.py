#!/usr/bin/env python3
"""
逐步扩球 + "未命中块"边界取环算法
严格按照指定算法实现空穴开口检测
"""

import numpy as np
import trimesh
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
import json
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from collections import deque

def load_pointcloud_from_glb(glb_path, unit_scale=1.0):
    """从GLB文件加载点云并统一单位"""
    print(f"📂 加载点云: {glb_path}")

    scene = trimesh.load(glb_path, force="scene")
    mesh = next(iter(scene.geometry.values()))
    points = np.asarray(mesh.vertices) * unit_scale

    # 尝试获取颜色信息
    if hasattr(mesh.visual, 'vertex_colors'):
        colors = np.asarray(mesh.visual.vertex_colors)[:, :3]
    else:
        colors = np.ones((len(points), 3)) * 128

    print(f"  原始点数: {len(points)}")
    print(f"  单位缩放: {unit_scale}")
    return points, colors

def fibonacci_sphere_sampling(K):
    """在单位球面上使用Fibonacci螺旋均匀采样K个方向"""
    print(f"🌐 生成 {K} 个Fibonacci球面采样方向桶")

    indices = np.arange(0, K, dtype=float) + 0.5

    # Fibonacci螺旋公式
    theta = np.arccos(1 - 2 * indices / K)  # 极角
    phi = np.pi * (1 + 5**0.5) * indices  # 方位角

    # 转换为笛卡尔坐标
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)

    directions = np.column_stack([x, y, z])
    print(f"  ✅ 方向桶生成完成")
    return directions

def build_spherical_adjacency(directions, k_neighbors=8):
    """构建球面方向桶的KNN邻接图"""
    print(f"🔗 构建球面邻接图 (k={k_neighbors})")

    # 使用KNN构建邻接关系
    nbrs = NearestNeighbors(n_neighbors=k_neighbors+1, algorithm='kd_tree').fit(directions)
    distances, indices = nbrs.kneighbors(directions)

    # 构建邻接表（排除自己）
    adjacency = []
    for i in range(len(directions)):
        neighbors = indices[i][1:]  # 排除自己（第一个）
        adjacency.append(neighbors.tolist())

    avg_neighbors = np.mean([len(adj) for adj in adjacency])
    print(f"  平均每个桶有 {avg_neighbors:.1f} 个邻居")

    return adjacency

def compute_robust_center(points, method='median'):
    """计算鲁棒中心"""
    print(f"📍 计算鲁棒中心 (method={method})")

    if method == 'mean':
        center = np.mean(points, axis=0)
    elif method == 'median':
        center = np.median(points, axis=0)
    else:
        raise ValueError(f"Unknown method: {method}")

    print(f"  鲁棒中心: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    return center

def assign_points_to_buckets(points, center, directions, theta_tol_deg=10):
    """将点分配到方向桶，返回点到桶的映射"""
    print(f"🎯 分配点到方向桶 (角容差={theta_tol_deg}°)")

    theta_tol_rad = np.radians(theta_tol_deg)
    cos_threshold = np.cos(theta_tol_rad)

    # 计算点的方向向量
    relative_vectors = points - center
    distances = np.linalg.norm(relative_vectors, axis=1)
    point_directions = relative_vectors / (distances[:, np.newaxis] + 1e-8)

    # 计算所有点与所有桶方向的余弦相似度
    cos_similarities = np.dot(point_directions, directions.T)

    # 为每个点找到满足角容差的桶
    point_to_buckets = []
    for i in range(len(points)):
        bucket_mask = cos_similarities[i] >= cos_threshold
        bucket_indices = np.where(bucket_mask)[0]
        point_to_buckets.append(bucket_indices.tolist())

    avg_buckets_per_point = np.mean([len(buckets) for buckets in point_to_buckets])
    print(f"  平均每个点分配到 {avg_buckets_per_point:.1f} 个桶")

    return point_to_buckets, distances

def find_connected_components(adjacency, mask):
    """在给定掩码下找连通分量"""
    n = len(adjacency)
    visited = np.zeros(n, dtype=bool)
    components = []

    for i in range(n):
        if mask[i] and not visited[i]:
            # BFS找连通分量
            component = []
            queue = deque([i])
            visited[i] = True

            while queue:
                node = queue.popleft()
                component.append(node)

                for neighbor in adjacency[node]:
                    if mask[neighbor] and not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

            components.append(component)

    return components

def progressive_sphere_expansion(points, center, directions, adjacency, point_to_buckets, distances,
                                voxel=0.005, r_max=None, stability_rounds=3, stability_threshold=0.01):
    """逐步扩球检测开口"""
    print(f"📈 逐步扩球检测 (voxel={voxel}, 稳定性检查={stability_rounds}轮)")

    K = len(directions)
    hit = np.zeros(K, dtype=bool)
    r_min = np.full(K, np.inf)

    # 参数设置 - 根据实际点云分布调整起始半径
    min_distance = np.min(distances[distances > 0])  # 排除距离为0的点
    r0 = max(2 * voxel, min_distance * 0.5)  # 确保起始半径合理
    dr = 1 * voxel
    if r_max is None:
        r_max = np.max(distances)

    print(f"  最小距离: {min_distance:.3f}")
    print(f"  起始半径: {r0:.3f}, 步长: {dr:.3f}, 最大半径: {r_max:.3f}")

    # 按距离排序点的索引
    sorted_indices = np.argsort(distances)

    # 记录历史
    radius_history = []
    largest_component_size_history = []

    current_radius = r0
    point_idx = 0

    while current_radius <= r_max:
        # 找到新进入球内的点
        new_points = []
        while point_idx < len(sorted_indices) and distances[sorted_indices[point_idx]] <= current_radius:
            new_points.append(sorted_indices[point_idx])
            point_idx += 1

        # 更新命中状态
        for pt_idx in new_points:
            pt_distance = distances[pt_idx]
            bucket_list = point_to_buckets[pt_idx]

            for bucket_idx in bucket_list:
                if not hit[bucket_idx]:
                    hit[bucket_idx] = True
                    r_min[bucket_idx] = pt_distance
                else:
                    r_min[bucket_idx] = min(r_min[bucket_idx], pt_distance)

        # 计算未命中集合的连通分量
        unhit_mask = ~hit
        components = find_connected_components(adjacency, unhit_mask)

        if len(components) > 0:
            largest_component = max(components, key=len)
            largest_size = len(largest_component)
        else:
            largest_size = 0

        # 记录历史
        radius_history.append(current_radius)
        largest_component_size_history.append(largest_size)

        # 每隔一定步数输出进度
        if len(radius_history) % 20 == 0:
            coverage_rate = np.mean(hit)
            print(f"    半径 {current_radius:.3f}: 覆盖率 {coverage_rate:.3f}, 最大未命中块 {largest_size}")

        # 稳定性检查 - 只有在有足够覆盖率时才检查稳定性
        coverage_rate = np.mean(hit)
        if len(largest_component_size_history) >= stability_rounds and coverage_rate > 0.5:
            recent_sizes = largest_component_size_history[-stability_rounds:]
            max_size = max(recent_sizes)
            min_size = min(recent_sizes)
            if len(set(recent_sizes)) == 1 or (max_size - min_size) / max(max_size, 1) < stability_threshold:
                print(f"    稳定性达到，在半径 {current_radius:.3f} 处停止")
                break

        current_radius += dr

    final_coverage = np.mean(hit)
    print(f"  最终覆盖率: {final_coverage:.3f}")
    print(f"  未覆盖桶数: {np.sum(~hit)} / {K}")

    return hit, r_min, radius_history, largest_component_size_history

def generate_fine_buckets_around_boundary(directions, boundary_buckets, refinement_factor=4):
    """在边界桶附近生成更精细的子桶"""
    print(f"🔬 在边界桶附近生成精细子桶 (细化因子={refinement_factor})")

    fine_directions = []
    fine_to_coarse_mapping = []

    for boundary_idx in boundary_buckets:
        boundary_dir = directions[boundary_idx]

        # 在该方向周围生成精细的子方向
        # 使用更大的扰动范围
        for i in range(refinement_factor):
            for j in range(refinement_factor):
                # 生成更大的扰动
                theta_offset = (i - refinement_factor/2) * 0.1  # 增大角度偏移
                phi_offset = (j - refinement_factor/2) * 0.1

                # 将方向转换为球坐标
                r = np.linalg.norm(boundary_dir)
                theta = np.arccos(np.clip(boundary_dir[2] / r, -1, 1))
                phi = np.arctan2(boundary_dir[1], boundary_dir[0])

                # 添加偏移
                new_theta = np.clip(theta + theta_offset, 0, np.pi)
                new_phi = phi + phi_offset

                # 转换回笛卡尔坐标
                new_dir = np.array([
                    np.sin(new_theta) * np.cos(new_phi),
                    np.sin(new_theta) * np.sin(new_phi),
                    np.cos(new_theta)
                ])

                # 归一化
                new_dir = new_dir / np.linalg.norm(new_dir)

                fine_directions.append(new_dir)
                fine_to_coarse_mapping.append(boundary_idx)

    fine_directions = np.array(fine_directions)
    print(f"  生成了 {len(fine_directions)} 个精细子桶")

    return fine_directions, fine_to_coarse_mapping

def find_rim_points_comprehensive(points, center, directions, boundary_buckets,
                                 distances, theta_tol_deg=15, method='both'):
    """全面寻找边缘环点，确保每个边界桶方向都有对应的边缘点"""
    print(f"🎯 全面寻找边缘环点 (方法={method}, 边界桶数={len(boundary_buckets)})")

    theta_tol_rad = np.radians(theta_tol_deg)
    cos_threshold = np.cos(theta_tol_rad)

    # 计算点的方向向量
    relative_vectors = points - center
    point_directions = relative_vectors / (distances[:, np.newaxis] + 1e-8)

    rim_point_indices = []
    boundary_coverage = {}  # 记录每个边界桶是否找到了边缘点

    if method in ['direct', 'both']:
        print("  方法1: 直接从边界桶方向找最近点")

        for boundary_idx in boundary_buckets:
            boundary_dir = directions[boundary_idx]
            boundary_coverage[boundary_idx] = False

            # 计算所有点与该边界方向的余弦相似度
            cos_similarities = np.dot(point_directions, boundary_dir)

            # 逐步放宽角容差，直到找到点
            for tolerance_multiplier in [1.0, 1.5, 2.0, 3.0]:
                current_threshold = np.cos(theta_tol_rad * tolerance_multiplier)
                valid_mask = cos_similarities >= current_threshold
                valid_indices = np.where(valid_mask)[0]

                if len(valid_indices) > 0:
                    # 在这些点中找距离最大的几个（边缘点通常在外围）
                    valid_distances = distances[valid_indices]
                    # 取距离最大的前几个点
                    top_k = min(2, len(valid_indices))
                    top_indices = valid_indices[np.argsort(valid_distances)[-top_k:]]
                    rim_point_indices.extend(top_indices)
                    boundary_coverage[boundary_idx] = True
                    break

            if not boundary_coverage[boundary_idx]:
                print(f"    ⚠️  边界桶 {boundary_idx} 未找到对应边缘点")

    if method in ['fine', 'both']:
        print("  方法2: 使用精细子桶找边缘点")

        # 为每个边界桶生成精细子桶
        for boundary_idx in boundary_buckets:
            if method == 'both' and boundary_coverage.get(boundary_idx, False):
                continue  # 如果直接方法已经找到，跳过

            boundary_dir = directions[boundary_idx]

            # 为单个边界桶生成精细子方向
            fine_dirs_for_bucket = []
            refinement_factor = 5  # 增加精细度

            for i in range(refinement_factor):
                for j in range(refinement_factor):
                    # 生成更密集的扰动
                    theta_offset = (i - refinement_factor/2) * 0.05
                    phi_offset = (j - refinement_factor/2) * 0.05

                    # 将方向转换为球坐标
                    r = np.linalg.norm(boundary_dir)
                    theta = np.arccos(np.clip(boundary_dir[2] / r, -1, 1))
                    phi = np.arctan2(boundary_dir[1], boundary_dir[0])

                    # 添加偏移
                    new_theta = np.clip(theta + theta_offset, 0, np.pi)
                    new_phi = phi + phi_offset

                    # 转换回笛卡尔坐标
                    new_dir = np.array([
                        np.sin(new_theta) * np.cos(new_phi),
                        np.sin(new_theta) * np.sin(new_phi),
                        np.cos(new_theta)
                    ])

                    # 归一化
                    new_dir = new_dir / np.linalg.norm(new_dir)
                    fine_dirs_for_bucket.append(new_dir)

            # 在精细子方向中寻找边缘点
            bucket_rim_indices = []
            for fine_dir in fine_dirs_for_bucket:
                cos_similarities = np.dot(point_directions, fine_dir)

                # 使用更宽松的角容差
                for tolerance_multiplier in [1.0, 2.0, 3.0]:
                    current_threshold = np.cos(theta_tol_rad * tolerance_multiplier)
                    valid_mask = cos_similarities >= current_threshold
                    valid_indices = np.where(valid_mask)[0]

                    if len(valid_indices) > 0:
                        # 找距离最大的点
                        valid_distances = distances[valid_indices]
                        max_dist_idx = valid_indices[np.argmax(valid_distances)]
                        bucket_rim_indices.append(max_dist_idx)
                        break

            if len(bucket_rim_indices) > 0:
                # 去重并添加到总列表
                bucket_rim_indices = list(set(bucket_rim_indices))
                rim_point_indices.extend(bucket_rim_indices)
                boundary_coverage[boundary_idx] = True
                print(f"    ✅ 边界桶 {boundary_idx} 找到 {len(bucket_rim_indices)} 个边缘点")
            else:
                print(f"    ❌ 边界桶 {boundary_idx} 仍未找到边缘点")

    # 去重
    rim_point_indices = list(set(rim_point_indices))
    rim_points = points[rim_point_indices]

    # 统计覆盖情况
    covered_buckets = sum(boundary_coverage.values())
    coverage_rate = covered_buckets / len(boundary_buckets) if boundary_buckets else 0

    print(f"  边界桶覆盖率: {covered_buckets}/{len(boundary_buckets)} ({coverage_rate:.1%})")
    print(f"  找到边缘环点数: {len(rim_points)}")

    return rim_points, rim_point_indices

def extract_opening_boundary_and_rim_improved(directions, adjacency, hit, r_min, points, center,
                                            point_to_buckets, distances, delta_r=0.01,
                                            rim_method='both'):
    """改进的边缘环提取：支持直接方法和精细子桶方法"""
    print(f"🔍 改进的边缘环提取 (方法={rim_method})...")

    # 找到未命中的连通分量
    unhit_mask = ~hit
    components = find_connected_components(adjacency, unhit_mask)

    if len(components) == 0:
        print("  ❌ 没有未命中的连通分量")
        return None, None, None, None, None

    # 选择最大连通分量作为开口区域
    largest_component = max(components, key=len)
    opening_dirs = set(largest_component)

    print(f"  找到 {len(components)} 个未命中连通分量")
    print(f"  最大分量（开口区域）包含 {len(largest_component)} 个桶")

    # 找边界桶：未命中且与已命中桶相邻
    boundary_buckets = []
    for bucket_idx in largest_component:
        for neighbor_idx in adjacency[bucket_idx]:
            if hit[neighbor_idx]:  # 有已命中的邻居
                boundary_buckets.append(bucket_idx)
                break

    boundary_buckets = list(set(boundary_buckets))  # 去重
    print(f"  边界桶数: {len(boundary_buckets)}")

    # 使用全面的方法找边缘环点
    rim_points, rim_point_indices = find_rim_points_comprehensive(
        points, center, directions, boundary_buckets, distances,
        theta_tol_deg=12, method=rim_method
    )

    # 计算开口轴向（参考用）
    opening_directions = directions[largest_component]
    opening_axis = np.mean(opening_directions, axis=0)
    opening_axis = opening_axis / np.linalg.norm(opening_axis)

    print(f"  开口轴向: ({opening_axis[0]:.3f}, {opening_axis[1]:.3f}, {opening_axis[2]:.3f})")

    return opening_dirs, boundary_buckets, rim_points, rim_point_indices, opening_axis

def fit_opening_plane(rim_points):
    """对边缘环点拟合平面（可选，仅用于可视化）"""
    if len(rim_points) < 3:
        return None, None

    # 计算中心点
    center = np.mean(rim_points, axis=0)

    # 中心化
    centered_points = rim_points - center

    # SVD拟合平面
    U, S, Vt = np.linalg.svd(centered_points, full_matrices=False)
    normal = Vt[-1]  # 最小奇异值对应的向量

    return center, normal

def save_results(points, colors, center, opening_axis, rim_points, rim_point_indices,
                opening_dirs, boundary_buckets, directions, hit, r_min,
                output_dir, base_name):
    """保存所有结果"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    print(f"💾 保存结果到: {output_dir}")

    # 1. 保存开口检测结果点云
    detection_colors = np.copy(colors)

    # 标记边缘环点为红色
    if len(rim_point_indices) > 0:
        detection_colors[rim_point_indices] = [255, 0, 0]

    pcd_detection = o3d.geometry.PointCloud()
    pcd_detection.points = o3d.utility.Vector3dVector(points)
    pcd_detection.colors = o3d.utility.Vector3dVector(detection_colors / 255.0)

    detection_path = output_dir / f"{base_name}_opening_detection.ply"
    o3d.io.write_point_cloud(str(detection_path), pcd_detection)
    print(f"  ✅ 开口检测结果: {detection_path}")

    # 2. 保存边缘环点
    if len(rim_points) > 0:
        pcd_rim = o3d.geometry.PointCloud()
        pcd_rim.points = o3d.utility.Vector3dVector(rim_points)
        pcd_rim.colors = o3d.utility.Vector3dVector(np.tile([1, 0, 0], (len(rim_points), 1)))

        rim_path = output_dir / f"{base_name}_rim_points.ply"
        o3d.io.write_point_cloud(str(rim_path), pcd_rim)
        print(f"  ✅ 边缘环点: {rim_path}")

    # 3. 保存JSON结果
    result_data = {
        "algorithm": "progressive_sphere_expansion_rim_based",
        "center": center.tolist(),
        "opening_axis": opening_axis.tolist() if opening_axis is not None else None,
        "rim_points_count": len(rim_points),
        "opening_dirs_count": len(opening_dirs) if opening_dirs else 0,
        "boundary_buckets_count": len(boundary_buckets) if boundary_buckets else 0,
        "total_direction_buckets": len(directions),
        "coverage_rate": float(np.mean(hit)),
        "total_points": len(points)
    }

    json_path = output_dir / f"{base_name}_opening_info.json"
    with open(json_path, 'w') as f:
        json.dump(result_data, f, indent=2)
    print(f"  ✅ 开口信息: {json_path}")

def main():
    parser = argparse.ArgumentParser(description="逐步扩球 + 未命中块边界取环算法")
    parser.add_argument('input_glb', help="输入GLB文件路径")
    parser.add_argument('--output_dir', default='opening_rim_results', help="输出目录")
    parser.add_argument('--unit_scale', type=float, default=1.0, help="单位缩放因子")
    parser.add_argument('--K', type=int, default=4000, help="方向桶数量")
    parser.add_argument('--theta_tol', type=float, default=10, help="角容差（度）")
    parser.add_argument('--voxel', type=float, default=0.005, help="体素大小")
    parser.add_argument('--delta_r', type=float, default=0.01, help="命中半径带宽")
    parser.add_argument('--k_neighbors', type=int, default=8, help="球面邻接KNN数")
    parser.add_argument('--rim_method', choices=['direct', 'fine', 'both'], default='both',
                       help="边缘环提取方法: direct=直接找最近点, fine=精细子桶, both=两种方法结合")

    args = parser.parse_args()

    print("🚀 开始逐步扩球开口检测...")

    # 1. 加载点云
    points, colors = load_pointcloud_from_glb(args.input_glb, args.unit_scale)

    # 2. 计算鲁棒中心
    center = compute_robust_center(points)

    # 3. 生成方向桶
    directions = fibonacci_sphere_sampling(args.K)

    # 4. 构建球面邻接图
    adjacency = build_spherical_adjacency(directions, args.k_neighbors)

    # 5. 分配点到桶
    point_to_buckets, distances = assign_points_to_buckets(points, center, directions, args.theta_tol)

    # 6. 逐步扩球检测
    hit, r_min, radius_history, size_history = progressive_sphere_expansion(
        points, center, directions, adjacency, point_to_buckets, distances, args.voxel
    )

    # 7. 提取开口边界和边缘环（改进方法）
    opening_dirs, boundary_buckets, rim_points, rim_point_indices, opening_axis = extract_opening_boundary_and_rim_improved(
        directions, adjacency, hit, r_min, points, center, point_to_buckets, distances,
        args.delta_r, rim_method=args.rim_method
    )

    if opening_dirs is None:
        print("❌ 未检测到开口")
        return

    # 8. 可选：拟合开口平面
    if len(rim_points) > 0:
        plane_center, plane_normal = fit_opening_plane(rim_points)
        if plane_center is not None:
            print(f"  开口平面中心: ({plane_center[0]:.3f}, {plane_center[1]:.3f}, {plane_center[2]:.3f})")
            print(f"  开口平面法向: ({plane_normal[0]:.3f}, {plane_normal[1]:.3f}, {plane_normal[2]:.3f})")

    # 9. 保存结果
    base_name = Path(args.input_glb).stem
    save_results(points, colors, center, opening_axis, rim_points,
                rim_point_indices, opening_dirs, boundary_buckets,
                directions, hit, r_min, args.output_dir, base_name)

    print(f"\n📊 检测结果:")
    print(f"鲁棒中心: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    if opening_axis is not None:
        print(f"开口轴向: ({opening_axis[0]:.3f}, {opening_axis[1]:.3f}, {opening_axis[2]:.3f})")
    print(f"边缘环点数: {len(rim_points) if rim_points is not None else 0}")
    print(f"开口方向桶数: {len(opening_dirs) if opening_dirs else 0}")
    print(f"边界桶数: {len(boundary_buckets) if boundary_buckets else 0}")
    print(f"覆盖率: {np.mean(hit):.3f}")

    print(f"\n🎉 检测完成！结果保存在: {args.output_dir}")

if __name__ == "__main__":
    main()
