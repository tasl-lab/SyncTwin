#!/usr/bin/env python3
"""
分析GLB文件中的绿色点云方块，计算VGGT归一化坐标到真实世界坐标的scale
"""

import numpy as np
import trimesh
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA

def load_pointcloud_from_glb(glb_path):
    """从GLB文件加载点云"""
    print(f"📂 加载点云: {glb_path}")

    scene = trimesh.load(glb_path, force="scene")
    mesh = next(iter(scene.geometry.values()))
    points = np.asarray(mesh.vertices)

    # 尝试获取颜色信息
    if hasattr(mesh.visual, 'vertex_colors'):
        colors = np.asarray(mesh.visual.vertex_colors)[:, :3]  # RGB
    else:
        colors = np.ones((len(points), 3)) * 128  # 默认灰色

    print(f"  原始点数: {len(points)}")
    print(f"  点云范围: X[{points[:, 0].min():.3f}, {points[:, 0].max():.3f}], "
          f"Y[{points[:, 1].min():.3f}, {points[:, 1].max():.3f}], "
          f"Z[{points[:, 2].min():.3f}, {points[:, 2].max():.3f}]")

    return points, colors

def analyze_color_distribution(colors):
    """分析颜色分布"""
    colors_norm = colors / 255.0

    print(f"🎨 颜色分布分析:")
    print(f"  红色通道: 最小={colors_norm[:, 0].min():.3f}, 最大={colors_norm[:, 0].max():.3f}, 平均={colors_norm[:, 0].mean():.3f}")
    print(f"  绿色通道: 最小={colors_norm[:, 1].min():.3f}, 最大={colors_norm[:, 1].max():.3f}, 平均={colors_norm[:, 1].mean():.3f}")
    print(f"  蓝色通道: 最小={colors_norm[:, 2].min():.3f}, 最大={colors_norm[:, 2].max():.3f}, 平均={colors_norm[:, 2].mean():.3f}")

    # 寻找可能的绿色点
    green_ratio = colors_norm[:, 1] / (colors_norm[:, 0] + colors_norm[:, 2] + 1e-6)
    high_green_mask = green_ratio > 2.0  # 绿色通道是红蓝通道之和的2倍以上

    print(f"  高绿色比例点数: {high_green_mask.sum()}")

    if high_green_mask.sum() > 0:
        high_green_colors = colors_norm[high_green_mask]
        print(f"  高绿色点的颜色范围:")
        print(f"    红色: [{high_green_colors[:, 0].min():.3f}, {high_green_colors[:, 0].max():.3f}]")
        print(f"    绿色: [{high_green_colors[:, 1].min():.3f}, {high_green_colors[:, 1].max():.3f}]")
        print(f"    蓝色: [{high_green_colors[:, 2].min():.3f}, {high_green_colors[:, 2].max():.3f}]")

def detect_green_points(points, colors, green_threshold=0.7, red_blue_threshold=0.3):
    """
    检测绿色点云

    Args:
        points: 点云坐标 (N, 3)
        colors: 点云颜色 (N, 3), 范围 [0, 255]
        green_threshold: 绿色通道阈值
        red_blue_threshold: 红蓝通道阈值

    Returns:
        green_points: 绿色点云坐标
        green_indices: 绿色点的索引
    """
    # 归一化颜色到 [0, 1]
    colors_norm = colors / 255.0

    # 方法1：传统绿色检测
    green_mask1 = (colors_norm[:, 1] > green_threshold) & \
                  (colors_norm[:, 0] < red_blue_threshold) & \
                  (colors_norm[:, 2] < red_blue_threshold)

    # 方法2：绿色比例检测
    green_ratio = colors_norm[:, 1] / (colors_norm[:, 0] + colors_norm[:, 2] + 1e-6)
    green_mask2 = (green_ratio > 2.0) & (colors_norm[:, 1] > 0.3)

    # 方法3：更宽松的绿色检测
    green_mask3 = (colors_norm[:, 1] > colors_norm[:, 0] + 0.2) & \
                  (colors_norm[:, 1] > colors_norm[:, 2] + 0.2) & \
                  (colors_norm[:, 1] > 0.4)

    print(f"🟢 绿色检测结果:")
    print(f"  方法1 (严格): {green_mask1.sum()} 点")
    print(f"  方法2 (比例): {green_mask2.sum()} 点")
    print(f"  方法3 (宽松): {green_mask3.sum()} 点")

    # 选择检测到最多点的方法
    methods = [green_mask1, green_mask2, green_mask3]
    counts = [mask.sum() for mask in methods]
    best_method_idx = np.argmax(counts)

    if counts[best_method_idx] > 0:
        green_mask = methods[best_method_idx]
        print(f"  选择方法{best_method_idx + 1}: {counts[best_method_idx]} 点")
    else:
        # 如果都没检测到，使用最宽松的条件
        green_mask = colors_norm[:, 1] > colors_norm[:, 0] * 1.1
        print(f"  使用最宽松条件: {green_mask.sum()} 点")

    green_indices = np.where(green_mask)[0]
    green_points = points[green_mask]

    print(f"🟢 最终检测到绿色点数: {len(green_points)}")

    if len(green_points) > 0:
        print(f"  绿色点范围: X[{green_points[:, 0].min():.3f}, {green_points[:, 0].max():.3f}], "
              f"Y[{green_points[:, 1].min():.3f}, {green_points[:, 1].max():.3f}], "
              f"Z[{green_points[:, 2].min():.3f}, {green_points[:, 2].max():.3f}]")

    return green_points, green_indices

def analyze_cube_dimensions(green_points):
    """
    分析绿色方块的尺寸

    Args:
        green_points: 绿色点云坐标 (N, 3)

    Returns:
        dimensions: 三个方向的边长 [x_length, y_length, z_length]
        center: 方块中心坐标
    """
    if len(green_points) == 0:
        print("❌ 没有绿色点云，无法分析尺寸")
        return None, None

    # 计算边界框
    min_coords = green_points.min(axis=0)
    max_coords = green_points.max(axis=0)

    # 计算各方向的边长
    dimensions = max_coords - min_coords
    center = (min_coords + max_coords) / 2

    print(f"📏 方块尺寸分析:")
    print(f"  X方向边长: {dimensions[0]:.6f}")
    print(f"  Y方向边长: {dimensions[1]:.6f}")
    print(f"  Z方向边长: {dimensions[2]:.6f}")
    print(f"  边长平均值: {dimensions.mean():.6f}")
    print(f"  方块中心: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")

    return dimensions, center

def analyze_square_edge_lengths(green_points):
    """
    使用PCA分析绿色正方形的四个边长

    Args:
        green_points: 绿色点云坐标

    Returns:
        edge_lengths: 四个边长的列表
        average_edge_length: 四个边长的平均值
        pca_center: PCA分析得到的中心点
    """
    print(f"📐 正方形四个边长精确分析:")

    # 去除离群点
    center_rough = green_points.mean(axis=0)
    distances = np.linalg.norm(green_points - center_rough, axis=1)
    distance_threshold = np.percentile(distances, 95)
    clean_points = green_points[distances <= distance_threshold]

    print(f"  清理后的点数: {len(clean_points)} (原始: {len(green_points)})")

    # PCA分析获得主方向
    pca = PCA(n_components=3)
    pca.fit(clean_points)

    principal_axes = pca.components_
    pca_center = clean_points.mean(axis=0)

    print(f"  主方向解释方差比: {pca.explained_variance_ratio_}")

    # 投影到主成分坐标系
    centered_points = green_points - pca_center
    projected_points = centered_points @ principal_axes.T

    # 在主成分坐标系中计算真实尺寸
    min_proj = np.percentile(projected_points, 1, axis=0)
    max_proj = np.percentile(projected_points, 99, axis=0)
    pca_dimensions = max_proj - min_proj

    # 正方形的四个边长（主要的两个方向各有两条边）
    edge1_length = pca_dimensions[0]  # 第一个主方向的边长
    edge2_length = pca_dimensions[1]  # 第二个主方向的边长

    # 四个边长：正方形有四条边，相对的两条边应该相等
    edge_lengths = [edge1_length, edge2_length, edge1_length, edge2_length]
    average_edge_length = (edge1_length + edge2_length) / 2

    print(f"  第一主方向边长: {edge1_length:.6f}")
    print(f"  第二主方向边长: {edge2_length:.6f}")
    print(f"  厚度: {pca_dimensions[2]:.6f}")
    print(f"  四个边长: [{edge_lengths[0]:.6f}, {edge_lengths[1]:.6f}, {edge_lengths[2]:.6f}, {edge_lengths[3]:.6f}]")
    print(f"  四个边长平均值: {average_edge_length:.6f}")
    print(f"  正方形中心: ({pca_center[0]:.3f}, {pca_center[1]:.3f}, {pca_center[2]:.3f})")

    return edge_lengths, average_edge_length, pca_center

def calculate_scale_factor(measured_dimensions, real_cube_size=0.1):
    """
    计算VGGT归一化坐标到真实世界坐标的scale

    Args:
        measured_dimensions: 测量的方块尺寸 [x, y, z]
        real_cube_size: 真实方块边长 (米)

    Returns:
        scale_factor: 缩放因子
    """
    if measured_dimensions is None:
        return None

    # 计算平均边长
    avg_measured_size = measured_dimensions.mean()

    # 计算缩放因子：真实尺寸 / 测量尺寸
    scale_factor = real_cube_size / avg_measured_size

    print(f"🔢 Scale计算:")
    print(f"  测量的平均边长: {avg_measured_size:.6f}")
    print(f"  真实方块边长: {real_cube_size} m")
    print(f"  Scale因子: {scale_factor:.6f}")
    print(f"  即: 1 VGGT单位 = {scale_factor:.6f} 米")

    return scale_factor

def save_green_cube_with_red_frame_as_glb(points, colors, green_indices, output_path):
    """
    将绿色方块和红色边框一起保存为GLB文件

    Args:
        points: 所有点云坐标
        colors: 所有点云颜色
        green_indices: 绿色点的索引
        output_path: 输出GLB文件路径
    """
    if len(green_indices) == 0:
        print("❌ 没有绿色点云，无法保存GLB文件")
        return False

    # 提取绿色点云
    green_points = points[green_indices]
    green_colors = colors[green_indices]

    print(f"💾 保存绿色方块和红色边框为GLB文件...")
    print(f"  绿色点数: {len(green_points)}")
    print(f"  输出路径: {output_path}")

    try:
        # 创建精确贴合绿色正方形姿态的粗红色轮廓点
        red_frame_points, red_frame_colors = create_thick_square_outline_points(
            green_points, [255, 0, 0], density=80, thickness=0.003
        )

        print(f"  红色边框点数: {len(red_frame_points)}")

        # 合并绿色点云和红色边框
        combined_points = np.vstack([green_points, red_frame_points])
        combined_colors = np.vstack([green_colors, red_frame_colors])

        # 创建合并后的点云对象
        combined_pointcloud = trimesh.points.PointCloud(
            vertices=combined_points,
            colors=combined_colors
        )

        # 保存为GLB文件
        combined_pointcloud.export(output_path)
        print(f"✅ 绿色方块和红色边框GLB文件已保存: {output_path}")
        print(f"  总点数: {len(combined_points)} (绿色: {len(green_points)}, 红框: {len(red_frame_points)})")
        return True

    except Exception as e:
        print(f"❌ 保存GLB文件失败: {e}")
        return False

def find_perfect_square_boundary(green_points, color=[255, 0, 0]):
    """
    完美贴合绿色正方形点云的边界，创建精确的红色边框

    Args:
        green_points: 绿色点云坐标
        color: 线框颜色 [r, g, b]

    Returns:
        vertices: 线框顶点
        edges: 线框边
        colors: 线框颜色
    """
    print(f"  完美贴合分析绿色正方形的边界...")

    # 1. 使用更鲁棒的PCA分析
    # 先去除可能的离群点
    from scipy.spatial.distance import cdist
    center_rough = green_points.mean(axis=0)
    distances = np.linalg.norm(green_points - center_rough, axis=1)
    distance_threshold = np.percentile(distances, 95)  # 保留95%的点
    clean_points = green_points[distances <= distance_threshold]

    print(f"  清理后的点数: {len(clean_points)} (原始: {len(green_points)})")

    # 2. 对清理后的点云进行PCA
    pca = PCA(n_components=3)
    pca.fit(clean_points)

    principal_axes = pca.components_
    center = clean_points.mean(axis=0)

    print(f"  正方形中心: ({center[0]:.6f}, {center[1]:.6f}, {center[2]:.6f})")
    print(f"  主方向解释方差比: {pca.explained_variance_ratio_}")

    # 3. 将所有绿色点投影到主成分坐标系
    centered_points = green_points - center
    projected_points = centered_points @ principal_axes.T

    # 4. 在主成分坐标系中找到真实边界
    # 使用更保守的百分位数来确保完全包含
    percentile_low = 0.5   # 0.5%百分位数
    percentile_high = 99.5  # 99.5%百分位数

    min_proj = np.percentile(projected_points, percentile_low, axis=0)
    max_proj = np.percentile(projected_points, percentile_high, axis=0)
    proj_dimensions = max_proj - min_proj

    print(f"  在主成分坐标系中的真实尺寸:")
    print(f"    主轴1: {proj_dimensions[0]:.6f}")
    print(f"    主轴2: {proj_dimensions[1]:.6f}")
    print(f"    主轴3: {proj_dimensions[2]:.6f}")

    # 5. 使用极小的边距，确保紧贴
    margin_xy = 0.0005    # XY方向极小边距
    margin_z = 0.001      # Z方向稍大边距

    local_vertices = np.array([
        [min_proj[0]-margin_xy, min_proj[1]-margin_xy, min_proj[2]-margin_z],
        [max_proj[0]+margin_xy, min_proj[1]-margin_xy, min_proj[2]-margin_z],
        [max_proj[0]+margin_xy, max_proj[1]+margin_xy, min_proj[2]-margin_z],
        [min_proj[0]-margin_xy, max_proj[1]+margin_xy, min_proj[2]-margin_z],
        [min_proj[0]-margin_xy, min_proj[1]-margin_xy, max_proj[2]+margin_z],
        [max_proj[0]+margin_xy, min_proj[1]-margin_xy, max_proj[2]+margin_z],
        [max_proj[0]+margin_xy, max_proj[1]+margin_xy, max_proj[2]+margin_z],
        [min_proj[0]-margin_xy, max_proj[1]+margin_xy, max_proj[2]+margin_z]
    ])

    # 6. 将顶点转换回原始坐标系
    vertices = (local_vertices @ principal_axes) + center

    # 7. 验证边界框是否正确包含绿色点
    # 将绿色点投影到边界框坐标系，检查是否都在边界内
    green_in_bbox = centered_points @ principal_axes.T
    bbox_min = local_vertices.min(axis=0)
    bbox_max = local_vertices.max(axis=0)

    inside_count = np.sum(
        (green_in_bbox[:, 0] >= bbox_min[0]) & (green_in_bbox[:, 0] <= bbox_max[0]) &
        (green_in_bbox[:, 1] >= bbox_min[1]) & (green_in_bbox[:, 1] <= bbox_max[1]) &
        (green_in_bbox[:, 2] >= bbox_min[2]) & (green_in_bbox[:, 2] <= bbox_max[2])
    )

    print(f"  边界框包含验证: {inside_count}/{len(green_points)} 点在边界框内 ({inside_count/len(green_points)*100:.1f}%)")

    # 8. 定义边界框的12条边
    edges = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 竖直边
    ])

    print(f"  生成了完美贴合绿色正方形的边界框")

    return vertices, edges, color

def create_thick_square_outline_points(green_points, color=[255, 0, 0], density=100, thickness=0.002):
    """
    创建完美贴合绿色正方形边缘的粗红色轮廓点

    Args:
        green_points: 绿色点云坐标
        color: 轮廓颜色 [r, g, b]
        density: 每条边的点密度
        thickness: 线条粗细

    Returns:
        outline_points: 轮廓点坐标
        outline_colors: 轮廓点颜色
    """
    # 获取完美贴合的有向边界框
    vertices, edges, _ = find_perfect_square_boundary(green_points, color)

    # 在每条边上生成密集的粗线点
    outline_points = []
    outline_colors = []

    for edge in edges:
        start_vertex = vertices[edge[0]]
        end_vertex = vertices[edge[1]]

        # 计算边的方向向量
        edge_vector = end_vertex - start_vertex
        edge_length = np.linalg.norm(edge_vector)
        edge_direction = edge_vector / edge_length

        # 计算垂直于边的方向（用于创建粗线）
        # 选择一个不平行于边的向量
        if abs(edge_direction[0]) < 0.9:
            perpendicular_base = np.array([1, 0, 0])
        else:
            perpendicular_base = np.array([0, 1, 0])

        # 计算两个垂直方向
        perp1 = np.cross(edge_direction, perpendicular_base)
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(edge_direction, perp1)
        perp2 = perp2 / np.linalg.norm(perp2)

        # 在边上生成密集点，并在垂直方向上扩展以创建粗线
        for i in range(density):
            t = i / (density - 1)
            center_point = start_vertex + t * edge_vector

            # 在垂直方向上创建多个点以形成粗线
            thickness_steps = 5  # 粗细方向的点数
            for j in range(-thickness_steps, thickness_steps + 1):
                for k in range(-thickness_steps, thickness_steps + 1):
                    offset1 = (j / thickness_steps) * thickness * perp1
                    offset2 = (k / thickness_steps) * thickness * perp2
                    thick_point = center_point + offset1 + offset2
                    outline_points.append(thick_point)
                    outline_colors.append(color)

    return np.array(outline_points), np.array(outline_colors)

def save_scene_with_bounding_box(points, colors, green_indices, output_path):
    """
    保存带有红色边界框的完整场景GLB文件

    Args:
        points: 所有点云坐标
        colors: 所有点云颜色
        green_indices: 绿色点的索引
        output_path: 输出GLB文件路径
    """
    if len(green_indices) == 0:
        print("❌ 没有绿色点云，无法创建边界框")
        return False

    print(f"📦 创建带边界框的场景GLB文件...")
    print(f"  输出路径: {output_path}")

    try:
        # 创建原始点云
        original_pointcloud = trimesh.points.PointCloud(
            vertices=points,
            colors=colors
        )

        # 计算绿色正方形的精确有向边界框
        green_points = points[green_indices]

        # 创建精确贴合绿色正方形姿态的粗红色轮廓点
        line_points, line_colors = create_thick_square_outline_points(
            green_points, [255, 0, 0], density=80, thickness=0.003
        )

        print(f"  精确粗红色边界框线点数: {len(line_points)}")

        # 合并原始点云和边界框线点
        combined_points = np.vstack([points, line_points])
        combined_colors = np.vstack([colors, line_colors])

        # 创建合并后的点云
        combined_pointcloud = trimesh.points.PointCloud(
            vertices=combined_points,
            colors=combined_colors
        )

        # 保存为GLB文件
        combined_pointcloud.export(output_path)
        print(f"✅ 带边界框的场景GLB文件已保存: {output_path}")
        print(f"  总点数: {len(combined_points)} (原始: {len(points)}, 边界框: {len(line_points)})")
        return True

    except Exception as e:
        print(f"❌ 保存带边界框的GLB文件失败: {e}")
        return False

def visualize_green_cube(points, colors, green_indices, save_path=None):
    """
    可视化绿色方块

    Args:
        points: 所有点云坐标
        colors: 所有点云颜色
        green_indices: 绿色点的索引
        save_path: 保存图片的路径
    """
    fig = plt.figure(figsize=(15, 5))

    # 子图1：所有点云
    ax1 = fig.add_subplot(131, projection='3d')
    colors_norm = colors / 255.0
    ax1.scatter(points[:, 0], points[:, 1], points[:, 2],
                c=colors_norm, s=1, alpha=0.6)
    ax1.set_title('所有点云')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')

    # 子图2：绿色点云
    if len(green_indices) > 0:
        green_points = points[green_indices]
        ax2 = fig.add_subplot(132, projection='3d')
        ax2.scatter(green_points[:, 0], green_points[:, 1], green_points[:, 2],
                    c='green', s=2)
        ax2.set_title(f'绿色点云 ({len(green_points)} 点)')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')

        # 子图3：绿色点云的边界框
        ax3 = fig.add_subplot(133, projection='3d')
        ax3.scatter(green_points[:, 0], green_points[:, 1], green_points[:, 2],
                    c='green', s=2, alpha=0.7)

        # 绘制边界框
        min_coords = green_points.min(axis=0)
        max_coords = green_points.max(axis=0)

        # 边界框的8个顶点
        vertices = np.array([
            [min_coords[0], min_coords[1], min_coords[2]],
            [max_coords[0], min_coords[1], min_coords[2]],
            [max_coords[0], max_coords[1], min_coords[2]],
            [min_coords[0], max_coords[1], min_coords[2]],
            [min_coords[0], min_coords[1], max_coords[2]],
            [max_coords[0], min_coords[1], max_coords[2]],
            [max_coords[0], max_coords[1], max_coords[2]],
            [min_coords[0], max_coords[1], max_coords[2]]
        ])

        # 绘制边界框的边
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
            [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
            [0, 4], [1, 5], [2, 6], [3, 7]   # 竖直边
        ]

        for edge in edges:
            points_edge = vertices[edge]
            ax3.plot3D(*points_edge.T, 'r-', linewidth=2)

        ax3.set_title('绿色方块边界框')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 可视化结果已保存: {save_path}")
        plt.close()  # 关闭图形，避免显示
    else:
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='分析GLB文件中的绿色方块并计算scale')
    parser.add_argument('--input', '-i', required=True,
                        help='输入GLB文件路径')
    parser.add_argument('--real_size', '-r', type=float, default=0.1,
                        help='真实方块边长 (米)')
    parser.add_argument('--green_threshold', type=float, default=0.7,
                        help='绿色通道阈值')
    parser.add_argument('--red_blue_threshold', type=float, default=0.3,
                        help='红蓝通道阈值')
    parser.add_argument('--visualize', action='store_true',
                        help='是否显示可视化')
    parser.add_argument('--save_plot', type=str,
                        help='保存可视化图片的路径')
    parser.add_argument('--save_green_glb', type=str,
                        help='保存绿色方块GLB文件的路径')
    parser.add_argument('--save_scene_with_bbox', type=str,
                        help='保存带红色边界框的完整场景GLB文件的路径')

    args = parser.parse_args()

    # 检查文件是否存在
    glb_path = Path(args.input)
    if not glb_path.exists():
        print(f"❌ 文件不存在: {glb_path}")
        return

    print("🚀 开始分析绿色方块...")

    # 1. 加载点云
    points, colors = load_pointcloud_from_glb(glb_path)

    # 1.5. 分析颜色分布
    analyze_color_distribution(colors)

    # 2. 检测绿色点云
    green_points, green_indices = detect_green_points(
        points, colors, args.green_threshold, args.red_blue_threshold)

    if len(green_points) == 0:
        print("❌ 未检测到绿色点云，请调整阈值参数")
        return

    # 3. 分析方块尺寸
    dimensions, center = analyze_cube_dimensions(green_points)

    # 3.5. 精确分析四个边长
    edge_lengths, average_edge_length, pca_center = analyze_square_edge_lengths(green_points)

    # 4. 计算scale因子（使用四个边长的平均值）
    scale_factor = args.real_size / average_edge_length

    print(f"🔢 Scale计算 (基于四个边长平均值):")
    print(f"  四个边长平均值: {average_edge_length:.6f}")
    print(f"  真实方块边长: {args.real_size} m")
    print(f"  Scale因子: {scale_factor:.6f}")
    print(f"  即: 1 VGGT单位 = {scale_factor:.6f} 米")

    # 4.5. Optional debug geometry.
    if args.save_green_glb:
        save_green_cube_with_red_frame_as_glb(
            points, colors, green_indices, args.save_green_glb
        )

    if args.save_scene_with_bbox:
        save_scene_with_bounding_box(
            points, colors, green_indices, args.save_scene_with_bbox
        )

    # 5. 可视化（可选）
    if args.visualize or args.save_plot:
        save_path = args.save_plot if args.save_plot else None
        visualize_green_cube(points, colors, green_indices, save_path)

    # 6. 输出结果
    print("\n" + "="*50)
    print("🎯 最终结果:")
    if scale_factor is not None:
        print(f"  VGGT到真实世界的Scale因子: {scale_factor:.6f} m/unit")
        print(f"  --scale-mm 参数: {scale_factor * 1000.0:.6f}")
    print("="*50)

if __name__ == "__main__":
    main()
