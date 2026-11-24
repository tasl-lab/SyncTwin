#!/usr/bin/env python3
"""
改进的空腔处理脚本：
1. 修正补全位置：在边缘环最内侧区域补全
2. 添加散点降噪：去除飘在物体附近的噪音点
"""

import numpy as np
import open3d as o3d
import json
import argparse
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

def load_rim_detection_results(result_dir):
    """加载边缘环检测结果"""
    result_dir = Path(result_dir)

    print(f"📂 加载边缘环检测结果: {result_dir}")

    # 查找文件
    detection_ply = None
    rim_ply = None
    info_json = None

    for file in result_dir.glob("*"):
        if "opening_detection.ply" in file.name:
            detection_ply = file
        elif "rim_points.ply" in file.name:
            rim_ply = file
        elif "opening_info.json" in file.name:
            info_json = file

    # 加载主点云
    if detection_ply and detection_ply.exists():
        pcd_main = o3d.io.read_point_cloud(str(detection_ply))
        main_points = np.asarray(pcd_main.points)
        main_colors = np.asarray(pcd_main.colors)
        print(f"  ✅ 主点云: {len(main_points)} 点")
    else:
        raise FileNotFoundError("未找到主检测结果文件")

    # 加载边缘环点
    if rim_ply and rim_ply.exists():
        pcd_rim = o3d.io.read_point_cloud(str(rim_ply))
        rim_points = np.asarray(pcd_rim.points)
        print(f"  ✅ 边缘环点: {len(rim_points)} 点")
    else:
        raise FileNotFoundError("未找到边缘环点文件")

    # 加载信息
    if info_json and info_json.exists():
        with open(info_json, 'r') as f:
            info = json.load(f)
        print(f"  ✅ 开口信息已加载")
    else:
        raise FileNotFoundError("未找到开口信息文件")

    return main_points, main_colors, rim_points, info

def fit_plane_to_rim_points(rim_points):
    """对边缘环点拟合平面"""
    print(f"📐 拟合边缘环平面...")

    if len(rim_points) < 3:
        raise ValueError("边缘环点数量不足，无法拟合平面")

    # 计算中心点
    center = np.mean(rim_points, axis=0)

    # 中心化点云
    centered_points = rim_points - center

    # 使用PCA拟合平面
    pca = PCA(n_components=3)
    pca.fit(centered_points)

    # 平面法向量（最小主成分）
    normal = pca.components_[-1]

    # 确保法向量指向正确方向（向上）
    if normal[2] < 0:
        normal = -normal

    print(f"  平面中心: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    print(f"  平面法向: ({normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f})")

    # 计算平面方程: ax + by + cz + d = 0
    d = -np.dot(normal, center)

    return center, normal, d

def identify_table_noise_points(points, plane_center, plane_normal, plane_d, thickness=0.02):
    """识别桌面噪音点（在平面体内的点）"""
    print(f"🔍 识别桌面噪音点 (平面厚度={thickness})")

    # 计算所有点到平面的距离
    distances_to_plane = np.abs(np.dot(points, plane_normal) + plane_d) / np.linalg.norm(plane_normal)

    # 在平面厚度范围内的点被认为是桌面噪音
    table_noise_mask = distances_to_plane <= thickness
    table_noise_indices = np.where(table_noise_mask)[0]

    print(f"  识别到桌面噪音点: {len(table_noise_indices)} 个")

    return table_noise_indices, table_noise_mask

def remove_table_noise(points, colors, table_noise_mask):
    """去除桌面噪音点"""
    print(f"🧹 去除桌面噪音点...")

    clean_mask = ~table_noise_mask
    clean_points = points[clean_mask]
    clean_colors = colors[clean_mask]

    print(f"  原始点数: {len(points)}")
    print(f"  清洁点数: {len(clean_points)}")
    print(f"  去除点数: {len(points) - len(clean_points)}")

    return clean_points, clean_colors

def generate_rim_convex_hull_2d(rim_points, plane_center, plane_normal):
    """在平面上生成边缘环的2D凸包"""
    print(f"🔺 生成边缘环2D凸包...")

    # 构建平面坐标系
    if abs(plane_normal[2]) < 0.9:
        u = np.cross(plane_normal, [0, 0, 1])
    else:
        u = np.cross(plane_normal, [1, 0, 0])

    u = u / np.linalg.norm(u)
    v = np.cross(plane_normal, u)
    v = v / np.linalg.norm(v)

    # 将边缘环点投影到平面坐标系
    rim_relative = rim_points - plane_center
    rim_2d = np.column_stack([
        np.dot(rim_relative, u),
        np.dot(rim_relative, v)
    ])

    # 计算2D凸包
    hull_2d = ConvexHull(rim_2d)
    hull_vertices_2d = rim_2d[hull_2d.vertices]

    print(f"  凸包顶点数: {len(hull_vertices_2d)}")

    return hull_vertices_2d, u, v

def find_cavity_bottom_plane(rim_points, clean_points, plane_normal, offset_distance=0.01):
    """找到空腔底部平面位置（在边缘环内侧最深处）"""
    print(f"🔍 寻找空腔底部位置...")

    # 计算边缘环的平均Z坐标作为参考
    rim_center = np.mean(rim_points, axis=0)

    # 沿法向量向下搜索，找到空腔内部最深的点
    # 首先找到在边缘环内侧的点
    rim_center_2d = rim_center[:2]  # 只考虑XY平面

    # 计算所有清洁点到边缘环中心的距离
    clean_points_2d = clean_points[:, :2]
    distances_to_rim_center = np.linalg.norm(clean_points_2d - rim_center_2d, axis=1)

    # 计算边缘环的平均半径
    rim_points_2d = rim_points[:, :2]
    rim_distances = np.linalg.norm(rim_points_2d - rim_center_2d, axis=1)
    avg_rim_radius = np.mean(rim_distances)

    # 找到在边缘环内侧的点（距离小于平均半径的80%）
    inside_mask = distances_to_rim_center < (avg_rim_radius * 0.8)
    inside_points = clean_points[inside_mask]

    if len(inside_points) > 0:
        # 找到内侧点中Z坐标最小的点（最深处）
        min_z = np.min(inside_points[:, 2])
        cavity_bottom_z = min_z - offset_distance

        # 底部平面中心位置
        bottom_center = rim_center.copy()
        bottom_center[2] = cavity_bottom_z

        print(f"  边缘环中心Z: {rim_center[2]:.3f}")
        print(f"  空腔内侧最深Z: {min_z:.3f}")
        print(f"  补全底部Z: {cavity_bottom_z:.3f}")
        print(f"  补全深度: {rim_center[2] - cavity_bottom_z:.3f}")

        return bottom_center, cavity_bottom_z
    else:
        # 如果没找到内侧点，使用边缘环中心向下偏移
        cavity_bottom_z = rim_center[2] - 0.02  # 默认向下2cm
        bottom_center = rim_center.copy()
        bottom_center[2] = cavity_bottom_z

        print(f"  未找到内侧点，使用默认偏移")
        print(f"  补全底部Z: {cavity_bottom_z:.3f}")

        return bottom_center, cavity_bottom_z

def generate_cavity_fill_points_corrected(rim_points, clean_points, plane_center, plane_normal,
                                        table_thickness=0.02, density=0.005, shrink_factor=0.7):
    """修正的空腔填充点生成：在边缘环最内侧区域补全"""
    print(f"🔧 生成修正的空腔填充点云 (密度={density}, 厚度={table_thickness}, 收缩={shrink_factor})")

    # 1. 找到空腔底部位置
    bottom_center, bottom_z = find_cavity_bottom_plane(rim_points, clean_points, plane_normal)

    # 2. 生成边缘环的2D凸包
    hull_vertices_2d, u, v = generate_rim_convex_hull_2d(rim_points, plane_center, plane_normal)

    # 3. 收缩凸包
    if shrink_factor < 1.0:
        hull_center_2d = np.mean(hull_vertices_2d, axis=0)
        shrunk_vertices_2d = hull_center_2d + shrink_factor * (hull_vertices_2d - hull_center_2d)
        hull_vertices_2d = shrunk_vertices_2d
        print(f"  凸包收缩因子: {shrink_factor}")

    # 4. 计算2D边界框
    min_x, min_y = np.min(hull_vertices_2d, axis=0)
    max_x, max_y = np.max(hull_vertices_2d, axis=0)

    # 5. 生成2D网格点
    x_range = np.arange(min_x, max_x, density)
    y_range = np.arange(min_y, max_y, density)
    xx, yy = np.meshgrid(x_range, y_range)
    grid_2d = np.column_stack([xx.ravel(), yy.ravel()])

    # 6. 检查哪些网格点在收缩后的凸包内
    from matplotlib.path import Path
    hull_path = Path(hull_vertices_2d)
    inside_mask = hull_path.contains_points(grid_2d)
    inside_points_2d = grid_2d[inside_mask]

    # 7. 生成厚度层数（从底部向上）
    num_layers = max(1, int(table_thickness / density))
    layer_heights = np.linspace(0, table_thickness, num_layers)

    print(f"  生成 {num_layers} 层填充点，从Z={bottom_z:.3f}开始")

    # 8. 将2D点转换回3D空间，在底部位置生成填充点
    fill_points_3d = []
    for layer_height in layer_heights:
        for point_2d in inside_points_2d:
            # 在底部平面上的3D位置
            base_point_3d = bottom_center + point_2d[0] * u + point_2d[1] * v

            # 沿法向量向上偏移（填充空腔）
            fill_point_3d = base_point_3d + layer_height * plane_normal
            fill_points_3d.append(fill_point_3d)

    fill_points_3d = np.array(fill_points_3d)

    print(f"  2D基础点数: {len(inside_points_2d)}")
    print(f"  总填充点数: {len(fill_points_3d)}")

    return fill_points_3d

def remove_scattered_noise_points(points, colors, min_neighbors=5, radius=0.01):
    """去除散点噪音：飘在物体附近的孤立点"""
    print(f"🧹 去除散点噪音 (最小邻居数={min_neighbors}, 搜索半径={radius})")

    if len(points) == 0:
        return points, colors

    # 使用Open3D的统计离群点去除
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # 方法1: 统计离群点去除
    pcd_clean, outlier_indices = pcd.remove_statistical_outlier(
        nb_neighbors=20, std_ratio=2.0
    )

    # 方法2: 半径离群点去除
    pcd_clean2, outlier_indices2 = pcd_clean.remove_radius_outlier(
        nb_points=min_neighbors, radius=radius
    )

    # 获取最终的清洁点
    final_points = np.asarray(pcd_clean2.points)

    # 找到保留的点的索引
    if len(final_points) > 0:
        # 通过距离匹配找到保留的点的原始索引
        distances = cdist(final_points, points)
        retained_indices = np.argmin(distances, axis=1)

        # 去重
        retained_indices = np.unique(retained_indices)
        final_colors = colors[retained_indices]
    else:
        retained_indices = np.array([])
        final_colors = np.array([]).reshape(0, 3)

    removed_count = len(points) - len(final_points)
    print(f"  原始点数: {len(points)}")
    print(f"  清洁点数: {len(final_points)}")
    print(f"  去除散点: {removed_count}")

    return final_points, final_colors

def save_processed_results(clean_points, clean_colors, table_noise_points, fill_points,
                          scattered_noise_points, output_dir, base_name):
    """保存处理结果"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    print(f"💾 保存处理结果到: {output_dir}")

    # 1. 保存清洁点云（去除桌面噪音）
    if len(clean_points) > 0:
        pcd_clean = o3d.geometry.PointCloud()
        pcd_clean.points = o3d.utility.Vector3dVector(clean_points)
        pcd_clean.colors = o3d.utility.Vector3dVector(clean_colors)

        clean_path = output_dir / f"{base_name}_clean_no_table_noise.ply"
        o3d.io.write_point_cloud(str(clean_path), pcd_clean)
        print(f"  ✅ 清洁点云: {clean_path}")

    # 2. 保存桌面噪音点
    if len(table_noise_points) > 0:
        pcd_noise = o3d.geometry.PointCloud()
        pcd_noise.points = o3d.utility.Vector3dVector(table_noise_points)
        pcd_noise.colors = o3d.utility.Vector3dVector(np.tile([1, 0, 0], (len(table_noise_points), 1)))

        noise_path = output_dir / f"{base_name}_table_noise_points.ply"
        o3d.io.write_point_cloud(str(noise_path), pcd_noise)
        print(f"  ✅ 桌面噪音点: {noise_path}")

    # 3. 保存填充点云
    if len(fill_points) > 0:
        pcd_fill = o3d.geometry.PointCloud()
        pcd_fill.points = o3d.utility.Vector3dVector(fill_points)
        pcd_fill.colors = o3d.utility.Vector3dVector(np.tile([0, 1, 0], (len(fill_points), 1)))

        fill_path = output_dir / f"{base_name}_cavity_fill_points.ply"
        o3d.io.write_point_cloud(str(fill_path), pcd_fill)
        print(f"  ✅ 空腔填充点: {fill_path}")

    # 4. 保存散点噪音
    if len(scattered_noise_points) > 0:
        pcd_scattered = o3d.geometry.PointCloud()
        pcd_scattered.points = o3d.utility.Vector3dVector(scattered_noise_points)
        pcd_scattered.colors = o3d.utility.Vector3dVector(np.tile([1, 0.5, 0], (len(scattered_noise_points), 1)))

        scattered_path = output_dir / f"{base_name}_scattered_noise_points.ply"
        o3d.io.write_point_cloud(str(scattered_path), pcd_scattered)
        print(f"  ✅ 散点噪音: {scattered_path}")

    # 5. 保存补全后的完整点云
    if len(clean_points) > 0 and len(fill_points) > 0:
        complete_points = np.vstack([clean_points, fill_points])
        complete_colors = np.vstack([clean_colors, np.tile([0, 1, 0], (len(fill_points), 1))])

        pcd_complete = o3d.geometry.PointCloud()
        pcd_complete.points = o3d.utility.Vector3dVector(complete_points)
        pcd_complete.colors = o3d.utility.Vector3dVector(complete_colors)

        complete_path = output_dir / f"{base_name}_complete_filled.ply"
        o3d.io.write_point_cloud(str(complete_path), pcd_complete)
        print(f"  ✅ 补全点云: {complete_path}")

def main():
    parser = argparse.ArgumentParser(description="改进的空腔处理：修正补全位置+散点降噪")
    parser.add_argument('rim_result_dir', help="边缘环检测结果目录")
    parser.add_argument('--output_dir', default='processed_cavity_results', help="输出目录")
    parser.add_argument('--plane_thickness', type=float, default=0.02, help="平面厚度（米）")
    parser.add_argument('--fill_density', type=float, default=0.005, help="填充点密度（米）")
    parser.add_argument('--shrink_factor', type=float, default=0.7, help="填充区域收缩因子（0-1）")
    parser.add_argument('--min_neighbors', type=int, default=5, help="散点降噪最小邻居数")
    parser.add_argument('--noise_radius', type=float, default=0.01, help="散点降噪搜索半径")

    args = parser.parse_args()

    print("🚀 开始改进的空腔处理...")

    try:
        # 1. 加载边缘环检测结果
        main_points, main_colors, rim_points, info = load_rim_detection_results(args.rim_result_dir)

        # 2. 拟合边缘环平面
        plane_center, plane_normal, plane_d = fit_plane_to_rim_points(rim_points)

        # 3. 识别桌面噪音点
        table_noise_indices, table_noise_mask = identify_table_noise_points(
            main_points, plane_center, plane_normal, plane_d, args.plane_thickness
        )

        # 4. 去除桌面噪音
        clean_points, clean_colors = remove_table_noise(main_points, main_colors, table_noise_mask)

        # 5. 生成修正的空腔填充点
        fill_points = generate_cavity_fill_points_corrected(
            rim_points, clean_points, plane_center, plane_normal,
            args.plane_thickness, args.fill_density, args.shrink_factor
        )

        # 6. 去除散点噪音
        final_clean_points, final_clean_colors = remove_scattered_noise_points(
            clean_points, clean_colors, args.min_neighbors, args.noise_radius
        )

        # 计算被去除的散点噪音
        if len(final_clean_points) < len(clean_points):
            # 找到被去除的点
            distances = cdist(clean_points, final_clean_points)
            min_distances = np.min(distances, axis=1)
            scattered_noise_mask = min_distances > args.noise_radius
            scattered_noise_points = clean_points[scattered_noise_mask]
        else:
            scattered_noise_points = np.array([]).reshape(0, 3)

        # 7. 保存所有结果
        base_name = Path(args.rim_result_dir).name
        table_noise_points = main_points[table_noise_indices]

        save_processed_results(
            final_clean_points, final_clean_colors, table_noise_points, fill_points,
            scattered_noise_points, args.output_dir, base_name
        )

        print(f"\n📊 处理结果:")
        print(f"原始点数: {len(main_points)}")
        print(f"桌面噪音点数: {len(table_noise_indices)}")
        print(f"散点噪音点数: {len(scattered_noise_points)}")
        print(f"最终清洁点数: {len(final_clean_points)}")
        print(f"填充点数: {len(fill_points)}")
        print(f"补全后总点数: {len(final_clean_points) + len(fill_points)}")

        print(f"\n🎉 处理完成！结果保存在: {args.output_dir}")

    except Exception as e:
        print(f"❌ 处理失败: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
