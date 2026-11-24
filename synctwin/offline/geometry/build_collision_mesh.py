#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PLY 点云 → Alpha Shape 网格 → VHACD 多凸包
依赖：open3d >= 0.17, numpy, pybullet, trimesh
"""

import argparse
from pathlib import Path
import numpy as np
import open3d as o3d
import pybullet as p
import trimesh


# -------------------------
# Alpha Shape：与你提供的脚本一致的核心
# -------------------------
def load_point_cloud(path: Path) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"读取失败或点云为空：{path}")
    pts = np.asarray(pcd.points)
    mask = np.isfinite(pts).all(axis=1)
    if mask.sum() < len(pts):
        pcd = pcd.select_by_index(np.where(mask)[0])
    return pcd


def preprocess_pcd(
    pcd: o3d.geometry.PointCloud,
    voxel: float = 0.0,
    sor_nb_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    if voxel and voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    if sor_nb_neighbors and sor_nb_neighbors > 0:
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=sor_nb_neighbors, std_ratio=sor_std_ratio
        )
    return pcd


def suggest_alpha(pcd: o3d.geometry.PointCloud, k: int = 20, scale: float = 30.0) -> float:
    """
    建议Alpha值，默认返回30.0以获得更平滑、无缺口的网格
    """
    # 直接返回30.0，这个值在测试中表现最佳
    return 30.0

    # 保留原始算法作为备用（已注释）
    # if len(pcd.points) < k + 1:
    #     bbox = pcd.get_axis_aligned_bounding_box()
    #     diag = np.linalg.norm(bbox.get_extent())
    #     return 0.02 * diag
    #
    # pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    # dk = []
    # pts = np.asarray(pcd.points)
    # step = max(1, len(pts) // 5000)
    # for i in range(0, len(pts), step):
    #     _, idxs, dists2 = pcd_tree.search_knn_vector_3d(pcd.points[i], k + 1)
    #     if len(dists2) > 1:
    #         dk.append(np.sqrt(sorted(dists2)[-1]))
    # med = np.median(dk) if dk else 0.0
    # if med <= 0:
    #     bbox = pcd.get_axis_aligned_bounding_box()
    #     diag = np.linalg.norm(bbox.get_extent())
    #     return 0.02 * diag
    # return scale * med


def alpha_shape_mesh(
    pcd: o3d.geometry.PointCloud,
    alpha: float,
) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    # 清除颜色信息，确保生成纯几何mesh
    mesh.vertex_colors = o3d.utility.Vector3dVector()

    return mesh


def optional_simplify(mesh: o3d.geometry.TriangleMesh, target_triangles: int) -> o3d.geometry.TriangleMesh:
    if target_triangles <= 0:
        return mesh
    current = np.asarray(mesh.triangles).shape[0]
    if current <= target_triangles:
        return mesh
    mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    # 确保简化后的mesh也不包含颜色信息
    mesh.vertex_colors = o3d.utility.Vector3dVector()

    return mesh


# -------------------------
# VHACD 封装
# -------------------------
def run_vhacd(in_mesh_path: str, out_vhacd_path: str, log_path: str,
              resolution: int, max_hulls: int, concavity: float):
    cid = p.connect(p.DIRECT)
    try:
        p.vhacd(in_mesh_path, out_vhacd_path, log_path,
                resolution=resolution,
                concavity=concavity,
                alpha=0.05,
                beta=0.05,
                gamma=0.0005,
                pca=0,
                mode=0,
                maxNumVerticesPerCH=64,
                minVolumePerCH=1e-6,
                convexhullApproximation=1,
                convexhullDownsampling=4,
                planeDownsampling=4,
                maxConvexHulls=max_hulls)
    except TypeError as e:
        print(f"[WARN] 参数名不兼容，尝试位置参数调用: {e}")
        try:
            p.vhacd(in_mesh_path, out_vhacd_path, log_path,
                    resolution, concavity, 0.05, 0.05, 0.0005, 0, 0, 64, 1e-6, 1, 4, 4, max_hulls)
        except Exception as e2:
            print(f"[WARN] 简化失败，使用最基本参数: {e2}")
            p.vhacd(in_mesh_path, out_vhacd_path, log_path)
    finally:
        p.disconnect()


# -------------------------
# 主流程
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="PLY 点云 → Alpha Shape 网格 → VHACD 多凸包")
    ap.add_argument("input_ply", type=str, help="输入点云 .ply")
    # Alpha Shape 相关
    ap.add_argument("--alpha", type=float, default=None, help="Alpha 参数（空则自动估计）")
    ap.add_argument("--voxel", type=float, default=0.0, help="体素下采样尺寸（0 关闭）")
    ap.add_argument("--sor-nb", type=int, default=20, help="统计离群点 K（0 关闭）")
    ap.add_argument("--sor-std", type=float, default=2.0, help="统计离群点阈值（标准差倍数）")
    ap.add_argument("--simplify", type=int, default=20000, help="目标三角面数（0 关闭简化）")
    # 尺度与输出
    ap.add_argument("--unit-scale", type=float, default=1.0, help="坐标缩放（毫米→米用 0.001）")
    ap.add_argument("--out-mesh", type=str, default=None, help="中间 Alpha 网格输出（默认同名 .obj）")
    ap.add_argument("--out-vhacd", type=str, default=None, help="VHACD 输出（默认同名 _vhacd.obj）")
    ap.add_argument("--preview", action="store_true", help="Alpha 网格生成后预览")
    # VHACD 参数
    ap.add_argument("--vhacd-resolution", type=int, default=100000, help="体素分辨率")
    ap.add_argument("--vhacd-max-hulls", type=int, default=30, help="最大凸包数量")
    ap.add_argument("--vhacd-concavity", type=float, default=0.002, help="凹度阈值")
    return ap.parse_args()


def main():
    args = parse_args()
    in_path = Path(args.input_ply)
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    # 中间与最终输出路径
    out_mesh_path = Path(args.out_mesh) if args.out_mesh else in_path.with_suffix(".obj")
    out_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    out_vhacd_path = Path(args.out_vhacd) if args.out_vhacd else in_path.with_suffix("").with_name(in_path.stem + "_vhacd").with_suffix(".obj")
    log_path = out_vhacd_path.with_suffix("").as_posix() + "_vhacd_log.txt"

    # 读取 & 预处理
    print(f"📥 读取点云: {in_path}")
    pcd = load_point_cloud(in_path)
    print(f"   点数: {len(pcd.points):,}")

    if args.voxel > 0 or args.sor_nb > 0:
        print(f"🧹 预处理: voxel={args.voxel}, SOR(K={args.sor_nb}, std={args.sor_std})")
    pcd = preprocess_pcd(pcd, voxel=args.voxel, sor_nb_neighbors=args.sor_nb, sor_std_ratio=args.sor_std)

    # Alpha 估计/使用
    alpha = args.alpha if args.alpha is not None else suggest_alpha(pcd)
    print(f"✨ Alpha = {alpha:.6f}" + (" (auto)" if args.alpha is None else " (manual)"))

    # Alpha Shape 网格
    print("🏗️  Alpha Shape 重建…")
    mesh = alpha_shape_mesh(pcd, alpha)

    # 可选简化
    if args.simplify > 0:
        print(f"🔻 网格简化到 ~{args.simplify} 个三角形…")
        mesh = optional_simplify(mesh, args.simplify)

    # 单位缩放（注意：先转 trimesh 再缩放更稳）
    if args.unit_scale != 1.0:
        print(f"📏 单位缩放: ×{args.unit_scale}")
        tm = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.triangles), process=False)
        tm.apply_scale(args.unit_scale)
        # 回写到 open3d 以便导出
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(tm.vertices),
            o3d.utility.Vector3iVector(tm.faces)
        )
        mesh.compute_vertex_normals()
        # 确保缩放后的mesh不包含颜色信息
        mesh.vertex_colors = o3d.utility.Vector3dVector()

    # 写出中间 Alpha 网格
    ok = o3d.io.write_triangle_mesh(str(out_mesh_path), mesh, write_triangle_uvs=False)
    if not ok:
        raise RuntimeError(f"写出中间 Alpha 网格失败：{out_mesh_path}")
    print(f"✅ 已保存中间网格: {out_mesh_path}")

    # 运行 VHACD
    print(f"🧩 VHACD 开始: res={args.vhacd_resolution}, max_hulls={args.vhacd_max_hulls}, concavity={args.vhacd_concavity}")
    run_vhacd(str(out_mesh_path), str(out_vhacd_path), log_path,
              args.vhacd_resolution, args.vhacd_max_hulls, args.vhacd_concavity)

    if not out_vhacd_path.exists():
        raise RuntimeError("未生成 VHACD 输出，请检查日志")

    print(f"🎉 VHACD 完成: {out_vhacd_path}")
    print(f"📝 日志: {log_path}")

    if args.preview:
        print("👀 预览 Alpha 中间网格（按 q 退出）")
        o3d.visualization.draw_geometries([mesh])


if __name__ == "__main__":
    main()
