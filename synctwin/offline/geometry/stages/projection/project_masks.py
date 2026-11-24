#!/usr/bin/env python3
"""
3D Point Cloud Segmentation via Pre-computed Masks and Camera Projections

This script performs the following steps:
  1. Load a GLB containing a point cloud and multiple camera poses.
  2. Load pre-computed masks for different objects from different viewpoints.
  3. Project point cloud into each camera view and filter using masks.
  4. Generate two outputs for each object:
     - Highlighted point cloud (original with object points colored)
     - Extracted object point cloud (only object points)
  5. Export results to output folder.
"""

import argparse
from pathlib import Path
import numpy as np
import trimesh
import cv2

def parse_args():
    parser = argparse.ArgumentParser(
        description="利用预计算的mask对多视图进行3D点云分割"
    )
    parser.add_argument('--pointcloud', default='pointclouds/glbscene_50_All_maskbFalse_maskwFalse_camTrue_skyFalse_predDepthmap_and_Camera_Branch.glb',
                        help="输入点云GLB文件路径")
    parser.add_argument('--images_dir', default='images',
                        help="图像文件夹路径")
    parser.add_argument('--masks_dir', default='masks',
                        help="mask文件夹路径")
    parser.add_argument('--output_dir', default='output',
                        help="输出文件夹路径")
    parser.add_argument('--camera_npz', required=True,
                        help="相机内参和外参的NPZ文件路径")
    parser.add_argument('--f_equiv_mm', type=float, default=26.0,
                        help="相机35mm等效焦距（mm），用于内参计算")
    parser.add_argument('--intrinsics_source', choices=['realsense', 'iphone', 'npz', 'equiv_focal', 'corrected_npz', 'calibrated', 'calibrated_corrected'],
                        default='iphone',
                        help="内参来源: realsense=RealSense D455真实内参, iphone=iPhone相机内参, npz=NPZ文件内参, equiv_focal=等效焦距计算, corrected_npz=修正NPZ内参主点偏移, calibrated=棋盘格标定内参, calibrated_corrected=棋盘格标定内参(裁剪补偿版本)")
    parser.add_argument('--fusion_strategy', choices=['union', 'intersection'],
                        default='intersection',
                        help="多视图融合策略: union=并集(任一视图识别), intersection=交集(所有视图都识别)")
    parser.add_argument('--focal_scale', type=float, default=1.0,
                        help="焦距缩放因子: <1.0扩大投影面积, >1.0缩小投影面积 (仅对realsense内参有效)")
    parser.add_argument('--mask_margin', type=int, default=150,
                        help="mask扩展边界像素数: >0扩大mask区域，用于补偿投影误差 (推荐值: 100-150)")
    parser.add_argument('--camera_source', choices=['npz', 'glb'], default='glb',
                        help="相机外参来源: npz=从NPZ文件读取, glb=从GLB文件提取")
    return parser.parse_args()

def load_point_cloud(glb_path, pc_mesh_name="geometry_0"):
    """
    用 trimesh 读取 GLB 场景和指定的点云网格
    """
    scene = trimesh.load(glb_path, force="scene")
    # 如果指定的名称不存在，就取第一个 geometry
    mesh = scene.geometry.get(pc_mesh_name, next(iter(scene.geometry.values())))
    pts = np.asarray(mesh.vertices)
    cols = np.asarray(mesh.visual.vertex_colors)
    return scene, mesh, pts, cols

def load_cameras_from_glb(glb_path, f_equiv_mm, img_w, img_h, intrinsics_source='iphone', focal_scale=1.0):
    """
    从GLB文件中提取相机外参信息（修正版）
    GLB文件中的geometry_1到geometry_6表示6个相机的几何体
    基于深度分析，GLB中包含真实外参但需要坐标变换
    """
    import trimesh
    from sklearn.decomposition import PCA

    scene = trimesh.load(glb_path, force='scene')
    cameras = []

    print(f"从GLB文件提取相机外参 (修正版): {glb_path}")

    # 遍历geometry_1到geometry_6
    for i in range(1, 7):
        geom_name = f'geometry_{i}'
        if geom_name in scene.geometry:
            geom = scene.geometry[geom_name]
            vertices = geom.vertices

            # 从相机几何体中提取相机位置
            # vertices[1]是相机中心位置
            glb_camera_center = vertices[1]

            # 应用坐标变换（基于分析发现的变换关系）
            # 对于大多数相机，XYZ翻转能得到最好的结果
            camera_center = -glb_camera_center  # XYZ翻转

            # 从视锥体几何结构提取相机朝向
            # 分析视锥体顶点的分布来确定相机坐标系
            directions = []
            for j, vertex in enumerate(vertices):
                if j != 1:  # 跳过中心点
                    direction = vertex - glb_camera_center
                    distance = np.linalg.norm(direction)
                    if distance > 1e-6:
                        unit_direction = direction / distance
                        directions.append(unit_direction)

            directions = np.array(directions)

            # 使用主成分分析找到主要方向
            pca = PCA(n_components=3)
            pca.fit(directions)

            # 提取主成分作为相机坐标轴
            # 需要根据相机坐标系约定调整
            pc_axes = pca.components_

            # 找到最接近Z轴正方向的主成分作为前向
            z_similarities = [abs(np.dot(axis, [0, 0, 1])) for axis in pc_axes]
            forward_idx = np.argmax(z_similarities)
            forward = pc_axes[forward_idx]

            # 确保前向指向正Z方向
            if forward[2] < 0:
                forward = -forward

            # 构建完整的旋转矩阵
            # 使用Gram-Schmidt正交化确保正交性
            up_ref = np.array([0, 1, 0])  # 参考上向
            right = np.cross(forward, up_ref)
            right = right / np.linalg.norm(right)

            up = np.cross(right, forward)
            up = up / np.linalg.norm(up)

            # 构建旋转矩阵 R = [right, up, forward]
            # 应用坐标变换
            R = np.column_stack([right, up, forward])

            # 平移向量（已经应用了坐标变换）
            t = camera_center

            # 根据选择的内参来源处理
            if intrinsics_source == 'realsense':
                K = build_realsense_d455_intrinsics(img_w, img_h, focal_scale)
                scale_info = f" (焦距缩放: {focal_scale})" if focal_scale != 1.0 else ""
                print(f"相机{i-1}: 使用RealSense D455真实内参{scale_info}")
            elif intrinsics_source == 'iphone':
                K = build_iphone_intrinsics(img_w, img_h)
                print(f"相机{i-1}: 使用iPhone相机内参 (26mm f1.6)")
            elif intrinsics_source == 'calibrated':
                K = build_calibrated_intrinsics(img_w, img_h)
                print(f"相机{i-1}: 使用棋盘格标定内参 (6x9棋盘格, 18mm)")
            elif intrinsics_source == 'calibrated_corrected':
                K = build_calibrated_corrected_intrinsics(img_w, img_h)
                print(f"相机{i-1}: 使用棋盘格标定内参 (6x9棋盘格, 18mm, 裁剪补偿)")
            elif intrinsics_source == 'equiv_focal' and f_equiv_mm > 0:
                K = build_pixel_K(f_equiv_mm, img_w, img_h)
                print(f"相机{i-1}: 使用等效焦距{f_equiv_mm}mm计算内参")
            else:
                # 默认使用iPhone内参
                K = build_iphone_intrinsics(img_w, img_h)
                print(f"相机{i-1}: 使用默认iPhone相机内参")

            # 构造4×4外参矩阵 E = [R|t; 0 0 0 1]
            E = np.eye(4, dtype=np.float64)
            E[:3, :3] = R
            E[:3, 3] = t

            cameras.append({
                'R': R,
                't': t,
                'K': K,
                'E': E,
                'index': i-1,
                'source': 'GLB'
            })

            print(f"  位置: [{t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f}]")
        else:
            print(f"警告: 未找到几何体 {geom_name}")

    return cameras

def load_cameras_from_npz(npz_path, f_equiv_mm, img_w, img_h, intrinsics_source='corrected_npz', focal_scale=1.0):
    """
    从 .npz 文件中读取相机内参和外参，返回一个 camera dict 列表。
    .npz 文件需包含：
      - 'extrinsic': shape (N, 3, 4)，每个相机的 [R|t]
      - 'intrinsic': shape (N, 3, 3)，每个相机的 K 矩阵

    Args:
        intrinsics_source: 内参来源选择
        focal_scale: 焦距缩放因子（仅对realsense内参有效）
    """
    data = np.load(npz_path)
    extrinsics = data['extrinsic']   # (N, 3, 4)
    intrinsics = data['intrinsic']   # (N, 3, 3)

    cameras = []
    for i in range(extrinsics.shape[0]):
        Rt = extrinsics[i]            # 3×4 矩阵
        R  = Rt[:, :3]                # 3×3 旋转
        t  = Rt[:,  3]                # 3×1 平移
        K  = intrinsics[i]            # 3×3 内参

        # 根据选择的内参来源处理
        if intrinsics_source == 'realsense':
            K = build_realsense_d455_intrinsics(img_w, img_h, focal_scale)
            scale_info = f" (焦距缩放: {focal_scale})" if focal_scale != 1.0 else ""
            print(f"相机{i}: 使用RealSense D455真实内参{scale_info}")
        elif intrinsics_source == 'iphone':
            K = build_iphone_intrinsics(img_w, img_h)
            print(f"相机{i}: 使用iPhone相机内参 (26mm f1.6)")
        elif intrinsics_source == 'calibrated':
            K = build_calibrated_intrinsics(img_w, img_h)
            print(f"相机{i}: 使用棋盘格标定内参 (6x9棋盘格, 18mm)")
        elif intrinsics_source == 'calibrated_corrected':
            K = build_calibrated_corrected_intrinsics(img_w, img_h)
            print(f"相机{i}: 使用棋盘格标定内参 (6x9棋盘格, 18mm, 裁剪补偿)")
        elif intrinsics_source == 'corrected_npz':
            K = correct_npz_intrinsics(K, img_w, img_h)
            print(f"相机{i}: 使用修正NPZ内参 (保持焦距，修正主点)")
        elif intrinsics_source == 'equiv_focal' and f_equiv_mm > 0:
            K = build_pixel_K(f_equiv_mm, img_w, img_h)
            print(f"相机{i}: 使用等效焦距{f_equiv_mm}mm计算内参")
        else:
            print(f"相机{i}: 使用NPZ文件中的原始内参")

        # 构造 4×4 外参矩阵 E = [R|t; 0 0 0 1]
        E = np.eye(4, dtype=Rt.dtype)
        E[:3, :3] = R
        E[:3,  3] = t

        cameras.append({'R': R, 't': t, 'K': K, 'E': E, 'index': i})
    return cameras

def build_realsense_d455_intrinsics(img_w, img_h, focal_scale=1.0):
    """
    构建RealSense D455相机的真实内参矩阵
    基于实际测量的相机参数 (来自intrinsics.yaml)

    Args:
        focal_scale: 焦距缩放因子，<1.0会扩大投影面积，>1.0会缩小投影面积
                    缩放以投影中心为基准，而不是图像中心
    """
    if img_w == 640 and img_h == 480:
        # 640x480分辨率的实际测量内参
        fx_orig = 412.08585855995591
        fy_orig = 413.88862407216789
        cx_orig = 317.64703215196306
        cy_orig = 230.87696621186046

        # 应用焦距缩放
        fx = fx_orig * focal_scale
        fy = fy_orig * focal_scale

        # 修正主点以补偿投影区域变化
        # 当焦距缩放时，投影区域会相应变化，需要调整主点来保持投影中心稳定

        # 计算投影区域在x和y方向的变化
        # 假设原始投影区域宽度为 2*cx_orig，高度为 2*cy_orig（简化模型）
        # 缩放后的投影区域宽度为 2*cx_orig/focal_scale，高度为 2*cy_orig/focal_scale

        # x方向：投影区域变化的差值除以2作为cx的修正值
        proj_width_orig = 2 * cx_orig  # 原始投影宽度（简化）
        proj_width_scaled = proj_width_orig / focal_scale  # 缩放后投影宽度
        cx_correction = (proj_width_scaled - proj_width_orig) / 2
        cx = cx_orig + cx_correction

        # y方向：投影区域变化的差值除以2作为cy的修正值
        proj_height_orig = 2 * cy_orig  # 原始投影高度（简化）
        proj_height_scaled = proj_height_orig / focal_scale  # 缩放后投影高度
        cy_correction = (proj_height_scaled - proj_height_orig) / 2
        cy = cy_orig + cy_correction

    elif img_w == 1280 and img_h == 720:
        # 1280x720分辨率的内参 (按比例缩放)
        fx_orig = 412.08585855995591 * 2
        fy_orig = 413.88862407216789 * 1.5
        cx_orig = 317.64703215196306 * 2
        cy_orig = 230.87696621186046 * 1.5

        fx = fx_orig * focal_scale
        fy = fy_orig * focal_scale

        # 使用相同的修正逻辑
        proj_width_orig = 2 * cx_orig
        proj_width_scaled = proj_width_orig / focal_scale
        cx_correction = (proj_width_scaled - proj_width_orig) / 2
        cx = cx_orig + cx_correction

        proj_height_orig = 2 * cy_orig
        proj_height_scaled = proj_height_orig / focal_scale
        cy_correction = (proj_height_scaled - proj_height_orig) / 2
        cy = cy_orig + cy_correction
    else:
        # 其他分辨率，按比例缩放640x480的内参
        scale_x = img_w / 640.0
        scale_y = img_h / 480.0
        fx_orig = 412.08585855995591 * scale_x
        fy_orig = 413.88862407216789 * scale_y
        cx_orig = 317.64703215196306 * scale_x
        cy_orig = 230.87696621186046 * scale_y

        fx = fx_orig * focal_scale
        fy = fy_orig * focal_scale

        # 使用相同的修正逻辑
        proj_width_orig = 2 * cx_orig
        proj_width_scaled = proj_width_orig / focal_scale
        cx_correction = (proj_width_scaled - proj_width_orig) / 2
        cx = cx_orig + cx_correction

        proj_height_orig = 2 * cy_orig
        proj_height_scaled = proj_height_orig / focal_scale
        cy_correction = (proj_height_scaled - proj_height_orig) / 2
        cy = cy_orig + cy_correction

    return np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1],
    ], dtype=float)


def build_iphone_intrinsics(img_w, img_h):
    """
    构建iPhone相机的内参矩阵
    基于iPhone相机26mm f1.6的参数，适配3024x3024分辨率

    iPhone相机参数:
    - 等效焦距: 26mm
    - 光圈: f/1.6
    - 传感器尺寸: 假设为全画幅等效
    - 默认分辨率: 3024x3024
    """
    # iPhone相机的基础参数 (基于3024x3024分辨率)
    if img_w == 3024 and img_h == 3024:
        # 3024x3024分辨率的iPhone相机内参
        # 基于26mm等效焦距计算
        # 假设传感器尺寸为36mm x 36mm (全画幅等效正方形)
        sensor_size_mm = 36.0  # 正方形传感器
        focal_length_mm = 26.0

        # 计算像素焦距
        fx = focal_length_mm / sensor_size_mm * img_w
        fy = focal_length_mm / sensor_size_mm * img_h

        # 主点位于图像中心
        cx = img_w / 2.0
        cy = img_h / 2.0

    else:
        # 其他分辨率，按比例缩放3024x3024的内参
        scale_x = img_w / 3024.0
        scale_y = img_h / 3024.0

        # 基础内参 (3024x3024)
        sensor_size_mm = 36.0
        focal_length_mm = 26.0
        fx_base = focal_length_mm / sensor_size_mm * 3024
        fy_base = focal_length_mm / sensor_size_mm * 3024
        cx_base = 3024 / 2.0
        cy_base = 3024 / 2.0

        # 按比例缩放
        fx = fx_base * scale_x
        fy = fy_base * scale_y
        cx = cx_base * scale_x
        cy = cy_base * scale_y

    return np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1],
    ], dtype=float)

def build_calibrated_intrinsics(img_w, img_h):
    """
    构建棋盘格标定的相机内参矩阵
    基于实际棋盘格标定结果 (7x10棋盘格, 18mm方格)

    标定结果来自: camera_intrinsics.yaml
    - 图像尺寸: 3024x3024
    - RMS误差: 2.02像素
    - 标定图像数: 6张
    """
    # 标定内参 (基于3024x3024分辨率) - 更新为最新标定结果
    if img_w == 3024 and img_h == 3024:
        # 棋盘格标定的真实内参 (6x9棋盘格, 18mm方格)
        fx = 2388.1987264818104
        fy = 2536.4867192944007
        cx = 1531.472437875173
        cy = 2200.0100091944387

    else:
        # 其他分辨率，按比例缩放3024x3024的内参
        scale_x = img_w / 3024.0
        scale_y = img_h / 3024.0

        # 基础标定内参 (3024x3024)
        fx_base = 2388.1987264818104
        fy_base = 2536.4867192944007
        cx_base = 1531.472437875173
        cy_base = 2200.0100091944387

        # 按比例缩放
        fx = fx_base * scale_x
        fy = fy_base * scale_y
        cx = cx_base * scale_x
        cy = cy_base * scale_y

    return np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1],
    ], dtype=float)


def build_calibrated_corrected_intrinsics(img_w, img_h):
    """
    构建棋盘格标定的相机内参矩阵 (裁剪补偿版本)
    基于实际棋盘格标定结果，并补偿了图像裁剪的影响

    原始iPhone图像: 4032x3024 -> 裁剪为: 3024x3024
    裁剪偏移: (504, 0) - 从左右各裁剪504像素
    """
    # 标定内参 (基于3024x3024分辨率，补偿裁剪)
    if img_w == 3024 and img_h == 3024:
        # 棋盘格标定的真实内参 + 裁剪补偿
        fx = 2388.1987264818104
        fy = 2536.4867192944007
        cx = 2035.472437875173  # 补偿了504像素的裁剪偏移
        cy = 2200.0100091944387

    else:
        # 其他分辨率，按比例缩放3024x3024的内参
        scale_x = img_w / 3024.0
        scale_y = img_h / 3024.0

        # 基础标定内参 (3024x3024, 裁剪补偿版本)
        fx_base = 2388.1987264818104
        fy_base = 2536.4867192944007
        cx_base = 2035.472437875173  # 补偿了504像素的裁剪偏移
        cy_base = 2200.0100091944387

        # 按比例缩放
        fx = fx_base * scale_x
        fy = fy_base * scale_y
        cx = cx_base * scale_x
        cy = cy_base * scale_y

    return np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1],
    ], dtype=float)


def correct_npz_intrinsics(K_npz, img_w, img_h):
    """
    修正NPZ内参的主点偏移问题
    保持原有的焦距，但将主点移到图像中心附近
    """
    # 保持原有焦距
    fx = K_npz[0, 0]
    fy = K_npz[1, 1]

    # 计算当前主点偏移
    current_cx = K_npz[0, 2]
    current_cy = K_npz[1, 2]
    center_cx = img_w / 2
    center_cy = img_h / 2

    # 使用实际测量的RealSense D455主点作为参考，但保持NPZ的焦距
    realsense_cx = 317.64703215196306
    realsense_cy = 230.87696621186046


    # 如果图像分辨率不是640x480，按比例缩放
    if img_w != 640 or img_h != 480:
        scale_x = img_w / 640.0
        scale_y = img_h / 480.0
        realsense_cx *= scale_x
        realsense_cy *= scale_y

    # 使用RealSense的主点位置
    corrected_cx = realsense_cx
    corrected_cy = realsense_cy

    return np.array([
        [fx,  0, corrected_cx],
        [ 0, fy, corrected_cy],
        [ 0,  0,  1],
    ], dtype=float)

def build_pixel_K(f_mm, img_w, img_h, sensor_w_mm=26, sensor_h_mm=26):
    """
    根据等效焦距计算像素内参矩阵
    """
    fx = f_mm / sensor_w_mm * img_w
    fy = f_mm / sensor_h_mm * img_h
    cx = img_w / 2
    cy = img_h / 2
    return np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1],
    ], dtype=float)

# 删除了不再需要的函数，现在直接使用NPZ文件中的相机参数

def project_points(points, K, E):
    """
    对 3D 点 cloud 做投影（与seg1.py完全一致）：
      points: (N,3) world
      E: 4×4 world→camera
      K: 3×3 intrinsics
    返回 uv (N,2) 像素坐标, depth (N,) 相机坐标 z
    """
    N = points.shape[0]
    hom = np.hstack([points, np.ones((N,1))])  # (N,4)
    cam = (E @ hom.T).T                       # (N,4)
    pts_cam = cam[:, :3]
    uvw = (K @ pts_cam.T).T                   # (N,3)
    uv = uvw[:, :2] / uvw[:, 2:3]
    return uv, pts_cam[:,2]

def load_object_masks(masks_dir, images_dir):
    """
    加载所有对象的mask文件
    返回: {object_name: {image_name: mask_array}}
    """
    masks_dir = Path(masks_dir)
    images_dir = Path(images_dir)

    objects_masks = {}

    # 获取所有图像文件，按名称排序
    image_files = []
    image_patterns = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
    for pattern in image_patterns:
        image_files.extend(images_dir.glob(pattern))
    image_files = sorted(image_files)

    print(f"找到图像文件: {[f.name for f in image_files]}")

    # 遍历每个对象文件夹
    for obj_dir in masks_dir.iterdir():
        if obj_dir.is_dir():
            obj_name = obj_dir.name
            objects_masks[obj_name] = {}

            # 获取所有mask文件，按名称排序
            mask_files = []
            mask_patterns = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
            for pattern in mask_patterns:
                mask_files.extend(obj_dir.glob(pattern))
            mask_files = sorted(mask_files)

            print(f"找到{obj_name}的mask文件: {[f.name for f in mask_files]}")

            # 按索引匹配mask和图像文件
            min_count = min(len(mask_files), len(image_files))
            for i in range(min_count):
                mask_file = mask_files[i]
                image_file = image_files[i]

                print(f"匹配: {mask_file.name} -> {image_file.name}")

                # 加载mask (假设mask是灰度图，白色区域为目标)
                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    # 转换为布尔mask (白色区域为True)
                    mask_bool = mask > 127
                    objects_masks[obj_name][image_file.name] = mask_bool
                else:
                    print(f"警告: 无法加载mask文件 {mask_file}")

    return objects_masks

def get_image_camera_mapping(images_dir, cameras):
    """
    建立图像文件与相机的对应关系
    基于时间戳进行精确匹配
    """
    images_dir = Path(images_dir)

    # 收集所有支持格式的图像文件
    image_files = []
    image_patterns = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
    for pattern in image_patterns:
        image_files.extend(images_dir.glob(pattern))
    image_files = sorted(image_files)

    # 提取图像时间戳
    image_timestamps = []
    for img_file in image_files:
        timestamp = img_file.stem.split('_')[-1]  # 从 original_155822.jpg 提取 155822
        image_timestamps.append((img_file.name, timestamp))

    # 按时间戳排序
    image_timestamps.sort(key=lambda x: x[1])

    mapping = {}

    # 如果相机有时间戳信息，进行精确匹配
    if cameras and hasattr(cameras[0], 'get') and 'timestamp' in cameras[0]:
        camera_dict = {cam['timestamp']: cam for cam in cameras}
        for img_name, timestamp in image_timestamps:
            if timestamp in camera_dict:
                mapping[img_name] = camera_dict[timestamp]
            else:
                print(f"警告: 图像 {img_name} 的时间戳 {timestamp} 没有对应的相机位姿")
    else:
        # 按顺序匹配
        min_count = min(len(image_timestamps), len(cameras))
        for i in range(min_count):
            img_name, timestamp = image_timestamps[i]
            mapping[img_name] = cameras[i]

        if len(image_timestamps) != len(cameras):
            print(f"警告: 图像数量({len(image_timestamps)})与相机数量({len(cameras)})不匹配")

    return mapping

def get_image_camera_mapping_by_index(images_dir, cameras):
    """
    建立图像文件与相机的对应关系（按索引顺序）
    """
    images_dir = Path(images_dir)

    # 收集所有支持格式的图像文件
    image_files = []
    image_patterns = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
    for pattern in image_patterns:
        image_files.extend(images_dir.glob(pattern))
    image_files = sorted(image_files)

    mapping = {}
    min_count = min(len(image_files), len(cameras))

    for i in range(min_count):
        img_name = image_files[i].name
        mapping[img_name] = cameras[i]

    if len(image_files) != len(cameras):
        print(f"警告: 图像数量({len(image_files)})与相机数量({len(cameras)})不匹配")

    return mapping

def expand_mask(mask, margin_pixels):
    """
    扩展mask边界，相当于放大mask区域

    Args:
        mask: 二值mask (H, W)
        margin_pixels: 扩展的像素数量

    Returns:
        expanded_mask: 扩展后的mask
    """
    if margin_pixels <= 0:
        return mask

    import cv2

    # 创建扩展核
    kernel_size = 2 * margin_pixels + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # 使用形态学膨胀操作扩展mask
    expanded_mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)

    return expanded_mask.astype(bool)

def segment_object_points_single_view(points, mask, camera, img_w, img_h, mask_margin=0):
    """
    使用单个视图的mask对点云进行分割

    Args:
        mask_margin: mask扩展边界像素数，用于补偿投影误差
    """
    # 扩展mask以补偿投影误差
    if mask_margin > 0:
        expanded_mask = expand_mask(mask, mask_margin)
        # print(f"    扩展mask边界: {mask_margin}像素")
    else:
        expanded_mask = mask

    # 将3D点投影到该相机视图
    # print(f"    📍 投影参数:")
    # print(f"      相机位置: [{camera['t'][0]:.6f}, {camera['t'][1]:.6f}, {camera['t'][2]:.6f}]")
    # print(f"      内参 fx,fy: [{camera['K'][0,0]:.1f}, {camera['K'][1,1]:.1f}]")
    # print(f"      内参 cx,cy: [{camera['K'][0,2]:.1f}, {camera['K'][1,2]:.1f}]")
    # print(f"      图像尺寸: {img_w}x{img_h}")

    uv, depth = project_points(points, camera["K"], camera["E"])

    # 分析投影结果 (可选)
    # print(f"    📊 投影结果:")
    # print(f"      总点数: {len(points)}")

    # 先检查深度，避免负深度导致的极端投影值
    positive_depth_mask = depth > 0
    if np.sum(positive_depth_mask) > 0:
        valid_uv = uv[positive_depth_mask]
        valid_depth = depth[positive_depth_mask]
        # print(f"      正深度点数: {np.sum(positive_depth_mask)} / {len(points)} ({100*np.sum(positive_depth_mask)/len(points):.1f}%)")
        # print(f"      投影U范围: [{valid_uv[:, 0].min():.1f}, {valid_uv[:, 0].max():.1f}]")
        # print(f"      投影V范围: [{valid_uv[:, 1].min():.1f}, {valid_uv[:, 1].max():.1f}]")
        # print(f"      深度范围: [{valid_depth.min():.3f}, {valid_depth.max():.3f}]")
    else:
        print(f"      ❌ 没有正深度点！")
        print(f"      深度范围: [{depth.min():.3f}, {depth.max():.3f}]")

    # 检查是否有异常的投影值
    extreme_u = np.abs(uv[:, 0]) > 100000
    extreme_v = np.abs(uv[:, 1]) > 100000
    if np.any(extreme_u) or np.any(extreme_v):
        print(f"      ⚠️  检测到极端投影值: U异常{np.sum(extreme_u)}个, V异常{np.sum(extreme_v)}个")

    # 筛选在图像范围内且深度为正的点
    valid_u = (uv[:, 0] >= 0) & (uv[:, 0] < img_w)
    valid_v = (uv[:, 1] >= 0) & (uv[:, 1] < img_h)
    valid_depth = depth > 0
    valid_points = valid_u & valid_v & valid_depth

    # print(f"    ✅ 有效性检查:")
    # print(f"      U坐标有效: {np.sum(valid_u)} / {len(points)} ({100*np.sum(valid_u)/len(points):.1f}%)")
    # print(f"      V坐标有效: {np.sum(valid_v)} / {len(points)} ({100*np.sum(valid_v)/len(points):.1f}%)")
    # print(f"      深度有效: {np.sum(valid_depth)} / {len(points)} ({100*np.sum(valid_depth)/len(points):.1f}%)")
    # print(f"      总体有效: {np.sum(valid_points)} / {len(points)} ({100*np.sum(valid_points)/len(points):.1f}%)")

    object_mask = np.zeros(points.shape[0], dtype=bool)

    if not np.any(valid_points):
        return object_mask

    # 获取有效点的像素坐标
    valid_uv = uv[valid_points].astype(int)

    # 检查这些点是否在扩展后的mask内
    mask_hits = expanded_mask[valid_uv[:, 1], valid_uv[:, 0]]

    # 更新对象mask
    valid_indices = np.where(valid_points)[0]
    object_mask[valid_indices[mask_hits]] = True

    return object_mask

def segment_object_points(points, object_masks, image_camera_mapping, img_w, img_h, mask_margin=0):
    """
    对指定对象进行点云分割（多视图融合）

    Args:
        mask_margin: mask扩展边界像素数，用于补偿投影误差
    """
    # 初始化对象点的mask
    object_mask = np.zeros(points.shape[0], dtype=bool)

    # 对每个有mask的图像进行处理
    for image_name, mask in object_masks.items():
        if image_name not in image_camera_mapping:
            continue

        camera = image_camera_mapping[image_name]

        # 使用单视图分割
        single_view_mask = segment_object_points_single_view(points, mask, camera, img_w, img_h, mask_margin)

        # 合并到总的mask中（取并集）
        object_mask |= single_view_mask

    return object_mask

def create_highlighted_pointcloud(scene, mesh, colors, object_mask, object_name):
    """
    创建高亮显示对象的点云（保留所有点，对象点用特殊颜色标记）
    """
    new_colors = colors.copy()

    # 为不同对象使用不同颜色
    color_map = {
        'object1': [255, 0, 0, 255],    # 红色
        'object2': [0, 255, 0, 255],    # 绿色
        'object3': [0, 0, 255, 255],    # 蓝色
        'object4': [255, 255, 0, 255],  # 黄色
        'object5': [255, 0, 255, 255],  # 紫色
    }

    highlight_color = color_map.get(object_name, [255, 255, 255, 255])  # 默认白色
    new_colors[object_mask] = np.array(highlight_color, dtype=np.uint8)

    # 创建新的mesh
    new_mesh = mesh.copy()
    new_mesh.visual.vertex_colors = new_colors

    # 创建新的场景
    new_scene = scene.copy()
    # 替换点云mesh
    for name, geom in new_scene.geometry.items():
        if np.array_equal(geom.vertices, mesh.vertices):
            new_scene.geometry[name] = new_mesh
            break

    return new_scene

def create_extracted_pointcloud(points, colors, object_mask):
    """
    创建提取的对象点云（只包含对象点）
    """
    if not np.any(object_mask):
        return None

    # 提取对象点和颜色
    object_points = points[object_mask]
    object_colors = colors[object_mask]

    # 创建新的mesh（只包含对象点）
    new_mesh = trimesh.PointCloud(vertices=object_points, colors=object_colors)

    # 创建新的场景（不包含相机，只有点云）
    new_scene = trimesh.Scene()
    new_scene.add_geometry(new_mesh, node_name="extracted_object")

    return new_scene

def main():
    args = parse_args()

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    print("🚀 开始点云分割处理...")
    print(f"点云文件: {args.pointcloud}")
    print(f"图像目录: {args.images_dir}")
    print(f"Mask目录: {args.masks_dir}")
    print(f"输出目录: {args.output_dir}")

    # 获取图像分辨率
    print("\n📷 获取图像分辨率...")
    images_dir = Path(args.images_dir)

    # 尝试查找不同扩展名的图像文件
    image_patterns = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
    first_image = None
    for pattern in image_patterns:
        try:
            first_image = next(images_dir.glob(pattern))
            break
        except StopIteration:
            continue

    if first_image is None:
        raise FileNotFoundError(f"在目录 {images_dir} 中未找到图像文件 (支持格式: jpg, jpeg, png)")

    tmp = cv2.imread(str(first_image))
    if tmp is None:
        raise FileNotFoundError(f"无法读取图片 {first_image}")
    img_h, img_w = tmp.shape[:2]
    print(f"图像分辨率: {img_w}x{img_h} (来自文件: {first_image.name})")

    # 加载点云
    print("\n☁️ 加载点云...")
    scene, mesh, points, colors = load_point_cloud(args.pointcloud)
    print(f"点云点数: {len(points)}")

    # 加载相机参数
    if args.camera_source == 'glb':
        print(f"\n📷 从GLB文件提取相机参数 (内参来源: {args.intrinsics_source})...")
        cameras = load_cameras_from_glb(args.pointcloud, args.f_equiv_mm, img_w, img_h, args.intrinsics_source, args.focal_scale)
    else:
        print(f"\n📷 从NPZ文件加载相机参数 (内参来源: {args.intrinsics_source})...")
        cameras = load_cameras_from_npz(args.camera_npz, args.f_equiv_mm, img_w, img_h, args.intrinsics_source, args.focal_scale)
    print(f"加载的相机数量: {len(cameras)}")

    # 详细打印每个相机的内参和外参 (可选)
    # print("\n📷 详细相机参数:")
    # for i, camera in enumerate(cameras):
    #     print(f"\n相机 {i}:")
    #     print(f"  位置 (t): [{camera['t'][0]:.6f}, {camera['t'][1]:.6f}, {camera['t'][2]:.6f}]")
    #     print(f"  旋转矩阵 (R):")
    #     for j, row in enumerate(camera['R']):
    #         print(f"    [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}]")
    #     print(f"  内参矩阵 (K):")
    #     for j, row in enumerate(camera['K']):
    #         print(f"    [{row[0]:.1f}, {row[1]:.1f}, {row[2]:.1f}]")
    #     print(f"  外参矩阵 (E) 4x4:")
    #     for j, row in enumerate(camera['E']):
    #         print(f"    [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}, {row[3]:.6f}]")

    # 加载所有对象的mask
    print("\n🎭 加载对象masks...")
    objects_masks = load_object_masks(args.masks_dir, args.images_dir)
    print(f"发现对象: {list(objects_masks.keys())}")

    # 获取所有图像的时间戳
    all_timestamps = set()
    for obj_name, masks in objects_masks.items():
        print(f"  {obj_name}: {len(masks)} 个mask")
        for img_name in masks.keys():
            # 提取时间戳，支持不同的文件扩展名
            timestamp = Path(img_name).stem.replace('original_', '')
            all_timestamps.add(timestamp)

    all_timestamps = sorted(list(all_timestamps))
    print(f"发现时间戳: {all_timestamps}")

    # 建立图像与相机的对应关系
    print("\n🔗 建立图像-相机映射...")
    image_camera_mapping = get_image_camera_mapping_by_index(args.images_dir, cameras)
    print(f"映射关系: {len(image_camera_mapping)} 对")

    # 显示映射详情
    for img_name, camera in image_camera_mapping.items():
        if 'index' in camera:
            print(f"  {img_name} -> 相机{camera['index']}")
        else:
            print(f"  {img_name} -> 相机(未知索引)")

    # 处理每个对象
    print("\n🎯 开始分割处理...")
    for obj_name, obj_masks in objects_masks.items():
        print(f"\n处理对象: {obj_name}")

        # 为每个视图单独生成结果
        print(f"  为每个视图单独生成结果...")
        view_masks = []

        for image_name, mask in obj_masks.items():
            if image_name not in image_camera_mapping:
                print(f"    ❌ {image_name}: 没有对应的相机位姿")
                continue

            camera = image_camera_mapping[image_name]
            view_name = Path(image_name).stem

            # 使用与seg1.py一致的投影逻辑
            single_view_mask = segment_object_points_single_view(points, mask, camera, img_w, img_h, args.mask_margin)
            view_point_count = np.sum(single_view_mask)

            print(f"    ✅ {view_name}: {view_point_count} 个点")

            if view_point_count > 0:
                view_masks.append(single_view_mask)

                # 生成单视图高亮点云
                highlighted_scene = create_highlighted_pointcloud(scene, mesh, colors, single_view_mask, obj_name)
                highlighted_output = output_dir / f"{obj_name}_{view_name}_highlighted.glb"
                highlighted_data = highlighted_scene.export(file_type='glb')
                with open(highlighted_output, 'wb') as f:
                    f.write(highlighted_data)

                # 生成单视图提取点云
                extracted_scene = create_extracted_pointcloud(points, colors, single_view_mask)
                if extracted_scene is not None:
                    extracted_output = output_dir / f"{obj_name}_{view_name}_extracted.glb"
                    extracted_data = extracted_scene.export(file_type='glb')
                    with open(extracted_output, 'wb') as f:
                        f.write(extracted_data)

                print(f"      保存: {highlighted_output.name}, {extracted_output.name}")
            else:
                print(f"    ❌ {view_name}: 没有分割出点")

        # 生成多视图融合结果
        if view_masks:
            print(f"  生成多视图融合结果 (策略: {args.fusion_strategy})...")

            if args.fusion_strategy == 'intersection':
                # 交集：只有在所有视图中都被识别的点才被包含
                combined_mask = np.ones(points.shape[0], dtype=bool)  # 初始化为全True
                for vm in view_masks:
                    combined_mask &= vm  # 交集操作
                strategy_desc = f"在所有{len(view_masks)}个视图中都被识别"
            else:  # union
                # 并集：在任何一个视图中被识别的点都被包含
                combined_mask = np.zeros(points.shape[0], dtype=bool)  # 初始化为全False
                for vm in view_masks:
                    combined_mask |= vm  # 并集操作
                strategy_desc = f"在{len(view_masks)}个视图中至少被1个识别"

            total_point_count = np.sum(combined_mask)
            print(f"  融合后总共 {total_point_count} 个点 ({strategy_desc})")

            # 生成融合的高亮点云
            highlighted_scene = create_highlighted_pointcloud(scene, mesh, colors, combined_mask, obj_name)
            highlighted_output = output_dir / f"{obj_name}_combined_highlighted.glb"
            highlighted_data = highlighted_scene.export(file_type='glb')
            with open(highlighted_output, 'wb') as f:
                f.write(highlighted_data)
            print(f"  ✅ 保存融合高亮点云: {highlighted_output}")

            # 生成融合的提取点云
            extracted_scene = create_extracted_pointcloud(points, colors, combined_mask)
            if extracted_scene is not None:
                extracted_output = output_dir / f"{obj_name}_combined_extracted.glb"
                extracted_data = extracted_scene.export(file_type='glb')
                with open(extracted_output, 'wb') as f:
                    f.write(extracted_data)
                print(f"  ✅ 保存融合提取点云: {extracted_output}")
        else:
            print(f"  警告: 对象 {obj_name} 在所有视图中都没有分割出点")

    print(f"\n🎉 处理完成！结果保存在: {output_dir}")

if __name__ == "__main__":
    main()
