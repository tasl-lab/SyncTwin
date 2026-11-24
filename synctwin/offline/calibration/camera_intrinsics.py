#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, glob, os, sys, cv2, numpy as np

def parse_args():
    ap = argparse.ArgumentParser("Camera intrinsic calibration (chessboard).")
    ap.add_argument("--images", nargs="+", required=True,
                    help="Image file pattern(s), e.g. ./imgs/*.png ./imgs/*.jpg")
    ap.add_argument("--square-size", type=float, required=True,
                    help="Square size in meters (e.g., 0.018 for 18 mm).")
    ap.add_argument("--force-cols", type=int, default=None,
                    help="Force inner-corner cols (override auto).")
    ap.add_argument("--force-rows", type=int, default=None,
                    help="Force inner-corner rows (override auto).")
    ap.add_argument("--visualize", action="store_true",
                    help="Show corner detection and reprojection preview.")
    ap.add_argument("--save-yaml", default="intrinsics.yaml",
                    help="Output YAML path.")
    ap.add_argument("--rational-model", action="store_true",
                    help="Enable k4..k6 for strong distortion lenses.")
    ap.add_argument("--zero-tangent", action="store_true",
                    help="Assume p1=p2=0.")
    ap.add_argument("--crop-offset", nargs=2, type=int, default=[0, 0],
                    help="Crop offset (x, y) if images were cropped from larger originals.")
    ap.add_argument("--original-size", nargs=2, type=int, default=None,
                    help="Original image size (width, height) before cropping.")
    return ap.parse_args()

def build_objp(cols, rows, s):
    objp = np.zeros((rows*cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1,2)
    objp[:,:2] = grid * s
    return objp

def try_detect(gray, board_size):
    # 1) 新版更鲁棒的检测（如可用）
    corners, ok = None, False
    if hasattr(cv2, "findChessboardCornersSB"):
        try:
            ok, corners = cv2.findChessboardCornersSB(gray, board_size,
                                                      flags=cv2.CALIB_CB_EXHAUSTIVE)
        except:
            ok = False
    # 2) 经典方法回退 + 亚像素
    if not ok:
        ok, corners = cv2.findChessboardCorners(
            gray, board_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                                       (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4))
    return ok, corners

def adjust_intrinsics_for_crop(K, crop_offset, original_size, cropped_size):
    """
    调整内参矩阵以补偿图像裁剪的影响

    Args:
        K: 基于裁剪图像标定的内参矩阵
        crop_offset: 裁剪偏移 (x, y)
        original_size: 原始图像尺寸 (width, height)
        cropped_size: 裁剪后图像尺寸 (width, height)

    Returns:
        调整后的内参矩阵
    """
    K_adjusted = K.copy()

    # 调整主点位置
    # 裁剪图像的主点需要映射回原始图像坐标系
    K_adjusted[0, 2] += crop_offset[0]  # cx += crop_x
    K_adjusted[1, 2] += crop_offset[1]  # cy += crop_y

    print(f"[INFO] Crop adjustment:")
    print(f"  Original size: {original_size}")
    print(f"  Cropped size: {cropped_size}")
    print(f"  Crop offset: {crop_offset}")
    print(f"  Principal point adjustment: cx+={crop_offset[0]}, cy+={crop_offset[1]}")

    return K_adjusted

def detect_crop_parameters(image_size):
    """
    自动检测可能的裁剪参数（针对iPhone图像）

    Args:
        image_size: 当前图像尺寸 (width, height)

    Returns:
        (crop_offset, original_size) 或 (None, None) 如果无法检测
    """
    width, height = image_size

    # 检测是否为正方形图像（可能从矩形裁剪而来）
    if width == height:
        # 常见的iPhone图像尺寸
        common_iphone_sizes = [
            (4032, 3024),  # iPhone 12/13/14 Pro Max
            (3024, 4032),  # 竖向
            (4000, 3000),  # iPhone 11 Pro
            (3000, 4000),  # 竖向
        ]

        for orig_w, orig_h in common_iphone_sizes:
            # 检查是否可能从这个尺寸裁剪为正方形
            if width <= min(orig_w, orig_h):
                # 假设从中心裁剪
                crop_x = (orig_w - width) // 2
                crop_y = (orig_h - height) // 2

                print(f"[INFO] Detected possible crop from {orig_w}x{orig_h} to {width}x{height}")
                print(f"[INFO] Estimated crop offset: ({crop_x}, {crop_y})")

                return (crop_x, crop_y), (orig_w, orig_h)

    return None, None

def main():
    args = parse_args()
    # 展开文件列表
    files = []
    for p in args.images:
        files.extend(glob.glob(p))
    files = sorted(files)
    if not files:
        print("[ERROR] No images matched."); sys.exit(1)

    # 若未强制尺寸，则自动尝试两种：6x9 与 9x6（与你的棋盘相符）
    candidate_sizes = []
    if args.force_cols and args.force_rows:
        candidate_sizes = [(args.force_cols, args.force_rows)]
    else:
        candidate_sizes = [(6,9), (9,6)]

    objpoints, imgpoints, used, chosen_sizes = [], [], [], []
    im_size = None

    print(f"[INFO] Try board sizes (inner corners): {candidate_sizes}")
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Fail to read: {f}"); continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if im_size is None:
            im_size = (gray.shape[1], gray.shape[0])

        found = False
        for board in candidate_sizes:
            ok, corners = try_detect(gray, board)
            if ok:
                objp = build_objp(board[0], board[1], args.square_size)
                objpoints.append(objp)
                imgpoints.append(corners)
                chosen_sizes.append(board)
                used.append((f, board))
                if args.visualize:
                    vis = img.copy()
                    cv2.drawChessboardCorners(vis, board, corners, True)
                    cv2.imshow("corners", vis); cv2.waitKey(30)
                found = True
                break
        if not found:
            print(f"[WARN] Chessboard not found in: {os.path.basename(f)}")

    if args.visualize: cv2.destroyAllWindows()

    n = len(objpoints)
    if n < 5:
        print(f"[ERROR] Need >=5 valid images, got {n}."); sys.exit(2)
    print(f"[INFO] Using {n} images. Image size = {im_size}")

    flags = 0
    if args.rational_model: flags |= cv2.CALIB_RATIONAL_MODEL
    if args.zero_tangent:   flags |= cv2.CALIB_ZERO_TANGENT_DIST

    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, im_size, None, None, flags=flags)

    # 平均重投影误差
    total_err, total_pts = 0.0, 0
    for i in range(n):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, D)
        err = cv2.norm(imgpoints[i], proj, cv2.NORM_L2)
        total_err += err*err
        total_pts += len(objpoints[i])
    mean_err = np.sqrt(total_err / total_pts)

    # 处理图像裁剪补偿
    K_original = K.copy()
    crop_info = None

    if args.original_size and args.crop_offset != [0, 0]:
        # 用户指定了裁剪参数
        K = adjust_intrinsics_for_crop(K, args.crop_offset, args.original_size, im_size)
        crop_info = (args.crop_offset, args.original_size)
    else:
        # 尝试自动检测裁剪参数
        detected_offset, detected_original = detect_crop_parameters(im_size)
        if detected_offset is not None:
            print(f"\n[INFO] Auto-detected crop parameters. Use --crop-offset and --original-size to override.")
            user_input = input("Apply crop compensation? (y/n): ").lower().strip()
            if user_input == 'y':
                K = adjust_intrinsics_for_crop(K, detected_offset, detected_original, im_size)
                crop_info = (detected_offset, detected_original)

    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    fx_orig, fy_orig, cx_orig, cy_orig = K_original[0,0], K_original[1,1], K_original[0,2], K_original[1,2]

    print("\n==== Calibration Result ====")
    print(f"RMS: {rms:.6f}  Mean reprojection error: {mean_err:.6f} px")
    print("Original K (based on cropped image) =\n", K_original)
    print("D =", D.ravel())
    print(f"Original: fx={fx_orig:.6f}, fy={fy_orig:.6f}, cx={cx_orig:.6f}, cy={cy_orig:.6f}")

    if crop_info:
        print("\nAdjusted K (compensated for crop) =\n", K)
        print(f"Adjusted: fx={fx:.6f}, fy={fy:.6f}, cx={cx:.6f}, cy={cy:.6f}")
        print(f"Principal point shift: Δcx={cx-cx_orig:.1f}, Δcy={cy-cy_orig:.1f}")
    else:
        print("No crop compensation applied.")
    # 保存结果
    fs = cv2.FileStorage(args.save_yaml, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", im_size[0]); fs.write("image_height", im_size[1])
    fs.write("camera_matrix", K); fs.write("distortion_coefficients", D)
    fs.write("rms", float(rms)); fs.write("mean_reprojection_error", float(mean_err))

    # 保存原始内参（基于裁剪图像）
    fs.write("camera_matrix_original", K_original)

    # 保存裁剪信息
    if crop_info:
        crop_offset, original_size = crop_info
        fs.write("crop_offset_x", crop_offset[0])
        fs.write("crop_offset_y", crop_offset[1])
        fs.write("original_width", original_size[0])
        fs.write("original_height", original_size[1])
        fs.write("crop_compensated", 1)
    else:
        fs.write("crop_compensated", 0)

    fs.release()
    print(f"[INFO] Saved to {args.save_yaml}")

    # 同时保存原始版本（不含裁剪补偿）
    if crop_info:
        original_yaml = args.save_yaml.replace('.yaml', '_original.yaml')
        fs_orig = cv2.FileStorage(original_yaml, cv2.FILE_STORAGE_WRITE)
        fs_orig.write("image_width", im_size[0]); fs_orig.write("image_height", im_size[1])
        fs_orig.write("camera_matrix", K_original); fs_orig.write("distortion_coefficients", D)
        fs_orig.write("rms", float(rms)); fs_orig.write("mean_reprojection_error", float(mean_err))
        fs_orig.write("crop_compensated", 0)
        fs_orig.release()
        print(f"[INFO] Original (uncorrected) saved to {original_yaml}")

    # 可选：挑一张图做重投影可视化
    if args.visualize:
        f0, b0 = used[0]
        img0 = cv2.imread(f0, cv2.IMREAD_COLOR)
        proj0, _ = cv2.projectPoints(objpoints[0], rvecs[0], tvecs[0], K, D)
        draw = img0.copy()
        for p in proj0.reshape(-1,2):
            cv2.circle(draw, tuple(np.int32(p)), 2, (0,255,0), -1)
        cv2.imshow("reprojection_check", draw); cv2.waitKey(0); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
