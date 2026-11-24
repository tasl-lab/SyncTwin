#!/usr/bin/env python3
"""
图片预处理脚本
将图片文件重命名为数字序列，以便SAM2处理
"""

import os
import shutil
from pathlib import Path
import argparse

def prepare_images(input_dir, output_dir):
    """准备图片文件，重命名为数字序列"""

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []

    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f"*{ext}"))
        image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))

    # 按文件名排序
    image_files = sorted(image_files)

    if len(image_files) == 0:
        print(f"错误：在 {input_dir} 中没有找到图片文件")
        return False

    print(f"找到 {len(image_files)} 个图片文件")

    # 创建映射文件
    mapping = {}

    # 重命名并复制文件
    for i, img_file in enumerate(image_files):
        # 新文件名：00000.jpg, 00001.jpg, ...
        new_name = f"{i:05d}.jpg"
        new_path = os.path.join(output_dir, new_name)

        # 复制文件
        shutil.copy2(img_file, new_path)

        # 记录映射关系
        mapping[new_name] = str(img_file)

        print(f"  {img_file.name} -> {new_name}")

    # 保存映射关系
    mapping_file = os.path.join(output_dir, "filename_mapping.txt")
    with open(mapping_file, 'w') as f:
        for new_name, original_path in mapping.items():
            f.write(f"{new_name} -> {original_path}\n")

    print(f"\n图片准备完成！")
    print(f"输出目录: {output_dir}")
    print(f"映射文件: {mapping_file}")

    return True

def main():
    parser = argparse.ArgumentParser(description='图片预处理脚本')
    parser.add_argument('--input_dir', type=str, default='croped_images',
                       help='输入图片目录 (默认: croped_images)')
    parser.add_argument('--output_dir', type=str, default='prepared_images',
                       help='输出图片目录 (默认: prepared_images)')

    args = parser.parse_args()

    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, args.input_dir)
    output_dir = os.path.join(script_dir, args.output_dir)

    # 检查输入目录
    if not os.path.exists(input_dir):
        print(f"错误：输入目录不存在: {input_dir}")
        return

    # 准备图片
    success = prepare_images(input_dir, output_dir)

    if success:
        print(f"\n现在可以使用准备好的图片进行分割:")
        print(
            "  python interactive_sam2.py "
            f"--input_dir {args.output_dir} --output_dir masks"
        )

if __name__ == "__main__":
    main()
