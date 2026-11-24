#!/usr/bin/env python3
"""
交互式批量分割工具
操作逻辑：
1. 在第一张图片上选择分割点
2. 自动批量处理所有图片
3. 生成所有图片的mask文件
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import argparse
import json
from PIL import Image

from synctwin.paths import WEIGHTS_ROOT

# 设置matplotlib使用英文，避免中文字体问题
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# SAM 2 is installed as an external editable package by scripts/setup_models.sh.

class InteractiveBatchSegmentation:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.device = self.setup_device()
        self.predictor = self.load_sam2_model()

        # 加载图片文件列表
        self.image_files = self.load_image_files()
        self.first_image = self.load_first_image()

        # 分割状态
        self.inference_state = None
        self.current_object_id = 1
        self.objects = {}  # {object_id: {'points': [], 'labels': []}}
        self.current_masks = {}

        # 颜色设置
        self.colors = [
            (0, 0, 255),      # 红色
            (0, 255, 0),      # 绿色
            (255, 0, 0),      # 蓝色
            (0, 255, 255),    # 黄色
            (255, 0, 255),    # 紫色
            (255, 255, 0),    # 青色
        ]

        # UI状态
        self.selection_complete = False

        # 初始化
        self.setup_ui()
        self.init_sam2()

    def setup_device(self):
        """设置计算设备"""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"Using device: cuda")
            torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        else:
            device = torch.device("cpu")
            print(f"Using device: cpu")
        return device

    def load_sam2_model(self):
        """加载SAM2模型"""
        try:
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as error:
            raise ImportError(
                "SAM 2 is not installed; run scripts/setup_models.sh sam2-large"
            ) from error
        sam2_checkpoint = WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_large.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

        if not sam2_checkpoint.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {sam2_checkpoint}")

        predictor = build_sam2_video_predictor(
            model_cfg, str(sam2_checkpoint), device=self.device
        )
        print("SAM2 model loaded successfully")
        return predictor

    def load_image_files(self):
        """加载图片文件列表"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []

        for ext in image_extensions:
            image_files.extend(Path(self.input_dir).glob(f"*{ext}"))
            image_files.extend(Path(self.input_dir).glob(f"*{ext.upper()}"))

        image_files = sorted(image_files)

        if len(image_files) == 0:
            raise ValueError(f"No image files found in {self.input_dir}")

        print(f"Found {len(image_files)} image files")
        return image_files

    def load_first_image(self):
        """加载第一张图片"""
        first_image_path = self.image_files[0]
        image = Image.open(first_image_path)
        image_array = np.array(image)
        print(f"Loaded first image: {first_image_path.name}")
        print(f"Image shape: {image_array.shape}")
        return image_array

    def setup_ui(self):
        """设置用户界面"""
        self.fig, self.ax = plt.subplots(1, 1, figsize=(12, 8))
        self.fig.suptitle('Interactive Batch Segmentation - Select Objects on First Image', fontsize=16)

        self.ax.set_title('Click to select objects for batch processing')
        self.ax.axis('off')

        # 绑定事件
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)

        plt.tight_layout()

    def init_sam2(self):
        """初始化SAM2推理状态"""
        # 初始化SAM2推理状态（使用整个图片序列）
        self.inference_state = self.predictor.init_state(video_path=self.input_dir)

        # 更新显示
        self.update_display()

        print("SAM2 inference state initialized for batch processing")

    def update_display(self):
        """更新显示"""
        # 清除之前的显示
        self.ax.clear()

        # 创建显示图像（原图+mask叠加）
        display_img = self.create_overlay_image()

        # 显示图像
        self.ax.imshow(display_img)

        if not self.selection_complete:
            self.ax.set_title('Click to select objects for batch processing')
        else:
            self.ax.set_title('Selection complete! Processing all images...')

        self.ax.axis('off')

        # 绘制点击点
        self.draw_points()

        # 显示操作说明
        if not self.selection_complete:
            info_text = f"Current Object: {self.current_object_id}\\n"
            info_text += f"Total Objects: {len(self.objects)}\\n"
            info_text += "Left Click: Positive point\\n"
            info_text += "Right Click: Negative point\\n"
            info_text += "N: New object | U: Undo\\n"
            info_text += "ENTER: Start batch processing"
        else:
            info_text = "Batch processing in progress...\\n"
            info_text += "Please wait for completion."

        self.ax.text(0.02, 0.98, info_text, transform=self.ax.transAxes,
                     verticalalignment='top', fontsize=10,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.draw()

    def create_overlay_image(self):
        """创建叠加了mask的图像"""
        overlay = self.first_image.copy()

        if self.current_masks:
            for obj_id, mask in self.current_masks.items():
                if obj_id in self.objects:
                    color_idx = (obj_id - 1) % len(self.colors)
                    color = self.colors[color_idx]

                    # 确保mask是2D的
                    if len(mask.shape) > 2:
                        mask = mask.squeeze()

                    # 检查mask是否有效
                    mask_pixels = np.sum(mask > 0)

                    if mask_pixels > 0:
                        # 创建彩色mask
                        mask_colored = np.zeros_like(overlay)
                        mask_colored[mask > 0] = color

                        # 叠加到overlay
                        alpha = 0.4
                        overlay = cv2.addWeighted(overlay, 1-alpha, mask_colored, alpha, 0)

        return overlay

    def draw_points(self):
        """绘制所有物体的点"""
        for obj_id, obj_data in self.objects.items():
            color_idx = (obj_id - 1) % len(self.colors)
            # 转换BGR到RGB用于matplotlib显示
            color_bgr = self.colors[color_idx]
            color_rgb = (color_bgr[2]/255.0, color_bgr[1]/255.0, color_bgr[0]/255.0)

            points = obj_data['points']
            labels = obj_data['labels']

            for i, (point, label) in enumerate(zip(points, labels)):
                x, y = point
                if label == 1:  # 正向点击
                    marker = 'o'
                    edge_color = 'white'
                    size = 100
                else:  # 负向点击
                    marker = 'x'
                    edge_color = 'black'
                    size = 120

                self.ax.scatter(x, y, c=[color_rgb], s=size, marker=marker,
                               edgecolors=edge_color, linewidths=2)

                # 添加物体ID标签（只在第一个点显示）
                if i == 0:
                    self.ax.text(x + 15, y - 15, f'Obj{obj_id}',
                                color=color_rgb, fontweight='bold', fontsize=12,
                                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    def on_click(self, event):
        """处理鼠标点击事件"""
        if self.selection_complete:
            return

        if event.inaxes != self.ax:
            return

        if event.xdata is None or event.ydata is None:
            return

        x, y = int(event.xdata), int(event.ydata)

        # 确定点击类型
        if event.button == 1:  # 左键 - 正向点击
            label = 1
            print(f"Added positive click: ({x}, {y}) to object {self.current_object_id}")
        elif event.button == 3:  # 右键 - 负向点击
            label = 0
            print(f"Added negative click: ({x}, {y}) to object {self.current_object_id}")
        else:
            return

        # 添加点到当前物体
        self.add_point_to_object(self.current_object_id, x, y, label)

        # 实时更新分割结果（仅在第一帧）
        self.update_segmentation_preview()

        # 更新显示
        self.update_display()

    def add_point_to_object(self, obj_id, x, y, label):
        """添加点到指定物体"""
        if obj_id not in self.objects:
            self.objects[obj_id] = {
                'points': [],
                'labels': []
            }

        self.objects[obj_id]['points'].append([x, y])
        self.objects[obj_id]['labels'].append(label)

    def update_segmentation_preview(self):
        """更新分割预览（仅第一帧）"""
        try:
            # 清除之前的物体
            self.predictor.reset_state(self.inference_state)
            self.current_masks = {}

            # 逐个添加物体，确保每个物体都能正确分割
            for obj_id, obj_data in self.objects.items():
                if len(obj_data['points']) > 0:
                    points = np.array(obj_data['points'], dtype=np.float32)
                    labels = np.array(obj_data['labels'], dtype=np.int32)

                    # 添加物体到SAM2（仅第一帧）
                    _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
                        inference_state=self.inference_state,
                        frame_idx=0,  # 第一帧
                        obj_id=obj_id,
                        points=points,
                        labels=labels,
                    )

                    # 获取对应物体的mask
                    if len(out_mask_logits) > 0 and obj_id in out_obj_ids:
                        # 找到对应obj_id的mask索引
                        mask_idx = out_obj_ids.index(obj_id)
                        if mask_idx < len(out_mask_logits):
                            mask = (out_mask_logits[mask_idx] > 0.0).cpu().numpy()
                            self.current_masks[obj_id] = mask
                            mask_pixels = np.sum(mask > 0)
                            print(f"Object {obj_id} updated ({mask_pixels} pixels)")
                        else:
                            print(f"Warning: Mask index {mask_idx} out of range for object {obj_id}")
                    else:
                        print(f"Warning: No mask generated for object {obj_id}")

        except Exception as e:
            print(f"Preview update error: {e}")
            import traceback
            traceback.print_exc()

    def on_key_press(self, event):
        """处理键盘事件"""
        if self.selection_complete:
            return

        if event.key == 'n':  # 新物体
            self.current_object_id += 1
            print(f"Started new object: {self.current_object_id}")
            # 更新分割预览以保持当前所有物体的mask显示
            self.update_segmentation_preview()
            self.update_display()
        elif event.key == 'u':  # 撤销最后一个点
            if self.current_object_id in self.objects and len(self.objects[self.current_object_id]['points']) > 0:
                self.objects[self.current_object_id]['points'].pop()
                self.objects[self.current_object_id]['labels'].pop()

                # 如果物体没有点了，删除物体
                if len(self.objects[self.current_object_id]['points']) == 0:
                    del self.objects[self.current_object_id]
                    if self.current_object_id in self.current_masks:
                        del self.current_masks[self.current_object_id]

                print(f"Undid last point for object {self.current_object_id}")
                self.update_segmentation_preview()
                self.update_display()
        elif event.key == 'enter':  # 开始批量处理
            if self.objects:
                self.start_batch_processing()
            else:
                print("No objects selected. Please add some objects first.")
        elif event.key == 'q':  # 退出
            plt.close()

    def start_batch_processing(self):
        """开始批量处理所有图片"""
        if not self.objects:
            print("No objects to process")
            return

        print("\\n=== Starting Batch Processing ===")
        print(f"Processing {len(self.image_files)} images with {len(self.objects)} objects")

        self.selection_complete = True
        self.update_display()

        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)

        try:
            # 重新初始化SAM2状态
            self.predictor.reset_state(self.inference_state)

            # 添加所有物体到第一帧
            for obj_id, obj_data in self.objects.items():
                points = np.array(obj_data['points'], dtype=np.float32)
                labels = np.array(obj_data['labels'], dtype=np.int32)

                self.predictor.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=0,
                    obj_id=obj_id,
                    points=points,
                    labels=labels,
                )
                print(f"Added object {obj_id} with {len(points)} points")

            # 传播到所有帧
            print("Propagating segmentation to all frames...")
            video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(self.inference_state):
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
                print(f"Processed frame {out_frame_idx}")

            # 保存每个物体的mask
            for obj_id in self.objects.keys():
                obj_dir = os.path.join(self.output_dir, f"object_{obj_id}")
                os.makedirs(obj_dir, exist_ok=True)

                for frame_idx in range(len(self.image_files)):
                    if frame_idx in video_segments and obj_id in video_segments[frame_idx]:
                        mask = video_segments[frame_idx][obj_id]
                        if len(mask.shape) > 2:
                            mask = mask.squeeze()
                        mask_image = (mask * 255).astype(np.uint8)

                        # 保存mask
                        img_name = self.image_files[frame_idx].stem
                        mask_path = os.path.join(obj_dir, f"{img_name}_mask.png")
                        cv2.imwrite(mask_path, mask_image)

                print(f"Saved masks for object {obj_id}")

            # 保存配置
            config = {
                'objects': {},
                'input_dir': self.input_dir,
                'output_dir': self.output_dir,
                'num_frames': len(self.image_files),
                'processing_complete': True
            }

            for obj_id, obj_data in self.objects.items():
                config['objects'][str(obj_id)] = {
                    'points': obj_data['points'],
                    'labels': obj_data['labels']
                }

            config_path = os.path.join(self.output_dir, "batch_segmentation_config.json")
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)

            print(f"\\n=== Batch Processing Complete! ===")
            print(f"Results saved to: {self.output_dir}")
            print(f"Config saved to: {config_path}")
            print(f"Processed {len(self.image_files)} images with {len(self.objects)} objects")

            # 更新UI显示完成状态
            self.ax.set_title('Batch processing completed successfully!')
            plt.draw()

        except Exception as e:
            print(f"Batch processing error: {e}")
            import traceback
            traceback.print_exc()

    def run(self):
        """运行交互式工具"""
        print("\\n=== Interactive Batch Segmentation Tool ===")
        print("Step 1: Select objects on the first image")
        print("Step 2: Press ENTER to start batch processing")
        print("\\nInstructions:")
        print("- Left Click: Add positive point (include region)")
        print("- Right Click: Add negative point (exclude region)")
        print("- N key: Start new object")
        print("- U key: Undo last point")
        print("- ENTER key: Start batch processing all images")
        print("- Q key: Quit")
        print("\\nClick on the first image to select objects!")
        print()

        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Interactive Batch Segmentation Tool')
    parser.add_argument('--input_dir', type=str, default='prepared_images',
                       help='Input image directory (default: prepared_images)')
    parser.add_argument('--output_dir', type=str, default='masks',
                       help='Output mask directory (default: masks)')

    args = parser.parse_args()

    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, args.input_dir)
    output_dir = os.path.join(script_dir, args.output_dir)

    # 检查输入目录
    if not os.path.exists(input_dir):
        print(f"Error: Input directory not found: {input_dir}")
        return

    try:
        # 创建并运行工具
        tool = InteractiveBatchSegmentation(input_dir, output_dir)
        tool.run()

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
