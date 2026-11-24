#!/usr/bin/env python3
"""
Real-time Segmentation Application
Integrates RealSense camera with SAM2 camera predictor for real-time segmentation
"""

import cv2
import numpy as np
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from synctwin.paths import OUTPUTS_ROOT, WEIGHTS_ROOT
from synctwin.online.realtime_segmentation.core.pointcloud_processor import PointCloudProcessor
from synctwin.online.realtime_segmentation.core.realsense_interface import RealSenseInterface
from synctwin.online.realtime_segmentation.core.sam2_camera_wrapper import SAM2CameraWrapper


class RealtimeSegmentationApp:
    """
    Main application for real-time segmentation using RealSense + SAM2
    """

    def __init__(self,
                 camera_width: int = 640,
                 camera_height: int = 480,
                 camera_fps: int = 30,
                 sam2_model: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                 sam2_checkpoint: str = str(
                     WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_large.pt"
                 ),
                 device: str = "cuda"):
        """
        Initialize the real-time segmentation application

        Args:
            camera_width: Camera width
            camera_height: Camera height
            camera_fps: Camera FPS
            sam2_model: SAM2 model config path
            sam2_checkpoint: SAM2 checkpoint path
            device: SAM2 inference device ("cuda" or "cpu")
        """
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps

        # Initialize components
        self.camera = None
        self.sam2_wrapper = None
        self.pointcloud_processor = None

        # Application state
        self.is_running = False
        self.current_frame = None
        self.current_masks = {}

        # Mouse interaction state
        self.mouse_points = []
        self.mouse_labels = []
        self.drawing_box = False
        self.box_start = None
        self.box_end = None

        # Output directory
        self.output_dir = (
            OUTPUTS_ROOT / "realtime_segmentation" /
            datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Initialize components and release earlier resources if a later step fails.
        try:
            self._initialize_camera()
            self._initialize_sam2(sam2_model, sam2_checkpoint, device)
            self._initialize_pointcloud_processor()
        except Exception:
            if self.camera:
                self.camera.stop_streaming()
            if self.sam2_wrapper:
                self.sam2_wrapper.cleanup()
            raise

    def _initialize_camera(self):
        """Initialize RealSense camera"""
        try:
            self.camera = RealSenseInterface(
                width=self.camera_width,
                height=self.camera_height,
                fps=self.camera_fps
            )

            if self.camera.start_streaming():
                self.logger.info("✅ RealSense camera initialized successfully")
            else:
                raise RuntimeError("Failed to start camera streaming")

        except Exception as e:
            self.logger.error(f"Failed to initialize camera: {e}")
            raise

    def _initialize_sam2(self, model_cfg: str, checkpoint: str, device: str):
        """Initialize SAM2 camera wrapper"""
        try:
            self.sam2_wrapper = SAM2CameraWrapper(
                model_cfg=model_cfg,
                checkpoint=checkpoint,
                device=device,
            )
            self.logger.info("✅ SAM2 camera wrapper initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize SAM2: {e}")
            raise

    def _initialize_pointcloud_processor(self):
        """Initialize point cloud processor"""
        try:
            self.pointcloud_processor = PointCloudProcessor()
            self.logger.info("✅ Point cloud processor initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize point cloud processor: {e}")
            raise

    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for object selection"""
        if event == cv2.EVENT_LBUTTONDOWN:
            if flags & cv2.EVENT_FLAG_CTRLKEY:
                # Negative point
                self.mouse_points.append((x, y))
                self.mouse_labels.append(0)
                self.logger.info(f"Added negative point at ({x}, {y})")
            elif flags & cv2.EVENT_FLAG_SHIFTKEY:
                # Start box drawing
                self.drawing_box = True
                self.box_start = (x, y)
                self.box_end = (x, y)
            else:
                # Positive point
                self.mouse_points.append((x, y))
                self.mouse_labels.append(1)
                self.logger.info(f"Added positive point at ({x}, {y})")

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing_box:
            self.box_end = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and self.drawing_box:
            self.drawing_box = False
            self.box_end = (x, y)
            self.logger.info(f"Added box from {self.box_start} to {self.box_end}")

    def queue_object_from_prompts(self):
        """Queue object using current mouse prompts (doesn't send to SAM2 yet)"""
        if self.current_frame is None:
            return

        try:
            points = None
            labels = None
            box = None

            if self.mouse_points and self.mouse_labels:
                points = self.mouse_points.copy()
                labels = self.mouse_labels.copy()

            if self.box_start and self.box_end:
                x1, y1 = self.box_start
                x2, y2 = self.box_end
                box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

            if points or box:
                obj_id = self.sam2_wrapper.queue_object(
                    points=points,
                    labels=labels,
                    box=box
                )

                if obj_id > 0:
                    self.logger.info(f"📋 Queued object {obj_id} (total: {self.sam2_wrapper.get_queued_objects_count()})")
                    self.logger.info("💡 Press Enter to process all queued objects")
                else:
                    self.logger.warning("⚠️ Cannot queue object (tracking already started)")

                # Clear prompts
                self.clear_prompts()

        except Exception as e:
            self.logger.error(f"Failed to queue object: {e}")

    def process_all_queued_objects(self):
        """Process all queued objects and send to SAM2"""
        if self.current_frame is None:
            return

        try:
            queued_count = self.sam2_wrapper.get_queued_objects_count()
            if queued_count == 0:
                self.logger.warning("No objects queued for processing")
                return

            self.logger.info(f"🚀 Processing {queued_count} queued objects...")

            # Process all queued objects in batch
            masks = self.sam2_wrapper.process_queued_objects(self.current_frame)

            # Update current masks
            self.current_masks.update(masks)

            self.logger.info(f"✅ Processed {len(masks)} objects successfully")

        except Exception as e:
            self.logger.error(f"Failed to process queued objects: {e}")

    def add_object_from_prompts(self):
        """Add object using current mouse prompts (legacy method for compatibility)"""
        if self.current_frame is None:
            return

        try:
            points = None
            labels = None
            box = None

            if self.mouse_points and self.mouse_labels:
                points = self.mouse_points.copy()
                labels = self.mouse_labels.copy()

            if self.box_start and self.box_end:
                x1, y1 = self.box_start
                x2, y2 = self.box_end
                box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

            if points or box:
                obj_id, mask = self.sam2_wrapper.add_object(
                    frame=self.current_frame,
                    points=points,
                    labels=labels,
                    box=box
                )

                if mask is not None:
                    self.current_masks[obj_id] = mask
                    if self.sam2_wrapper.is_tracking_started():
                        self.logger.info(f"✅ Added object {obj_id} during tracking")
                    else:
                        self.logger.info(f"✅ Added object {obj_id}")
                else:
                    self.logger.warning(f"⚠️ Object {obj_id} queued for next session")

                # Clear prompts
                self.clear_prompts()

        except Exception as e:
            self.logger.error(f"Failed to add object: {e}")

    def add_object_during_tracking(self):
        """Add new object during tracking using current mouse prompts"""
        if self.current_frame is None:
            return

        if not self.sam2_wrapper.is_tracking_started():
            self.logger.warning("⚠️ Tracking not started yet. Use Space to queue objects or Enter to start tracking.")
            return

        try:
            points = None
            labels = None
            box = None

            if self.mouse_points and self.mouse_labels:
                points = self.mouse_points.copy()
                labels = self.mouse_labels.copy()

            if self.box_start and self.box_end:
                x1, y1 = self.box_start
                x2, y2 = self.box_end
                box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

            if points or box:
                obj_id, mask = self.sam2_wrapper.add_object_during_tracking(
                    frame=self.current_frame,
                    points=points,
                    labels=labels,
                    box=box
                )

                if mask is not None:
                    self.current_masks = self.sam2_wrapper.get_latest_masks()
                    self.logger.info(f"🎯 Added new object {obj_id} during tracking!")
                else:
                    self.logger.warning(f"⚠️ Failed to add object {obj_id} during tracking")

                # Clear prompts
                self.clear_prompts()
            else:
                self.logger.warning("⚠️ No prompts available. Click to add points or draw a box first.")

        except Exception as e:
            self.logger.error(f"Failed to add object during tracking: {e}")

    def clear_prompts(self):
        """Clear current prompts"""
        self.mouse_points.clear()
        self.mouse_labels.clear()
        self.box_start = None
        self.box_end = None

    def overlay_masks_on_frame(self, frame: np.ndarray, masks: Dict[int, np.ndarray], alpha: float = 0.6) -> np.ndarray:
        """Overlay masks on frame with different colors"""
        if not masks:
            return frame.copy()

        result = frame.copy()

        # Color palette for different objects
        colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (255, 128, 0),  # Orange
            (128, 0, 255),  # Purple
            (0, 128, 255),  # Light Blue
            (255, 128, 128) # Pink
        ]

        for i, (obj_id, mask) in enumerate(masks.items()):
            if mask is not None and np.any(mask > 0):
                color = colors[i % len(colors)]

                # Create colored mask
                colored_mask = np.zeros_like(frame, dtype=np.uint8)
                colored_mask[mask > 0] = color

                # Blend with original frame
                mask_area = mask > 0
                result[mask_area] = (alpha * colored_mask[mask_area] + (1 - alpha) * frame[mask_area]).astype(np.uint8)

        return result

    def draw_prompts(self, frame: np.ndarray) -> np.ndarray:
        """Draw current prompts on frame"""
        result = frame.copy()

        # Draw points
        for i, (point, label) in enumerate(zip(self.mouse_points, self.mouse_labels)):
            color = (0, 255, 0) if label == 1 else (0, 0, 255)
            cv2.circle(result, point, 5, color, -1)
            cv2.putText(result, f"{i+1}", (point[0]+10, point[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw box
        if self.box_start and self.box_end:
            cv2.rectangle(result, self.box_start, self.box_end, (255, 0, 0), 2)

        return result

    def save_results(self):
        """Save current segmentation results including point clouds"""
        if self.current_frame is None:
            return

        timestamp = datetime.now().strftime("%H%M%S")

        try:
            # Get current frames including depth
            color_img, depth_img, aligned_depth = self.camera.get_frames()

            if color_img is None or depth_img is None:
                self.logger.warning("No current frames available for saving")
                return

            # Save original frame
            original_file = self.output_dir / f"original_{timestamp}.jpg"
            cv2.imwrite(str(original_file), cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR))

            # Save overlay if we have masks
            if self.current_masks:
                overlay_frame = self.overlay_masks_on_frame(color_img, self.current_masks)
                overlay_file = self.output_dir / f"overlay_{timestamp}.jpg"
                cv2.imwrite(str(overlay_file), cv2.cvtColor(overlay_frame, cv2.COLOR_RGB2BGR))

                # Save individual masks
                for obj_id, mask in self.current_masks.items():
                    mask_file = self.output_dir / f"mask_{obj_id}_{timestamp}.jpg"
                    mask_colored = np.zeros_like(color_img)
                    mask_colored[mask > 0] = [255, 255, 255]
                    cv2.imwrite(str(mask_file), mask_colored)

                # Process point clouds if we have depth data
                if aligned_depth is not None and self.pointcloud_processor:
                    self._save_point_clouds(color_img, aligned_depth, timestamp)

            self.logger.info(f"✅ Results saved to {self.output_dir}")

        except Exception as e:
            self.logger.error(f"Failed to save results: {e}")

    def _save_point_clouds(self, color_img: np.ndarray, depth_img: np.ndarray, timestamp: str):
        """Save point clouds with segmentation"""
        try:
            # Get camera intrinsics
            camera_info = self.camera.get_camera_info()
            if 'color_intrinsics' not in camera_info:
                self.logger.warning("No camera intrinsics available for point cloud generation")
                return

            intrinsics = camera_info['color_intrinsics']

            # Create original point cloud
            original_cloud = self.pointcloud_processor.create_point_cloud_from_rgbd(
                color_img, depth_img, intrinsics
            )

            if len(original_cloud.points) == 0:
                self.logger.warning("Empty point cloud generated")
                return

            # Segment point cloud with masks
            colored_cloud, segmented_clouds = self.pointcloud_processor.segment_point_cloud_with_masks(
                original_cloud, self.current_masks, color_img, depth_img, intrinsics
            )

            # Save point clouds
            saved_files = self.pointcloud_processor.save_point_clouds(
                self.output_dir, timestamp, original_cloud, colored_cloud, segmented_clouds
            )

            # Get and save statistics
            stats = self.pointcloud_processor.get_point_cloud_statistics(
                original_cloud, segmented_clouds
            )

            stats_file = self.output_dir / f"pointcloud_stats_{timestamp}.txt"
            with open(stats_file, 'w') as f:
                f.write(f"Point Cloud Statistics - {timestamp}\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"Original points: {stats.get('original_points', 0)}\n")
                f.write(f"Total segmented points: {stats.get('total_segmented_points', 0)}\n\n")

                for obj_id, obj_stats in stats.get('objects', {}).items():
                    f.write(f"Object {obj_id}:\n")
                    f.write(f"  Points: {obj_stats['point_count']}\n")
                    f.write(f"  Centroid: {obj_stats['centroid']}\n")
                    f.write(f"  Volume: {obj_stats['volume']:.6f} m³\n\n")

            self.logger.info(f"✅ Point clouds saved: {len(saved_files)} files")

        except Exception as e:
            self.logger.error(f"Failed to save point clouds: {e}")

    def visualize_current_point_clouds(self):
        """Visualize current point clouds"""
        if self.current_frame is None:
            self.logger.warning("No current frame available for visualization")
            return

        try:
            # Get current frames including depth
            color_img, depth_img, aligned_depth = self.camera.get_frames()

            if color_img is None or aligned_depth is None:
                self.logger.warning("No depth data available for point cloud visualization")
                return

            if not self.current_masks:
                self.logger.warning("No segmentation masks available for visualization")
                return

            # Get camera intrinsics
            camera_info = self.camera.get_camera_info()
            if 'color_intrinsics' not in camera_info:
                self.logger.warning("No camera intrinsics available")
                return

            intrinsics = camera_info['color_intrinsics']

            # Create original point cloud
            original_cloud = self.pointcloud_processor.create_point_cloud_from_rgbd(
                color_img, aligned_depth, intrinsics
            )

            if len(original_cloud.points) == 0:
                self.logger.warning("Empty point cloud generated")
                return

            # Segment point cloud with masks
            colored_cloud, segmented_clouds = self.pointcloud_processor.segment_point_cloud_with_masks(
                original_cloud, self.current_masks, color_img, aligned_depth, intrinsics
            )

            # Visualize point clouds (non-blocking)
            self.pointcloud_processor.visualize_point_clouds_non_blocking(
                original_cloud, colored_cloud, segmented_clouds
            )

        except Exception as e:
            self.logger.error(f"Failed to visualize point clouds: {e}")

    def run(self):
        """Main application loop"""
        self.is_running = True

        # Setup OpenCV window
        cv2.namedWindow("SAM2 + RealSense Real-time Segmentation", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("SAM2 + RealSense Real-time Segmentation", self.mouse_callback)

        self.logger.info("🚀 Starting real-time segmentation...")
        self.logger.info("🎮 Controls:")
        self.logger.info("  Left click: Add positive point")
        self.logger.info("  Ctrl+Left click: Add negative point")
        self.logger.info("  Shift+Left drag: Draw bounding box")
        self.logger.info("  Space: Queue object (add to batch)")
        self.logger.info("  Enter: Process all queued objects")
        self.logger.info("  A: Add new object during tracking")
        self.logger.info("  S: Save results (images + point clouds)")
        self.logger.info("  V: Visualize current point clouds")
        self.logger.info("  C: Clear prompts")
        self.logger.info("  R: Reset session")
        self.logger.info("  Q: Quit")
        self.logger.info("")
        self.logger.info("📋 Workflow:")
        self.logger.info("  1. Select first object → Press Space (queues object)")
        self.logger.info("  2. Select more objects → Press Space (queues more)")
        self.logger.info("  3. Press Enter to process ALL queued objects")
        self.logger.info("  4. SAM2 starts tracking all objects simultaneously")
        self.logger.info("  5. 🆕 During tracking: Select new object → Press 'A' to add immediately")
        self.logger.info("  6. Use 'R' to reset and start over")

        frame_count = 0

        try:
            while self.is_running:
                # Get frame from camera
                color_img, depth_img, aligned_depth = self.camera.get_frames()

                if color_img is not None:
                    self.current_frame = color_img.copy()

                    # Track objects if we have any
                    if self.sam2_wrapper.get_object_count() > 0:
                        self.current_masks = self.sam2_wrapper.track_objects(color_img)

                    # Create display frame
                    display_frame = self.overlay_masks_on_frame(color_img, self.current_masks)
                    display_frame = self.draw_prompts(display_frame)

                    # Add status information
                    cv2.putText(display_frame, f"Frame: {frame_count}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(display_frame, f"Objects: {len(self.current_masks)}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(display_frame, f"Prompts: {len(self.mouse_points)}", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    # Add tracking status
                    if self.sam2_wrapper.is_tracking_started():
                        status_text = "Status: TRACKING"
                        status_color = (0, 255, 0)  # Green
                    else:
                        status_text = "Status: READY"
                        status_color = (255, 255, 0)  # Yellow
                    cv2.putText(display_frame, status_text, (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

                    # Add queued objects count
                    queued_count = self.sam2_wrapper.get_queued_objects_count()
                    if queued_count > 0:
                        cv2.putText(display_frame, f"Queued: {queued_count} (Press Enter)", (10, 150),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

                    # Add pending objects count if any
                    pending_count = self.sam2_wrapper.get_pending_objects_count()
                    if pending_count > 0:
                        cv2.putText(display_frame, f"Pending: {pending_count}", (10, 180),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2)

                    # Show frame (convert RGB to BGR for cv2.imshow)
                    display_frame_bgr = cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR)
                    cv2.imshow("SAM2 + RealSense Real-time Segmentation", display_frame_bgr)
                    frame_count += 1

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):  # Space - Queue object
                    self.queue_object_from_prompts()
                elif key == 13:  # Enter - Process queued objects
                    self.process_all_queued_objects()
                elif key in (ord('a'), ord('A')):  # A - Add object during tracking
                    self.add_object_during_tracking()
                elif key == ord('s'):  # Save
                    self.save_results()
                elif key == ord('v'):  # Visualize point clouds
                    self.logger.info("🎨 Opening 3D visualization window...")
                    self.visualize_current_point_clouds()
                elif key == ord('c'):  # Clear prompts
                    self.clear_prompts()
                elif key == ord('x'):  # Clear queued objects
                    self.sam2_wrapper.clear_queued_objects()
                    self.logger.info("🗑️ Cleared all queued objects")
                elif key == ord('r'):  # Reset
                    self.sam2_wrapper.reset_session()
                    self.current_masks = {}
                    self.clear_prompts()
                    self.logger.info("Session reset")

        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")

        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources"""
        self.is_running = False

        if self.camera:
            self.camera.stop_streaming()

        if self.sam2_wrapper:
            self.sam2_wrapper.cleanup()

        cv2.destroyAllWindows()
        self.logger.info("🧹 Application cleanup completed")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Real-time Segmentation with RealSense + SAM2")
    parser.add_argument("--width", type=int, default=640, help="Camera width")
    parser.add_argument("--height", type=int, default=480, help="Camera height")
    parser.add_argument("--fps", type=int, default=30, help="Camera FPS")
    parser.add_argument("--model", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml",
                       help="SAM2 model config")
    parser.add_argument("--checkpoint", type=str,
                        default=str(WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_large.pt"),
                       help="SAM2 checkpoint")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                        help="Inference device")

    args = parser.parse_args()

    try:
        app = RealtimeSegmentationApp(
            camera_width=args.width,
            camera_height=args.height,
            camera_fps=args.fps,
            sam2_model=args.model,
            sam2_checkpoint=args.checkpoint,
            device=args.device,
        )

        app.run()

    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
