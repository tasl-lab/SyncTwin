#!/usr/bin/env python3
"""
RealSense Camera Interface for SAM2 Real-time Segmentation
Optimized for SAM2 camera predictor integration
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import logging
import time
import threading
from typing import Tuple, Optional, Dict, Any, Callable
from pathlib import Path


class RealSenseInterface:
    """
    RealSense camera interface optimized for SAM2 real-time segmentation
    """

    def __init__(self,
                 width: int = 640,
                 height: int = 480,
                 fps: int = 30,
                 enable_depth: bool = True,
                 enable_color: bool = True):
        """
        Initialize RealSense camera interface

        Args:
            width: Image width
            height: Image height
            fps: Frames per second
            enable_depth: Enable depth stream
            enable_color: Enable color stream
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_depth = enable_depth
        self.enable_color = enable_color

        # Initialize pipeline and config
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # Camera intrinsics
        self.color_intrinsics = None
        self.depth_intrinsics = None
        self.depth_to_color_extrinsics = None

        # Alignment object
        self.align = None

        # Status
        self.is_streaming = False
        self.frame_count = 0

        # Frame callback
        self.frame_callback = None

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def configure_streams(self):
        """Configure color and depth streams"""
        if self.enable_color:
            # 修复: 使用 RGB 格式而不是 BGR，避免点云颜色错误
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)

        if self.enable_depth:
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

    def start_streaming(self, max_retries: int = 3, test_frames: int = 3) -> bool:
        """
        Start camera streaming with validation

        Args:
            max_retries: Maximum number of retry attempts
            test_frames: Number of test frames to validate streaming

        Returns:
            bool: True if successful and validated, False otherwise
        """
        for attempt in range(max_retries):
            try:
                self.logger.info(f"Starting camera (attempt {attempt + 1}/{max_retries})")

                if attempt > 0:
                    self._reset_pipeline()
                    time.sleep(2)

                self.configure_streams()

                # Start streaming
                profile = self.pipeline.start(self.config)

                # Get camera intrinsics
                if self.enable_color:
                    color_stream = profile.get_stream(rs.stream.color)
                    self.color_intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

                if self.enable_depth:
                    depth_stream = profile.get_stream(rs.stream.depth)
                    self.depth_intrinsics = depth_stream.as_video_stream_profile().get_intrinsics()

                # Setup alignment
                if self.enable_depth and self.enable_color:
                    self.depth_to_color_extrinsics = depth_stream.get_extrinsics_to(color_stream)
                    self.align = rs.align(rs.stream.color)

                self.is_streaming = True
                self.frame_count = 0
                self.logger.info(f"RealSense camera started at {self.width}x{self.height}@{self.fps}fps")

                # Validate streaming
                if self._validate_streaming(test_frames):
                    self.logger.info(f"✅ Camera validated successfully on attempt {attempt + 1}")
                    return True
                else:
                    self.logger.warning(f"❌ Camera validation failed on attempt {attempt + 1}")
                    self._stop_streaming_internal()

            except Exception as e:
                self.logger.warning(f"Camera start attempt {attempt + 1} failed: {e}")
                self._stop_streaming_internal()

            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2
                self.logger.info(f"Waiting {wait_time}s before retry...")
                time.sleep(wait_time)

        self.logger.error("❌ Failed to start camera after all attempts")
        return False

    def _reset_pipeline(self):
        """Reset pipeline for retry"""
        try:
            if hasattr(self, 'pipeline') and self.pipeline:
                self.pipeline.stop()
        except:
            pass

        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.is_streaming = False

    def _stop_streaming_internal(self):
        """Internal method to stop streaming"""
        try:
            if self.is_streaming and hasattr(self, 'pipeline'):
                self.pipeline.stop()
        except:
            pass
        self.is_streaming = False

    def _validate_streaming(self, test_frames: int) -> bool:
        """Validate streaming by testing frame acquisition"""
        self.logger.info(f"Validating streaming with {test_frames} test frames...")

        successful_frames = 0

        for i in range(test_frames):
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=2000)

                has_color = frames.get_color_frame() is not None if self.enable_color else True
                has_depth = frames.get_depth_frame() is not None if self.enable_depth else True

                if has_color and has_depth:
                    successful_frames += 1
                    self.logger.info(f"  ✅ Test frame {i+1}/{test_frames}: OK")
                else:
                    self.logger.warning(f"  ❌ Test frame {i+1}/{test_frames}: Incomplete")

            except Exception as e:
                self.logger.warning(f"  ❌ Test frame {i+1}/{test_frames}: {e}")

            time.sleep(0.1)

        success_rate = successful_frames / test_frames
        self.logger.info(f"Validation: {successful_frames}/{test_frames} frames ({success_rate:.1%})")

        return success_rate >= 0.66

    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get current RGB and depth frames

        Returns:
            Tuple of (color_image, depth_image, aligned_depth_image)
        """
        if not self.is_streaming:
            return None, None, None

        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)

            color_image = None
            depth_image = None
            aligned_depth_image = None

            if self.enable_color:
                color_frame = frames.get_color_frame()
                if color_frame:
                    color_image = np.asanyarray(color_frame.get_data())
                    self.frame_count += 1

            if self.enable_depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth_image = np.asanyarray(depth_frame.get_data())

            # Align depth to color
            if self.enable_depth and self.enable_color and self.align:
                try:
                    aligned_frames = self.align.process(frames)
                    aligned_depth_frame = aligned_frames.get_depth_frame()
                    if aligned_depth_frame:
                        aligned_depth_image = np.asanyarray(aligned_depth_frame.get_data())
                except Exception as e:
                    self.logger.warning(f"Depth alignment failed: {e}")
                    aligned_depth_image = depth_image

            return color_image, depth_image, aligned_depth_image

        except Exception as e:
            if "timeout" not in str(e).lower():
                self.logger.warning(f"Failed to get frames: {e}")
            return None, None, None

    def set_frame_callback(self, callback: Callable[[np.ndarray, Optional[np.ndarray]], None]):
        """Set callback function for frame processing"""
        self.frame_callback = callback

    def get_camera_info(self) -> Dict[str, Any]:
        """Get camera intrinsic parameters"""
        info = {
            'width': self.width,
            'height': self.height,
            'fps': self.fps,
            'is_streaming': self.is_streaming,
            'frame_count': self.frame_count
        }

        if self.color_intrinsics:
            info['color_intrinsics'] = {
                'fx': self.color_intrinsics.fx,
                'fy': self.color_intrinsics.fy,
                'ppx': self.color_intrinsics.ppx,
                'ppy': self.color_intrinsics.ppy,
                'coeffs': self.color_intrinsics.coeffs
            }

        if self.depth_intrinsics:
            info['depth_intrinsics'] = {
                'fx': self.depth_intrinsics.fx,
                'fy': self.depth_intrinsics.fy,
                'ppx': self.depth_intrinsics.ppx,
                'ppy': self.depth_intrinsics.ppy,
                'coeffs': self.depth_intrinsics.coeffs
            }

        return info

    def stop_streaming(self):
        """Stop camera streaming and release resources"""
        if self.is_streaming:
            try:
                self.pipeline.stop()
                self.is_streaming = False
                self.logger.info("RealSense camera stopped")

                time.sleep(1)
                import gc
                gc.collect()

            except Exception as e:
                self.logger.warning(f"Error stopping camera: {e}")
                self.is_streaming = False

    def __enter__(self):
        """Context manager entry"""
        self.start_streaming()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop_streaming()

    def __del__(self):
        """Destructor"""
        try:
            if hasattr(self, 'is_streaming') and self.is_streaming:
                self.stop_streaming()
        except:
            pass
