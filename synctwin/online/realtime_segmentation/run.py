#!/usr/bin/env python3
"""
Main launcher for SAM2 + RealSense Real-time Segmentation
"""

import argparse

from synctwin.paths import WEIGHTS_ROOT

def main():
    """Main launcher function"""
    print("🎯 SAM2 + RealSense Real-time Segmentation")
    print("=" * 50)

    parser = argparse.ArgumentParser(description="Real-time Segmentation with RealSense + SAM2")
    parser.add_argument("--width", type=int, default=640, help="Camera width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Camera height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Camera FPS (default: 30)")
    parser.add_argument("--model", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml",
                       help="SAM2 model config")
    parser.add_argument("--checkpoint", type=str,
                       default=str(WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_large.pt"),
                       help="SAM2 checkpoint")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"],
                       help="Device to run on")

    args = parser.parse_args()

    print(f"📷 Camera: {args.width}x{args.height}@{args.fps}fps")
    print(f"🤖 Model: {args.model}")
    print(f"💾 Checkpoint: {args.checkpoint}")
    print(f"🖥️  Device: {args.device}")
    print()

    try:
        # Import and run the application
        from synctwin.online.realtime_segmentation.core.realtime_segmentation_app import RealtimeSegmentationApp

        app = RealtimeSegmentationApp(
            camera_width=args.width,
            camera_height=args.height,
            camera_fps=args.fps,
            sam2_model=args.model,
            sam2_checkpoint=args.checkpoint,
            device=args.device,
        )

        app.run()

    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Make sure all dependencies are installed:")
        print("  - pyrealsense2")
        print("  - torch")
        print("  - opencv-python")
        print("  - numpy")
        print("  - SAM2 (properly installed)")
        return 1

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
