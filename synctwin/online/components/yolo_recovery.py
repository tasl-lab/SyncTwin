#!/usr/bin/env python3
"""Open-vocabulary YOLO recovery detector for SyncTwin memory-bank objects."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from synctwin.paths import OUTPUTS_ROOT, WEIGHTS_ROOT


ONLINE_RUN = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = WEIGHTS_ROOT / "yolo" / "yolov8s-worldv2.pt"

# Multiple phrases improve zero-shot recall.  Class-agnostic NMS removes
# duplicate boxes produced by aliases that describe the same physical object.
DATABASE_PROMPTS: Dict[int, Dict[str, object]] = {
    1: {
        "name": "Bottle World Mm",
        "prompts": (
            "black sports water bottle", "black thermos bottle",
            "plastic water bottle", "water bottle", "bottle",
        ),
    },
    2: {
        "name": "Chips Can",
        "prompts": (
            "green Pringles chips can", "Pringles potato chips can",
            "potato chips can", "chips can",
        ),
    },
    3: {
        "name": "Cookie Box",
        "prompts": (
            "red Nut Thins cracker box", "Nut Thins box", "cracker box",
            "cookie box", "red snack box",
        ),
    },
    4: {
        "name": "Ketchup",
        "prompts": (
            "orange ketchup squeeze bottle", "ketchup squeeze bottle",
            "tomato sauce bottle", "ketchup bottle",
        ),
    },
}

# Chips Can (DB 2) is temporarily disabled because the zero-shot model
# consistently confuses the green can with Bottle in the current camera setup.
# Keep its vocabulary above so it can be re-enabled from the CLI after a
# closed-set model is trained.
DEFAULT_ENABLED_DATABASE_IDS = (1, 3, 4)


@dataclass(frozen=True)
class YoloDetection:
    database_id: int
    database_name: str
    prompt: str
    confidence: float
    xyxy: Tuple[int, int, int, int]
    center: Tuple[int, int]

    def contains(self, point: Tuple[int, int]) -> bool:
        x, y = point
        x1, y1, x2, y2 = self.xyxy
        return x1 <= x <= x2 and y1 <= y <= y2


def _torch_memory() -> Optional[Dict[str, float]]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return {
            "allocated_mib": float(torch.cuda.memory_allocated() / (1024 ** 2)),
            "reserved_mib": float(torch.cuda.memory_reserved() / (1024 ** 2)),
            "max_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
            "max_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
        }
    except Exception:
        return None


class YoloRecoveryDetector:
    """Detect known database categories and return stable database IDs."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        device: str = "cuda",
        confidence: float = 0.15,
        iou: float = 0.45,
        image_size: int = 640,
        warmup: bool = True,
        enabled_database_ids: Sequence[int] = DEFAULT_ENABLED_DATABASE_IDS,
    ):
        if not 0.0 < confidence <= 1.0:
            raise ValueError("YOLO confidence must be in (0, 1]")
        if not 0.0 < iou <= 1.0:
            raise ValueError("YOLO IoU must be in (0, 1]")
        if image_size < 64:
            raise ValueError("YOLO image size must be at least 64")

        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YOLO model not found: {self.model_path}. "
                "Run the deployment command from README.md first."
            )
        self.device = self._normalize_device(device)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.enabled_database_ids = self._normalize_enabled_database_ids(
            enabled_database_ids
        )
        self.prompt_to_database_id: Dict[int, int] = {}
        self.reference_appearances: Dict[int, np.ndarray] = {}
        self.prompts: List[str] = []
        for database_id in self.enabled_database_ids:
            spec = DATABASE_PROMPTS[database_id]
            for prompt in spec["prompts"]:
                self.prompt_to_database_id[len(self.prompts)] = database_id
                self.prompts.append(str(prompt))

        before = _torch_memory()
        started = time.perf_counter()
        from ultralytics import YOLO, YOLOWorld

        # A custom closed-set model can replace YOLO-World without changing the
        # pipeline. Its class names are mapped to database IDs below.
        self.is_world_model = "world" in self.model_path.stem.lower()
        self.model = (
            YOLOWorld(str(self.model_path), verbose=False)
            if self.is_world_model
            else YOLO(str(self.model_path), verbose=False)
        )
        model_loaded = time.perf_counter()
        if self.is_world_model:
            self.model.set_classes(self.prompts)
        else:
            self._configure_closed_set_mapping()
        vocabulary_ready = time.perf_counter()
        self.model.to(self.device)

        warmup_ms = 0.0
        if warmup:
            warmup_start = time.perf_counter()
            self.detect(np.zeros((480, 640, 3), dtype=np.uint8))
            self._synchronize()
            warmup_ms = (time.perf_counter() - warmup_start) * 1000.0
        after = _torch_memory()
        self.startup_telemetry = {
            "model": str(self.model_path),
            "device": self.device,
            "enabled_database_ids": list(self.enabled_database_ids),
            "model_load_ms": (model_loaded - started) * 1000.0,
            "vocabulary_encode_ms": (vocabulary_ready - model_loaded) * 1000.0,
            "warmup_ms": warmup_ms,
            "total_ms": (time.perf_counter() - started) * 1000.0,
            "torch_before": before,
            "torch_after": after,
            "torch_allocated_delta_mib": (
                None if before is None or after is None
                else after["allocated_mib"] - before["allocated_mib"]
            ),
            "torch_reserved_delta_mib": (
                None if before is None or after is None
                else after["reserved_mib"] - before["reserved_mib"]
            ),
        }
        self.last_timing: Dict[str, float] = {}

    @staticmethod
    def _normalize_enabled_database_ids(values: Sequence[int]) -> Tuple[int, ...]:
        enabled = tuple(dict.fromkeys(int(value) for value in values))
        unknown = sorted(set(enabled) - set(DATABASE_PROMPTS))
        if unknown:
            raise ValueError(f"Unknown YOLO database IDs: {unknown}")
        if not enabled:
            raise ValueError("At least one YOLO database ID must be enabled")
        return enabled

    @staticmethod
    def _normalize_device(device: str) -> str:
        import torch

        requested = str(device).strip().lower()
        if requested in ("cuda", "gpu"):
            requested = "cuda:0"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return requested

    def _configure_closed_set_mapping(self):
        aliases = {}
        for database_id in self.enabled_database_ids:
            spec = DATABASE_PROMPTS[database_id]
            aliases[str(spec["name"]).lower()] = database_id
            for prompt in spec["prompts"]:
                aliases[str(prompt).lower()] = database_id
        self.prompt_to_database_id.clear()
        names = self.model.names
        items = names.items() if isinstance(names, dict) else enumerate(names)
        for class_index, class_name in items:
            normalized = str(class_name).strip().lower().replace("_", " ")
            database_id = aliases.get(normalized)
            if database_id is not None:
                self.prompt_to_database_id[int(class_index)] = database_id
        if not self.prompt_to_database_id:
            raise ValueError(
                "Custom YOLO weight has no recognized class names. Expected names like "
                "bottle, chips can, cookie box, or ketchup bottle."
            )

    @staticmethod
    def _synchronize():
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass

    def detect(self, frame_rgb: np.ndarray) -> List[YoloDetection]:
        """Run detection on an RGB uint8 image."""
        if frame_rgb is None or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            raise ValueError("YOLO input must be an RGB image with shape HxWx3")
        inference_device = 0 if self.device == "cuda:0" else self.device
        started = time.perf_counter()
        results = self.model.predict(
            source=np.ascontiguousarray(frame_rgb[..., ::-1]),
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            device=inference_device,
            agnostic_nms=True,
            verbose=False,
        )
        self._synchronize()
        total_ms = (time.perf_counter() - started) * 1000.0
        result = results[0]
        speed = getattr(result, "speed", {}) or {}
        self.last_timing = {
            "preprocess_ms": float(speed.get("preprocess", 0.0)),
            "inference_ms": float(speed.get("inference", 0.0)),
            "postprocess_ms": float(speed.get("postprocess", 0.0)),
            "total_ms": total_ms,
        }

        detections: List[YoloDetection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections
        xyxy_values = boxes.xyxy.detach().cpu().numpy()
        confidence_values = boxes.conf.detach().cpu().numpy()
        class_values = boxes.cls.detach().cpu().numpy().astype(int)
        model_names = self.model.names
        for xyxy, score, class_index in zip(
            xyxy_values, confidence_values, class_values
        ):
            database_id = self.prompt_to_database_id.get(int(class_index))
            if database_id is None:
                continue
            x1, y1, x2, y2 = np.rint(xyxy).astype(int).tolist()
            height, width = frame_rgb.shape[:2]
            x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
            y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
            if x2 <= x1 or y2 <= y1:
                continue
            prompt = (
                str(model_names.get(class_index, class_index))
                if isinstance(model_names, dict)
                else str(model_names[class_index])
            )
            detections.append(
                YoloDetection(
                    database_id=database_id,
                    database_name=str(DATABASE_PROMPTS[database_id]["name"]),
                    prompt=prompt,
                    confidence=float(score),
                    xyxy=(x1, y1, x2, y2),
                    center=((x1 + x2) // 2, (y1 + y2) // 2),
                )
            )
        return self._deduplicate(detections)

    @staticmethod
    def _box_iou(first: YoloDetection, second: YoloDetection) -> float:
        ax1, ay1, ax2, ay2 = first.xyxy
        bx1, by1, bx2, by2 = second.xyxy
        intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
            0, min(ay2, by2) - max(ay1, by1)
        )
        first_area = max(1, (ax2 - ax1) * (ay2 - ay1))
        second_area = max(1, (bx2 - bx1) * (by2 - by1))
        return float(intersection / max(1, first_area + second_area - intersection))

    @classmethod
    def _deduplicate(cls, detections: Sequence[YoloDetection]):
        kept: List[YoloDetection] = []
        for detection in sorted(
            detections, key=lambda item: item.confidence, reverse=True
        ):
            if all(cls._box_iou(detection, other) < 0.45 for other in kept):
                kept.append(detection)
        return kept

    @staticmethod
    def _appearance_descriptor(
        frame_rgb: np.ndarray,
        xyxy: Optional[Tuple[int, int, int, int]] = None,
        mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        height, width = frame_rgb.shape[:2]
        if xyxy is None:
            x1, y1, x2, y2 = 0, 0, width, height
        else:
            x1, y1, x2, y2 = xyxy
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame_rgb[y1:y2, x1:x2]
        if mask is not None:
            selected = np.asarray(mask[y1:y2, x1:x2] > 0, dtype=np.uint8)
        else:
            selected = np.zeros(crop.shape[:2], dtype=np.uint8)
            margin_y = max(1, crop.shape[0] // 10)
            margin_x = max(1, crop.shape[1] // 10)
            selected[margin_y:crop.shape[0] - margin_y,
                     margin_x:crop.shape[1] - margin_x] = 1
        if int(selected.sum()) < 20:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], selected, [24, 12], [0, 180, 0, 256])
        histogram = cv2.normalize(histogram, None).reshape(-1).astype(np.float32)
        return histogram

    def register_reference(
        self, tracking_id: int, frame_rgb: np.ndarray, mask: np.ndarray
    ) -> bool:
        ys, xs = np.where(np.asarray(mask) > 0)
        if not len(xs):
            return False
        descriptor = self._appearance_descriptor(
            frame_rgb,
            (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
            mask,
        )
        if descriptor is None:
            return False
        self.reference_appearances[int(tracking_id)] = descriptor
        return True

    def match_reference(
        self,
        detections: Sequence[YoloDetection],
        frame_rgb: np.ndarray,
        tracking_id: int,
        expected_database_id: Optional[int] = None,
        minimum_similarity: float = 0.45,
    ) -> Tuple[Optional[YoloDetection], Optional[float]]:
        """Match a reappearing proposal to the click-time masked appearance."""
        reference = self.reference_appearances.get(int(tracking_id))
        if not detections:
            return None, None
        candidates = list(detections)
        if reference is None:
            exact = (
                self.match_database_id(candidates, expected_database_id)
                if expected_database_id is not None else None
            )
            return exact, None
        scored = []
        for detection in candidates:
            descriptor = self._appearance_descriptor(frame_rgb, detection.xyxy)
            if descriptor is None:
                continue
            correlation = float(
                cv2.compareHist(reference, descriptor, cv2.HISTCMP_CORREL)
            )
            semantic_bonus = (
                0.08
                if expected_database_id is not None
                and detection.database_id == int(expected_database_id)
                else 0.0
            )
            scored.append((correlation + semantic_bonus, correlation, detection))
        if not scored:
            return None, None
        _, correlation, best = max(scored, key=lambda item: item[0])
        return (best, correlation) if correlation >= minimum_similarity else (None, correlation)

    @staticmethod
    def match_clicked_object(
        detections: Sequence[YoloDetection],
        positive_points: Iterable[Tuple[int, int]],
        frame_shape: Tuple[int, ...],
    ) -> Optional[YoloDetection]:
        """Prefer a box containing a click, then the closest detection center."""
        points = list(positive_points)
        if not detections or not points:
            return None
        containing = [
            detection for detection in detections
            if any(detection.contains(point) for point in points)
        ]
        if containing:
            return max(containing, key=lambda item: item.confidence)
        click = np.mean(np.asarray(points, dtype=float), axis=0)
        height, width = frame_shape[:2]
        max_distance = 0.25 * float(np.hypot(width, height))
        nearest = min(
            detections,
            key=lambda item: float(np.linalg.norm(np.asarray(item.center) - click)),
        )
        distance = float(np.linalg.norm(np.asarray(nearest.center) - click))
        return nearest if distance <= max_distance else None

    @staticmethod
    def match_database_id(
        detections: Sequence[YoloDetection], database_id: int
    ) -> Optional[YoloDetection]:
        candidates = [
            item for item in detections if item.database_id == int(database_id)
        ]
        return max(candidates, key=lambda item: item.confidence) if candidates else None


def draw_detections_bgr(frame_bgr: np.ndarray, detections: Sequence[YoloDetection]):
    """Draw database ID, name, confidence and center on a BGR display frame."""
    display = frame_bgr.copy()
    colors = {1: (60, 220, 60), 2: (20, 180, 255), 3: (255, 160, 40), 4: (60, 60, 255)}
    for item in detections:
        color = colors.get(item.database_id, (255, 255, 255))
        x1, y1, x2, y2 = item.xyxy
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.circle(display, item.center, 4, color, -1)
        label = f"DB {item.database_id} {item.database_name} {item.confidence:.2f}"
        cv2.putText(
            display, label, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, color, 2, cv2.LINE_AA,
        )
    return display


def draw_detections(frame_rgb: np.ndarray, detections: Sequence[YoloDetection]):
    return draw_detections_bgr(
        cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), detections
    )


def _stats(values: Sequence[float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return {
        "samples": int(array.size),
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def run_realsense_test(args) -> int:
    import pyrealsense2 as rs

    detector = YoloRecoveryDetector(
        args.model,
        args.device,
        args.confidence,
        args.iou,
        args.imgsz,
        enabled_database_ids=args.enabled_database_ids,
    )
    print(json.dumps(detector.startup_telemetry, ensure_ascii=False, indent=2))
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.rgb8, args.fps)
    profile = pipeline.start(config)
    sensor = profile.get_device().first_color_sensor()
    print(f"📷 RealSense: {profile.get_device().get_info(rs.camera_info.name)}")
    print("YOLO_RECOVERY_TEST_READY; 按 Q 退出")
    records = []
    last_visualization = None
    started = time.perf_counter()
    try:
        while True:
            frames = pipeline.wait_for_frames(5000)
            frame_rgb = np.asanyarray(frames.get_color_frame().get_data())
            detections = detector.detect(frame_rgb)
            record = {
                "timestamp": time.time(),
                "timing_ms": dict(detector.last_timing),
                "detections": [asdict(item) for item in detections],
            }
            records.append(record)
            summary = ", ".join(
                f"DB{item.database_id}:{item.confidence:.2f}" for item in detections
            ) or "none"
            print(
                f"frame={len(records)} yolo={detector.last_timing['total_ms']:.1f}ms "
                f"detections={summary}"
            )
            last_visualization = draw_detections(frame_rgb, detections)
            if not args.no_display:
                cv2.imshow("SyncTwin YOLO recovery test", last_visualization)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and len(records) >= args.max_frames:
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    class_counts = {
        str(database_id): 0 for database_id in detector.enabled_database_ids
    }
    class_confidences = {
        str(database_id): [] for database_id in detector.enabled_database_ids
    }
    for record in records:
        seen = set()
        for item in record["detections"]:
            database_id = str(item["database_id"])
            class_confidences[database_id].append(float(item["confidence"]))
            if database_id not in seen:
                class_counts[database_id] += 1
                seen.add(database_id)
    output = {
        "schema": "synctwin.yolo_recovery_test.v1",
        "model_startup": detector.startup_telemetry,
        "frame_count": len(records),
        "wall_seconds": time.perf_counter() - started,
        "effective_fps": len(records) / max(time.perf_counter() - started, 1e-9),
        "timing_ms": {
            key: _stats([record["timing_ms"][key] for record in records])
            for key in ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms")
        },
        "class_frame_counts": class_counts,
        "class_confidence": {
            key: _stats(values) for key, values in class_confidences.items()
        },
        "frames": records,
    }
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    if last_visualization is not None:
        frame_path = output_path.with_name(f"{output_path.stem}_last_frame.jpg")
        cv2.imwrite(str(frame_path), last_visualization)
        print(f"🖼️ YOLO 最后一帧: {frame_path}")
    print(f"💾 YOLO 检测统计: {output_path}")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--enabled-database-ids",
        type=int,
        nargs="+",
        choices=sorted(DATABASE_PROMPTS),
        default=list(DEFAULT_ENABLED_DATABASE_IDS),
        help="YOLO database classes to detect (default: 1 3 4; DB 2 disabled)",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--output", default=str(OUTPUTS_ROOT / "online" / "yolo_recovery_test.json")
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run_realsense_test(parse_args()))
