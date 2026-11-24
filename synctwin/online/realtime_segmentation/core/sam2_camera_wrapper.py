#!/usr/bin/env python3
"""
SAM2 Camera Predictor Wrapper for RealSense Integration
Integrates SAM2 camera predictor with RealSense camera interface
"""

from pathlib import Path
import sys
import numpy as np
import torch
import logging
from contextlib import nullcontext
from typing import Dict, List, Tuple, Optional

from synctwin.paths import REPOSITORY_ROOT, WEIGHTS_ROOT

class SAM2CameraWrapper:
    """
    Wrapper for SAM2 camera predictor with RealSense integration
    """

    def __init__(self,
                 model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                 checkpoint: str = str(
                     WEIGHTS_ROOT / "sam2" / "sam2.1_hiera_large.pt"
                 ),
                 device: str = "cuda"):
        """
        Initialize SAM2 camera predictor wrapper

        Args:
            model_cfg: Path to model configuration
            checkpoint: Path to model checkpoint
            device: Device to run on ('cuda' or 'cpu')
        """
        self.model_cfg = model_cfg
        self.checkpoint = checkpoint
        self.device = device

        # Initialize predictor
        self.predictor = None
        self.is_initialized = False

        # Tracking state
        self.frame_idx = 0
        self.objects = {}  # obj_id -> object info
        self.next_obj_id = 1
        self.is_first_frame = True
        self.current_frame = None
        self.tracking_started = False
        self.pending_objects = []  # Objects to add on first frame
        self.queued_objects = []  # Objects queued for batch processing
        self.latest_masks = {}  # Most recent masks used to preserve targets on reset
        self.last_tracking_successful = False

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Initialize predictor
        self._initialize_predictor()

    def _initialize_predictor(self):
        """Initialize SAM2 camera predictor"""
        try:
            # Check CUDA availability first
            cuda_available = torch.cuda.is_available()
            self.logger.info(f"CUDA available: {cuda_available}")

            # Try CUDA first if requested
            if self.device == "cuda" and cuda_available:
                try:
                    if torch.cuda.get_device_properties(0).major >= 8:
                        torch.backends.cuda.matmul.allow_tf32 = True
                        torch.backends.cudnn.allow_tf32 = True

                    # Build predictor on CUDA
                    self.logger.info("Building SAM2 predictor on CUDA...")
                    self.predictor = self._build_predictor("cuda")
                    self.is_initialized = True
                    self.logger.info("✅ SAM2 camera predictor initialized successfully on CUDA")

                except RuntimeError as cuda_error:
                    self.logger.warning(f"⚠️  CUDA initialization failed: {cuda_error}")
                    self.logger.warning("Falling back to CPU...")
                    self.device = "cpu"
                    torch.cuda.empty_cache()
                    # Rebuild on CPU
                    self.predictor = self._build_predictor("cpu")
                    self.is_initialized = True
                    self.logger.info("✅ SAM2 camera predictor initialized successfully on CPU (fallback)")
            else:
                # Use CPU directly
                if self.device == "cuda":
                    self.logger.warning("CUDA was requested but is unavailable; using CPU")
                    self.device = "cpu"
                self.logger.info("Building SAM2 predictor on CPU...")
                self.predictor = self._build_predictor("cpu")
                self.is_initialized = True
                self.logger.info("✅ SAM2 camera predictor initialized successfully on CPU")

        except Exception as e:
            self.logger.error(f"❌ Failed to initialize SAM2 camera predictor: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _build_predictor(self, device: str):
        """Build the predictor with paths normalized independently of the shell cwd."""
        try:
            from synctwin.online.synctwin_adapters.sam2_builder import (
                build_synctwin_camera_predictor,
            )
        except ImportError as error:
            raise ImportError(
                "SAM 2 is not installed; run scripts/setup_models.sh sam2"
            ) from error
        model_cfg = self._normalize_model_cfg(self.model_cfg)
        checkpoint = self._resolve_checkpoint(self.checkpoint)
        return build_synctwin_camera_predictor(
            model_cfg,
            str(checkpoint),
            device=device,
        )

    @staticmethod
    def _normalize_model_cfg(model_cfg: str) -> str:
        """Convert a filesystem-like SAM2 config path to Hydra's config name."""
        parts = Path(model_cfg).as_posix().split("/")
        if "configs" in parts:
            return "/".join(parts[parts.index("configs"):])
        return model_cfg

    @staticmethod
    def _resolve_checkpoint(checkpoint: str) -> Path:
        checkpoint_path = Path(checkpoint).expanduser()
        if checkpoint_path.is_absolute():
            candidates = [checkpoint_path]
        else:
            candidates = [
                Path.cwd() / checkpoint_path,
                REPOSITORY_ROOT / checkpoint_path,
                WEIGHTS_ROOT / "sam2" / checkpoint_path.name,
            ]

        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()

        checked = ", ".join(str(path.resolve()) for path in candidates)
        raise FileNotFoundError(
            f"SAM2 checkpoint not found: {checkpoint}. Checked: {checked}. "
            "Run scripts/setup_models.sh sam2 or pass --sam2-checkpoint."
        )

    def _inference_context(self):
        if self.device == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    @staticmethod
    def _prepare_frame(frame: np.ndarray) -> np.ndarray:
        """Validate and preserve the RGB frame provided by RealSense."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be an RGB image with shape (H, W, 3)")
        return np.ascontiguousarray(frame)

    @staticmethod
    def _masks_from_prediction(out_obj_ids, out_mask_logits) -> Dict[int, np.ndarray]:
        """Convert SAM2 logits to a correctly keyed object-mask dictionary."""
        masks = {}
        for index, raw_obj_id in enumerate(out_obj_ids):
            obj_id = int(raw_obj_id.item()) if hasattr(raw_obj_id, "item") else int(raw_obj_id)
            mask = (out_mask_logits[index] > 0.0).detach().cpu().numpy()
            masks[obj_id] = np.squeeze(mask).astype(np.uint8)
        return masks

    @staticmethod
    def _validate_prompts(points, labels, box):
        has_points = points is not None and len(points) > 0
        if box is None and not has_points:
            raise ValueError("Either points+labels or box must be provided")
        if points is not None and (labels is None or len(points) != len(labels)):
            raise ValueError("points and labels must have the same non-zero length")
        if box is not None:
            x1, y1, x2, y2 = box
            if x1 == x2 or y1 == y2:
                raise ValueError("Bounding box must have a non-zero area")

    def reset_session(self):
        """Reset tracking session"""
        if self.predictor:
            self.predictor.condition_state = {}
            self.frame_idx = 0
            self.objects = {}
            self.next_obj_id = 1
            self.is_first_frame = True
            self.current_frame = None
            self.tracking_started = False
            self.pending_objects = []
            self.queued_objects = []
            self.latest_masks = {}
            self.last_tracking_successful = False
            self.logger.info("SAM2 session reset")

    def queue_object(self,
                    points: Optional[List[Tuple[int, int]]] = None,
                    labels: Optional[List[int]] = None,
                    box: Optional[Tuple[int, int, int, int]] = None) -> int:
        """
        Queue object for batch processing (doesn't send to SAM2 yet)

        Args:
            points: List of (x, y) coordinates
            labels: List of labels (1 for positive, 0 for negative)
            box: Bounding box as (x1, y1, x2, y2)

        Returns:
            Object ID for the queued object
        """
        if not self.is_initialized:
            raise RuntimeError("SAM2 predictor not initialized")

        if self.tracking_started:
            self.logger.warning("Cannot queue objects after tracking has started")
            return -1

        self._validate_prompts(points, labels, box)

        obj_id = self.next_obj_id
        self.next_obj_id += 1

        # Store object in queue
        queued_obj = {
            'obj_id': obj_id,
            'points': points,
            'labels': labels,
            'box': box
        }

        self.queued_objects.append(queued_obj)
        self.logger.info(f"Queued object {obj_id} for batch processing ({len(self.queued_objects)} total)")

        return obj_id

    def process_queued_objects(self, frame: np.ndarray) -> Dict[int, np.ndarray]:
        """
        Process all queued objects in batch on the first frame

        Args:
            frame: Current frame (RGB)

        Returns:
            Dictionary mapping object_id to mask
        """
        if not self.is_initialized:
            raise RuntimeError("SAM2 predictor not initialized")

        if self.tracking_started:
            self.logger.warning("Cannot process queued objects after tracking has started")
            return {}

        if not self.queued_objects:
            self.logger.warning("No objects queued for processing")
            return {}

        try:
            # RealSenseInterface supplies RGB frames.
            frame_rgb = self._prepare_frame(frame)
            self.current_frame = frame_rgb

            # Load first frame if needed
            if self.is_first_frame:
                with torch.inference_mode(), self._inference_context():
                    self.predictor.load_first_frame(frame_rgb)
                self.is_first_frame = False
                self.logger.info("Loaded first frame into SAM2 predictor")

            masks = {}

            # Process all queued objects
            for queued_obj in self.queued_objects:
                obj_id = queued_obj['obj_id']
                points = queued_obj['points']
                labels = queued_obj['labels']
                box = queued_obj['box']

                # Convert inputs to numpy arrays
                np_points = None
                np_labels = None
                np_bbox = None

                if points is not None and labels is not None:
                    np_points = np.array(points, dtype=np.float32)
                    np_labels = np.array(labels, dtype=np.int32)

                if box is not None:
                    # Convert (x1, y1, x2, y2) to [[x1, y1], [x2, y2]] format
                    x1, y1, x2, y2 = box
                    np_bbox = np.array([[x1, y1], [x2, y2]], dtype=np.float32)

                # Add object to predictor using correct API
                with torch.inference_mode(), self._inference_context():
                    if np_bbox is not None:
                        # Use bbox
                        _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                            frame_idx=self.frame_idx,
                            obj_id=obj_id,
                            bbox=np_bbox
                        )
                    elif np_points is not None and np_labels is not None:
                        # Use points
                        _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                            frame_idx=self.frame_idx,
                            obj_id=obj_id,
                            points=np_points,
                            labels=np_labels
                        )
                    else:
                        self.logger.warning(f"Object {obj_id} has no valid prompts, skipping")
                        continue

                masks.update(self._masks_from_prediction(out_obj_ids, out_mask_logits))

                # Store object info
                self.objects[obj_id] = {
                    'points': np_points,
                    'labels': np_labels,
                    'bbox': np_bbox,
                    'frame_idx': self.frame_idx
                }

                self.logger.info(f"Processed queued object {obj_id}")

            # Clear the queue
            processed_count = len(self.queued_objects)
            self.queued_objects.clear()
            self.latest_masks = {obj_id: mask.copy() for obj_id, mask in masks.items()}
            self.last_tracking_successful = True

            self.logger.info(f"✅ Processed {processed_count} objects in batch")
            return masks

        except Exception as e:
            self.logger.error(f"Failed to process queued objects: {e}")
            raise

    def add_object(self,
                   frame: np.ndarray,
                   points: Optional[List[Tuple[int, int]]] = None,
                   labels: Optional[List[int]] = None,
                   box: Optional[Tuple[int, int, int, int]] = None) -> Tuple[int, Optional[np.ndarray]]:
        """
        Add new object to track

        Args:
            frame: Current frame (RGB)
            points: List of (x, y) coordinates
            labels: List of labels (1 for positive, 0 for negative)
            box: Bounding box as (x1, y1, x2, y2)

        Returns:
            Tuple of (object_id, mask or None if failed)
        """
        if not self.is_initialized:
            raise RuntimeError("SAM2 predictor not initialized")

        self._validate_prompts(points, labels, box)

        obj_id = self.next_obj_id
        self.next_obj_id += 1

        # Check if tracking has already started
        if self.tracking_started:
            # Try to add object during tracking
            return self.add_object_during_tracking(frame, points, labels, box, obj_id)

        try:
            frame_rgb = self._prepare_frame(frame)
            self.current_frame = frame_rgb

            # Load first frame if needed
            if self.is_first_frame:
                with torch.inference_mode(), self._inference_context():
                    self.predictor.load_first_frame(frame_rgb)
                self.is_first_frame = False
                self.logger.info("Loaded first frame into SAM2 predictor")

            # Convert inputs to numpy arrays
            np_points = None
            np_labels = None
            np_bbox = None

            if points is not None and labels is not None:
                np_points = np.array(points, dtype=np.float32)
                np_labels = np.array(labels, dtype=np.int32)

            if box is not None:
                # Convert (x1, y1, x2, y2) to [[x1, y1], [x2, y2]] format
                x1, y1, x2, y2 = box
                np_bbox = np.array([[x1, y1], [x2, y2]], dtype=np.float32)

            # Add object to predictor using correct API
            with torch.inference_mode(), self._inference_context():
                if np_bbox is not None:
                    # Use bbox
                    _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                        frame_idx=self.frame_idx,
                        obj_id=obj_id,
                        bbox=np_bbox
                    )
                elif np_points is not None and np_labels is not None:
                    # Use points
                    _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                        frame_idx=self.frame_idx,
                        obj_id=obj_id,
                        points=np_points,
                        labels=np_labels
                    )
                else:
                    raise ValueError("Either points+labels or box must be provided")

            masks = self._masks_from_prediction(out_obj_ids, out_mask_logits)
            mask = masks.get(obj_id)
            if mask is None:
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            self.latest_masks.update(masks)
            self.last_tracking_successful = True

            # Store object info
            self.objects[obj_id] = {
                'points': np_points,
                'labels': np_labels,
                'bbox': np_bbox,
                'frame_idx': self.frame_idx
            }

            self.logger.info(f"Added object {obj_id} at frame {self.frame_idx}")
            return obj_id, mask

        except Exception as e:
            self.logger.error(f"Failed to add object: {e}")
            raise

    def add_object_during_tracking(self,
                                   frame: np.ndarray,
                                   points: Optional[List[Tuple[int, int]]] = None,
                                   labels: Optional[List[int]] = None,
                                   box: Optional[Tuple[int, int, int, int]] = None,
                                   obj_id: Optional[int] = None) -> Tuple[int, Optional[np.ndarray]]:
        """Add a new object while preserving existing objects at their current masks.

        SAM2 does not accept a new object id once propagation has started. The
        predictor is therefore restarted on the current frame: existing targets
        are seeded from their current masks and the new target from its prompt.

        Args:
            frame: Current frame (RGB)
            points: List of (x, y) coordinates
            labels: List of labels (1 for positive, 0 for negative)
            box: Bounding box as (x1, y1, x2, y2)
            obj_id: Object ID (if None, will generate new one)

        Returns:
            Tuple of (object_id, mask or None if failed)
        """
        if not self.is_initialized:
            raise RuntimeError("SAM2 predictor not initialized")

        self._validate_prompts(points, labels, box)

        if not self.tracking_started:
            self.logger.warning("Tracking not started yet, using regular add_object method")
            return self.add_object(frame, points, labels, box)

        if not self.last_tracking_successful:
            self.logger.warning("Cannot add an object because the latest tracking frame failed")
            return self.next_obj_id if obj_id is None else obj_id, None

        if obj_id is None:
            obj_id = self.next_obj_id
            self.next_obj_id += 1

        try:
            self.logger.info("Rebuilding tracking state on the current frame")
            return self._add_object_via_reset(frame, points, labels, box, obj_id)
        except Exception as error:
            # Reuse the failed id on the next attempt.
            if obj_id == self.next_obj_id - 1 and obj_id not in self.objects:
                self.next_obj_id -= 1
            self.logger.error(f"Failed to add object during tracking: {error}")
            return obj_id, None

    def _add_object_via_reset(self,
                              frame: np.ndarray,
                              points: Optional[List[Tuple[int, int]]] = None,
                              labels: Optional[List[int]] = None,
                              box: Optional[Tuple[int, int, int, int]] = None,
                              obj_id: Optional[int] = None) -> Tuple[int, Optional[np.ndarray]]:
        """
        Add a new object by rebuilding the predictor on the current RGB frame.

        Existing objects are restored from their latest masks, not their original
        click coordinates. This is what keeps moving targets in the correct place.

        Args:
            frame: Current frame (RGB)
            points: List of (x, y) coordinates
            labels: List of labels (1 for positive, 0 for negative)
            box: Bounding box as (x1, y1, x2, y2)
            obj_id: Object ID (if None, will generate new one)

        Returns:
            Tuple of (object_id, mask or None if failed)
        """
        if obj_id is None:
            obj_id = self.next_obj_id
            self.next_obj_id += 1

        self._validate_prompts(points, labels, box)
        frame_rgb = self._prepare_frame(frame)
        saved_objects = dict(self.objects)
        saved_masks = {}
        for existing_id in saved_objects:
            mask = self.latest_masks.get(existing_id)
            if mask is None or mask.shape != frame_rgb.shape[:2]:
                raise RuntimeError(
                    f"No current-frame mask is available for existing object {existing_id}"
                )
            saved_masks[existing_id] = mask.copy()

        np_points = np.asarray(points, dtype=np.float32) if points is not None else None
        np_labels = np.asarray(labels, dtype=np.int32) if labels is not None else None
        np_bbox = None
        if box is not None:
            x1, y1, x2, y2 = box
            np_bbox = np.asarray([[x1, y1], [x2, y2]], dtype=np.float32)

        new_object = {
            'points': np_points,
            'labels': np_labels,
            'bbox': np_bbox,
            'frame_idx': 0,
        }

        try:
            self.predictor.reset_state()
            with torch.inference_mode(), self._inference_context():
                self.predictor.load_first_frame(frame_rgb)
            masks = {}

            with torch.inference_mode(), self._inference_context():
                for existing_id, existing_mask in saved_masks.items():
                    _, out_obj_ids, out_mask_logits = self.predictor.add_new_mask(
                        frame_idx=0,
                        obj_id=existing_id,
                        mask=existing_mask,
                    )
                    masks.update(self._masks_from_prediction(out_obj_ids, out_mask_logits))

                prompt_kwargs = {}
                if np_points is not None:
                    prompt_kwargs.update(points=np_points, labels=np_labels)
                if np_bbox is not None:
                    prompt_kwargs['bbox'] = np_bbox
                _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                    frame_idx=0,
                    obj_id=obj_id,
                    **prompt_kwargs,
                )
                masks.update(self._masks_from_prediction(out_obj_ids, out_mask_logits))

            if obj_id not in masks:
                raise RuntimeError(f"SAM2 returned no mask for new object {obj_id}")

            self.objects = {**saved_objects, obj_id: new_object}
            self.latest_masks = {oid: mask.copy() for oid, mask in masks.items()}
            self.current_frame = frame_rgb
            self.frame_idx = 0
            self.is_first_frame = False
            self.tracking_started = False
            self.last_tracking_successful = True

            self.logger.info(
                f"✅ Added object {obj_id}; restored {len(saved_objects)} existing object(s)"
            )
            return obj_id, masks[obj_id]

        except Exception as error:
            self.logger.error(f"Failed to rebuild tracking state: {error}")
            try:
                self._restore_objects_from_masks(frame_rgb, saved_objects, saved_masks)
            except Exception as restore_error:
                self.logger.error(f"Could not restore previous tracking state: {restore_error}")
                self.reset_session()
            raise

    def _restore_objects_from_masks(self, frame_rgb, objects, masks):
        """Best-effort recovery used if adding a runtime object fails mid-reset."""
        self.predictor.reset_state()
        with torch.inference_mode(), self._inference_context():
            self.predictor.load_first_frame(frame_rgb)
        restored_masks = {}
        with torch.inference_mode(), self._inference_context():
            for obj_id, mask in masks.items():
                _, out_obj_ids, out_mask_logits = self.predictor.add_new_mask(0, obj_id, mask)
                restored_masks.update(self._masks_from_prediction(out_obj_ids, out_mask_logits))

        self.objects = objects
        self.latest_masks = restored_masks
        self.current_frame = frame_rgb
        self.frame_idx = 0
        self.is_first_frame = False
        self.tracking_started = False
        self.last_tracking_successful = True

    def track_objects(self, frame: np.ndarray) -> Dict[int, np.ndarray]:
        """
        Track all objects in current frame

        Args:
            frame: Current frame (RGB)

        Returns:
            Dictionary mapping object_id to mask
        """
        if not self.is_initialized:
            return {}

        if not self.objects:
            return {}

        if self.is_first_frame:
            # Can't track without first loading a frame with objects
            return {}

        try:
            frame_rgb = self._prepare_frame(frame)
            self.current_frame = frame_rgb

            with torch.inference_mode(), self._inference_context():
                # Track all objects using the correct API
                out_obj_ids, out_mask_logits = self.predictor.track(frame_rgb)

            masks = self._masks_from_prediction(out_obj_ids, out_mask_logits)
            masks = {obj_id: mask for obj_id, mask in masks.items() if obj_id in self.objects}
            self.latest_masks = {obj_id: mask.copy() for obj_id, mask in masks.items()}
            self.last_tracking_successful = True
            self.frame_idx = int(getattr(self.predictor, 'frame_idx', self.frame_idx + 1))
            if not self.tracking_started:
                self.tracking_started = True
                self.logger.info("Started tracking mode")

            return masks

        except Exception as e:
            self.logger.warning(f"Failed to track objects: {e}")
            self.last_tracking_successful = False
            # Preserve latest_masks internally for session rebuilds, but do not
            # report them as an observation for this frame.  Returning a stale
            # mask here prevents the recovery profiler from ever confirming a
            # loss when SAM2 inference itself fails.
            return {}

    def update_object(self,
                      obj_id: int,
                      frame: np.ndarray,
                      points: Optional[List[Tuple[int, int]]] = None,
                      labels: Optional[List[int]] = None,
                      box: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        """
        Update existing object with new prompts during tracking

        Args:
            obj_id: Object ID to update
            frame: Current frame
            points: New points
            labels: New labels
            box: New box

        Returns:
            Updated mask or None if failed
        """
        if obj_id not in self.objects:
            self.logger.warning(f"Object {obj_id} not found")
            return None

        if self.is_first_frame:
            self.logger.warning("Cannot update object before first frame is loaded")
            return None

        try:
            self._validate_prompts(points, labels, box)
            frame_rgb = self._prepare_frame(frame)
            self.current_frame = frame_rgb

            # Add conditioning frame for updates
            with torch.inference_mode(), self._inference_context():
                self.predictor.add_conditioning_frame(frame_rgb)

            # Convert inputs
            np_points = None
            np_labels = None
            np_bbox = None

            if points is not None and labels is not None:
                np_points = np.array(points, dtype=np.float32)
                np_labels = np.array(labels, dtype=np.int32)

            if box is not None:
                # Convert (x1, y1, x2, y2) to [[x1, y1], [x2, y2]] format
                x1, y1, x2, y2 = box
                np_bbox = np.array([[x1, y1], [x2, y2]], dtype=np.float32)

            with torch.inference_mode(), self._inference_context():
                if np_bbox is not None:
                    # Update with bbox
                    self.predictor.add_new_prompt_during_track(
                        bbox=np_bbox,
                        obj_id=obj_id,
                        if_new_target=False,
                        clear_old_points=False
                    )
                elif np_points is not None and np_labels is not None:
                    # Update with points
                    self.predictor.add_new_prompt_during_track(
                        point=np_points,
                        labels=np_labels,
                        obj_id=obj_id,
                        if_new_target=False,
                        clear_old_points=False
                    )
                else:
                    raise ValueError("Either points+labels or box must be provided")

                # Get updated masks by tracking
                out_obj_ids, out_mask_logits = self.predictor.track(frame_rgb)

                masks = self._masks_from_prediction(out_obj_ids, out_mask_logits)
                self.latest_masks = {oid: mask.copy() for oid, mask in masks.items()}
                self.frame_idx = int(getattr(self.predictor, 'frame_idx', self.frame_idx + 1))
                mask = masks.get(obj_id)
                if mask is None:
                    return None

                self.objects[obj_id].update({
                    'points': np_points,
                    'labels': np_labels,
                    'bbox': np_bbox,
                    'frame_idx': self.frame_idx
                })

                self.logger.info(f"Updated object {obj_id}")
                return mask

        except Exception as e:
            self.logger.error(f"Failed to update object {obj_id}: {e}")
            return None

    def segment_single_frame(self,
                             frame: np.ndarray,
                             obj_id: int,
                             points: Optional[List[Tuple[int, int]]] = None,
                             labels: Optional[List[int]] = None,
                             box: Optional[Tuple[int, int, int, int]] = None
                             ) -> Optional[np.ndarray]:
        """Prompt SAM2 on one independent frame without starting propagation.

        FoundationPose only needs SAM2 for initial registration and recovery.
        Its steady-state ``track_one`` path therefore leaves the camera
        predictor idle.  Re-loading the recovery frame avoids the invalid
        ``update_object`` transition that requires an immediately preceding
        SAM2 tracking call.  Replacing SAM2's internal condition state is safe
        here because FoundationPose does not consume SAM2 temporal state.
        """
        if not self.is_initialized:
            raise RuntimeError("SAM2 predictor not initialized")
        self._validate_prompts(points, labels, box)
        obj_id = int(obj_id)
        try:
            frame_rgb = self._prepare_frame(frame)
            np_points = (
                np.asarray(points, dtype=np.float32)
                if points is not None else None
            )
            np_labels = (
                np.asarray(labels, dtype=np.int32)
                if labels is not None else None
            )
            np_bbox = None
            if box is not None:
                x1, y1, x2, y2 = box
                np_bbox = np.asarray([[x1, y1], [x2, y2]], dtype=np.float32)

            with torch.inference_mode(), self._inference_context():
                self.predictor.load_first_frame(frame_rgb)
                if np_bbox is not None:
                    _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                        frame_idx=0, obj_id=obj_id, bbox=np_bbox
                    )
                else:
                    _, out_obj_ids, out_mask_logits = self.predictor.add_new_prompt(
                        frame_idx=0,
                        obj_id=obj_id,
                        points=np_points,
                        labels=np_labels,
                    )

            masks = self._masks_from_prediction(out_obj_ids, out_mask_logits)
            mask = masks.get(obj_id)
            if mask is None:
                raise RuntimeError(f"SAM2 returned no mask for object {obj_id}")
            self.current_frame = frame_rgb
            self.frame_idx = 0
            self.is_first_frame = False
            self.tracking_started = False
            self.last_tracking_successful = True
            self.latest_masks[obj_id] = mask.copy()
            self.objects[obj_id] = {
                "points": np_points,
                "labels": np_labels,
                "bbox": np_bbox,
                "frame_idx": 0,
            }
            return mask
        except Exception as error:
            self.last_tracking_successful = False
            self.logger.error(
                "Failed to segment object %s on an independent frame: %s",
                obj_id,
                error,
            )
            return None

    def remove_object(self, obj_id: int):
        """Remove object from tracking"""
        if obj_id in self.objects:
            del self.objects[obj_id]
            self.latest_masks.pop(obj_id, None)
            # Note: SAM2 camera predictor doesn't have explicit remove method
            # Objects will naturally fade out if not updated
            self.logger.info(f"Removed object {obj_id}")

    def get_object_count(self) -> int:
        """Get number of tracked objects"""
        return len(self.objects)

    def get_frame_index(self) -> int:
        """Get current frame index"""
        return self.frame_idx

    def get_latest_masks(self) -> Dict[int, np.ndarray]:
        """Return copies so UI code cannot mutate the recovery masks."""
        return {obj_id: mask.copy() for obj_id, mask in self.latest_masks.items()}

    def is_tracking_started(self) -> bool:
        """Check if tracking has started"""
        return self.tracking_started

    def get_pending_objects_count(self) -> int:
        """Get number of pending objects waiting for next session"""
        return len(self.pending_objects)

    def get_queued_objects_count(self) -> int:
        """Get number of queued objects waiting for batch processing"""
        return len(self.queued_objects)

    def can_add_objects(self) -> bool:
        """Check if new objects can be added"""
        return not self.tracking_started

    def can_queue_objects(self) -> bool:
        """Check if objects can be queued for batch processing"""
        return not self.tracking_started and self.is_first_frame

    def clear_queued_objects(self):
        """Clear all queued objects"""
        cleared_count = len(self.queued_objects)
        self.queued_objects.clear()
        self.logger.info(f"Cleared {cleared_count} queued objects")

    def cleanup(self):
        """Clean up resources"""
        if self.predictor:
            self.predictor = None
        self.objects = {}
        self.is_initialized = False
        self.is_first_frame = True
        self.current_frame = None
        self.tracking_started = False
        self.pending_objects = []
        self.queued_objects = []
        self.latest_masks = {}
        self.last_tracking_successful = False
        self.logger.info("SAM2 camera wrapper cleaned up")
