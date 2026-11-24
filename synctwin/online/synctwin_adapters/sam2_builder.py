"""Build the SyncTwin streaming predictor on top of an installed SAM 2.

The upstream SAM 2 package and checkpoints are intentionally not vendored in
this repository.  Only the live-camera predictor developed for SyncTwin lives
here; it subclasses the upstream :class:`sam2.modeling.sam2_base.SAM2Base`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import torch
from hydra import compose
from hydra.utils import instantiate
from omegaconf import OmegaConf

# Importing sam2 initializes Hydra's ``sam2_configs`` search path.
import sam2  # noqa: F401


def build_synctwin_camera_predictor(
    config_file: str,
    checkpoint: str | Path,
    device: str = "cuda",
    mode: str = "eval",
    hydra_overrides: Iterable[str] = (),
):
    """Instantiate the SyncTwin camera predictor with an upstream checkpoint."""

    overrides = [
        "++model._target_=synctwin.online.synctwin_adapters.sam2_camera_predictor.SAM2CameraPredictor",
        *hydra_overrides,
    ]
    cfg = compose(config_name=config_file, overrides=overrides)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = state.get("model", state)
    missing, unexpected = model.load_state_dict(state_dict)
    if missing or unexpected:
        raise RuntimeError(
            "SAM 2 checkpoint does not match the installed model code: "
            f"missing={missing}, unexpected={unexpected}"
        )

    model = model.to(device)
    if mode == "eval":
        model.eval()
    logging.getLogger(__name__).info("Loaded SAM 2 checkpoint: %s", checkpoint_path)
    return model
