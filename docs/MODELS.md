# External models and dependencies

SyncTwin ships adapters and setup automation, not model weights or third-party
source trees. Always review the current upstream terms yourself.

| Component | Official source | SyncTwin use | Local location |
|---|---|---|---|
| SAM 2 | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) | Offline masks and online streaming segmentation | `third_party/sam2`, `weights/sam2` |
| VGGT | [facebookresearch/vggt](https://github.com/facebookresearch/vggt) | Multi-view geometry and cameras | `third_party/vggt`, Hugging Face cache |
| YOLO-World | [Ultralytics documentation](https://docs.ultralytics.com/models/yolo-world/) | Out-of-view candidate detection | `weights/yolo` |
| FoundationPose | [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) | Optional model-based 6D pose | `third_party/FoundationPose`, external image/weights |
| Isaac Sim | [NVIDIA installation guide](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/index.html) | Digital twin | separate environment |
| cuRobo | [NVlabs/curobo](https://github.com/NVlabs/curobo) | Optional collision-aware planning | Isaac Sim environment |

Important release considerations:

- The copied and adapted SAM 2 camera predictor retains Meta's copyright
  notice and is covered by SAM 2's upstream Apache-2.0 license.
- VGGT code, checkpoints, and model variants may have distinct terms. Check
  the repository license and the exact checkpoint model card.
- Ultralytics offers AGPL-3.0 and enterprise licensing paths. Confirm that the
  chosen deployment and any redistributed derivative comply.
- FoundationPose source, container, dependencies, and scorer/refiner weights
  have their own NVIDIA/upstream terms. The setup script deliberately does not
  redistribute the weights.
- Isaac Sim is governed by NVIDIA's software terms rather than this
  repository's future open-source license.
- cuRobo's current main branch uses a V2 API. SyncTwin expects its earlier V1
  API and should be pinned to a compatible v0.7.x release.

Pinned source revisions in `scripts/setup_models.sh` are reproducibility
references, not a claim that all upstream components share one license.
