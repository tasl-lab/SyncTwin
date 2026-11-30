# SyncTwin

**Fast digital-twin construction and synchronization for safe robotic
manipulation.**

[Project Website](https://sync-twin.github.io/) ·
[Paper (PDF)](https://sync-twin.github.io/static/pdfs/synctwin.pdf) ·
[IEEE Xplore](https://doi.org/10.1109/LRA.2026.3752338) ·
[arXiv](https://arxiv.org/abs/2601.09920) ·
[Video](https://www.youtube.com/watch?v=vbVTZYMYg38) ·
[Code](https://github.com/tasl-lab/SyncTwin) ·
[TASL](https://tasl-lab.github.io/)

SyncTwin builds reusable object geometry from multi-view RGB images, then
synchronizes those assets with a live RGB-D scene. The released pipeline
follows the two stages in the IEEE Robotics and Automation Letters paper:

1. **Offline construction:** VGGT reconstruction, SAM 2 multi-view masks,
   mask-guided point-cloud extraction, opening/rim processing, support-plane
   denoising, metric scaling, mesh generation, and a reusable object memory
   bank.
2. **Online synchronization:** RealSense RGB-D capture, SAM 2 streaming
   segmentation, ICP or FoundationPose 6D pose estimation, YOLO-World
   re-detection after targets leave the view, and optional Isaac Sim/cuRobo
   integration.

> Paper: *SyncTwin: Fast Digital Twin Construction and Synchronization for
> Safe Robotic Manipulation*, R. Huang, B. Yang, W. Gui, J. Morgan, E. Bıyık,
> and J. Li, IEEE RA-L (Early Access, 2026),
> [doi:10.1109/LRA.2026.3752338](https://doi.org/10.1109/LRA.2026.3752338).

[Installation](docs/INSTALL.md) · [End-to-end usage](docs/USAGE.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Verified setup](docs/VERIFICATION.md)

## Hardware-free quick demo

The demo mirrors the online RGB-D projection step without requiring a camera,
GPU, or downloaded model:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
synctwin-demo
```

It writes a synthetic RGB image, aligned depth, object mask, full scene cloud,
and segmented object cloud to `outputs/demo_pointcloud_segmentation/`.
Inspect `scene.ply` and `object_segment.ply` with Open3D, MeshLab, or
CloudCompare.

The repository also includes a trimmed example retained from the original
offline construction data. It projects six object masks into the reconstructed
scene and intersects their selections:

```bash
./scripts/run_offline_segmentation_demo.sh --highlight
```

This writes the extracted object cloud, a highlighted full scene, and a JSON
run summary to `outputs/offline_multiview_segmentation/`. The default run is a
reproducible check: 101,181 of 1,207,458 scene points are selected. Only the
scene, masks, and camera parameters required by this example are packaged;
source photographs and the 93 MB VGGT prediction archive are omitted.

Re-extract the object from any aligned point cloud and mask with the standalone
one-command tool:

```bash
./scripts/segment_pointcloud_with_mask.sh \
  outputs/demo_pointcloud_segmentation/scene.ply \
  outputs/demo_pointcloud_segmentation/mask.png --highlight
```

Organized clouds need no calibration. Sparse/unorganized clouds require camera
intrinsics so their 3D points can be projected into the mask; see
[the usage guide](docs/USAGE.md#single-view-point-cloud--mask-extraction).

## Install external models

Model source trees and checkpoints are intentionally excluded from this
repository:

```bash
conda env create -f environment.yml
conda activate SyncTwin

# Small SAM 2 checkpoint, VGGT, YOLO-World, and FoundationPose:
./scripts/setup_models.sh all

# Optional large SAM 2 checkpoint:
./scripts/setup_models.sh sam2-large
```

Downloads go to ignored `third_party/` and `weights/` directories. See
[model sources and licenses](docs/MODELS.md), especially before redistribution
or commercial use.

## Main entry points

| Path | Purpose |
|---|---|
| `synctwin/demos/pointcloud_segmentation_demo.py` | Deterministic RGB-D point-cloud demo |
| `scripts/run_offline_segmentation_demo.sh` | Bundled six-view mask-to-3D segmentation demo |
| `scripts/segment_pointcloud_with_mask.sh` | One-command 3D point-cloud extraction from a 2D mask |
| `synctwin/offline/reconstruction/vggt.py` | External VGGT → scene GLB, cameras, processed views |
| `synctwin/offline/segmentation/` | External SAM 2 → multi-view object masks |
| `synctwin/offline/geometry/run_pipeline.py` | 3D extraction, rim processing, denoising |
| `synctwin/offline/geometry/build_collision_mesh.py` | Alpha-shape mesh and VHACD generation |
| `synctwin/memory_bank/object_database.json` | Object geometry and collision-mesh registry |
| `synctwin/online/run_pipeline.py` | Full online synchronization client |
| `synctwin/online/realtime_segmentation/` | Standalone RealSense + SAM 2 tracker |
| `synctwin/integrations/foundationpose/` | Mesh exporter and FoundationPose RPC adapter |
| `synctwin/integrations/isaacsim/object_server.py` | Isaac Sim/cuRobo TCP server |

## Minimal online run

Connect an Intel RealSense camera, install SAM 2 and YOLO, then validate paths:

```bash
python -m synctwin.online.run_pipeline \
  --small-model --pose-backend icp --no-isaac --check-only
```

Run segmentation, tracking, CPU ICP pose estimation, and recovery without
Isaac Sim:

```bash
python -m synctwin.online.run_pipeline \
  --small-model --pose-backend icp --icp-backend cpu --no-isaac
```

The interactive window uses left/right clicks for positive/negative prompts,
`Space` to queue an object, and `Enter` to begin tracking. Full offline,
FoundationPose, Isaac Sim, and cuRobo commands are in
[docs/USAGE.md](docs/USAGE.md).

## Repository policy

- Generated results, datasets, camera recordings, upstream model repositories,
  and weights are ignored.
- Runtime geometry uses **millimetres** in the SyncTwin/ICP path.
  FoundationPose assets and Isaac Sim transforms use **metres**; adapters make
  the conversion explicitly.
- The latest cuRobo V2 API is not compatible with this integration. The paper
  baseline uses Isaac Sim 4.0 and cuRobo's v0.7-era API. See
  [docs/INSTALL.md](docs/INSTALL.md).
- SyncTwin source is released under the [BSD 3-Clause License](LICENSE).
  The SAM 2-derived camera predictor remains under Apache-2.0; see
  [third-party notices](THIRD_PARTY.md). External models retain their own
  upstream terms.

## Citation

```bibtex
@article{huang2026synctwin,
  title   = {SyncTwin: Fast Digital Twin Construction and Synchronization
             for Safe Robotic Manipulation},
  author  = {Huang, Ruopeng and Yang, Boyu and Gui, Wenlong and Morgan, Jeremy
             and Bıyık, Erdem and Li, Jiachen},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3752338}
}
```
