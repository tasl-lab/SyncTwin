# Offline asset construction

Recommended order:

1. `reconstruction/vggt.py`: multi-view images → colored scene and cameras.
2. `segmentation/`: interactive SAM 2 prompts → per-view masks.
3. `geometry/run_pipeline.py`: masks + cameras → clean object cloud.
4. `calibration/estimate_metric_scale.py` and
   `calibration/scale_pointcloud.py`:
   known-size marker → calibrated millimetres.
5. `geometry/build_collision_mesh.py`: object cloud → simplified and VHACD meshes.
6. Add the aligned assets to `../memory_bank/object_database.json`.

| Directory | Responsibility |
|---|---|
| `calibration/` | Camera intrinsics, metric-scale estimation and scaling |
| `reconstruction/` | VGGT adapter and reconstruction export contract |
| `segmentation/` | Multi-view SAM 2 interaction and mask propagation |
| `geometry/` | 3D projection, cleaning, mesh and collision generation |

See [the end-to-end guide](../../docs/USAGE.md#b-offline-object-asset-construction)
for commands and file contracts.
