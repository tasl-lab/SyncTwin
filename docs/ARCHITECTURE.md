# Architecture

## Paper-to-code map

| Paper component | Release implementation |
|---|---|
| Fast RGB scene reconstruction | `synctwin/offline/reconstruction/vggt.py` |
| Multi-view 2D segmentation | `synctwin/offline/segmentation/` |
| Mask expansion and 3D projection | `synctwin/offline/geometry/stages/projection/` |
| Replayable mask-to-3D example | `synctwin/demos/offline_multiview_segmentation_demo.py` |
| Opening/rim detection | `synctwin/offline/geometry/stages/opening/` |
| Support-plane denoising and cavity fill | `synctwin/offline/geometry/stages/denoising/` |
| Metric scale conversion | `synctwin/offline/calibration/` |
| Simplified/VHACD collision mesh | `synctwin/offline/geometry/build_collision_mesh.py` |
| Object geometry memory | `synctwin/memory_bank/object_database.json` |
| Sliding-window RGB-D segmentation | `synctwin/online/realtime_segmentation/` and `synctwin_adapters/` |
| Partial-cloud pose tracking | `synctwin/online/core/realtime_pipeline.py` |
| FoundationPose alternative | `synctwin/online/backends/foundationpose.py`, `synctwin/integrations/foundationpose/` |
| Out-of-view recovery | `synctwin/online/components/yolo_recovery.py` |
| Digital-twin synchronization | `synctwin/integrations/isaacsim/object_server.py` |
| Collision-aware motion planning | Isaac Sim server's optional cuRobo integration |

## Runtime data flow

```text
RealSense RGB ──► SAM 2 masks ──► partial RGB-D clouds ──► colored ICP ─┐
      │                                                               │
      ├──────────────► FoundationPose register/track (alternative) ────┤
      │                                                               ▼
      └─► YOLO recovery ─► SAM 2 re-prompt ─► pose reacquisition   6D pose
                                                                      │
Memory bank complete cloud/mesh ──────────────────────────────────────┤
                                                                      ▼
                                                        Isaac Sim / cuRobo
```

ICP and FoundationPose are mutually exclusive pose backends. YOLO is dormant
during healthy tracking and is used for recovery. The memory bank supplies
complete geometry even when the current camera sees only a partial object.

## Coordinate and unit contracts

| Boundary | Unit / convention |
|---|---|
| RealSense depth input | raw uint16 plus camera-provided metres-per-unit |
| SyncTwin point clouds and ICP transforms | millimetres |
| Memory-bank geometry | millimetres, centered shared object frame |
| FoundationPose tracking meshes/poses | metres |
| Isaac Sim world transforms | metres |
| Client → Isaac quaternion | configurable, default `wxyz` |

The FoundationPose exporter scales memory meshes by `0.001`; its client scales
pose translations back by `1000`. Do not add implicit unit conversions
elsewhere.

## Recovery state

Tracking loss is debounced across consecutive invalid-mask frames. A recovery
episode records detection, re-prompt, pose-backend attempts, confirmed recovery,
and optional GPU usage. Appearance matching can override an unreliable
zero-shot product class, while explicit `--object-id-map` remains the
authoritative memory-bank mapping.

## Extension points

- Add a reconstruction backend that exports the same `scene.glb`,
  `predictions.npz`, and processed-image contract as `reconstruction/vggt.py`.
- Add a pose backend behind the result contract currently returned by ICP and
  `FoundationPoseBackendClient.estimate()`.
- Add objects by extending the relative-path memory-bank JSON and validating
  cloud/mesh origin alignment.
- Replace YOLO-World with a closed-set detector by passing its Ultralytics
  checkpoint and validating the database-ID mapping.
