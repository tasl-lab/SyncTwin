# End-to-end usage

## A. Hardware-free point-cloud segmentation demo

```bash
./scripts/run_demo.sh
```

Optional resolution/output:

```bash
./scripts/run_demo.sh --width 320 --height 240 \
  --output outputs/my_pointcloud_demo
```

This is a deterministic smoke test of the projection step used online:

```text
RGB + aligned depth + camera intrinsics + 2D mask
                         │
                         ▼
                 depth unprojection
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
          scene.ply        object_segment.ply
```

## B. Offline object-asset construction

### B1. Capture multi-view images

Capture overlapping views around a static scene. Avoid motion blur and
auto-exposure jumps. Put the original images in a working directory outside
the repository, for example `data/my_scene/images_raw/`.

### B2. Reconstruct with VGGT

```bash
python -m synctwin.offline.reconstruction.vggt \
  --images data/my_scene/images_raw \
  --output outputs/my_scene/vggt
```

Outputs:

- `scene.glb`: colored scene point cloud in VGGT reconstruction units;
- `predictions.npz`: camera extrinsics/intrinsics, depth, and confidence;
- `images/`: the resized views that exactly match those camera predictions;
- `metadata.json`: source list, threshold, resolution, and units.

VGGT reconstruction is not metrically scaled. Include a known-size marker and
estimate millimetres per reconstruction unit before robot use. Scale a PLY
object cloud with:

```bash
python -m synctwin.offline.calibration.estimate_metric_scale \
  --input outputs/my_scene/vggt/scene.glb --real_size 0.1

python -m synctwin.offline.calibration.scale_pointcloud input.ply output_mm.ply \
  --scale-mm 543.869
```

The value above is only an example from one capture. Re-estimate it for every
camera/capture configuration.

### B3. Create multi-view SAM 2 masks

Copy or point the interactive tool at the processed VGGT images:

```bash
python -m synctwin.offline.segmentation.prepare_images \
  --input_dir "$PWD/outputs/my_scene/vggt/images" \
  --output_dir prepared_images
./synctwin/offline/segmentation/run_interactive.sh
```

On the first view, left-click positive points, right-click negative points,
press `N` for the next object, and press `Enter` to propagate masks through
all views. The output layout must be:

```text
masks/
├── object_1/00000_mask.png ...
├── object_2/00000_mask.png ...
└── batch_segmentation_config.json
```

### B4. Extract and clean object geometry

```bash
python -m synctwin.offline.geometry.run_pipeline \
  --pointcloud outputs/my_scene/vggt/scene.glb \
  --camera-npz outputs/my_scene/vggt/predictions.npz \
  --images-dir outputs/my_scene/vggt/images \
  --masks-dir synctwin/offline/segmentation/masks \
  --object-name object_1 \
  --output-dir outputs/my_scene/object_1
```

The three output stages are multi-view extraction, opening/rim detection, and
support-plane/scattered-noise removal with cavity fill. `--mask-margin`
compensates for imperfect learned camera poses; start at 150 pixels and reduce
it if adjacent geometry leaks into the object.

### B5. Generate collision geometry

```bash
python -m synctwin.offline.geometry.build_collision_mesh \
  outputs/my_scene/object_1/03_denoising/<clean_cloud>.ply \
  --unit-scale 1.0 --simplify 20000
```

Use `--unit-scale 0.001` only when converting a millimetre cloud to a
metre-scale mesh for a consumer that requires metres. Preserve one complete
point cloud for ICP and one simplified/VHACD collision mesh.

### B6. Register an object in the memory bank

Place the final assets under `synctwin/memory_bank/objects/<object_name>/` and
add an entry to `synctwin/memory_bank/object_database.json`:

```json
{
  "id": 7,
  "name": "My Object",
  "pointcloud_path": "objects/my_object/complete_mm.ply",
  "downsampled_path": "objects/my_object/model_3mm.ply",
  "stl_path": "objects/my_object/visual_mesh_mm.stl",
  "vhacd_path": "objects/my_object/collision_mesh_mm.obj",
  "model_voxel_size_mm": 3.0
}
```

Paths are relative to `synctwin/memory_bank/`. The ICP cloud, visual mesh, and
collision mesh must share the same object origin and orientation.

## C. Online synchronization with ICP

List available memory-bank IDs:

```bash
python -m synctwin.online.run_pipeline --list-objects
```

Run without Isaac Sim:

```bash
python -m synctwin.online.run_pipeline \
  --small-model \
  --pose-backend icp \
  --icp-backend cpu \
  --icp-mode colored \
  --icp-voxel-size-mm 10 \
  --object-id-map 1:1 \
  --no-isaac
```

`--object-id-map SAM2_ID:DATABASE_ID` is the safest mesh-routing mechanism.
Zero-shot YOLO suggestions are not automatically accepted unless
`--yolo-auto-assign-id` is explicitly set.

Interactive controls:

- left click: positive foreground prompt;
- right click: negative/background prompt;
- `Space`: queue the current object;
- `Enter`: initialize queued objects and start tracking;
- `A`: add another object during tracking;
- `S`: save current images and point clouds;
- `R`: reset;
- `Q`: quit.

When a mask is invalid for the configured number of frames, YOLO-World proposes
a box, the adapter re-prompts SAM 2, and the pose backend reacquires the
memory-bank asset.

## D. Online synchronization with FoundationPose

Export the database assets once:

```bash
python -m synctwin.integrations.foundationpose.export_assets
```

Automatically launch the Docker sidecar:

```bash
python -m synctwin.online.run_pipeline \
  --small-model \
  --pose-backend foundationpose \
  --launch-foundationpose \
  --object-id-map 1:1 \
  --no-isaac
```

The first observation and every confirmed recovery call FoundationPose
`register` with a SAM 2 mask. Continuous frames call `track_one`.
FoundationPose camera poses are returned in metres and converted to
millimetres at the SyncTwin client boundary.

## E. Isaac Sim and cuRobo

Start the server in its dedicated environment:

```bash
conda activate isaacsim
python -m synctwin.integrations.isaacsim.object_server
```

Then run the client without `--no-isaac`:

```bash
conda activate SyncTwin
python -m synctwin.online.run_pipeline \
  --small-model --pose-backend icp --object-id-map 1:1
```

The client can launch the server and initialize cuRobo:

```bash
python -m synctwin.online.run_pipeline \
  --small-model \
  --launch-isaac-server \
  --enable-curobo \
  --curobo-robot /absolute/path/to/robot.yml \
  --curobo-world collision_table.yml \
  --curobo-track-objects-as-obstacles
```

Before sending commands to a physical robot, validate camera-to-world
extrinsics, quaternion order, mesh units/origins, collision padding, joint
limits, and emergency-stop behavior.
