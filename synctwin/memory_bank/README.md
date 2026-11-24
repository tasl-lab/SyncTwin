# Object memory bank

`object_database.json` maps stable numeric IDs to assets under `objects/`:
complete point clouds,
downsampled ICP models, visual meshes, and collision meshes. Paths are relative
to this directory and assets use millimetres.

For each object:

- all geometry must share one object origin and orientation;
- `pointcloud_path` is the complete registration model;
- `downsampled_path` is optional but recommended for real-time ICP;
- `stl_path` is used for visual/FoundationPose export;
- `vhacd_path` is used for collision geometry;
- `model_voxel_size_mm` records the cloud resolution.

Run `synctwin-assets` after changing an asset. Use
`--visualize-id ID` for an optional cloud/mesh overlay, and keep generated
debug renders outside the repository.
