# Offline multi-view segmentation demo data

This is the minimal replayable subset of the original
`Offline-Build/seg_pointclouds/data` example:

- `scene.glb`: reconstructed scene; `geometry_0` contains 1,207,458 colored
  points;
- `masks/object1/`: six binary object masks, ordered by filename;
- `cameras.npz`: matching world-to-camera extrinsics, VGGT intrinsics, and the
  intrinsics' source resolution.

The original RGB images and full `predictions.npz` are deliberately omitted.
They are inputs and intermediate outputs of SAM 2/VGGT, but are not required to
replay mask-guided 3D point extraction. This reduces the example from roughly
129 MB to 19 MB.

Run it from the repository root:

```bash
./scripts/run_offline_segmentation_demo.sh --highlight
```

The default configuration uses the 26 mm full-frame-equivalent iPhone
intrinsics retained by the original SyncTwin pipeline, intersection fusion,
and no mask expansion. It deterministically selects 101,181 points.
