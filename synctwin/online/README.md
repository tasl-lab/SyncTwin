# Online synchronization

The recommended entry point is `run_pipeline.py`. It combines RealSense input,
SAM 2 streaming masks, an ICP or FoundationPose pose backend, YOLO recovery,
profiling, and an optional Isaac Sim client.

| Path | Responsibility |
|---|---|
| `run_pipeline.py` | Public online entry point and Isaac client |
| `core/` | Camera, partial-cloud processing, CPU ICP, memory-bank routing |
| `backends/` | Optional Cupoch and FoundationPose backends |
| `components/` | YOLO recovery and GPU profiling |
| `realtime_segmentation/` | Standalone RealSense + SAM 2 application |
| `synctwin_adapters/` | SyncTwin extensions for externally installed models |
| `benchmarks/` | Paper/runtime diagnostics; not required for deployment |

Use `realtime_segmentation/start.sh` when only the camera segmentation UI is
needed. Model implementations and weights remain external; the custom SAM 2
streaming adapter is under `synctwin_adapters/`.

Start with:

```bash
python -m synctwin.online.run_pipeline \
  --small-model --pose-backend icp --no-isaac --check-only
```

Then follow [the online usage guide](../../docs/USAGE.md#c-online-synchronization-with-icp).
Scripts under `benchmarks/` are optional diagnostics and do not form part of
the runtime control loop.
