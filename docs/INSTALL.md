# Installation

SyncTwin separates the lightweight client environment from GPU-heavy
FoundationPose and Isaac Sim environments. This avoids CUDA and Python package
conflicts between the three runtimes.

## 1. Host requirements

- Linux (the current camera and container scripts target Ubuntu)
- Conda or Mamba
- NVIDIA GPU and a compatible driver for model inference
- Intel RealSense camera for online operation
- Docker plus NVIDIA Container Toolkit for FoundationPose
- Isaac Sim only when simulation or cuRobo planning is required

The hardware-free demo and most logic tests run without a camera or GPU.

## 2. Minimal hardware-free installation

This verifies the package, bundled assets, and point-cloud demo without CUDA
or a camera:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
synctwin-demo
synctwin-offline-demo
synctwin-assets
```

## 3. Full SyncTwin client environment

From the repository root:

```bash
conda env create -f environment.yml
conda activate SyncTwin
```

To update an existing environment:

```bash
conda env update -n SyncTwin -f environment.yml --prune
```

The environment contains PyTorch, RealSense, Open3D, OpenCV GUI, Ultralytics,
trimesh, the geometry-processing dependencies, and an editable install of the
local `synctwin` package. It does not vendor any foundation-model repository.

## 4. External model source and weights

```bash
conda activate SyncTwin

# Recommended first setup:
./scripts/setup_models.sh sam2 yolo vggt

# Optional large SAM 2 checkpoint:
./scripts/setup_models.sh sam2-large

# Optional FoundationPose checkout and official image:
./scripts/setup_models.sh foundationpose
```

The setup script pins the SAM 2 and VGGT source revisions used by the adapters.
It is idempotent for existing checkouts and weights. Review
[MODELS.md](MODELS.md) before redistributing any external model.

Expected local layout:

```text
third_party/
├── sam2/
├── vggt/
└── FoundationPose/
weights/
├── sam2/
│   ├── sam2.1_hiera_small.pt
│   └── sam2.1_hiera_large.pt       # optional
└── yolo/
    └── yolov8s-worldv2.pt
```

Both directories are ignored by Git.

## 5. FoundationPose sidecar

The official FoundationPose image is kept separate from the SyncTwin client.
After running the setup command, follow the upstream README to place its
scorer/refiner weights in the FoundationPose checkout. Then export metre-scale
tracking assets:

```bash
conda activate SyncTwin
python -m synctwin.integrations.foundationpose.export_assets
```

The default export location is
`outputs/foundationpose/synctwin_assets/`. Start the sidecar manually with:

```bash
FOUNDATIONPOSE_ROOT="$PWD/third_party/FoundationPose" \
FOUNDATIONPOSE_DATA_DIR="$PWD/outputs/foundationpose" \
./scripts/run_foundationpose_server.sh \
  --host 0.0.0.0 --port 5011 \
  --asset-root /data/synctwin_assets \
  --output-dir /data/backend_output
```

The online client can also launch and stop this sidecar using
`--launch-foundationpose`.

## 6. Isaac Sim and cuRobo

Install Isaac Sim in a separate environment following NVIDIA's installation
documentation. The paper baseline used Isaac Sim 4.0. The current integration
imports the cuRobo V1 API and should be paired with cuRobo v0.7.x (for example,
v0.7.8). cuRobo V2 introduced breaking API changes and is not a drop-in
replacement.

Verify the simulator environment:

```bash
conda activate isaacsim
python -m synctwin.integrations.isaacsim.object_server --check-only
```

Run the simulator server:

```bash
python -m synctwin.integrations.isaacsim.object_server
# or: python -m synctwin.integrations.isaacsim.object_server --headless
```

Use a robot-specific cuRobo YAML containing the URDF path, joint-space limits,
kinematics, and collision spheres. A URDF alone is not sufficient for reliable
motion planning.

## 7. Verification

```bash
./scripts/verify_install.sh
```

The script checks installed requirements, compiles the package, executes both
hardware-free demos, and validates bundled assets. A minimal installation runs
the six base-package tests; an environment containing OpenCV, Open3D, and
PyTorch automatically runs all 25 tests and checks the public online entry
point. See [VERIFICATION.md](VERIFICATION.md) for the latest clean-install
result and hardware-dependent validation boundaries.

Camera/model preflight:

```bash
python -m synctwin.online.run_pipeline \
  --small-model --pose-backend icp --no-isaac --check-only
```

Common issues:

- **OpenCV says GUI support is missing:** remove `opencv-python-headless` and
  reinstall `opencv-python`.
- **SAM 2 config cannot be found:** run the setup script in the active
  `SyncTwin` environment; the adapter uses Hydra configs from the installed
  package.
- **RealSense cannot start:** check USB 3 bandwidth, camera permissions, and
  whether another process holds the device.
- **FoundationPose has no assets:** run `export_assets.py` and confirm the
  memory-bank mesh paths exist.
