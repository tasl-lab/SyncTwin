# Installation verification

The public base installation flow was re-tested on 2026-11-24 after the
repository reorganization and addition of the offline multi-view example.

## Tested host

- Ubuntu 24.04.4 LTS, Linux 7.0.0 x86_64
- NVIDIA GeForce RTX 5090, driver 580.178.04
- Python 3.11 (full environment) and Python 3.12 (clean base venv)
- PyTorch 2.7.0+cu128
- OpenCV 4.11.0
- Open3D 0.19.0

## Clean-install results

The base package and full environment were tested independently:

1. `pip install <built-wheel>` in a new Python 3.12 venv built and installed a
   35 MB wheel with only NumPy, Pillow, and Trimesh. From outside the source
   checkout, `synctwin-demo`, `synctwin-segment-mask --help`, and the packaged
   `synctwin-offline-demo` all ran successfully. The installed multi-view demo
   reproduced 101,181 points. The strict `scripts/verify_install.sh` base path
   passed all six applicable tests, and `pip check` found no broken
   requirements.
2. The source tree passed all 25 unit tests in the Python 3.11 SyncTwin
   environment, including organized/projected mask extraction and multi-view
   fusion tests. Python compilation and shell syntax checks also passed.
3. On 2026-11-23, `conda env create -f environment.yml` in a new temporary
   prefix installed the complete CUDA, RealSense, Open3D, Ultralytics, and
   geometry stack. Its demo, memory-bank validation, and online object listing
   all completed successfully.

The FoundationPose exporter also generated metre-scale meshes and a manifest
for all six objects. Python compilation, Shell syntax, and public CLI help
checks passed.

Run the repeatable hardware-free verification after installation:

```bash
./scripts/verify_install.sh
```

The command runs `pip check` by default. If testing inside an existing
environment with known conflicts in unrelated optional packages, continue the
SyncTwin-specific checks with:

```bash
./scripts/verify_install.sh --skip-pip-check
```

This still imports every base dependency, compiles the package, runs the tests
available for the installed dependency set and both demos, validates
memory-bank assets, and checks shell syntax. It does not certify the rest of
that mixed environment.

In a minimal venv the script runs six point-cloud/demo tests. When OpenCV,
Open3D, and PyTorch are installed, it automatically runs all 25 tests and the
online object-listing check.

## Hardware-dependent checks still required

The automated verification does not claim to validate a particular camera,
robot, or simulator setup. Before a release or deployment, separately test:

- RealSense streaming and camera permissions;
- downloaded SAM 2, VGGT, and YOLO checkpoints;
- FoundationPose inference in its Docker environment;
- Isaac Sim/cuRobo with the target robot configuration;
- camera-to-world calibration and physical safety limits.
