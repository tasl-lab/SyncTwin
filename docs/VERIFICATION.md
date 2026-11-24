# Installation verification

The public installation flow was re-tested on 2026-11-23 after the repository
reorganization.

## Tested host

- Ubuntu 24.04.4 LTS, Linux 7.0.0 x86_64
- NVIDIA GeForce RTX 5090, driver 580.178.04
- Python 3.11
- PyTorch 2.7.0+cu128
- OpenCV 4.11.0
- Open3D 0.19.0

## Clean-install results

Two independent installations were tested:

1. `pip install .` in a new venv built a 21 MB wheel, installed only the
   hardware-free dependencies, ran `synctwin-demo`, and validated all six
   packaged memory-bank objects from outside the source checkout.
2. `conda env create -f environment.yml` in a new temporary prefix installed
   the complete CUDA, RealSense, Open3D, Ultralytics, and geometry stack.
   `pip check` reported no broken requirements, all 20 unit tests passed, the
   demo ran, all six assets validated, and the online client listed all six
   database objects.

The FoundationPose exporter also generated metre-scale meshes and a manifest
for all six objects. Python compilation, Shell syntax, and public CLI help
checks passed.

Run the repeatable hardware-free verification after installation:

```bash
./scripts/verify_install.sh
```

## Hardware-dependent checks still required

The automated verification does not claim to validate a particular camera,
robot, or simulator setup. Before a release or deployment, separately test:

- RealSense streaming and camera permissions;
- downloaded SAM 2, VGGT, and YOLO checkpoints;
- FoundationPose inference in its Docker environment;
- Isaac Sim/cuRobo with the target robot configuration;
- camera-to-world calibration and physical safety limits.
