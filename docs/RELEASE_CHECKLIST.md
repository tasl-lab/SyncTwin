# Public release checklist

## Blocking before making the repository public

- [x] Authors chose and added the BSD 3-Clause project `LICENSE`.
- [ ] Confirm every contributor and institution approves the release.
- [ ] Verify the final paper metadata, DOI, project URL, and BibTeX.
- [ ] Review SAM 2-derived adapter attribution and all external model terms.
- [ ] Decide whether the bundled memory-bank and offline demo assets may be
      redistributed.
- [ ] Confirm no captured images, faces, private paths, credentials, robot
      network addresses, or unpublished results remain.

## Reproducibility

- [ ] Create the client environment from a clean machine.
- [x] Run `scripts/verify_install.sh` in that clean environment.
- [ ] Run `scripts/setup_models.sh sam2 yolo vggt`.
- [x] Run the hardware-free demos and all unit tests.
- [ ] Validate one complete offline reconstruction and one memory-bank import.
- [ ] Validate RealSense + SAM 2 + CPU ICP with `--no-isaac`.
- [ ] If advertised, validate FoundationPose and Isaac Sim/cuRobo separately.
- [ ] Record tested OS, GPU, driver, CUDA, camera firmware, Isaac Sim, and
      cuRobo versions in a GitHub release.

## Repository hygiene

- [x] `git status --ignored` shows weights, outputs, datasets, and upstream
      checkouts as ignored.
- [x] No file larger than the 20 MB public-asset limit is tracked.
- [x] No absolute developer path appears in tracked text files.
- [ ] README commands work from the repository root.
- [ ] Create an immutable release tag matching the archived code.
