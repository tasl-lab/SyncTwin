#!/usr/bin/env python3
"""Scale a VGGT/object point cloud into millimetres after metric calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--scale-mm",
        type=float,
        required=True,
        help="millimetres represented by one reconstruction unit",
    )
    args = parser.parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if args.scale_mm <= 0:
        parser.error("--scale-mm must be positive")
    cloud = o3d.io.read_point_cloud(str(input_path))
    points = np.asarray(cloud.points)
    if not len(points):
        raise SystemExit(f"Empty or unreadable point cloud: {input_path}")
    cloud.points = o3d.utility.Vector3dVector(points * args.scale_mm)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output_path), cloud):
        raise SystemExit(f"Could not write {output_path}")
    metadata = {
        "schema": "synctwin.metric_scale.v1",
        "input": str(input_path),
        "output": str(output_path),
        "scale_mm_per_reconstruction_unit": args.scale_mm,
        "points": int(len(points)),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Scaled {len(points):,} points -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
