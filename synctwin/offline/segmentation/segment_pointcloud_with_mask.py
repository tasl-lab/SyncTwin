#!/usr/bin/env python3
"""Extract an object point cloud by projecting 3D points into a 2D mask.

Two input layouts are supported:

* ``organized``: one point per mask pixel, stored in row-major order;
* ``project``: an arbitrary camera-frame cloud plus pinhole intrinsics.

The output points remain in the input point cloud's coordinate frame.  When
the input is in a world frame, pass a world-to-camera transform for projection.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
import trimesh

from synctwin.paths import OUTPUTS_ROOT


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int | None = None
    height: int | None = None

    def scaled_to(self, width: int, height: int) -> "CameraIntrinsics":
        if self.width is None or self.height is None:
            return CameraIntrinsics(
                self.fx, self.fy, self.cx, self.cy, width, height
            )
        if self.width == width and self.height == height:
            return self
        scale_x = width / self.width
        scale_y = height / self.height
        return CameraIntrinsics(
            fx=self.fx * scale_x,
            fy=self.fy * scale_y,
            cx=self.cx * scale_x,
            cy=self.cy * scale_y,
            width=width,
            height=height,
        )


INTRINSIC_PRESETS = {
    # Calibration retained from the original SyncTwin D455 projection code.
    "realsense-d455-640x480": CameraIntrinsics(
        fx=412.08585855995591,
        fy=413.88862407216789,
        cx=317.64703215196306,
        cy=230.87696621186046,
        width=640,
        height=480,
    ),
}


def _find_mapping(data: Any, keys: tuple[str, ...]) -> Any:
    while isinstance(data, dict):
        if any(key in data for key in keys):
            return data
        for wrapper in ("intrinsics", "camera_intrinsics", "camera"):
            if wrapper in data:
                data = data[wrapper]
                break
        else:
            return data
    return data


def intrinsics_from_mapping(data: dict[str, Any]) -> CameraIntrinsics:
    root = data
    data = _find_mapping(data, ("fx", "fy", "camera_matrix"))
    if not isinstance(data, dict):
        raise ValueError("intrinsics JSON must contain an object")

    if "camera_matrix" in data:
        matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("camera_matrix must be a 3x3 array")
        fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
        cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    else:
        try:
            fx = float(data["fx"])
            fy = float(data["fy"])
            cx_value = data["cx"] if "cx" in data else data["ppx"]
            cy_value = data["cy"] if "cy" in data else data["ppy"]
            cx = float(cx_value)
            cy = float(cy_value)
        except KeyError as error:
            raise ValueError(
                "intrinsics require fx, fy, and cx/cy (or ppx/ppy)"
            ) from error

    width = data.get("width", data.get("image_width"))
    height = data.get("height", data.get("image_height"))
    resolution = data.get("resolution", root.get("resolution"))
    if resolution is not None and len(resolution) == 2:
        width = width or resolution[0]
        height = height or resolution[1]
    return CameraIntrinsics(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=int(width) if width is not None else None,
        height=int(height) if height is not None else None,
    )


def load_intrinsics(path: Path) -> CameraIntrinsics:
    with path.open("r", encoding="utf-8") as input_file:
        return intrinsics_from_mapping(json.load(input_file))


def load_transform(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)
    if isinstance(data, dict):
        for key in (
            "world_to_camera",
            "camera_from_world",
            "transform",
            "matrix",
        ):
            if key in data:
                data = data[key]
                break
    matrix = np.asarray(data, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("world-to-camera transform must be a 4x4 array")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("world-to-camera transform contains non-finite values")
    return matrix


def _vertex_colors(geometry: Any, count: int) -> np.ndarray | None:
    visual = getattr(geometry, "visual", None)
    colors = getattr(visual, "vertex_colors", None)
    if colors is None:
        colors = getattr(geometry, "colors", None)
    if colors is None:
        return None
    colors = np.asarray(colors)
    if len(colors) != count or colors.ndim != 2 or colors.shape[1] not in (3, 4):
        return None
    if np.issubdtype(colors.dtype, np.floating) and colors.size and colors.max() <= 1.0:
        colors = colors * 255.0
    colors = np.clip(colors, 0, 255).astype(np.uint8)
    if colors.shape[1] == 3:
        colors = np.column_stack(
            (colors, np.full(count, 255, dtype=np.uint8))
        )
    return colors


def load_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    loaded = trimesh.load(path, process=False)
    geometries = (
        list(loaded.geometry.values())
        if isinstance(loaded, trimesh.Scene)
        else [loaded]
    )
    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray | None] = []
    for geometry in geometries:
        vertices = np.asarray(getattr(geometry, "vertices", ()), dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            continue
        point_parts.append(vertices)
        color_parts.append(_vertex_colors(geometry, len(vertices)))
    if not point_parts:
        raise ValueError(f"no point geometry found in {path}")
    points = np.vstack(point_parts)
    colors = None
    if all(part is not None for part in color_parts):
        colors = np.vstack(color_parts)  # type: ignore[arg-type]
    if not np.all(np.isfinite(points)):
        raise ValueError("point cloud contains non-finite coordinates")
    return points, colors


def load_mask(
    path: Path,
    threshold: int = 127,
    invert: bool = False,
    dilate: int = 0,
) -> np.ndarray:
    with Image.open(path) as image:
        grayscale = image.convert("L")
        if dilate > 0:
            grayscale = grayscale.filter(ImageFilter.MaxFilter(2 * dilate + 1))
        mask = np.asarray(grayscale) > threshold
    if invert:
        mask = ~mask
    if not np.any(mask):
        raise ValueError(f"mask has no foreground pixels: {path}")
    return mask


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points))))
    transformed = homogeneous @ matrix.T
    scale = transformed[:, 3]
    if np.any(np.isclose(scale, 0.0)):
        raise ValueError("transform produced points with zero homogeneous scale")
    return transformed[:, :3] / scale[:, None]


def select_projected_points(
    camera_points: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    visible_only: bool = True,
    depth_tolerance: float = 0.0,
) -> np.ndarray:
    height, width = mask.shape
    intrinsics = intrinsics.scaled_to(width, height)
    z = camera_points[:, 2]
    finite_positive = np.isfinite(camera_points).all(axis=1) & (z > 0)
    safe_z = np.where(finite_positive, z, 1.0)
    pixel_x = np.rint(
        camera_points[:, 0] * intrinsics.fx / safe_z + intrinsics.cx
    ).astype(np.int64)
    pixel_y = np.rint(
        camera_points[:, 1] * intrinsics.fy / safe_z + intrinsics.cy
    ).astype(np.int64)
    in_frame = (
        finite_positive
        & (pixel_x >= 0)
        & (pixel_x < width)
        & (pixel_y >= 0)
        & (pixel_y < height)
    )
    candidates = np.flatnonzero(in_frame)
    if not len(candidates):
        return np.zeros(len(camera_points), dtype=bool)

    candidate_pixels = pixel_y[candidates] * width + pixel_x[candidates]
    keep_candidate = mask[pixel_y[candidates], pixel_x[candidates]]
    if visible_only:
        nearest_depth = np.full(width * height, np.inf, dtype=np.float64)
        np.minimum.at(nearest_depth, candidate_pixels, z[candidates])
        keep_candidate &= (
            z[candidates] <= nearest_depth[candidate_pixels] + depth_tolerance
        )

    selected = np.zeros(len(camera_points), dtype=bool)
    selected[candidates[keep_candidate]] = True
    return selected


def export_point_cloud(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = trimesh.points.PointCloud(vertices=points, colors=colors)
    cloud.export(path)


def run(
    pointcloud_path: Path,
    mask_path: Path,
    output_path: Path,
    *,
    mode: str = "auto",
    intrinsics: CameraIntrinsics | None = None,
    world_to_camera: np.ndarray | None = None,
    threshold: int = 127,
    invert_mask: bool = False,
    mask_dilate: int = 0,
    visible_only: bool = True,
    depth_tolerance: float = 0.0,
    write_highlight: bool = False,
) -> dict[str, Any]:
    points, colors = load_point_cloud(pointcloud_path)
    mask = load_mask(mask_path, threshold, invert_mask, mask_dilate)
    height, width = mask.shape

    resolved_mode = mode
    if mode == "auto":
        resolved_mode = "organized" if len(points) == mask.size else "project"

    if resolved_mode == "organized":
        if len(points) != mask.size:
            raise ValueError(
                "organized mode requires one point per mask pixel: "
                f"got {len(points)} points and {mask.size} pixels"
            )
        selected = mask.reshape(-1)
    elif resolved_mode == "project":
        if intrinsics is None:
            raise ValueError(
                "projection mode requires camera intrinsics; pass --intrinsics, "
                "--preset, or --fx/--fy/--cx/--cy"
            )
        camera_points = (
            transform_points(points, world_to_camera)
            if world_to_camera is not None
            else points
        )
        selected = select_projected_points(
            camera_points,
            mask,
            intrinsics,
            visible_only=visible_only,
            depth_tolerance=depth_tolerance,
        )
    else:
        raise ValueError(f"unsupported mode: {mode}")

    if not np.any(selected):
        raise ValueError(
            "no 3D points matched the mask; check coordinate frame and intrinsics"
        )
    selected_colors = colors[selected] if colors is not None else None
    export_point_cloud(output_path, points[selected], selected_colors)

    outputs: dict[str, str] = {"object": str(output_path)}
    if write_highlight:
        highlight_path = output_path.with_name(
            f"{output_path.stem}_highlighted{output_path.suffix}"
        )
        highlight_colors = (
            colors.copy()
            if colors is not None
            else np.full((len(points), 4), (130, 140, 150, 255), dtype=np.uint8)
        )
        highlight_colors[selected] = (255, 80, 40, 255)
        export_point_cloud(highlight_path, points, highlight_colors)
        outputs["highlighted"] = str(highlight_path)

    summary_path = output_path.with_suffix(".json")
    outputs["summary"] = str(summary_path)
    summary = {
        "schema": "synctwin.mask_pointcloud_segmentation.v1",
        "mode": resolved_mode,
        "pointcloud": str(pointcloud_path),
        "mask": str(mask_path),
        "mask_resolution": [width, height],
        "mask_foreground_pixels": int(mask.sum()),
        "input_points": int(len(points)),
        "segmented_points": int(selected.sum()),
        "segmented_fraction": float(selected.mean()),
        "intrinsics": asdict(intrinsics.scaled_to(width, height))
        if intrinsics is not None and resolved_mode == "project"
        else None,
        "world_to_camera_applied": world_to_camera is not None,
        "outputs": outputs,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _explicit_intrinsics(args: argparse.Namespace) -> CameraIntrinsics | None:
    values = (args.fx, args.fy, args.cx, args.cy)
    if any(value is not None for value in values):
        if not all(value is not None for value in values):
            raise ValueError("--fx, --fy, --cx, and --cy must be provided together")
        return CameraIntrinsics(*values)
    if args.intrinsics is not None:
        return load_intrinsics(args.intrinsics)
    if args.preset is not None:
        return INTRINSIC_PRESETS[args.preset]
    sibling_summary = args.pointcloud.parent / "summary.json"
    if sibling_summary.is_file():
        return load_intrinsics(sibling_summary)
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pointcloud", type=Path, help="input PLY/GLB point cloud")
    parser.add_argument("mask", type=Path, help="aligned binary/grayscale mask")
    parser.add_argument("--output", type=Path, help="object point-cloud output")
    parser.add_argument(
        "--mode",
        choices=("auto", "organized", "project"),
        default="auto",
    )
    parser.add_argument("--intrinsics", type=Path, help="camera intrinsics JSON")
    parser.add_argument(
        "--preset",
        choices=tuple(INTRINSIC_PRESETS),
        help="built-in camera intrinsics",
    )
    parser.add_argument("--fx", type=float)
    parser.add_argument("--fy", type=float)
    parser.add_argument("--cx", type=float)
    parser.add_argument("--cy", type=float)
    parser.add_argument(
        "--world-to-camera",
        type=Path,
        help="optional JSON 4x4 transform used only for projection",
    )
    parser.add_argument("--threshold", type=int, default=127)
    parser.add_argument("--invert-mask", action="store_true")
    parser.add_argument("--mask-dilate", type=int, default=0)
    parser.add_argument(
        "--include-occluded",
        action="store_true",
        help="keep all projected points instead of the nearest point per pixel",
    )
    parser.add_argument(
        "--depth-tolerance",
        type=float,
        default=0.0,
        help="z-buffer tolerance in the point cloud's coordinate unit",
    )
    parser.add_argument("--highlight", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.pointcloud = args.pointcloud.expanduser().resolve()
    args.mask = args.mask.expanduser().resolve()
    if args.output is None:
        args.output = (
            OUTPUTS_ROOT
            / "pointcloud_mask_segmentation"
            / f"{args.pointcloud.stem}__{args.mask.stem}.ply"
        )
    args.output = args.output.expanduser().resolve()

    try:
        intrinsics = _explicit_intrinsics(args)
        world_to_camera = (
            load_transform(args.world_to_camera.expanduser().resolve())
            if args.world_to_camera is not None
            else None
        )
        summary = run(
            args.pointcloud,
            args.mask,
            args.output,
            mode=args.mode,
            intrinsics=intrinsics,
            world_to_camera=world_to_camera,
            threshold=args.threshold,
            invert_mask=args.invert_mask,
            mask_dilate=args.mask_dilate,
            visible_only=not args.include_occluded,
            depth_tolerance=args.depth_tolerance,
            write_highlight=args.highlight,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Error: {error}")
        return 2
    print(json.dumps(summary, indent=2))
    print(f"Object point cloud: {summary['outputs']['object']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
