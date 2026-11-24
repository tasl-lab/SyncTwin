#!/usr/bin/env python3
"""Export SyncTwin memory-bank meshes as metre-scale FoundationPose assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import trimesh

from synctwin.paths import MEMORY_BANK_ROOT, OUTPUTS_ROOT


def safe_name(value: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    if not name:
        raise ValueError(f"cannot derive an asset name from {value!r}")
    return name


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        geometries = tuple(loaded.geometry.values())
        if not geometries:
            raise ValueError(f"empty mesh scene: {path}")
        loaded = trimesh.util.concatenate(geometries)
    if not isinstance(loaded, trimesh.Trimesh) or not len(loaded.faces):
        raise ValueError(f"not a triangle mesh: {path}")
    return loaded


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        default=MEMORY_BANK_ROOT / "object_database.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS_ROOT / "foundationpose" / "synctwin_assets",
    )
    parser.add_argument(
        "--ids",
        type=int,
        nargs="+",
        help="database IDs to export (default: every object with an STL/mesh)",
    )
    args = parser.parse_args()

    database_path = args.database.expanduser().resolve()
    database_root = database_path.parent
    output_root = args.output.expanduser().resolve()
    payload = json.loads(database_path.read_text(encoding="utf-8"))
    selected = set(args.ids or [])
    manifest = {
        "schema": "synctwin.foundationpose.assets.v1",
        "source_database": str(database_path),
        "objects": [],
    }

    for item in payload.get("objects", []):
        database_id = int(item["id"])
        if selected and database_id not in selected:
            continue
        raw_mesh_path = item.get("stl_path") or item.get("vhacd_path")
        if not raw_mesh_path:
            continue
        mesh_path = Path(raw_mesh_path).expanduser()
        if not mesh_path.is_absolute():
            mesh_path = (database_root / mesh_path).resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)

        mesh = load_mesh(mesh_path).copy()
        # Memory-bank assets in this release use millimetres; FoundationPose
        # consumes metres and returns camera-frame poses in metres.
        mesh.apply_scale(0.001)
        object_dir = (
            output_root / "assets" /
            f"{database_id:02d}_{safe_name(str(item['name']))}"
        )
        object_dir.mkdir(parents=True, exist_ok=True)
        output_mesh = object_dir / "tracking_mesh_m.ply"
        mesh.export(output_mesh)
        if min(mesh.extents) <= 0.001 or max(mesh.extents) >= 5.0:
            raise ValueError(
                f"implausible metre-scale extents for DB {database_id}: {mesh.extents}"
            )
        entry = {
            "id": database_id,
            "name": item["name"],
            "source_mesh_mm": str(mesh_path),
            "tracking_mesh_m": str(output_mesh),
            "extents_m": mesh.extents.tolist(),
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "sha256": sha256(output_mesh),
        }
        manifest["objects"].append(entry)
        print(f"[{database_id}] {item['name']}: {mesh.extents.tolist()} m")

    if not manifest["objects"]:
        raise RuntimeError("no assets were exported")
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
