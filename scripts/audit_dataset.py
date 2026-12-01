#!/usr/bin/env python3
"""Read-only audit of image datasets.

The script scans a directory recursively. If a path contains conventional
split/class folders (for example Training/glioma/image.jpg), those folder
names are recorded as split and class. Otherwise, the nearest parent folder
is used as the class label.

No source images are modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 hash for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_split_and_class(path: Path, root: Path) -> tuple[str, str]:
    """Infer split/class from relative path, without assuming fixed dataset names."""
    relative_parts = path.relative_to(root).parts
    parent_parts = relative_parts[:-1]

    split_index = next(
        (index for index, part in enumerate(parent_parts)
         if part.casefold() in SPLIT_NAMES),
        None,
    )
    if split_index is not None:
        split = parent_parts[split_index]
        if split_index + 1 < len(parent_parts):
            class_name = parent_parts[split_index + 1]
        else:
            class_name = "unlabelled"
        return split, class_name

    if len(parent_parts) >= 2:
        return parent_parts[-2], parent_parts[-1]
    if len(parent_parts) == 1:
        return "unspecified", parent_parts[0]
    return "unspecified", "unlabelled"


def inspect_image(path: Path, root: Path) -> dict[str, Any]:
    """Collect file and decoded-image metadata; retain failures in the report."""
    split, class_name = infer_split_and_class(path, root)
    record: dict[str, Any] = {
        "relative_path": path.relative_to(root).as_posix(),
        "split": split,
        "class_name": class_name,
        "extension": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "sha256": "",
        "format": "",
        "width": None,
        "height": None,
        "mode": "",
        "status": "ok",
        "error": "",
    }

    try:
        record["sha256"] = sha256_file(path)
        with Image.open(path) as image:
            record["format"] = image.format or ""
            record["width"], record["height"] = image.size
            record["mode"] = image.mode
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        record["status"] = "unreadable"
        record["error"] = str(error)[:300]

    return record


def build_report(
    dataset_root: Path,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Scan images and return summary, per-image rows and exact duplicate groups."""
    root = dataset_root.resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Dataset root does not exist or is not a directory: {root}")

    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    records = [inspect_image(path, root) for path in paths]

    extension_counts = Counter(row["extension"] for row in records)
    class_counts = Counter(row["class_name"] for row in records)
    split_counts = Counter(row["split"] for row in records)
    split_class_counts = Counter((row["split"], row["class_name"]) for row in records)
    dimensions = Counter(
        f'{row["width"]}x{row["height"]}'
        for row in records if row["status"] == "ok"
    )
    modes = Counter(row["mode"] for row in records if row["status"] == "ok")
    hashes: dict[str, list[dict[str, str]]] = defaultdict(list)

    for row in records:
        if row["sha256"]:
            hashes[row["sha256"]].append({
                "relative_path": row["relative_path"],
                "split": row["split"],
                "class_name": row["class_name"],
            })

    duplicate_groups = []
    for file_hash, members in hashes.items():
        if len(members) > 1:
            duplicate_groups.append({
                "sha256": file_hash,
                "file_count": len(members),
                "members": members,
                "cross_split": len({member["split"] for member in members}) > 1,
            })

    summary = {
        "dataset_root": str(root),
        "image_count": len(records),
        "readable_count": sum(row["status"] == "ok" for row in records),
        "unreadable_count": sum(row["status"] == "unreadable" for row in records),
        "total_size_bytes": sum(row["size_bytes"] for row in records),
        "extension_counts": dict(sorted(extension_counts.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "split_class_counts": {
            f"{split}/{class_name}": count
            for (split, class_name), count in sorted(split_class_counts.items())
        },
        "dimension_counts": dict(dimensions.most_common()),
        "color_mode_counts": dict(sorted(modes.items())),
        "exact_duplicate_group_count": len(duplicate_groups),
        "duplicate_copies_beyond_first": sum(
            group["file_count"] - 1 for group in duplicate_groups
        ),
        "cross_split_duplicate_group_count": sum(
            group["cross_split"] for group in duplicate_groups
        ),
        "limitations": [
            "Exact hashes do not detect visually similar or near-duplicate images.",
            "Folder-derived labels and splits must be checked against dataset documentation.",
            "Image-level split checks do not establish patient-level independence.",
            "A successful image decode does not establish clinical image quality.",
        ],
    }
    return summary, records, duplicate_groups


def write_reports(
    output_dir: Path,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    duplicate_groups: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    image_fields = [
        "relative_path", "split", "class_name", "extension", "size_bytes",
        "sha256", "format", "width", "height", "mode", "status", "error",
    ]
    with (output_dir / "images.csv").open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=image_fields)
        writer.writeheader()
        writer.writerows(records)

    duplicate_fields = ["sha256", "file_count", "cross_split", "members"]
    with (output_dir / "duplicate_groups.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=duplicate_fields)
        writer.writeheader()
        for group in duplicate_groups:
            writer.writerow({
                **group,
                "members": json.dumps(group["members"]),
            })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a local MRI image dataset.")
    parser.add_argument(
        "--dataset-root", type=Path, required=True,
        help="Directory containing one or more image dataset folders.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/dataset-audit"),
        help="Directory for JSON and CSV reports (default: reports/dataset-audit).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary, records, duplicates = build_report(args.dataset_root)
        write_reports(args.output_dir, summary, records, duplicates)
    except (OSError, ValueError) as error:
        print(f"Dataset audit failed: {error}")
        return 1

    print(f"Images scanned: {summary['image_count']}")
    print(f"Readable: {summary['readable_count']}")
    print(f"Unreadable: {summary['unreadable_count']}")
    print(f"Exact duplicate groups: {summary['exact_duplicate_group_count']}")
    print(f"Cross-split duplicate groups: {summary['cross_split_duplicate_group_count']}")
    print(f"Reports written to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
