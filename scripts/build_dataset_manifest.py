#!/usr/bin/env python3
"""Build a deterministic canonical manifest from the first-stage image audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

MULTICLASS_DATASET = "Multilabel_classification_dataset"
BINARY_DATASET = "Navoneel_binary_classification_dataset"

MULTICLASS_LABELS = {
    "glioma": 0,
    "meningioma": 1,
    "notumor": 2,
    "pituitary": 3,
}
BINARY_LABELS = {"no": 0, "yes": 1}
READABLE_STATUSES = {"ok", "readable", "success"}


def identify_record(relative_path: str, class_name: str) -> tuple[str, str, str]:
    """Return dataset_id, canonical split, and normalized label."""
    parts = PurePosixPath(relative_path.replace("\\", "/")).parts
    dataset_id = parts[0] if parts else "unknown"

    if dataset_id == MULTICLASS_DATASET and len(parts) >= 4:
        split_name = parts[1].casefold()
        split_map = {
            "training": "train",
            "train": "train",
            "testing": "test",
            "test": "test",
            "validation": "validation",
            "valid": "validation",
            "val": "validation",
        }
        split = split_map.get(split_name, "unspecified")
        label = class_name.strip().casefold()
        return dataset_id, split, label

    if dataset_id == BINARY_DATASET and len(parts) >= 3:
        label = class_name.strip().casefold()
        return dataset_id, "not_applicable", label

    return dataset_id, "unspecified", class_name.strip().casefold()


def stable_id(value: str, prefix: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def read_audit_rows(images_csv: Path) -> list[dict[str, str]]:
    required_columns = {"relative_path", "class_name", "sha256", "status"}
    with images_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required_columns.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"images.csv is missing required columns: {sorted(missing)}"
            )
        return [
            {key: (value or "").strip() for key, value in row.items()}
            for row in reader
        ]


def build_manifest(
    audit_rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    hash_members: dict[str, list[int]] = defaultdict(list)

    for row in audit_rows:
        relative_path = row["relative_path"].replace("\\", "/")
        dataset_id, split, label = identify_record(relative_path, row["class_name"])
        status = row["status"].casefold()
        readable = status in READABLE_STATUSES
        image_hash = row["sha256"].casefold()

        if dataset_id == MULTICLASS_DATASET:
            task_type = "multiclass"
            label_id = MULTICLASS_LABELS.get(label)
            binary_label = 0 if label == "notumor" else (
                1 if label in {"glioma", "meningioma", "pituitary"} else None
            )
        elif dataset_id == BINARY_DATASET:
            task_type = "binary_auxiliary"
            label_id = BINARY_LABELS.get(label)
            binary_label = label_id
        else:
            task_type = "unknown"
            label_id = None
            binary_label = None

        image_id = stable_id(relative_path, "img")
        record: dict[str, Any] = {
            "image_id": image_id,
            "relative_path": relative_path,
            "dataset_id": dataset_id,
            "task_type": task_type,
            "label": label,
            "label_id": label_id,
            "binary_label": binary_label,
            "split": split,
            "sha256": image_hash or None,
            "duplicate_group_id": None,
            "duplicate_count": 1,
            "duplicate_representative": True,
            "has_label_conflict": False,
            "has_cross_split_duplicate": False,
            "is_readable": readable,
            "is_training_eligible": False,
            "is_evaluation_eligible": False,
            "is_auxiliary_candidate": False,
            "extension": row.get("extension") or None,
            "size_bytes": _optional_int(row.get("size_bytes")),
            "format": row.get("format") or None,
            "width": _optional_int(row.get("width")),
            "height": _optional_int(row.get("height")),
            "mode": row.get("mode") or None,
            "audit_status": status,
            "audit_error": row.get("error") or None,
        }
        records.append(record)
        if readable and image_hash:
            hash_members[image_hash].append(len(records) - 1)

    # Annotate exact-hash groups globally. Group IDs are stable across runs.
    for image_hash, indices in hash_members.items():
        if len(indices) < 2:
            continue
        group_id = stable_id(image_hash, "dup")
        # Compare labels only within the same task/dataset. A multiclass
        # "notumor" image and its binary "no" copy are semantically aligned,
        # not a conflicting-label duplicate.
        labels_by_task: dict[str, set[str]] = {}
        for index in indices:
            task_type = records[index]["task_type"]
            labels_by_task.setdefault(task_type, set()).add(records[index]["label"])
        for index in indices:
            task_type = records[index]["task_type"]
            records[index]["duplicate_group_id"] = group_id
            records[index]["duplicate_count"] = len(indices)
            records[index]["has_label_conflict"] = (
                len(labels_by_task[task_type]) > 1
            )

    # Determine whether an exact image hash spans primary train/test partitions.
    cross_split_hashes: set[str] = set()
    for image_hash, indices in hash_members.items():
        primary_splits = {
            records[index]["split"]
            for index in indices
            if records[index]["dataset_id"] == MULTICLASS_DATASET
            and records[index]["split"] in {"train", "test"}
        }
        if {"train", "test"}.issubset(primary_splits):
            cross_split_hashes.add(image_hash)
            for index in indices:
                records[index]["has_cross_split_duplicate"] = True

    # Keep one deterministic representative per hash within each primary split.
    # Any train/test overlap or conflicting class label makes the whole hash
    # ineligible pending manual review.
    primary_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for image_hash, indices in hash_members.items():
        for index in indices:
            record = records[index]
            if (
                record["dataset_id"] == MULTICLASS_DATASET
                and record["split"] in {"train", "test"}
            ):
                primary_groups[(image_hash, record["split"])].append(index)

    for (image_hash, split), indices in primary_groups.items():
        ordered = sorted(indices, key=lambda idx: records[idx]["relative_path"])
        representative = ordered[0]
        for index in ordered:
            records[index]["duplicate_representative"] = index == representative

        group_has_label_conflict = any(
            records[index]["has_label_conflict"] for index in indices
        )
        unsafe_overlap = image_hash in cross_split_hashes
        eligible = (
            records[representative]["is_readable"]
            and not group_has_label_conflict
            and not unsafe_overlap
            and records[representative]["label_id"] is not None
        )
        if eligible and split == "train":
            records[representative]["is_training_eligible"] = True
        elif eligible and split == "test":
            records[representative]["is_evaluation_eligible"] = True

    # The small binary dataset is retained for auxiliary research only.
    # It is deliberately excluded from primary train/evaluation eligibility.
    binary_seen: set[str] = set()
    for record in records:
        if record["dataset_id"] != BINARY_DATASET or not record["is_readable"]:
            continue
        image_hash = record["sha256"]
        key = image_hash or record["relative_path"]
        if key not in binary_seen and record["label_id"] is not None:
            record["is_auxiliary_candidate"] = True
            binary_seen.add(key)
        if record["has_label_conflict"]:
            record["is_auxiliary_candidate"] = False

    records.sort(key=lambda item: item["relative_path"])
    summary = summarize(records)
    return records, summary


def _optional_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_counts = Counter(record["dataset_id"] for record in records)
    split_counts = Counter(
        f"{record['dataset_id']}/{record['split']}/{record['label']}"
        for record in records
    )
    duplicate_groups = {
        record["duplicate_group_id"]
        for record in records
        if record["duplicate_group_id"]
    }
    cross_split_groups = {
        record["duplicate_group_id"]
        for record in records
        if record["has_cross_split_duplicate"] and record["duplicate_group_id"]
    }
    return {
        "schema_version": "1.0",
        "record_count": len(records),
        "readable_count": sum(record["is_readable"] for record in records),
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "dataset_split_label_counts": dict(sorted(split_counts.items())),
        "exact_duplicate_group_count": len(duplicate_groups),
        "cross_split_duplicate_group_count": len(cross_split_groups),
        "training_eligible_count": sum(
            record["is_training_eligible"] for record in records
        ),
        "evaluation_eligible_count": sum(
            record["is_evaluation_eligible"] for record in records
        ),
        "auxiliary_binary_candidate_count": sum(
            record["is_auxiliary_candidate"] for record in records
        ),
        "limitations": [
            "Eligibility is based on exact SHA-256 duplicates and folder-derived labels.",
            "Exact hashes do not detect near-duplicate images.",
            "Image-level records do not establish patient-level independence.",
            "The binary auxiliary dataset is not included in primary model training or evaluation.",
            "Original images are never modified by this manifest builder.",
        ],
    }


def write_manifest(
    records: list[dict[str, Any]], summary: dict[str, Any], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "canonical_manifest.jsonl"
    csv_path = output_dir / "canonical_manifest.csv"
    summary_path = output_dir / "manifest_summary.json"

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    fields = list(records[0]) if records else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(records)

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build NeuroScan's canonical dataset manifest."
    )
    parser.add_argument("--images-csv", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/canonical-manifest")
    )
    args = parser.parse_args()

    try:
        audit_rows = read_audit_rows(args.images_csv)
        records, summary = build_manifest(audit_rows)
        write_manifest(records, summary, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Manifest generation failed: {error}")
        return 1

    print(f"Manifest records: {summary['record_count']}")
    print(f"Training eligible: {summary['training_eligible_count']}")
    print(f"Evaluation eligible: {summary['evaluation_eligible_count']}")
    print(f"Auxiliary binary candidates: {summary['auxiliary_binary_candidate_count']}")
    print(f"Output directory: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
