"""Compare original NeuroScan MRI Training and Testing folder distributions.

This is a read-only dataset audit. It does not load, modify, or evaluate a model.
It scans:
  data/raw/Multilabel_classification_dataset/Training/<class>/
  data/raw/Multilabel_classification_dataset/Testing/<class>/

Outputs per-image measurements and per-class distribution comparisons.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageOps

CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
SPLITS = ("Training", "Testing")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def std_or_none(values: list[float]) -> float | None:
    return float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None)


def wasserstein_1d(a: list[float], b: list[float]) -> float | None:
    """Empirical 1-D Wasserstein distance, implemented without SciPy."""
    if not a or not b:
        return None
    x = np.sort(np.asarray(a, dtype=np.float64))
    y = np.sort(np.asarray(b, dtype=np.float64))
    points = np.sort(np.concatenate((x, y)))
    if len(points) < 2:
        return 0.0
    midpoints = (points[:-1] + points[1:]) / 2.0
    cdf_x = np.searchsorted(x, midpoints, side="right") / len(x)
    cdf_y = np.searchsorted(y, midpoints, side="right") / len(y)
    return float(np.sum(np.abs(cdf_x - cdf_y) * np.diff(points)))


def image_measurements(path: Path) -> dict:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        original_mode = image.mode
        width, height = image.size
        gray = np.asarray(image.convert("L"), dtype=np.uint8)

    pixels = gray.astype(np.float64) / 255.0
    p01, p50, p99 = np.percentile(pixels, [1, 50, 99])
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probabilities = hist / max(hist.sum(), 1.0)
    probabilities = probabilities[probabilities > 0]
    entropy = float(-(probabilities * np.log2(probabilities)).sum())

    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": float(width / height) if height else None,
        "original_mode": original_mode,
        "gray_mean": float(pixels.mean()),
        "gray_std": float(pixels.std()),
        "gray_p01": float(p01),
        "gray_p50": float(p50),
        "gray_p99": float(p99),
        "dynamic_range_p01_p99": float(p99 - p01),
        "dark_pixel_fraction": float((pixels <= 0.02).mean()),
        "bright_pixel_fraction": float((pixels >= 0.98).mean()),
        "entropy_bits": entropy,
    }


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "std": None, "median": None, "p10": None, "p90": None}
    return {
        "count": len(values),
        "mean": mean_or_none(values),
        "std": std_or_none(values),
        "median": float(median(values)),
        "p10": percentile(values, 10),
        "p90": percentile(values, 90),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only comparison of Training vs Testing MRI image distributions."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/Multilabel_classification_dataset"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/diagnostics/dataset_distribution_audit"),
    )
    args = parser.parse_args()

    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.dataset_root}")

    rows: list[dict] = []
    failures: list[dict] = []
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for split in SPLITS:
        for label in CLASSES:
            folder = args.dataset_root / split / label
            if not folder.is_dir():
                failures.append({
                    "split": split,
                    "class": label,
                    "path": str(folder),
                    "error": "class folder missing",
                })
                continue

            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    measurements = image_measurements(path)
                    row = {
                        "split": split,
                        "label": label,
                        "relative_path": path.relative_to(args.dataset_root).as_posix(),
                        **measurements,
                        "error": "",
                    }
                    rows.append(row)
                    grouped[(split, label)].append(row)
                except Exception as exc:
                    failures.append({
                        "split": split,
                        "class": label,
                        "path": str(path),
                        "error": f"{type(exc).__name__}: {exc}",
                    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_image_distribution.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    numeric_fields = (
        "width",
        "height",
        "aspect_ratio",
        "gray_mean",
        "gray_std",
        "gray_p01",
        "gray_p50",
        "gray_p99",
        "dynamic_range_p01_p99",
        "dark_pixel_fraction",
        "bright_pixel_fraction",
        "entropy_bits",
    )

    summary: dict = {
        "dataset_root": str(args.dataset_root),
        "read_only": True,
        "model_loaded": False,
        "held_out_test_predictions_or_metrics_computed": False,
        "image_count": len(rows),
        "read_failures_count": len(failures),
        "read_failures": failures,
        "classes": {},
    }

    for label in CLASSES:
        train_rows = grouped[("Training", label)]
        test_rows = grouped[("Testing", label)]
        class_result = {
            "Training": {"image_count": len(train_rows)},
            "Testing": {"image_count": len(test_rows)},
            "distribution_comparison": {},
        }

        for field in numeric_fields:
            train_values = [float(row[field]) for row in train_rows if row[field] is not None]
            test_values = [float(row[field]) for row in test_rows if row[field] is not None]
            train_summary = summarize(train_values)
            test_summary = summarize(test_values)
            pooled_std = None
            if train_summary["std"] is not None and test_summary["std"] is not None:
                pooled_std = math.sqrt(
                    (train_summary["std"] ** 2 + test_summary["std"] ** 2) / 2.0
                )
            smd = None
            if (
    pooled_std
    and pooled_std > 0
    and train_summary["mean"] is not None
    and test_summary["mean"] is not None
):
                smd = (test_summary["mean"] - train_summary["mean"]) / pooled_std

            class_result["Training"][field] = train_summary
            class_result["Testing"][field] = test_summary
            class_result["distribution_comparison"][field] = {
                "testing_minus_training_mean": (
                    test_summary["mean"] - train_summary["mean"]
                    if train_summary["mean"] is not None and test_summary["mean"] is not None
                    else None
                ),
                "standardized_mean_difference": smd,
                "wasserstein_distance": wasserstein_1d(train_values, test_values),
            }

        class_result["mode_counts"] = {
            split: {
                mode: sum(1 for row in grouped[(split, label)] if row["original_mode"] == mode)
                for mode in sorted({row["original_mode"] for row in grouped[(split, label)]})
            }
            for split in SPLITS
        }
        summary["classes"][label] = class_result

    summary_path = args.output_dir / "distribution_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Scanned images: {len(rows)}")
    print(f"Read failures: {len(failures)}")
    print(f"Per-image CSV: {csv_path}")
    print(f"Summary JSON: {summary_path}")
    print("\nPer-class image counts:")
    for label in CLASSES:
        print(
            f"  {label}: Training={len(grouped[('Training', label)])}, "
            f"Testing={len(grouped[('Testing', label)])}"
        )
    print("\nKey Training vs Testing comparisons (means and standardized differences):")
    for label in CLASSES:
        print(f"\n{label}")
        for field in (
    "aspect_ratio",
    "gray_mean",
    "gray_std",
    "dynamic_range_p01_p99",
    "entropy_bits",
):
            comparison = summary["classes"][label]["distribution_comparison"][field]
            print(
                f"  {field}: delta={comparison['testing_minus_training_mean']}, "
                f"SMD={comparison['standardized_mean_difference']}, "
                f"W1={comparison['wasserstein_distance']}"
            )


if __name__ == "__main__":
    main()
