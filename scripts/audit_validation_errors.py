"""Non-destructive validation error audit for a NeuroScan checkpoint.

Uses ONLY the validation partition from the saved train/validation split.
Does not read the held-out test partition or modify model/checkpoint artifacts.
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from neuroscan.data.dataset import EXPECTED_LABELS, NeuroScanMRIDataset
from neuroscan.data.preprocessing import ImagePreprocessor
from neuroscan.data.splits import load_split_manifest
from neuroscan.ml.models.factory import build_model
from neuroscan.ml.training.checkpointing import (
    load_checkpoint,
    model_config_from_checkpoint,
)
from neuroscan.ml.training.trainer import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(
        description="Audit validation-set errors without touching the held-out test set."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "artifacts/experiments/resnet18_partial_ft_v1_20261202/best_model.pt"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/canonical-manifest/canonical_manifest.csv"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("reports/canonical-manifest/train_val_split.json"),
    )
    parser.add_argument("--image-root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/diagnostics/resnet18_partial_ft_validation"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--contact-sheet-limit", type=int, default=60)
    return parser.parse_args()


def make_contact_sheet(rows, image_root, output_path, limit):
    selected = [
        row for row in rows
        if row["true_label"] == "glioma"
        and row["predicted_label"] == "meningioma"
    ][:limit]

    if not selected:
        return 0

    columns = 4
    cell_w, cell_h = 240, 265
    rows_count = (len(selected) + columns - 1) // columns
    sheet = Image.new(
        "RGB", (columns * cell_w, rows_count * cell_h), (245, 245, 245)
    )
    draw = ImageDraw.Draw(sheet)

    for index, item in enumerate(selected):
        path = image_root / item["relative_path"]
        x = (index % columns) * cell_w
        y = (index // columns) * cell_h

        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((cell_w - 16, 205))
                px = x + (cell_w - image.width) // 2
                py = y + 5
                sheet.paste(image, (px, py))
        except Exception as exc:
            draw.text((x + 8, y + 8), f"Could not open image: {exc}", fill="red")

        filename = Path(item["relative_path"]).name
        draw.text((x + 8, y + 215), filename[:34], fill="black")
        draw.text(
            (x + 8, y + 235),
            f"True: glioma | Pred: meningioma",
            fill=(150, 0, 0),
        )
        draw.text(
            (x + 8, y + 250),
            f"Scores G={float(item['score_glioma']):.3f} M={float(item['score_meningioma']):.3f}",
            fill="black",
        )

    sheet.save(output_path, quality=90)
    return len(selected)


def main():
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")
    if not args.split_manifest.is_file():
        raise FileNotFoundError(f"Split manifest not found: {args.split_manifest}")

    device = resolve_device(args.device)
    split_data = load_split_manifest(args.split_manifest)
    validation_ids = split_data["partitions"]["val"]

    validation_dataset = NeuroScanMRIDataset(
        args.manifest,
        args.image_root,
        split="val",
        training=False,
        preprocessor=ImagePreprocessor(),
        allowed_image_ids=validation_ids,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_config = model_config_from_checkpoint(checkpoint)
    model = build_model(model_config).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)
    model.eval()

    class_names = [
        name for name, _ in sorted(EXPECTED_LABELS.items(), key=lambda item: item[1])
    ]
    rows = []
    confusion = [[0 for _ in class_names] for _ in class_names]
    record_offset = 0

    with torch.inference_mode():
        for images, labels in validation_loader:
            images = images.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1).cpu()
            predictions = probabilities.argmax(dim=1)

            batch_size = labels.shape[0]
            batch_records = validation_dataset.records[
                record_offset : record_offset + batch_size
            ]
            record_offset += batch_size

            for record, true_idx, pred_idx, scores in zip(
                batch_records,
                labels.tolist(),
                predictions.tolist(),
                probabilities.tolist(),
                strict=True,
            ):
                true_label = class_names[true_idx]
                predicted_label = class_names[pred_idx]
                confusion[true_idx][pred_idx] += 1
                row = {
                    "image_id": record.get("image_id", ""),
                    "relative_path": record["relative_path"],
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "correct": true_label == predicted_label,
                }
                for class_name, score in zip(class_names, scores, strict=True):
                    row[f"score_{class_name}"] = f"{score:.10f}"
                rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "validation_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    correct = sum(row["correct"] for row in rows)
    per_class = {}
    for index, class_name in enumerate(class_names):
        support = sum(confusion[index])
        true_positive = confusion[index][index]
        predicted_count = sum(confusion[row][index] for row in range(len(class_names)))
        per_class[class_name] = {
            "support": support,
            "correct": true_positive,
            "recall": true_positive / support if support else 0.0,
            "predicted_count": predicted_count,
        }

    glioma_to_meningioma = [
        row for row in rows
        if row["true_label"] == "glioma"
        and row["predicted_label"] == "meningioma"
    ]
    contact_sheet_path = args.output_dir / "glioma_to_meningioma_contact_sheet.jpg"
    contact_count = make_contact_sheet(
        glioma_to_meningioma,
        args.image_root,
        contact_sheet_path,
        args.contact_sheet_limit,
    )

    summary = {
        "evaluation_split": "validation_only",
        "checkpoint": str(args.checkpoint),
        "num_samples": total,
        "accuracy": correct / total if total else 0.0,
        "confusion_matrix": confusion,
        "class_order": class_names,
        "per_class": per_class,
        "glioma_predicted_as_meningioma_count": len(glioma_to_meningioma),
        "contact_sheet_images": contact_count,
        "held_out_test_used": False,
    }
    summary_path = args.output_dir / "validation_error_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nCSV: {csv_path}")
    print(f"Summary: {summary_path}")
    if contact_count:
        print(f"Contact sheet: {contact_sheet_path}")
    else:
        print("No glioma-to-meningioma validation errors; no contact sheet created.")


if __name__ == "__main__":
    main()
