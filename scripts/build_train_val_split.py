"""CLI script to generate the deterministic stratified train/validation split."""

import argparse
from pathlib import Path

from neuroscan.data.splits import create_stratified_train_val_split, save_split_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a deterministic stratified train/validation split."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/canonical-manifest/canonical_manifest.csv"),
        help="Path to the canonical manifest (.csv or .jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/canonical-manifest/train_val_split.json"),
        help="Output path for the generated split manifest JSON.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Fraction of eligible training records assigned to validation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic stratified splitting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_data = create_stratified_train_val_split(
        args.manifest,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    output_path = save_split_manifest(split_data, args.output)
    print(f"Saved split manifest to {output_path}")
    print(f"Train count: {split_data['counts']['train']}")
    print(f"Val count:   {split_data['counts']['val']}")
    print(f"Class counts (train): {split_data['class_counts']['train']}")
    print(f"Class counts (val):   {split_data['class_counts']['val']}")


if __name__ == "__main__":
    main()
