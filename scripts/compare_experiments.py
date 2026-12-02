"""Compare validation-only experiment artifacts."""
import argparse
import json
from pathlib import Path

from neuroscan.ml.experiments import compare_experiments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--output", type=Path, default=Path("reports/experiment_comparison.json"))
    args = parser.parse_args()
    rows = compare_experiments(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
