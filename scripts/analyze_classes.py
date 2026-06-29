from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from airline_satisfaction.analysis import generate_class_reports
from airline_satisfaction.config import DEFAULT_TRAIN_CSV


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate class analysis, dependencies, and recommendations."
    )
    parser.add_argument("--train-csv", default=str(DEFAULT_TRAIN_CSV))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = generate_class_reports(train_csv=args.train_csv)
    print(f"Saved class report to {result['class_report_path']}")
    print(f"Saved recommendations to {result['business_report_path']}")


if __name__ == "__main__":
    main()
