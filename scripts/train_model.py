from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from airline_satisfaction.config import (
    DEFAULT_SATISFACTION_THRESHOLD,
    DEFAULT_TRAIN_CSV,
    MODELS_DIR,
)
from airline_satisfaction.train import train_random_forest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train passenger satisfaction model.")
    parser.add_argument("--train-csv", default=str(DEFAULT_TRAIN_CSV))
    parser.add_argument("--model-dir", default=str(MODELS_DIR))
    parser.add_argument("--variant", default="best")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--class-weight", choices=["balanced"], default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_SATISFACTION_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train_random_forest(
        train_csv=args.train_csv,
        model_dir=args.model_dir,
        variant=args.variant,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        class_weight=args.class_weight,
        threshold=args.threshold,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
