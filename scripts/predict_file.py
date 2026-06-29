from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from airline_satisfaction.config import DEFAULT_SATISFACTION_THRESHOLD, MODELS_DIR
from airline_satisfaction.predict import predict_dataframe
from airline_satisfaction.readable_results import hide_internal_score_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict passenger satisfaction for a CSV file.")
    parser.add_argument("input_csv")
    parser.add_argument("--output-csv", default="reports/tables/predictions.csv")
    parser.add_argument("--model-dir", default=str(MODELS_DIR))
    parser.add_argument("--variant", default="best")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SATISFACTION_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_csv)
    predictions = predict_dataframe(
        df,
        model_dir=args.model_dir,
        variant=args.variant,
        threshold=args.threshold,
    )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hide_internal_score_columns(predictions).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
