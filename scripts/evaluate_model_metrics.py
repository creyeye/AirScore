from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from airline_satisfaction.config import (
    DEFAULT_SATISFACTION_THRESHOLD,
    DEFAULT_TEST_CSV,
    MODELS_DIR,
    TABLES_DIR,
    TEXT_REPORTS_DIR,
)
from airline_satisfaction.features import make_target, validate_required_columns
from airline_satisfaction.predict import predict_dataframe
from airline_satisfaction.readable_results import hide_internal_score_columns
from airline_satisfaction.schema import NEGATIVE_LABEL, POSITIVE_LABEL
from airline_satisfaction.train import classification_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate model quality with multiple metrics."
    )
    parser.add_argument("--test-csv", default=str(DEFAULT_TEST_CSV))
    parser.add_argument("--model-dir", default=str(MODELS_DIR))
    parser.add_argument("--variant", default="best")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SATISFACTION_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.test_csv)
    validate_required_columns(df, include_target=True)

    result = predict_dataframe(
        df,
        model_dir=args.model_dir,
        variant=args.variant,
        threshold=args.threshold,
        include_source=False,
    )
    y_true = make_target(df)
    final_probabilities = result["satisfaction_probability"].astype(float) / 100
    model_probabilities = result["model_probability"].astype(float) / 100

    final_predictions = result["prediction_binary"].astype(int)
    model_predictions = (model_probabilities >= args.threshold).astype(int)

    metrics = {
        "final_with_rules": classification_metrics(
            y_true,
            final_predictions,
            final_probabilities,
            threshold=args.threshold,
        ),
        "monotonic_before_rules": classification_metrics(
            y_true,
            model_predictions,
            model_probabilities,
            threshold=args.threshold,
        ),
    }

    class_report = classification_report(
        y_true,
        final_predictions,
        target_names=[NEGATIVE_LABEL, POSITIVE_LABEL],
        zero_division=0,
    )

    TEXT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    report_path = TEXT_REPORTS_DIR / "model_metrics_report.txt"
    json_path = TEXT_REPORTS_DIR / "model_metrics_current.json"
    table_path = TABLES_DIR / "model_metrics_predictions.csv"

    report_path.write_text(
        _render_report(metrics, class_report, args.threshold),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    output = hide_internal_score_columns(result.copy())
    output["actual_satisfaction"] = df["satisfaction"].values
    output.to_csv(table_path, index=False, encoding="utf-8-sig")

    print(f"Saved metrics report to {report_path}")
    print(f"Saved metrics JSON to {json_path}")
    print(f"Saved prediction table to {table_path}")


def _render_report(
    metrics: dict,
    class_report: str,
    threshold: float,
) -> str:
    lines = [
        "ОТЧЕТ ПО МЕТРИКАМ КАЧЕСТВА МОДЕЛИ",
        "",
        f"Порог satisfied: {threshold:.0%}",
        "",
        "1. Оценка до штрафов",
        *_render_metric_lines(metrics["monotonic_before_rules"]),
        "",
        "2. Финальный результат с бизнес-правилами",
        *_render_metric_lines(metrics["final_with_rules"]),
        "",
        "Classification report для финального результата:",
        class_report,
    ]
    return "\n".join(lines)


def _render_metric_lines(metrics: dict) -> list[str]:
    cm = metrics["confusion_matrix"]
    return [
        f"Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']:.2%})",
        f"Balanced accuracy: {metrics['balanced_accuracy']:.4f} ({metrics['balanced_accuracy']:.2%})",
        f"Precision: {metrics['precision']:.4f} ({metrics['precision']:.2%})",
        f"Recall: {metrics['recall']:.4f} ({metrics['recall']:.2%})",
        f"Specificity: {metrics['specificity']:.4f} ({metrics['specificity']:.2%})",
        f"F1-score: {metrics['f1']:.4f} ({metrics['f1']:.2%})",
        f"ROC-AUC: {metrics['roc_auc']:.4f} ({metrics['roc_auc']:.2%})",
        f"PR-AUC: {metrics['pr_auc']:.4f} ({metrics['pr_auc']:.2%})",
        f"Confusion matrix: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}",
    ]


if __name__ == "__main__":
    main()
