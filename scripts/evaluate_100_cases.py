from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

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
from airline_satisfaction.schema import NEGATIVE_LABEL, POSITIVE_LABEL, TARGET_COLUMN
from airline_satisfaction.train import classification_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate predictions on 100 balanced passenger cases."
    )
    parser.add_argument("--test-csv", default=str(DEFAULT_TEST_CSV))
    parser.add_argument("--model-dir", default=str(MODELS_DIR))
    parser.add_argument("--variant", default="best")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=DEFAULT_SATISFACTION_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.test_csv)
    validate_required_columns(df, include_target=True)
    sample = _balanced_sample(df, limit=args.limit, random_state=args.random_state)

    result = predict_dataframe(
        sample,
        model_dir=args.model_dir,
        variant=args.variant,
        threshold=args.threshold,
        include_source=True,
    )

    y_true = make_target(sample)
    y_pred = result["prediction_binary"].astype(int)
    probabilities = result["satisfaction_probability"].astype(float) / 100
    metrics = classification_metrics(
        y_true,
        y_pred,
        probabilities,
        threshold=args.threshold,
    )

    result["actual_binary"] = y_true.values
    result["is_correct"] = result["actual_binary"] == result["prediction_binary"]

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table_path = TABLES_DIR / "test_100_results.csv"
    report_path = TEXT_REPORTS_DIR / "test_100_report.txt"

    hide_internal_score_columns(result).to_csv(table_path, index=False, encoding="utf-8-sig")
    report_path.write_text(
        _render_report(result, metrics, args.threshold),
        encoding="utf-8",
    )

    print(f"Saved 100-case table to {table_path}")
    print(f"Saved 100-case report to {report_path}")


def _balanced_sample(df: pd.DataFrame, limit: int, random_state: int) -> pd.DataFrame:
    positive = df[df[TARGET_COLUMN] == POSITIVE_LABEL]
    negative = df[df[TARGET_COLUMN] == NEGATIVE_LABEL]
    per_class = limit // 2

    if len(positive) >= per_class and len(negative) >= per_class:
        sample = pd.concat(
            [
                positive.sample(per_class, random_state=random_state),
                negative.sample(limit - per_class, random_state=random_state),
            ],
            ignore_index=True,
        )
        return sample.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df.sample(min(limit, len(df)), random_state=random_state).reset_index(drop=True)


def _render_report(result: pd.DataFrame, metrics: dict, threshold: float) -> str:
    cm = metrics["confusion_matrix"]
    actual_counts = result[TARGET_COLUMN].value_counts()
    predicted_counts = result["prediction"].value_counts()
    group_lines = []
    for label, group in result.groupby(TARGET_COLUMN):
        group_lines.extend(
            [
                f"{label}:",
                f"- случаев: {len(group)}",
                f"- средняя итоговая вероятность satisfied: {group['satisfaction_probability'].mean():.2f}%",
                f"- предсказано satisfied: {group['prediction_binary'].mean() * 100:.1f}%",
                f"- точность внутри группы: {group['is_correct'].mean() * 100:.1f}%",
            ]
        )

    lines = [
        "ОТЧЕТ ПО ТЕСТИРОВАНИЮ НА 100 СЛУЧАЯХ",
        "",
        f"Порог satisfied: {threshold:.0%}",
        f"Всего протестировано: {len(result)} случаев",
        "",
        "Фактические классы:",
        f"- {POSITIVE_LABEL}: {int(actual_counts.get(POSITIVE_LABEL, 0))}",
        f"- {NEGATIVE_LABEL}: {int(actual_counts.get(NEGATIVE_LABEL, 0))}",
        "",
        "Предсказанные классы:",
        f"- {POSITIVE_LABEL}: {int(predicted_counts.get(POSITIVE_LABEL, 0))}",
        f"- {NEGATIVE_LABEL}: {int(predicted_counts.get(NEGATIVE_LABEL, 0))}",
        "",
        f"Accuracy: {metrics['accuracy']:.2%}",
        f"Precision: {metrics['precision']:.2%}",
        f"Recall: {metrics['recall']:.2%}",
        f"Specificity: {metrics['specificity']:.2%}",
        f"F1-score: {metrics['f1']:.2%}",
        f"ROC-AUC: {metrics['roc_auc']:.2%}",
        "",
        "Confusion matrix:",
        f"TN: {cm['tn']}, FP: {cm['fp']}",
        f"FN: {cm['fn']}, TP: {cm['tp']}",
        "",
        "Сравнение satisfied и neutral/dissatisfied:",
        *group_lines,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
