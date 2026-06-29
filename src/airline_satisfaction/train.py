from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .config import (
    DEFAULT_SATISFACTION_THRESHOLD,
    DEFAULT_TRAIN_CSV,
    MODELS_DIR,
    TEXT_REPORTS_DIR,
    ensure_project_dirs,
)
from .features import fit_feature_artifacts, make_target, transform_features, validate_required_columns
from .model_io import ModelBundle, save_model_bundle


def train_random_forest(
    train_csv: str | Path = DEFAULT_TRAIN_CSV,
    model_dir: str | Path = MODELS_DIR,
    variant: str = "best",
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int | None = None,
    class_weight: str | None = None,
    threshold: float = DEFAULT_SATISFACTION_THRESHOLD,
) -> dict[str, Any]:
    ensure_project_dirs()

    train_csv = Path(train_csv)
    df = pd.read_csv(train_csv)
    validate_required_columns(df, include_target=True)

    y_all = make_target(df)
    train_df, valid_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=y_all,
    )

    X_train, y_train, artifacts = fit_feature_artifacts(train_df)
    X_valid = transform_features(
        valid_df,
        label_encoders=artifacts.label_encoders,
        scaler=artifacts.scaler,
        feature_cols=artifacts.feature_cols,
    )
    y_valid = make_target(valid_df)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        class_weight=class_weight,
    )
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_valid)[:, 1]
    predictions = probabilities >= threshold
    metrics = classification_metrics(
        y_valid,
        predictions,
        probabilities,
        threshold=threshold,
    )

    bundle = ModelBundle(
        model=model,
        scaler=artifacts.scaler,
        label_encoders=artifacts.label_encoders,
        feature_cols=artifacts.feature_cols,
        variant=variant,
        model_dir=Path(model_dir),
        metrics=metrics,
    )
    save_model_bundle(bundle, model_dir=model_dir)
    write_metrics_report(metrics, variant=variant)

    return metrics


def classification_metrics(
    y_true: pd.Series,
    predictions: pd.Series,
    probabilities: pd.Series,
    threshold: float | None = None,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }
    if threshold is not None:
        metrics["threshold"] = float(threshold)

    return metrics


def write_metrics_report(metrics: dict[str, Any], variant: str) -> Path:
    TEXT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = TEXT_REPORTS_DIR / f"{variant}_training_metrics.json"
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
