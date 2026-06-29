from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_SATISFACTION_THRESHOLD,
    MODELS_DIR,
)
from .features import transform_features
from .model_io import ModelBundle, load_model_bundle
from .rules import adjust_probability_by_rules
from .schema import (
    LOW_RELIABILITY_SERVICE_COLUMNS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    SERVICE_COLUMNS,
)

CRITICAL_SERVICE_COLUMNS = [
    "Online boarding",
    "Seat comfort",
    "Cleanliness",
    "Baggage handling",
]

TRAVEL_CLASS_ADJUSTMENTS = {
    ("business travel", "business"): 0.03,
    ("business travel", "eco plus"): -0.01,
    ("business travel", "eco"): -0.04,
    ("personal travel", "business"): -0.02,
    ("personal travel", "eco plus"): -0.05,
    ("personal travel", "eco"): -0.08,
}


def predict_dataframe(
    df: pd.DataFrame,
    bundle: ModelBundle | None = None,
    model_dir: str | Path = MODELS_DIR,
    variant: str = "best",
    threshold: float = DEFAULT_SATISFACTION_THRESHOLD,
    include_source: bool = True,
) -> pd.DataFrame:
    if bundle is None:
        bundle = load_model_bundle(model_dir=model_dir, variant=variant)

    context_model_probabilities = _context_model_probabilities(df=df, bundle=bundle)
    service_probabilities = _monotonic_service_probabilities(df)
    model_probabilities = _monotonic_calibrated_probabilities(
        df=df,
        service_probabilities=service_probabilities,
        context_probabilities=context_model_probabilities,
    )
    adjusted_results = [
        adjust_probability_by_rules(probability, df.iloc[index])
        for index, probability in enumerate(model_probabilities)
    ]
    probabilities = np.asarray([item[0] for item in adjusted_results])
    notes = ["; ".join(item[1]) for item in adjusted_results]
    predictions = probabilities >= threshold

    result = df.copy() if include_source else pd.DataFrame(index=df.index)
    result["service_probability"] = np.round(service_probabilities * 100, 2)
    result["model_probability"] = np.round(model_probabilities * 100, 2)
    result["satisfaction_probability"] = np.round(probabilities * 100, 2)
    result["prediction"] = np.where(predictions, POSITIVE_LABEL, NEGATIVE_LABEL)
    result["prediction_binary"] = predictions.astype(int)
    result["risk_notes"] = notes
    return result


def predict_one(
    passenger: dict[str, Any],
    bundle: ModelBundle | None = None,
    model_dir: str | Path = MODELS_DIR,
    variant: str = "best",
    threshold: float = DEFAULT_SATISFACTION_THRESHOLD,
) -> dict[str, Any]:
    result = predict_dataframe(
        pd.DataFrame([passenger]),
        bundle=bundle,
        model_dir=model_dir,
        variant=variant,
        threshold=threshold,
        include_source=False,
    )
    return result.iloc[0].to_dict()


def _positive_probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        classes = list(getattr(model, "classes_", []))
        positive_index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
        return probabilities[:, positive_index]

    predictions = model.predict(X)
    return np.asarray(predictions, dtype=float)


def _context_model_probabilities(df: pd.DataFrame, bundle: ModelBundle) -> np.ndarray:
    context_df = df.copy()
    for column in SERVICE_COLUMNS:
        if column in context_df.columns:
            context_df[column] = 3.0

    context_X = transform_features(
        df=context_df,
        label_encoders=bundle.label_encoders,
        scaler=bundle.scaler,
        feature_cols=bundle.feature_cols,
    )
    return _positive_probabilities(bundle.model, context_X)


def _monotonic_service_probabilities(df: pd.DataFrame) -> np.ndarray:
    scores = df.reindex(columns=SERVICE_COLUMNS, fill_value=3.0).apply(
        pd.to_numeric,
        errors="coerce",
    )
    scores = scores.fillna(3.0).clip(lower=0.0, upper=5.0)

    weights = pd.Series(1.0, index=SERVICE_COLUMNS)
    weights.loc[LOW_RELIABILITY_SERVICE_COLUMNS] = 0.75
    weights.loc[CRITICAL_SERVICE_COLUMNS] = 1.25

    weighted_average = scores.mul(weights, axis=1).sum(axis=1) / weights.sum()
    critical_average = scores[CRITICAL_SERVICE_COLUMNS].mean(axis=1)

    weighted_probability = _score_to_probability(weighted_average)
    critical_probability = _score_to_probability(critical_average)
    return np.clip(
        (weighted_probability * 0.75) + (critical_probability * 0.25),
        0.0,
        0.99,
    )


def _score_to_probability(scores: pd.Series) -> np.ndarray:
    normalized = (scores.astype(float) / 5.0).clip(lower=0.0, upper=1.0)
    return (0.05 + (np.power(normalized, 1.2) * 0.93)).to_numpy()


def _monotonic_calibrated_probabilities(
    df: pd.DataFrame,
    service_probabilities: np.ndarray,
    context_probabilities: np.ndarray,
) -> np.ndarray:
    context_lift = np.maximum(0.0, context_probabilities - service_probabilities)
    travel_class_adjustment = _travel_class_adjustments(df)
    return np.clip(
        service_probabilities + (context_lift * 0.25) + travel_class_adjustment,
        0.0,
        0.99,
    )


def _travel_class_adjustments(df: pd.DataFrame) -> np.ndarray:
    travel = df.get("Type of Travel", pd.Series("", index=df.index))
    passenger_class = df.get("Class", pd.Series("", index=df.index))

    adjustments = []
    for travel_value, class_value in zip(travel, passenger_class):
        key = (str(travel_value).strip().lower(), str(class_value).strip().lower())
        adjustments.append(TRAVEL_CLASS_ADJUSTMENTS.get(key, 0.0))

    return np.asarray(adjustments, dtype=float)
