from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .schema import (
    CATEGORICAL_COLUMNS,
    DEFAULT_FEATURE_COLUMNS,
    ID_COLUMNS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    REQUIRED_INPUT_COLUMNS,
    SCALED_COLUMNS,
    SERVICE_COLUMNS,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class FeatureArtifacts:
    scaler: StandardScaler
    label_encoders: dict[str, LabelEncoder]
    feature_cols: list[str]


def validate_required_columns(df: pd.DataFrame, include_target: bool = False) -> None:
    required = list(REQUIRED_INPUT_COLUMNS)
    if include_target:
        required.append(TARGET_COLUMN)

    missing = [column for column in required if column not in df.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Missing required columns: {missing_text}")


def make_target(df: pd.DataFrame) -> pd.Series:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing")

    target = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    return (target == POSITIVE_LABEL).astype(int)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    drop_columns = [column for column in ID_COLUMNS if column in result.columns]
    if drop_columns:
        result = result.drop(columns=drop_columns)
    return result


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    validate_required_columns(df)

    result = clean_dataframe(df)

    numeric_columns = [
        "Age",
        "Flight Distance",
        "Departure Delay in Minutes",
        "Arrival Delay in Minutes",
    ]
    for column in SERVICE_COLUMNS + numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result["Arrival Delay in Minutes"] = result["Arrival Delay in Minutes"].fillna(
        result["Departure Delay in Minutes"]
    )
    result["Arrival Delay in Minutes"] = result["Arrival Delay in Minutes"].fillna(0)
    result["Departure Delay in Minutes"] = result["Departure Delay in Minutes"].fillna(0)

    for column in SERVICE_COLUMNS + ["Age", "Flight Distance"]:
        result[column] = result[column].fillna(0)

    result["Total_Delay"] = (
        result["Departure Delay in Minutes"] + result["Arrival Delay in Minutes"]
    )
    result["Is_Delayed"] = (result["Total_Delay"] > 0).astype(int)
    result["Avg_Service"] = result[SERVICE_COLUMNS].mean(axis=1)

    return result.fillna(0)


def fit_feature_artifacts(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, FeatureArtifacts]:
    validate_required_columns(df, include_target=True)

    y = make_target(df)
    data = add_engineered_features(df)

    label_encoders: dict[str, LabelEncoder] = {}
    for column in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        values = data[column].fillna("Unknown").astype(str)
        data[f"{column}_encoded"] = encoder.fit_transform(values)
        label_encoders[column] = encoder

    feature_cols = list(DEFAULT_FEATURE_COLUMNS)
    X = data.reindex(columns=feature_cols, fill_value=0).copy()

    scaler = StandardScaler()
    scale_columns = [column for column in SCALED_COLUMNS if column in X.columns]
    scaled_values = scaler.fit_transform(X[scale_columns].astype(float))
    X[scale_columns] = pd.DataFrame(
        scaled_values,
        columns=scale_columns,
        index=X.index,
    )

    return X, y, FeatureArtifacts(
        scaler=scaler,
        label_encoders=label_encoders,
        feature_cols=feature_cols,
    )


def transform_features(
    df: pd.DataFrame,
    label_encoders: dict[str, Any],
    scaler: Any,
    feature_cols: list[str],
) -> pd.DataFrame:
    data = add_engineered_features(df)

    for column in CATEGORICAL_COLUMNS:
        values = data[column].fillna("Unknown").astype(str)
        encoder = label_encoders.get(column)
        if encoder is None:
            data[f"{column}_encoded"] = -1
            continue

        data[f"{column}_encoded"] = _encode_with_unknown(values, encoder)

    X = data.reindex(columns=feature_cols, fill_value=0).copy()

    if scaler is not None:
        scale_columns = [column for column in SCALED_COLUMNS if column in X.columns]
        if scale_columns:
            scaled_values = scaler.transform(X[scale_columns].astype(float))
            X[scale_columns] = pd.DataFrame(
                scaled_values,
                columns=scale_columns,
                index=X.index,
            )

    return X


def _encode_with_unknown(values: pd.Series, encoder: Any) -> np.ndarray:
    classes = [str(value) for value in encoder.classes_]
    mapping = {value: index for index, value in enumerate(classes)}
    return values.map(mapping).fillna(-1).astype(int).to_numpy()
