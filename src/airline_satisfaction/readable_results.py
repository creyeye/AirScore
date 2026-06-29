from __future__ import annotations

from typing import Any

import pandas as pd

from .recommendations import passenger_recommendations
from .schema import (
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    SERVICE_COLUMNS,
    SERVICE_LABELS,
    TARGET_COLUMN,
)

INTERNAL_SCORE_COLUMNS = [
    "raw_model_probability",
    "stabilized_model_probability",
    "context_model_probability",
    "model_probability",
]


def make_readable_results(result: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for index, (_, passenger) in enumerate(result.iterrows(), start=1):
        probability = _as_float(passenger.get("satisfaction_probability")) / 100
        prediction = str(passenger.get("prediction", ""))
        readable_row = {
            "N": index,
            "Пол": _readable_gender(passenger.get("Gender", "")),
            "Прогноз": _readable_prediction(prediction),
            "Итоговая оценка, %": _round(passenger.get("satisfaction_probability")),
            "Оценка сервисов, %": _round(passenger.get("service_probability")),
            "Оценка до штрафов, %": _round(passenger.get("model_probability")),
            "Тип клиента": _readable_customer_type(passenger.get("Customer Type", "")),
            "Возраст": passenger.get("Age", ""),
            "Тип поездки": _readable_travel_type(passenger.get("Type of Travel", "")),
            "Класс": _readable_class(passenger.get("Class", "")),
            "Дистанция полета": passenger.get("Flight Distance", ""),
            "Задержка вылета, мин": passenger.get("Departure Delay in Minutes", ""),
            "Задержка прилета, мин": passenger.get("Arrival Delay in Minutes", ""),
            "Средняя оценка сервиса": _average_service_score(passenger),
            "Проблемные сервисы": _low_services(passenger),
            "Рекомендации": " | ".join(
                passenger_recommendations(passenger, probability=probability, max_items=3)
            ),
            "Причины снижения": _risk_notes(passenger.get("risk_notes", "")),
        }

        if TARGET_COLUMN in passenger:
            actual = str(passenger.get(TARGET_COLUMN, ""))
            readable_row["Фактическая satisfaction"] = _readable_prediction(actual)
            readable_row["Прогноз совпал"] = "да" if actual == prediction else "нет"

        rows.append(readable_row)

    return pd.DataFrame(rows)


def hide_internal_score_columns(result: pd.DataFrame) -> pd.DataFrame:
    return result.drop(columns=INTERNAL_SCORE_COLUMNS, errors="ignore")


def _readable_prediction(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized == POSITIVE_LABEL:
        return "доволен"
    if normalized == NEGATIVE_LABEL:
        return "нейтрален или недоволен"
    return value


def _readable_gender(value: Any) -> str:
    normalized = str(value).strip().lower()
    if normalized == "male":
        return "мужской"
    if normalized == "female":
        return "женский"
    return str(value)


def _readable_customer_type(value: Any) -> str:
    normalized = str(value).strip().lower()
    if normalized == "loyal customer":
        return "лояльный клиент"
    if normalized == "disloyal customer":
        return "нелояльный клиент"
    return str(value)


def _readable_travel_type(value: Any) -> str:
    normalized = str(value).strip().lower()
    if normalized == "business travel":
        return "деловая поездка"
    if normalized == "personal travel":
        return "личная поездка"
    return str(value)


def _readable_class(value: Any) -> str:
    normalized = str(value).strip().lower()
    if normalized == "business":
        return "бизнес"
    if normalized == "eco":
        return "эконом"
    if normalized == "eco plus":
        return "эконом плюс"
    return str(value)


def _average_service_score(row: pd.Series) -> float:
    scores = [_as_float(row.get(column, 0)) for column in SERVICE_COLUMNS]
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 2)


def _low_services(row: pd.Series) -> str:
    services = []
    for column in SERVICE_COLUMNS:
        score = _as_float(row.get(column, 0))
        if score <= 2:
            services.append(f"{_service_label(column)}={score:g}")
    return ", ".join(services) if services else "нет"


def _risk_notes(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "нет"
    if text == "Сильных штрафов по правилам сервиса нет":
        return "нет"
    for column in SERVICE_COLUMNS:
        text = text.replace(column, _service_label(column))
    return text.replace("; ", " | ")


def _service_label(column: str) -> str:
    return SERVICE_LABELS.get(column, column)


def _round(value: Any) -> float:
    return round(_as_float(value), 2)


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
