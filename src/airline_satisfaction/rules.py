from __future__ import annotations

from typing import Any

import pandas as pd

from .schema import LOW_RELIABILITY_SERVICE_COLUMNS, SERVICE_COLUMNS, SERVICE_LABELS

CRITICAL_SERVICES = {
    "Online boarding",
    "Seat comfort",
    "Cleanliness",
    "Baggage handling",
}

SERVICE_PENALTY_WEIGHTS = {
    "Inflight wifi service": 0.35,
    "Departure/Arrival time convenient": 0.50,
    "Ease of Online booking": 0.70,
    "Gate location": 0.50,
}


def adjust_probability_by_rules(
    model_probability: float,
    passenger: dict[str, Any] | pd.Series,
) -> tuple[float, list[str]]:
    row = dict(passenger)
    adjusted = float(model_probability)
    notes: list[str] = []

    low_service_weight = 0.0
    penalty = 0.0

    for service in SERVICE_COLUMNS:
        score = _as_float(row.get(service, 0))
        weight = _service_weight(service)
        penalty_note = _penalty_note(service, weight)

        if score <= 1:
            penalty += 0.025 * weight
            low_service_weight += weight
            notes.append(
                f"{_service_label(service)}: оценка 1, сильный штраф{penalty_note}"
            )
        elif score <= 2:
            penalty += 0.010 * weight
            low_service_weight += weight
            notes.append(
                f"{_service_label(service)}: оценка 2, заметный штраф{penalty_note}"
            )

        if service in CRITICAL_SERVICES and score <= 2:
            penalty += 0.01 if score == 2 else 0.03

    adjusted -= penalty

    if any(_as_float(row.get(service, 0)) <= 1 for service in CRITICAL_SERVICES):
        adjusted = min(adjusted, 0.60)
        notes.append(
            "Критичный сервис с оценкой 1: итоговая вероятность ограничена 60%"
        )
    elif any(_as_float(row.get(service, 0)) <= 2 for service in CRITICAL_SERVICES):
        adjusted = min(adjusted, 0.80)
        notes.append(
            "Критичный сервис с оценкой 2: итоговая вероятность ограничена 80%"
        )

    if low_service_weight >= 5:
        adjusted = min(adjusted, 0.55)
        notes.append(
            "Много слабых сервисов: итоговая вероятность ограничена 55%"
        )
    elif low_service_weight >= 3:
        adjusted = min(adjusted, 0.65)
        notes.append(
            "Несколько слабых сервисов: итоговая вероятность ограничена 65%"
        )

    stacked_service_penalty = max(0.0, low_service_weight - 1.0) * 0.06
    if stacked_service_penalty:
        adjusted -= stacked_service_penalty
        notes.append(
            f"Дополнительные слабые сервисы: дополнительный штраф {stacked_service_penalty:.0%}"
        )

    total_delay = (
        _as_float(row.get("Departure Delay in Minutes", 0))
        + _as_float(row.get("Arrival Delay in Minutes", 0))
    )
    if total_delay >= 120:
        adjusted -= 0.40
        adjusted = min(adjusted, 0.50)
        notes.append(
            "Большая суммарная задержка: итоговая вероятность ограничена 50%"
        )
    elif total_delay >= 90:
        adjusted -= 0.30
        adjusted = min(adjusted, 0.50)
        notes.append("Delay >= 90 min: final probability capped at 50%")
    elif total_delay >= 60:
        adjusted -= 0.22
        adjusted = min(adjusted, 0.62)
        notes.append("Delay >= 60 min: final probability capped at 62%")
    elif total_delay >= 30:
        adjusted -= 0.12
        adjusted = min(adjusted, 0.78)
        notes.append("Delay >= 30 min: satisfaction probability reduced")
    elif total_delay >= 15:
        adjusted -= 0.05
        adjusted = min(adjusted, 0.88)
        notes.append(
            "Заметная суммарная задержка: итоговая вероятность ограничена 70%"
        )

    if total_delay >= 15 and notes:
        notes[-1] = _delay_note(total_delay)

    if not notes:
        notes.append("Сильных штрафов по правилам сервиса нет")

    floor = _probability_floor(row)
    return max(floor, min(1.0, adjusted)), notes


def _service_weight(service: str) -> float:
    return SERVICE_PENALTY_WEIGHTS.get(service, 1.0)


def _delay_note(total_delay: float) -> str:
    if total_delay >= 120:
        return "Delay >= 120 min: final probability capped at 50%"
    if total_delay >= 90:
        return "Delay >= 90 min: final probability capped at 50%"
    if total_delay >= 60:
        return "Delay >= 60 min: final probability capped at 62%"
    if total_delay >= 30:
        return "Delay >= 30 min: satisfaction probability reduced"
    return "Delay >= 15 min: small delay penalty added"


def _service_label(service: str) -> str:
    return SERVICE_LABELS.get(service, service)


def _penalty_note(service: str, weight: float) -> str:
    if service in LOW_RELIABILITY_SERVICE_COLUMNS and weight < 1:
        return " с пониженным весом"
    return ""


def _probability_floor(row: dict[str, Any]) -> float:
    scores = [_as_float(row.get(service, 3)) for service in SERVICE_COLUMNS]
    if not scores:
        return 0.0

    average_score = sum(scores) / len(scores)
    very_low_count = sum(score <= 1 for score in scores)
    total_delay = (
        _as_float(row.get("Departure Delay in Minutes", 0))
        + _as_float(row.get("Arrival Delay in Minutes", 0))
    )

    if total_delay > 120:
        return 0.0
    if average_score >= 3:
        if very_low_count >= 7:
            return 0.20
        return 0.30
    if average_score >= 2:
        return 0.15
    return 0.0


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
