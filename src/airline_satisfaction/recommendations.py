from __future__ import annotations

from typing import Any

import pandas as pd

from .schema import SERVICE_COLUMNS, SERVICE_LABELS

SERVICE_ACTIONS = {
    "Inflight wifi service": "Усилить стабильность и скорость Wi-Fi на борту.",
    "Departure/Arrival time convenient": "Пересмотреть расписание неудобных рейсов.",
    "Ease of Online booking": "Упростить онлайн-бронирование и убрать лишние шаги.",
    "Gate location": "Улучшить навигацию до выхода и информирование в аэропорту.",
    "Food and drink": "Обновить меню и контроль качества питания.",
    "Online boarding": "Упростить онлайн-регистрацию и посадочные уведомления.",
    "Seat comfort": "Проверить комфорт кресел, особенно на дальних рейсах.",
    "Inflight entertainment": "Обновить развлечения и доступный контент.",
    "On-board service": "Усилить стандарты сервиса экипажа на борту.",
    "Leg room service": "Проверить места с ограниченным пространством для ног.",
    "Baggage handling": "Сократить ошибки и задержки при обработке багажа.",
    "Checkin service": "Ускорить регистрацию и работу стоек.",
    "Inflight service": "Проверить общий сервис во время полета.",
    "Cleanliness": "Усилить контроль чистоты салона.",
}


def passenger_recommendations(
    passenger: dict[str, Any] | pd.Series,
    probability: float | None = None,
    max_items: int = 5,
) -> list[str]:
    row = dict(passenger)
    recommendations: list[str] = []

    low_services = []
    for column in SERVICE_COLUMNS:
        try:
            score = float(row.get(column, 0))
        except (TypeError, ValueError):
            score = 0
        if score <= 2:
            low_services.append((column, score))

    for column, score in sorted(low_services, key=lambda item: item[1])[:max_items]:
        recommendations.append(f"{SERVICE_LABELS.get(column, column)}: {SERVICE_ACTIONS[column]}")

    departure_delay = _as_float(row.get("Departure Delay in Minutes", 0))
    arrival_delay = _as_float(row.get("Arrival Delay in Minutes", 0))
    total_delay = departure_delay + arrival_delay
    if total_delay >= 30 and len(recommendations) < max_items:
        recommendations.append(
            "Задержка: разобрать причины задержки и заранее информировать пассажира."
        )

    if probability is not None and probability < 0.35 and len(recommendations) < max_items:
        recommendations.append(
            "Приоритет: пассажир в зоне риска, стоит дать компенсацию или персональное обращение."
        )

    if not recommendations:
        recommendations.append("Критичных проблем по введенным оценкам не видно.")

    return recommendations


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
