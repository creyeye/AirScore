from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import DEFAULT_TRAIN_CSV, TABLES_DIR, TEXT_REPORTS_DIR
from .features import make_target, validate_required_columns
from .recommendations import SERVICE_ACTIONS
from .schema import (
    LOW_RELIABILITY_SERVICE_COLUMNS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    SERVICE_COLUMNS,
    TARGET_COLUMN,
)

CLASS_STRATEGY = {
    "Business": "Удерживать премиальный уровень: развлечения, кресла, питание, стабильный сервис экипажа.",
    "Eco": "Убирать массовые боли: онлайн-посадка, багаж, базовый комфорт и понятные цифровые процессы.",
    "Eco Plus": "Подчеркнуть доплату за ценность: место для ног, комфорт кресел и развлечения на борту.",
}


def generate_class_reports(
    train_csv: str | Path = DEFAULT_TRAIN_CSV,
    tables_dir: str | Path = TABLES_DIR,
    text_reports_dir: str | Path = TEXT_REPORTS_DIR,
) -> dict[str, Any]:
    df = pd.read_csv(train_csv)
    validate_required_columns(df, include_target=True)
    df = df.copy()
    df["satisfaction_binary"] = make_target(df)
    df["Avg_Service"] = df[SERVICE_COLUMNS].mean(axis=1)

    tables_dir = Path(tables_dir)
    text_reports_dir = Path(text_reports_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    text_reports_dir.mkdir(parents=True, exist_ok=True)

    class_summary = _class_summary(df)
    service_means = df.groupby("Class")[SERVICE_COLUMNS].mean().round(3)
    correlations = _correlations_by_class(df).round(4)
    recommendations = _business_recommendations(df, correlations, service_means)

    class_summary.to_csv(tables_dir / "class_summary.csv", encoding="utf-8-sig")
    service_means.to_csv(tables_dir / "service_means_by_class.csv", encoding="utf-8-sig")
    correlations.to_csv(tables_dir / "correlations_by_class.csv", encoding="utf-8-sig")
    pd.DataFrame(recommendations).to_csv(
        tables_dir / "business_recommendations.csv",
        index=False,
        encoding="utf-8-sig",
    )

    class_report_path = text_reports_dir / "class_analysis_report.txt"
    business_report_path = text_reports_dir / "business_recommendations.txt"
    class_report_path.write_text(
        _render_class_report(class_summary, service_means, correlations),
        encoding="utf-8",
    )
    business_report_path.write_text(
        _render_business_recommendations(recommendations),
        encoding="utf-8",
    )

    return {
        "class_summary": class_summary,
        "service_means": service_means,
        "correlations": correlations,
        "recommendations": recommendations,
        "class_report_path": class_report_path,
        "business_report_path": business_report_path,
    }


def _class_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.groupby("Class").agg(
        passengers=("Class", "size"),
        satisfaction_rate_pct=("satisfaction_binary", lambda value: value.mean() * 100),
        avg_service=("Avg_Service", "mean"),
        avg_departure_delay=("Departure Delay in Minutes", "mean"),
        avg_arrival_delay=("Arrival Delay in Minutes", "mean"),
        avg_age=("Age", "mean"),
        avg_flight_distance=("Flight Distance", "mean"),
    )
    summary["share_pct"] = summary["passengers"] / len(df) * 100
    return summary[
        [
            "passengers",
            "share_pct",
            "satisfaction_rate_pct",
            "avg_service",
            "avg_departure_delay",
            "avg_arrival_delay",
            "avg_age",
            "avg_flight_distance",
        ]
    ].round(2)


def _correlations_by_class(df: pd.DataFrame) -> pd.DataFrame:
    correlations: dict[str, pd.Series] = {}
    for class_name, class_df in df.groupby("Class"):
        corr = class_df[SERVICE_COLUMNS + ["satisfaction_binary"]].corr(numeric_only=True)
        correlations[class_name] = corr["satisfaction_binary"].drop("satisfaction_binary")
    return pd.DataFrame(correlations).fillna(0.0)


def _business_recommendations(
    df: pd.DataFrame,
    correlations: pd.DataFrame,
    service_means: pd.DataFrame,
) -> list[dict[str, Any]]:
    satisfied = df[df[TARGET_COLUMN] == POSITIVE_LABEL]
    dissatisfied = df[df[TARGET_COLUMN] == NEGATIVE_LABEL]
    dissatisfied_means = dissatisfied[SERVICE_COLUMNS].mean()
    gaps = satisfied[SERVICE_COLUMNS].mean() - dissatisfied_means
    overall_corr = df[SERVICE_COLUMNS + ["satisfaction_binary"]].corr(numeric_only=True)[
        "satisfaction_binary"
    ].drop("satisfaction_binary")

    rows: list[dict[str, Any]] = []
    for service in SERVICE_COLUMNS:
        potential = max(0.0, 5.0 - float(dissatisfied_means[service]))
        signal_weight = 0.65 if service in LOW_RELIABILITY_SERVICE_COLUMNS else 1.0
        priority_score = (
            max(0.0, float(gaps[service]))
            * potential
            * max(0.0, float(overall_corr[service]))
            * signal_weight
        )
        rows.append(
            {
                "service": service,
                "priority_score": priority_score,
                "current_score_dissatisfied": round(float(dissatisfied_means[service]), 2),
                "gap_satisfied_vs_dissatisfied": round(float(gaps[service]), 2),
                "correlation": round(float(overall_corr[service]), 3),
                "expected_effect_pct": round(min(12.0, priority_score * 18), 1),
                "action": SERVICE_ACTIONS.get(service, "Проверить процесс и убрать причины низких оценок."),
            }
        )

    rows = sorted(rows, key=lambda item: item["priority_score"], reverse=True)
    top_rows = rows[:5]
    for index, row in enumerate(top_rows, 1):
        row["rank"] = index
        row["priority"] = "HIGH" if index <= 3 else "MEDIUM"
        row["class_focus"] = _class_focus_for_service(row["service"], correlations, service_means)
    return top_rows


def _class_focus_for_service(
    service: str,
    correlations: pd.DataFrame,
    service_means: pd.DataFrame,
) -> str:
    weakest_class = str(service_means[service].idxmin())
    strongest_dependency_class = str(correlations.loc[service].idxmax())
    if weakest_class == strongest_dependency_class:
        return weakest_class
    return f"{weakest_class}; сильная зависимость у {strongest_dependency_class}"


def _render_class_report(
    class_summary: pd.DataFrame,
    service_means: pd.DataFrame,
    correlations: pd.DataFrame,
) -> str:
    lines = [
        "АНАЛИЗ ПО КЛАССАМ ОБСЛУЖИВАНИЯ",
        "",
        "Классы: Business, Eco, Eco Plus",
        "",
    ]

    for class_name, row in class_summary.sort_values(
        "satisfaction_rate_pct",
        ascending=False,
    ).iterrows():
        top_drivers = correlations[class_name].sort_values(ascending=False).head(3)
        weak_services = service_means.loc[class_name].sort_values().head(3)
        lines.extend(
            [
                f"{class_name}",
                f"- Пассажиров: {int(row['passengers'])} ({row['share_pct']:.1f}%)",
                f"- Удовлетворенность: {row['satisfaction_rate_pct']:.1f}%",
                f"- Средняя оценка сервиса: {row['avg_service']:.2f}/5",
                f"- Средняя задержка: вылет {row['avg_departure_delay']:.1f} мин, прилет {row['avg_arrival_delay']:.1f} мин",
                f"- Главные зависимости: {_format_pairs(top_drivers)}",
                f"- Слабые места: {_format_pairs(weak_services)}",
                f"- Рекомендация: {CLASS_STRATEGY.get(class_name, 'Сфокусироваться на слабых сервисах класса.')}",
                "",
            ]
        )

    return "\n".join(lines)


def _render_business_recommendations(recommendations: list[dict[str, Any]]) -> str:
    lines = [
        "КОНКРЕТНЫЕ ПРЕДЛОЖЕНИЯ",
        "",
        "Приоритеты рассчитаны по разнице между satisfied и neutral/dissatisfied, корреляции с удовлетворенностью и потенциалу роста.",
        "Wi-Fi, гейт, удобство времени и онлайн-бронирование учитываются с пониженным весом, чтобы не переоценивать один шумный фактор.",
        "",
    ]
    for item in recommendations:
        lines.extend(
            [
                f"{item['rank']}. {item['service']} ({item['priority']})",
                f"- Текущая оценка у неудовлетворенных: {item['current_score_dissatisfied']}/5",
                f"- Разрыв satisfied vs dissatisfied: {item['gap_satisfied_vs_dissatisfied']} балла",
                f"- Корреляция с удовлетворенностью: {item['correlation']}",
                f"- Ожидаемый эффект: +{item['expected_effect_pct']}%",
                f"- Где фокус: {item['class_focus']}",
                f"- Действие: {item['action']}",
                "",
            ]
        )
    return "\n".join(lines)


def _format_pairs(values: pd.Series) -> str:
    return ", ".join(f"{name} ({value:.2f})" for name, value in values.items())
