from __future__ import annotations

from html import escape
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from airline_satisfaction.config import (
    DEFAULT_SAMPLE_CSV,
    DEFAULT_SATISFACTION_THRESHOLD,
    MODELS_DIR,
)
from airline_satisfaction.features import validate_required_columns
from airline_satisfaction.model_io import available_variants, load_model_bundle
from airline_satisfaction.predict import predict_dataframe
from airline_satisfaction.readable_results import (
    hide_internal_score_columns,
    make_readable_results,
)
from airline_satisfaction.recommendations import passenger_recommendations
from airline_satisfaction.schema import (
    REQUIRED_INPUT_COLUMNS,
    SERVICE_COLUMNS,
    SERVICE_LABELS,
    TARGET_COLUMN,
)


DISPLAY_LABELS = {
    "Male": "мужской",
    "Female": "женский",
    "Loyal Customer": "лояльный клиент",
    "disloyal Customer": "нелояльный клиент",
    "Business travel": "деловая поездка",
    "Personal Travel": "личная поездка",
    "Business": "бизнес",
    "Eco": "эконом",
    "Eco Plus": "эконом плюс",
    "satisfied": "доволен",
    "neutral or dissatisfied": "нейтрален или недоволен",
}

APP_CSS = """
<style>
:root {
    --app-bg: #f4faf9;
    --panel: #ffffff;
    --panel-soft: #eef9f7;
    --ink: #1d2628;
    --muted: #66787c;
    --line: rgba(35, 74, 78, 0.14);
    --teal: #0e7c7b;
    --teal-2: #14a097;
    --coral: #ff6b4a;
    --gold: #f4b942;
    --danger: #d84a3a;
    --shadow: 0 18px 45px rgba(19, 87, 83, 0.10);
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 18% 8%, rgba(20, 160, 151, 0.12), transparent 34%),
        radial-gradient(circle at 82% 0%, rgba(255, 107, 74, 0.10), transparent 32%),
        linear-gradient(180deg, #f4faf9 0%, #f7fbfb 48%, #ffffff 100%);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1320px;
    padding-top: 1.3rem;
    padding-bottom: 3.5rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0e7c7b 0%, #116568 54%, #154d50 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.16);
}

[data-testid="stSidebar"] * {
    color: rgba(255, 255, 255, 0.94);
}

[data-testid="stSidebar"] [data-baseweb="slider"] div {
    color: inherit;
}

.sidebar-brand {
    padding: 0.65rem 0 1.05rem;
}

.sidebar-brand__mark {
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.24);
    font-weight: 900;
    letter-spacing: 0.04em;
}

.sidebar-brand__title {
    margin-top: 0.75rem;
    font-size: 1.05rem;
    font-weight: 800;
}

.sidebar-brand__caption {
    color: rgba(255, 255, 255, 0.68);
    font-size: 0.86rem;
    line-height: 1.35;
    margin-top: 0.25rem;
}

.hero {
    position: relative;
    overflow: hidden;
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(260px, 0.65fr);
    gap: 1.2rem;
    align-items: stretch;
    padding: 1.4rem;
    margin-bottom: 1.25rem;
    border: 1px solid var(--line);
    border-radius: 8px;
    background:
        linear-gradient(135deg, rgba(14, 124, 123, 0.10), rgba(255, 255, 255, 0.78) 46%, rgba(255, 107, 74, 0.10)),
        var(--panel);
    box-shadow: var(--shadow);
}

.hero::after {
    content: "";
    position: absolute;
    inset: auto 1.2rem 1.05rem auto;
    width: 240px;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(14, 124, 123, 0.55), rgba(255, 107, 74, 0.55));
}

.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.32rem 0.56rem;
    border-radius: 999px;
    background: rgba(14, 124, 123, 0.10);
    color: var(--teal);
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.hero h1 {
    margin: 0.55rem 0 0.55rem;
    max-width: 820px;
    color: var(--ink);
    font-size: 3.45rem;
    line-height: 0.98;
    letter-spacing: 0;
}

.hero p {
    max-width: 720px;
    margin: 0;
    color: var(--muted);
    font-size: 1.02rem;
    line-height: 1.6;
}

.flight-card {
    position: relative;
    min-height: 168px;
    padding: 1rem;
    border-radius: 8px;
    background: #173d40;
    color: white;
    border: 1px solid rgba(255, 255, 255, 0.18);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18);
}

.flight-card__label {
    color: rgba(255, 255, 255, 0.68);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.flight-card__score {
    margin-top: 0.25rem;
    font-size: 2.3rem;
    font-weight: 900;
    line-height: 1;
}

.flight-card__route {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-top: 1.4rem;
    color: rgba(255, 255, 255, 0.9);
    font-weight: 800;
}

.flight-card__route span:nth-child(2) {
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--teal-2), var(--gold), var(--coral));
}

.section-title {
    margin: 1.4rem 0 0.7rem;
}

.section-title h2 {
    margin: 0;
    color: var(--ink);
    font-size: 1.32rem;
    line-height: 1.2;
}

.section-title p {
    margin: 0.3rem 0 0;
    color: var(--muted);
}

.panel-kicker {
    margin: 0 0 0.7rem;
    color: var(--teal);
    font-size: 0.78rem;
    font-weight: 900;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

[data-testid="stMetric"] {
    padding: 0.88rem 0.95rem;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid var(--line);
    box-shadow: 0 12px 28px rgba(22, 92, 89, 0.08);
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-weight: 800;
}

[data-testid="stMetricValue"] {
    color: var(--ink);
    font-weight: 900;
}

.result-card {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    gap: 1rem;
    align-items: center;
    padding: 1rem;
    margin: 0.25rem 0 1rem;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
}

.result-card.good {
    border-left: 5px solid var(--teal-2);
}

.result-card.bad {
    border-left: 5px solid var(--danger);
}

.result-card__score {
    min-width: 145px;
    color: var(--ink);
    font-size: 2.45rem;
    line-height: 1;
    font-weight: 950;
}

.result-card__label {
    color: var(--muted);
    font-size: 0.84rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.result-card__prediction {
    margin-top: 0.25rem;
    color: var(--ink);
    font-size: 1.2rem;
    font-weight: 850;
}

.recommendation-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 0.75rem;
    margin: 0.35rem 0 1rem;
}

.recommendation-card {
    padding: 0.82rem 0.9rem;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--line);
    color: var(--ink);
    box-shadow: 0 10px 25px rgba(24, 86, 84, 0.06);
}

div.stButton > button,
div.stDownloadButton > button {
    border-radius: 8px;
    border: 0;
    min-height: 2.7rem;
    background: linear-gradient(135deg, var(--teal), var(--teal-2));
    color: white;
    font-weight: 850;
    box-shadow: 0 12px 24px rgba(14, 124, 123, 0.24);
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    border: 0;
    color: white;
    transform: translateY(-1px);
    box-shadow: 0 16px 30px rgba(14, 124, 123, 0.28);
}

[data-testid="stFileUploader"] {
    padding: 0.75rem;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.86);
    border: 1px dashed rgba(14, 124, 123, 0.35);
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--line);
    box-shadow: 0 10px 25px rgba(24, 86, 84, 0.05);
}

[data-testid="stAlert"] {
    border-radius: 8px;
}

div[data-baseweb="select"] > div,
input,
textarea {
    border-radius: 8px !important;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, var(--coral), var(--gold), var(--teal-2));
}

@media (max-width: 900px) {
    .hero {
        grid-template-columns: 1fr;
    }

    .hero h1 {
        font-size: 2.15rem;
    }

    .result-card {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def apply_theme() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_app_header() -> None:
    st.markdown(
        """
        <section class="hero">
            <div>
                <div class="eyebrow">Airline Satisfaction AI</div>
                <h1>Предсказание удовлетворенности пассажиров</h1>
                <p>
                    Быстрая оценка рейса по сервисам, задержкам и профилю пассажира.
                    Интерфейс показывает итоговый риск, причины снижения и понятные рекомендации.
                </p>
            </div>
            <div class="flight-card">
                <div class="flight-card__label">Live scoring</div>
                <div class="flight-card__score">0-98%</div>
                <div class="flight-card__route">
                    <strong>SVO</strong>
                    <span></span>
                    <strong>AQS</strong>
                </div>
                <p style="margin:1rem 0 0;color:rgba(255,255,255,.70);font-size:.9rem;line-height:1.45;">
                    Чем хуже сервисы и задержки, тем ниже итоговая вероятность satisfied.
                </p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_header() -> None:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand__mark">AQS</div>
            <div class="sidebar-brand__title">Airline Quality Score</div>
            <div class="sidebar-brand__caption">Настрой порог и выбери режим работы приложения.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, caption: str | None = None) -> None:
    caption_html = f"<p>{escape(caption)}</p>" if caption else ""
    st.markdown(
        f"""
        <div class="section-title">
            <h2>{escape(title)}</h2>
            {caption_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel_kicker(text: str) -> None:
    st.markdown(f'<div class="panel-kicker">{escape(text)}</div>', unsafe_allow_html=True)


def render_result_panel(probability: float, prediction: str, threshold: float) -> None:
    status_class = "good" if probability >= threshold else "bad"
    st.markdown(
        f"""
        <div class="result-card {status_class}">
            <div class="result-card__score">{probability:.1%}</div>
            <div>
                <div class="result-card__label">Итоговая оценка</div>
                <div class="result-card__prediction">{escape(readable_value(prediction))}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_cards(items: list[str]) -> None:
    cards = "\n".join(
        f'<div class="recommendation-card">{escape(str(item))}</div>' for item in items
    )
    st.markdown(f'<div class="recommendation-grid">{cards}</div>', unsafe_allow_html=True)


st.set_page_config(
    page_title="Airline Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()


@st.cache_resource
def cached_bundle(variant: str):
    return load_model_bundle(model_dir=MODELS_DIR, variant=variant)


def main() -> None:
    render_app_header()
    render_sidebar_header()

    variants = available_variants(MODELS_DIR)
    if not variants:
        st.error(
            "Модель не найдена. Сначала запустите обучение или положите pkl-файлы в models/."
        )
        st.stop()

    variant = "best" if "best" in variants else variants[0]
    with st.sidebar:
        threshold = st.slider(
            "Порог satisfied",
            0.05,
            0.95,
            DEFAULT_SATISFACTION_THRESHOLD,
            0.05,
        )
        page = st.radio(
            "Раздел",
            ["Один пассажир", "CSV загрузка"],
        )
        st.caption(f"Активная модель: {variant}")
    bundle = cached_bundle(variant)

    if page == "Один пассажир":
        render_single_passenger_page(bundle=bundle, threshold=threshold)
    else:
        render_batch_page(bundle=bundle, threshold=threshold)


def render_single_passenger_page(bundle, threshold: float) -> None:
    section_title(
        "Оценка одного пассажира",
        "Заполни профиль, параметры рейса и оценки сервисов. Результат пересчитывается по текущим правилам.",
    )
    left, right = st.columns([0.9, 1.1], gap="large")

    with left:
        panel_kicker("Профиль и рейс")
        gender = st.selectbox(
            "Пол",
            ["Male", "Female"],
            format_func=readable_value,
        )
        customer_type = st.selectbox(
            "Тип клиента",
            ["Loyal Customer", "disloyal Customer"],
            format_func=readable_value,
        )
        travel_type = st.selectbox(
            "Тип поездки",
            ["Business travel", "Personal Travel"],
            format_func=readable_value,
        )
        passenger_class = st.selectbox(
            "Класс",
            ["Business", "Eco", "Eco Plus"],
            format_func=readable_value,
        )
        age = st.number_input("Возраст", min_value=0, max_value=100, value=35)
        flight_distance = st.number_input("Дистанция полета", min_value=0, value=1000)
        departure_delay = st.number_input(
            "Задержка вылета, мин",
            min_value=0,
            value=0,
        )
        arrival_delay = st.number_input(
            "Задержка прилета, мин",
            min_value=0,
            value=0,
        )

    with right:
        panel_kicker("Оценки сервиса")
        service_scores = {}
        service_input_columns = st.columns(2)
        for index, column in enumerate(SERVICE_COLUMNS):
            with service_input_columns[index % 2]:
                service_scores[column] = st.slider(service_label(column), 0, 5, 3)

    passenger = {
        "Gender": gender,
        "Customer Type": customer_type,
        "Age": age,
        "Type of Travel": travel_type,
        "Class": passenger_class,
        "Flight Distance": flight_distance,
        "Departure Delay in Minutes": departure_delay,
        "Arrival Delay in Minutes": arrival_delay,
        **service_scores,
    }

    if st.button("Рассчитать", type="primary", use_container_width=True):
        result = predict_dataframe(
            pd.DataFrame([passenger]),
            bundle=bundle,
            threshold=threshold,
            include_source=False,
        ).iloc[0]

        probability = float(result["satisfaction_probability"]) / 100
        model_probability = float(
            result.get("model_probability", result["satisfaction_probability"])
        ) / 100
        service_probability = float(
            result.get("service_probability", result["satisfaction_probability"])
        ) / 100
        prediction = result["prediction"]

        section_title("Результат")
        render_result_panel(probability, prediction, threshold)
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Итоговая оценка", f"{probability:.1%}")
        col_b.metric("Оценка до штрафов", f"{model_probability:.1%}")
        col_c.metric("Сервисы", f"{service_probability:.1%}")
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(
            "Итоговая оценка = монотонная оценка сервисов с учетом данных рейса "
            "и бизнес-штрафами за критично плохие параметры."
        )

        if result.get("risk_notes"):
            st.info(readable_risk_notes(result["risk_notes"]))

        section_title("Рекомендации")
        render_recommendation_cards(passenger_recommendations(passenger, probability=probability))


def render_batch_page(bundle, threshold: float) -> None:
    section_title(
        "CSV загрузка пассажиров",
        "Загрузи таблицу или включи пример из data/samples, чтобы получить сводку, причины риска и готовый CSV.",
    )

    uploaded_file = st.file_uploader(
        "Загрузите CSV с пассажирами",
        type=["csv"],
    )
    use_sample = st.checkbox(
        "Использовать пример из data/samples",
        value=uploaded_file is None and DEFAULT_SAMPLE_CSV.exists(),
    )

    with st.expander("Требуемые колонки"):
        st.write(", ".join(REQUIRED_INPUT_COLUMNS))

    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif use_sample and DEFAULT_SAMPLE_CSV.exists():
        df = pd.read_csv(DEFAULT_SAMPLE_CSV)

    if df is None:
        return

    try:
        validate_required_columns(df)
        result = predict_dataframe(df, bundle=bundle, threshold=threshold)
    except Exception as exc:
        st.error(str(exc))
        return

    show_batch_summary(result)
    show_failure_statistics(result)
    show_optional_actual_metrics(result)

    readable_result = make_readable_results(result)
    section_title("Читаемый результат")
    show_dataframe_preview(readable_result)

    readable_csv = readable_result.to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        "Скачать читаемый результат",
        data=readable_csv,
        file_name="satisfaction_predictions_readable.csv",
        mime="text/csv",
    )

    with st.expander("Полная таблица"):
        full_result = hide_internal_score_columns(result)
        show_dataframe_preview(full_result)
        full_csv = full_result.to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            "Скачать полный результат",
            data=full_csv,
            file_name="satisfaction_predictions_full.csv",
            mime="text/csv",
        )


def show_batch_summary(result: pd.DataFrame) -> None:
    satisfied_share = result["prediction_binary"].mean() * 100
    avg_probability = result["satisfaction_probability"].mean()
    avg_before_rules = result["model_probability"].mean()
    avg_services = result["service_probability"].mean()

    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    col_a.metric("Пассажиров", len(result))
    col_b.metric("Доля satisfied", f"{satisfied_share:.2f}%")
    col_c.metric("Средняя итоговая", f"{avg_probability:.2f}%")
    col_d.metric("Средняя до штрафов", f"{avg_before_rules:.2f}%")
    col_e.metric("Средняя сервисы", f"{avg_services:.2f}%")

    if "Class" in result.columns:
        class_summary = (
            result.groupby("Class")
            .agg(
                passengers=("prediction_binary", "size"),
                satisfied_share=("prediction_binary", "mean"),
                avg_probability=("satisfaction_probability", "mean"),
            )
            .reset_index()
        )
        class_summary["satisfied_share"] = class_summary["satisfied_share"] * 100
        class_summary["Class"] = class_summary["Class"].map(readable_value)
        class_summary = class_summary.rename(
            columns={
                "Class": "Класс",
                "passengers": "Пассажиров",
                "satisfied_share": "Доля satisfied, %",
                "avg_probability": "Средняя итоговая, %",
            }
        )
        section_title("Сводка по классам")
        chart_summary = class_summary.set_index("Класс")[
            ["Доля satisfied, %", "Средняя итоговая, %"]
        ]
        st.bar_chart(chart_summary)
        st.dataframe(class_summary.round(2), use_container_width=True)


def show_dataframe_preview(df: pd.DataFrame, limit: int = 500) -> None:
    if len(df) > limit:
        st.caption(f"Показаны первые {limit} строк из {len(df)}. Полный результат доступен в CSV.")
        st.dataframe(df.head(limit), use_container_width=True)
        return

    st.dataframe(df, use_container_width=True)


def show_failure_statistics(result: pd.DataFrame) -> None:
    section_title("Основные провальные параметры")

    service_frame = result.reindex(columns=SERVICE_COLUMNS).apply(
        pd.to_numeric,
        errors="coerce",
    )
    low_service_mask = service_frame <= 2
    low_service_passengers = int(low_service_mask.any(axis=1).sum())

    departure_delay = pd.to_numeric(
        result.get("Departure Delay in Minutes", 0),
        errors="coerce",
    ).fillna(0)
    arrival_delay = pd.to_numeric(
        result.get("Arrival Delay in Minutes", 0),
        errors="coerce",
    ).fillna(0)
    total_delay = departure_delay + arrival_delay

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("С плохим сервисом", low_service_passengers)
    col_b.metric("Задержка > 60 мин", int((total_delay > 60).sum()))
    col_c.metric("Задержка > 120 мин", int((total_delay > 120).sum()))
    col_d.metric(
        "Средняя задержка",
        f"{total_delay.mean():.1f} мин" if len(total_delay) else "0 мин",
    )

    service_stats = []
    for column in SERVICE_COLUMNS:
        scores = service_frame[column]
        low_count = int((scores <= 2).sum())
        service_stats.append(
            {
                "Параметр": service_label(column),
                "Средняя оценка": scores.mean(),
                "Оценок 0-2": low_count,
                "Доля проблем, %": (low_count / len(result) * 100) if len(result) else 0,
            }
        )

    service_table = (
        pd.DataFrame(service_stats)
        .sort_values(["Оценок 0-2", "Средняя оценка"], ascending=[False, True])
        .head(7)
        .round(2)
    )
    st.write("Худшие сервисы по загруженному файлу")
    st.dataframe(service_table, use_container_width=True, hide_index=True)

    segment_columns = [column for column in ["Class", "Type of Travel"] if column in result.columns]
    if segment_columns:
        segment_table = (
            result.groupby(segment_columns)
            .agg(
                passengers=("prediction_binary", "size"),
                satisfied_share=("prediction_binary", "mean"),
                avg_probability=("satisfaction_probability", "mean"),
            )
            .reset_index()
            .sort_values(["avg_probability", "passengers"], ascending=[True, False])
            .head(8)
        )
        segment_table["satisfied_share"] = segment_table["satisfied_share"] * 100
        if "Class" in segment_table.columns:
            segment_table["Class"] = segment_table["Class"].map(readable_value)
        if "Type of Travel" in segment_table.columns:
            segment_table["Type of Travel"] = segment_table["Type of Travel"].map(readable_value)
        segment_table = segment_table.rename(
            columns={
                "Class": "Класс",
                "Type of Travel": "Тип поездки",
                "passengers": "Пассажиров",
                "satisfied_share": "Доля satisfied, %",
                "avg_probability": "Средняя итоговая, %",
            }
        )
        st.write("Сегменты с самой низкой оценкой")
        st.dataframe(segment_table.round(2), use_container_width=True, hide_index=True)

    reason_table = frequent_risk_reasons(result)
    if not reason_table.empty:
        st.write("Частые причины снижения оценки")
        st.dataframe(reason_table, use_container_width=True, hide_index=True)


def show_optional_actual_metrics(result: pd.DataFrame) -> None:
    if TARGET_COLUMN not in result.columns:
        return

    actual = result[TARGET_COLUMN].astype(str).str.strip().str.lower()
    predicted = result["prediction"].astype(str).str.strip().str.lower()
    accuracy = (actual == predicted).mean() * 100

    section_title("Сравнение с фактической satisfaction")
    col_a, col_b = st.columns(2)
    col_a.metric("Accuracy по загруженному CSV", f"{accuracy:.2f}%")
    col_b.metric("Строк с фактической меткой", len(result))


def frequent_risk_reasons(result: pd.DataFrame) -> pd.DataFrame:
    if "risk_notes" not in result.columns:
        return pd.DataFrame()

    counts: dict[str, int] = {}
    for value in result["risk_notes"].dropna().astype(str):
        for note in value.split("; "):
            note = readable_risk_notes(note)
            if not note or note == "Сильных штрафов по правилам сервиса нет":
                continue
            counts[note] = counts.get(note, 0) + 1

    if not counts:
        return pd.DataFrame()

    table = pd.DataFrame(
        [{"Причина": reason, "Случаев": count} for reason, count in counts.items()]
    )
    return table.sort_values("Случаев", ascending=False).head(7)


def readable_value(value: object) -> str:
    return DISPLAY_LABELS.get(str(value), str(value))


def service_label(column: str) -> str:
    return SERVICE_LABELS.get(column, column)


def readable_risk_notes(value: object) -> str:
    text = str(value or "").strip()
    for column in SERVICE_COLUMNS:
        text = text.replace(column, service_label(column))
    return text


if __name__ == "__main__":
    main()
