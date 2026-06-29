from __future__ import annotations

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
from airline_satisfaction.schema import REQUIRED_INPUT_COLUMNS


st.set_page_config(page_title="Batch Satisfaction Analysis", page_icon="📊", layout="wide")
st.title("Массовый анализ пассажиров")


@st.cache_resource
def cached_bundle(variant: str):
    return load_model_bundle(model_dir=MODELS_DIR, variant=variant)


variants = available_variants(MODELS_DIR)
if not variants:
    st.error("Модель не найдена. Сначала запустите обучение или положите pkl-файлы в models/.")
    st.stop()

variant = "best" if "best" in variants else variants[0]
threshold = st.sidebar.slider(
    "Порог satisfied",
    0.05,
    0.95,
    DEFAULT_SATISFACTION_THRESHOLD,
    0.05,
)
bundle = cached_bundle(variant)

uploaded_file = st.file_uploader("CSV с пассажирами", type=["csv"])
use_sample = st.checkbox("Использовать пример из data/samples", value=uploaded_file is None)

df = None
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif use_sample and DEFAULT_SAMPLE_CSV.exists():
    df = pd.read_csv(DEFAULT_SAMPLE_CSV)

with st.expander("Требуемые колонки"):
    st.write(", ".join(REQUIRED_INPUT_COLUMNS))

if df is not None:
    try:
        validate_required_columns(df)
        result = predict_dataframe(df, bundle=bundle, threshold=threshold)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    satisfied_share = (result["prediction_binary"].mean() * 100).round(2)
    avg_probability = result["satisfaction_probability"].mean().round(2)
    if "model_probability" not in result.columns:
        result["model_probability"] = result["satisfaction_probability"]
    if "service_probability" not in result.columns:
        result["service_probability"] = result["satisfaction_probability"]
    avg_model_probability = result["model_probability"].mean().round(2)
    avg_service_probability = result["service_probability"].mean().round(2)

    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    col_a.metric("Пассажиров", len(result))
    col_b.metric("Доля satisfied", f"{satisfied_share}%")
    col_c.metric("Средняя итоговая оценка", f"{avg_probability}%")
    col_d.metric("Средняя до штрафов", f"{avg_model_probability}%")
    col_e.metric("Средняя сервисы", f"{avg_service_probability}%")

    visible_result = result.drop(
        columns=[
            "raw_model_probability",
            "stabilized_model_probability",
            "context_model_probability",
        ],
        errors="ignore",
    )
    if len(visible_result) > 500:
        st.caption(
            f"Показаны первые 500 строк из {len(visible_result)}. Полный результат доступен в CSV."
        )
        st.dataframe(visible_result.head(500), use_container_width=True)
    else:
        st.dataframe(visible_result, use_container_width=True)

    csv = visible_result.to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        "Скачать результат",
        data=csv,
        file_name="satisfaction_predictions.csv",
        mime="text/csv",
    )
