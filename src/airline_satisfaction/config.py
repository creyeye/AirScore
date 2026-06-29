from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
TEXT_REPORTS_DIR = REPORTS_DIR / "text"

DEFAULT_TRAIN_CSV = RAW_DATA_DIR / "train.csv"
DEFAULT_TEST_CSV = RAW_DATA_DIR / "test.csv"
DEFAULT_SAMPLE_CSV = SAMPLES_DIR / "generated_100_passengers.csv"

DEFAULT_SATISFACTION_THRESHOLD = 0.70

MODEL_ARTIFACTS = {
    "best": {
        "model": "best_model.pkl",
        "scaler": "scaler_predict.pkl",
        "label_encoders": "label_encoders.pkl",
        "feature_cols": "feature_cols.pkl",
    },
    "balanced": {
        "model": "balanced_model.pkl",
        "scaler": "balanced_scaler.pkl",
        "label_encoders": "balanced_label_encoders.pkl",
        "feature_cols": "balanced_feature_cols.pkl",
    },
    "forced_balanced": {
        "model": "forced_balanced_model.pkl",
        "scaler": "forced_balanced_scaler.pkl",
        "label_encoders": "forced_balanced_label_encoders.pkl",
        "feature_cols": "forced_balanced_feature_cols.pkl",
    },
    "system": {
        "bundle": "model.pkl",
    },
}


def ensure_project_dirs() -> None:
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAMPLES_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        TEXT_REPORTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
