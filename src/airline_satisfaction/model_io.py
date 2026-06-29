from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from .config import MODEL_ARTIFACTS, MODELS_DIR


@dataclass
class ModelBundle:
    model: Any
    scaler: Any
    label_encoders: dict[str, Any]
    feature_cols: list[str]
    variant: str = "best"
    model_dir: Path = MODELS_DIR
    metrics: dict[str, Any] | None = None


def available_variants(model_dir: Path = MODELS_DIR) -> list[str]:
    variants: list[str] = []
    for variant, artifacts in MODEL_ARTIFACTS.items():
        if "bundle" in artifacts:
            if (model_dir / artifacts["bundle"]).exists():
                variants.append(variant)
            continue

        required_files = [
            model_dir / artifacts["model"],
            model_dir / artifacts["scaler"],
            model_dir / artifacts["label_encoders"],
            model_dir / artifacts["feature_cols"],
        ]
        if all(path.exists() for path in required_files):
            variants.append(variant)

    return variants


def load_model_bundle(
    model_dir: str | Path = MODELS_DIR,
    variant: str = "best",
) -> ModelBundle:
    model_dir = Path(model_dir)
    if variant not in MODEL_ARTIFACTS:
        known = ", ".join(MODEL_ARTIFACTS)
        raise ValueError(f"Unknown model variant '{variant}'. Known variants: {known}")

    artifacts = MODEL_ARTIFACTS[variant]

    if "bundle" in artifacts:
        data = joblib.load(model_dir / artifacts["bundle"])
        return ModelBundle(
            model=data["model"],
            scaler=data.get("scaler"),
            label_encoders=data.get("label_encoders", {}),
            feature_cols=list(data.get("feature_cols", [])),
            variant=variant,
            model_dir=model_dir,
            metrics={
                "accuracy": data.get("accuracy"),
                "roc_auc": data.get("roc_auc"),
            },
        )

    return ModelBundle(
        model=joblib.load(model_dir / artifacts["model"]),
        scaler=joblib.load(model_dir / artifacts["scaler"]),
        label_encoders=joblib.load(model_dir / artifacts["label_encoders"]),
        feature_cols=list(joblib.load(model_dir / artifacts["feature_cols"])),
        variant=variant,
        model_dir=model_dir,
    )


def save_model_bundle(bundle: ModelBundle, model_dir: str | Path = MODELS_DIR) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    if bundle.variant not in MODEL_ARTIFACTS:
        raise ValueError(f"Unknown model variant '{bundle.variant}'")

    artifacts = MODEL_ARTIFACTS[bundle.variant]
    if "bundle" in artifacts:
        joblib.dump(
            {
                "model": bundle.model,
                "scaler": bundle.scaler,
                "label_encoders": bundle.label_encoders,
                "feature_cols": bundle.feature_cols,
                "metrics": bundle.metrics or {},
            },
            model_dir / artifacts["bundle"],
        )
        return

    joblib.dump(bundle.model, model_dir / artifacts["model"])
    joblib.dump(bundle.scaler, model_dir / artifacts["scaler"])
    joblib.dump(bundle.label_encoders, model_dir / artifacts["label_encoders"])
    joblib.dump(bundle.feature_cols, model_dir / artifacts["feature_cols"])
