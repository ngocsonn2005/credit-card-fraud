"""Contract tests for serialized inference artifacts and sample transactions."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_FILE,
    FEATURE_COLS,
    MODEL_METADATA_FILE,
    PREPROCESSOR_FILE,
    SAMPLE_DATA_FILE,
    TARGET_COL,
)
from src.models import build_fraud_pipeline
from src.preprocessor import FraudDataPreprocessor, prepare_train_test_split
from tests.test_pipeline_and_leakage import _make_small_imbalanced_df


def test_serialized_inference_roundtrip(tmp_path: Path):
    df = _make_small_imbalanced_df(n_normal=220, n_fraud=18)
    X_train, X_test, y_train, _, prep = prepare_train_test_split(df, test_size=0.2, random_state=42)

    prep_path = tmp_path / "preprocessor.joblib"
    model_path = tmp_path / "best_model.joblib"
    prep.save(prep_path)

    pipe = build_fraud_pipeline(resampler_name="smote", classifier_name="random_forest", sampling_strategy=0.25)
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, model_path)

    loaded_prep = FraudDataPreprocessor.load(prep_path)
    loaded_model = joblib.load(model_path)

    raw_sample = df.drop(columns=[TARGET_COL]).head(5)
    scaled_sample = loaded_prep.transform(raw_sample)
    probs = loaded_model.predict_proba(scaled_sample)[:, 1]
    assert probs.shape == (5,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_production_artifacts_if_present():
    if not (BEST_MODEL_FILE.exists() and PREPROCESSOR_FILE.exists() and SAMPLE_DATA_FILE.exists()):
        return

    sample_df = pd.read_csv(SAMPLE_DATA_FILE)
    for col in FEATURE_COLS:
        assert col in sample_df.columns

    prep = FraudDataPreprocessor.load(PREPROCESSOR_FILE)
    model = joblib.load(BEST_MODEL_FILE)
    X_sample = sample_df[FEATURE_COLS]
    X_scaled = prep.transform(X_sample)
    probs = model.predict_proba(X_scaled)[:, 1]

    assert len(probs) == len(sample_df)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    if MODEL_METADATA_FILE.exists():
        meta = json.loads(MODEL_METADATA_FILE.read_text(encoding="utf-8"))
        assert 0.05 <= float(meta["recommended_threshold"]) <= 0.95
