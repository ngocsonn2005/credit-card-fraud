"""Unit and integration tests for data preparation, zero-leakage pipelines, and evaluation."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.config import BENCHMARK_RESAMPLERS, FEATURE_COLS, PCA_COLS, RESAMPLER_DISPLAY_NAMES, TARGET_COL
from src.data_loader import generate_mock_dataset, stratified_subsample
from src.diagnostics import (
    plot_correlation_comparison,
    plot_dimensionality_reduction,
    plot_feature_boxplots,
    plot_learning_curves,
)
from src.evaluate import (
    compute_feature_importance_comparison,
    evaluate_predictions,
    get_resampling_counts,
    run_statistical_significance_tests,
)
from src.models import build_fraud_pipeline
from src.preprocessor import FraudDataPreprocessor, prepare_train_test_split


def _make_small_imbalanced_df(n_normal: int = 300, n_fraud: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    n_total = n_normal + n_fraud
    data = {col: rng.normal(0.0, 1.0, size=n_total) for col in PCA_COLS}
    data["Time"] = np.linspace(0, 86400, n_total)
    data["Amount"] = rng.exponential(50.0, size=n_total)
    df = pd.DataFrame(data)[FEATURE_COLS]
    y = np.array([0] * n_normal + [1] * n_fraud, dtype=int)
    df[TARGET_COL] = y
    # Shift fraud signal in V14/V12 so classifiers learn cleanly
    df.loc[df[TARGET_COL] == 1, "V14"] -= 4.5
    df.loc[df[TARGET_COL] == 1, "V12"] -= 3.5
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def test_stratified_subsample_preserves_ratio(tmp_path: Path):
    mock_csv = generate_mock_dataset(output_path=tmp_path / "mock.csv", n_samples=2000, fraud_ratio=0.01)
    df_full = pd.read_csv(mock_csv)
    sub = stratified_subsample(df_full, n_samples=1000, random_state=42)
    assert len(sub) == 1000
    assert abs(sub[TARGET_COL].mean() - df_full[TARGET_COL].mean()) < 0.005


def test_preprocessor_zero_leakage():
    df = _make_small_imbalanced_df(n_normal=200, n_fraud=15)
    X_train_1, X_test_1, y_train, y_test, prep = prepare_train_test_split(df, test_size=0.2, random_state=42)

    center_before = prep.amount_scaler.center_.copy()
    scale_before = prep.amount_scaler.scale_.copy()

    # Inject extreme outlier in test features and transform; scaler parameters must not change
    X_raw_extreme = df.drop(columns=[TARGET_COL]).iloc[:10].copy()
    X_raw_extreme.iloc[0, X_raw_extreme.columns.get_loc("Amount")] = 9_999_999.0
    _ = prep.transform(X_raw_extreme)

    assert np.allclose(prep.amount_scaler.center_, center_before)
    assert np.allclose(prep.amount_scaler.scale_, scale_before)
    assert list(X_train_1.columns) == ["scaled_Time"] + PCA_COLS + ["scaled_Amount"]
    assert len(X_train_1) + len(X_test_1) == len(df)
    assert len(y_train) == len(X_train_1)
    assert len(y_test) == len(X_test_1)


@pytest.mark.parametrize("resampler_name", BENCHMARK_RESAMPLERS + ["class_weight_balanced", "nearmiss"])
def test_all_registered_resamplers_fit_and_predict(resampler_name: str):
    df = _make_small_imbalanced_df(n_normal=250, n_fraud=20)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test = X.iloc[:216], X.iloc[216:]
    y_train = y.iloc[:216]

    pipe = build_fraud_pipeline(
        resampler_name=resampler_name,
        classifier_name="random_forest",
        sampling_strategy=0.25,
        preprocessor=FraudDataPreprocessor(),
        classifier_params={"n_estimators": 20, "max_depth": 6},
        random_state=42,
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]

    # Pipeline must output exact test length without resampling test rows
    assert len(preds) == len(X_test)
    assert len(probs) == len(X_test)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_resampling_counts_and_metrics_invariants():
    df = _make_small_imbalanced_df(n_normal=200, n_fraud=20)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    counts = get_resampling_counts("smote_tomek", X, y, sampling_strategy=0.25)

    assert counts["train_normal_before"] == 200
    assert counts["train_fraud_before"] == 20
    assert counts["train_fraud_after"] > 20
    assert counts["synthetic_frauds_added"] >= 0

    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 0, 1, 0])
    y_prob = np.array([0.1, 0.7, 0.2, 0.3, 0.9, 0.4])
    amounts = np.array([10.0, 20.0, 30.0, 40.0, 100.0, 250.0])

    metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        save_plots=False,
        amounts=amounts,
        fp_admin_cost=10.0,
    )
    assert metrics["true_positives"] + metrics["false_negatives"] == 2
    assert metrics["true_negatives"] + metrics["false_positives"] == 4
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["total_financial_cost"] == pytest.approx(
        metrics["fraud_amount_missed"] + metrics["fp_verification_cost"], abs=1e-2
    )


def test_statistical_significance_and_feature_importance(tmp_path: Path):
    fold_scores_map = {
        "Baseline (None)": {
            "recall": [0.70, 0.72, 0.68, 0.71, 0.69],
            "f1_score": [0.78, 0.80, 0.77, 0.79, 0.78],
            "pr_auc": [0.80, 0.81, 0.79, 0.80, 0.80],
        },
        "SMOTE": {
            "recall": [0.88, 0.89, 0.86, 0.90, 0.87],
            "f1_score": [0.89, 0.90, 0.87, 0.89, 0.88],
            "pr_auc": [0.85, 0.86, 0.84, 0.85, 0.85],
        },
    }
    stat_df = run_statistical_significance_tests(
        fold_scores_map=fold_scores_map,
        output_csv=tmp_path / "stat.csv",
    )
    assert len(stat_df) == 3
    assert set(stat_df["metric"]) == {"recall", "f1_score", "pr_auc"}
    assert all(stat_df["mean_diff"] > 0)

    df = _make_small_imbalanced_df(n_normal=220, n_fraud=18)
    X_train, _, y_train, _, _ = prepare_train_test_split(df, test_size=0.2, random_state=42)
    fi_df = compute_feature_importance_comparison(
        X_train=X_train,
        y_train=y_train,
        resamplers=["none", "rus", "smote"],
        sampling_strategy=0.25,
        output_csv=tmp_path / "fi.csv",
        output_fig=tmp_path / "fi.png",
    )
    assert not fi_df.empty
    assert (tmp_path / "fi.csv").exists()
    assert (tmp_path / "fi.png").exists()


def test_nearmiss_config_and_resampling_counts():
    assert "nearmiss" in RESAMPLER_DISPLAY_NAMES
    assert RESAMPLER_DISPLAY_NAMES["nearmiss"] == "NearMiss (v1)"
    assert "nearmiss" not in BENCHMARK_RESAMPLERS

    df = _make_small_imbalanced_df(n_normal=200, n_fraud=15)
    X_train, _, y_train, _, _ = prepare_train_test_split(df, test_size=0.2, random_state=42)
    counts = get_resampling_counts("nearmiss", X_train, y_train, sampling_strategy=0.25)
    assert counts["train_fraud_after"] == counts["train_fraud_before"]
    assert counts["majority_removed"] > 0


def test_diagnostics_plots_leakage_free(tmp_path: Path):
    df = _make_small_imbalanced_df(n_normal=220, n_fraud=20)
    X_train, _, y_train, _, _ = prepare_train_test_split(df, test_size=0.2, random_state=42)

    corr_fig = plot_correlation_comparison(
        X_train_scaled=X_train,
        y_train=y_train,
        resampler_name="smote",
        sampling_strategy=0.5,
        output_fig=tmp_path / "corr.png",
    )
    assert corr_fig.exists() and corr_fig.stat().st_size > 0

    box_fig = plot_feature_boxplots(
        X_train_scaled=X_train,
        y_train=y_train,
        features=("V14", "V12", "V10"),
        output_fig=tmp_path / "box.png",
    )
    assert box_fig.exists() and box_fig.stat().st_size > 0

    fraud_idx = y_train[y_train == 1].index[:2].tolist()
    dr_fig = plot_dimensionality_reduction(
        X_train_scaled=X_train,
        y_train=y_train,
        sampling_strategy=0.5,
        output_fig=tmp_path / "dr.png",
        fn_indices=fraud_idx,
    )
    assert dr_fig.exists() and dr_fig.stat().st_size > 0

    X_full = df.drop(columns=[TARGET_COL])
    y_full = df[TARGET_COL].astype(int)
    lc_fig = plot_learning_curves(
        X_full=X_full,
        y_full=y_full,
        resamplers=("none", "rus", "smote", "smote_tomek"),
        sampling_strategy=0.5,
        output_fig=tmp_path / "lc.png",
        cv_splits=3,
        train_sizes=[0.5, 0.75, 1.0],
        classifier_params={"n_estimators": 10, "max_depth": 5},
    )
    assert lc_fig.exists() and lc_fig.stat().st_size > 0
