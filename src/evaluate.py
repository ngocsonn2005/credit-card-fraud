"""Evaluation module focused on imbalanced classification:
- Repeated Stratified K-Fold CV with in-fold scaling & resampling
- Leak-free Nested Threshold Tuning & Threshold Moving baseline
- Hybrid cleaning diagnostics (SMOTE-Tomek with sampling_strategy='all', SMOTE-ENN)
- Sampling Ratio Study & k_neighbors Sensitivity Study
- Prior Shift / Calibration & Cost-Sensitive (Amount) Evaluation
- Error Analysis of consistently missed Fraud cases (False Negatives)
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import joblib
import matplotlib
if matplotlib.get_backend().lower() not in ("agg", "module://matplotlib_inline.backend_inline"):
    matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors

from src.config import (
    AMOUNT_COL,
    BENCHMARK_CLASSIFIERS,
    BENCHMARK_RESAMPLERS,
    BEST_MODEL_FILE,
    CV_N_REPEATS,
    CV_N_SPLITS,
    DEFAULT_SAMPLING_STRATEGY,
    FEATURE_IMPORTANCE_FILE,
    FIGURES_DIR,
    FN_ERROR_ANALYSIS_FILE,
    FP_ADMIN_COST,
    INNER_CV_SPLITS,
    K_NEIGHBORS_STUDY_FILE,
    K_NEIGHBORS_VALUES,
    METRICS_DIR,
    METRICS_SUMMARY_FILE,
    MODEL_METADATA_FILE,
    PREPROCESSOR_FILE,
    RANDOM_STATE,
    RATIO_STUDY_FILE,
    RESAMPLER_DISPLAY_NAMES,
    SAMPLING_RATIOS,
    STAT_TEST_FILE,
    TARGET_COL,
    THRESHOLD_STUDY_FILE,
)
from src.models import RESAMPLER_REGISTRY, build_fraud_pipeline
from src.preprocessor import FraudDataPreprocessor, prepare_train_test_split

logger = logging.getLogger(__name__)

# Configure clean plot styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

NO_DATA_RESAMPLE_KEYS = ("none", "baseline", "class_weight_balanced", "balanced_rf", "threshold_moving")


def _safe_filename(label: str) -> str:
    return (
        label.lower()
        .replace(" ", "_")
        .replace("+", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace(":", "_")
        .replace("=", "_")
        .replace(".", "_")
    )


def format_sampling_strategy_label(sampling_strategy: Optional[Union[float, str]]) -> str:
    """Format sampling_strategy into a human-readable ratio string."""
    if sampling_strategy is None or sampling_strategy == "auto" or sampling_strategy == 1.0:
        return "1:1 (auto)"
    if isinstance(sampling_strategy, float):
        inv = int(round(1.0 / sampling_strategy)) if sampling_strategy > 0 else 0
        return f"{sampling_strategy:.2f} (~1:{inv})"
    return str(sampling_strategy)


def _summarize_resampling_counts(
    r_key: str,
    y_before: Union[pd.Series, np.ndarray],
    y_after: Union[pd.Series, np.ndarray],
    n_fraud_pre_clean: Optional[int] = None,
) -> Dict[str, Any]:
    """Build standardized class-count summary before and after resampling."""
    y_b = np.asarray(y_before, dtype=int)
    y_a = np.asarray(y_after, dtype=int)
    n_normal_before = int((y_b == 0).sum())
    n_fraud_before = int((y_b == 1).sum())
    n_normal_after = int((y_a == 0).sum())
    n_fraud_after = int((y_a == 1).sum())

    if r_key in NO_DATA_RESAMPLE_KEYS:
        ratio_after = (
            "1 : 1 (per-tree)"
            if r_key == "balanced_rf"
            else f"1 : {int(round(n_normal_before / max(n_fraud_before, 1)))}"
        )
        return {
            "train_normal_before": n_normal_before,
            "train_fraud_before": n_fraud_before,
            "train_normal_after": n_normal_before,
            "train_fraud_after": n_fraud_before,
            "synthetic_frauds_added": 0,
            "majority_removed": 0,
            "minority_removed": 0,
            "tomek_links_removed": 0,
            "enn_cleaned_total": 0,
            "imbalance_ratio_after": ratio_after,
        }

    pre_clean = n_fraud_before if n_fraud_pre_clean is None else int(n_fraud_pre_clean)
    synthetic_added = max(0, n_fraud_after - n_fraud_before)
    majority_removed = max(0, n_normal_before - n_normal_after)
    minority_removed = max(0, pre_clean - n_fraud_after) if r_key in ("smote_tomek", "smote_enn") else 0
    cleaned_total = majority_removed + minority_removed
    tomek_removed = cleaned_total if r_key == "smote_tomek" else 0
    enn_cleaned = cleaned_total if r_key == "smote_enn" else 0
    ratio_after = n_normal_after / max(n_fraud_after, 1)

    return {
        "train_normal_before": n_normal_before,
        "train_fraud_before": n_fraud_before,
        "train_normal_after": n_normal_after,
        "train_fraud_after": n_fraud_after,
        "synthetic_frauds_added": synthetic_added,
        "majority_removed": majority_removed,
        "minority_removed": minority_removed,
        "tomek_links_removed": tomek_removed,
        "enn_cleaned_total": enn_cleaned,
        "imbalance_ratio_after": f"1 : {ratio_after:.1f}",
    }


def _fit_resample_with_probe(
    resampler,
    r_key: str,
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
) -> Tuple[Any, np.ndarray, Optional[int]]:
    """Run fit_resample once, capturing pre-clean minority count for hybrid cleaners."""
    if r_key in ("smote_tomek", "smote_enn"):
        resampler._validate_estimator()
        X_smote, y_smote = resampler.smote_.fit_resample(X_train, y_train)
        n_fraud_pre_clean = int((np.asarray(y_smote, dtype=int) == 1).sum())
        cleaner = resampler.tomek_ if r_key == "smote_tomek" else resampler.enn_
        X_res, y_res = cleaner.fit_resample(X_smote, y_smote)
        return X_res, np.asarray(y_res, dtype=int), n_fraud_pre_clean

    X_res, y_res = resampler.fit_resample(X_train, y_train)
    return X_res, np.asarray(y_res, dtype=int), None


def get_resampling_counts(
    resampler_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    random_state: int = RANDOM_STATE,
    resampler_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return class counts before and after applying an imbalanced-learn resampler on Train.

    For hybrid methods (SMOTE-Tomek, SMOTE-ENN), counts samples cleaned from BOTH
    majority and minority classes in a single SMOTE + cleaner pass.
    """
    r_key = resampler_name.lower()
    if r_key in NO_DATA_RESAMPLE_KEYS:
        return _summarize_resampling_counts(r_key, y_train, y_train)

    kwargs: Dict[str, Any] = dict(resampler_params or {})
    kwargs.setdefault("random_state", random_state)
    if sampling_strategy is not None and "sampling_strategy" not in kwargs:
        kwargs["sampling_strategy"] = sampling_strategy

    resampler = RESAMPLER_REGISTRY[r_key](**kwargs)
    _, y_res, n_fraud_pre_clean = _fit_resample_with_probe(resampler, r_key, X_train, y_train)
    return _summarize_resampling_counts(r_key, y_train, y_res, n_fraud_pre_clean=n_fraud_pre_clean)


def compute_resampling_geometry(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    resampler_name: str,
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    random_state: int = RANDOM_STATE,
    max_normal_plot: int = 800,
) -> pd.DataFrame:
    """Return 2D feature data (V14, V12) distinguishing Original vs Synthetic/Retained samples."""
    r_key = resampler_name.lower()
    X_arr = X_train.reset_index(drop=True)
    y_arr = y_train.reset_index(drop=True)

    orig_normal = X_arr[y_arr == 0]
    orig_fraud = X_arr[y_arr == 1]

    if r_key in NO_DATA_RESAMPLE_KEYS:
        sampled_normal = orig_normal.sample(n=min(max_normal_plot, len(orig_normal)), random_state=random_state)
        df_norm = sampled_normal[["V14", "V12"]].copy()
        df_norm["SampleType"] = "Hợp lệ gốc (Class 0)"
        df_fraud = orig_fraud[["V14", "V12"]].copy()
        df_fraud["SampleType"] = "Gian lận gốc (Class 1)"
        return pd.concat([df_norm, df_fraud], ignore_index=True)

    kwargs: Dict[str, Any] = {"random_state": random_state}
    if sampling_strategy is not None:
        kwargs["sampling_strategy"] = sampling_strategy

    resampler = RESAMPLER_REGISTRY[r_key](**kwargs)
    X_res, y_res = resampler.fit_resample(X_arr, y_arr)
    X_res_df = pd.DataFrame(X_res, columns=X_arr.columns)
    y_res_s = pd.Series(y_res)

    if r_key == "rus":
        res_normal = X_res_df[y_res_s == 0]
        res_fraud = X_res_df[y_res_s == 1]
        if len(res_normal) > max_normal_plot:
            res_normal = res_normal.sample(n=max_normal_plot, random_state=random_state)
        df_norm = res_normal[["V14", "V12"]].copy()
        df_norm["SampleType"] = "Hợp lệ giữ lại (RUS)"
        df_fraud = res_fraud[["V14", "V12"]].copy()
        df_fraud["SampleType"] = "Gian lận gốc (Class 1)"
        return pd.concat([df_norm, df_fraud], ignore_index=True)

    res_normal = X_res_df[y_res_s == 0]
    if len(res_normal) > max_normal_plot:
        res_normal = res_normal.sample(n=max_normal_plot, random_state=random_state)
    df_norm = res_normal[["V14", "V12"]].copy()
    df_norm["SampleType"] = "Hợp lệ gốc (Class 0)"

    orig_coords = set(map(tuple, np.round(orig_fraud[["V14", "V12"]].values, 8)))
    res_fraud_df = X_res_df[y_res_s == 1][["V14", "V12"]].copy()
    is_orig = [tuple(np.round(row, 8)) in orig_coords for row in res_fraud_df.values]

    df_fraud_orig = res_fraud_df[is_orig].copy()
    df_fraud_orig["SampleType"] = "Gian lận gốc (Class 1)"
    df_fraud_syn = res_fraud_df[[not v for v in is_orig]].copy()
    df_fraud_syn["SampleType"] = "Gian lận tổng hợp (Synthetic)"

    return pd.concat([df_norm, df_fraud_orig, df_fraud_syn], ignore_index=True)


def _extract_positive_probabilities(model, X_test: pd.DataFrame, y_pred: np.ndarray) -> np.ndarray:
    """Extract positive-class probability scores for PR-AUC / ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        return 1.0 / (1.0 + np.exp(-scores))
    return y_pred.astype(float)


def _predict_and_proba(model, X_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Compute class predictions and positive probabilities in a single predict_proba pass."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_data)
        classes = np.asarray(getattr(model, "classes_", [0, 1]))
        y_pred = classes[np.argmax(proba, axis=1)].astype(int)
        pos_matches = np.where(classes == 1)[0]
        pos_idx = int(pos_matches[0]) if len(pos_matches) > 0 else (proba.shape[1] - 1)
        return y_pred, np.asarray(proba[:, pos_idx], dtype=float)
    y_pred = np.asarray(model.predict(X_data)).astype(int)
    return y_pred, _extract_positive_probabilities(model, X_data, y_pred)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, float, float]:
    """Find threshold maximizing F1-score from probability scores (vectorized)."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    thresholds = np.arange(0.10, 0.91, 0.05)

    preds_mat = p_arr[:, None] >= thresholds[None, :]
    pos_mask = y_arr == 1
    total_pos = int(pos_mask.sum())

    tp = preds_mat[pos_mask].sum(axis=0).astype(float)
    pred_pos = preds_mat.sum(axis=0).astype(float)
    denom = 2.0 * tp + (pred_pos - tp) + (total_pos - tp)
    f1s = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)

    best_idx = int(np.argmax(f1s))
    best_th = float(round(thresholds[best_idx], 2))
    best_f1 = float(f1s[best_idx])
    best_rec = float(tp[best_idx] / total_pos) if total_pos > 0 else 0.0
    best_prec = float(tp[best_idx] / pred_pos[best_idx]) if pred_pos[best_idx] > 0 else 0.0
    return best_th, best_f1, best_rec, best_prec


def _compute_cost_metrics(
    y_true_arr: np.ndarray,
    y_pred_arr: np.ndarray,
    amounts: Optional[Union[pd.Series, np.ndarray]],
    fp_admin_cost: float = FP_ADMIN_COST,
) -> Dict[str, float]:
    """Compute cost-sensitive metrics based on real transaction Amounts and FP review cost."""
    if amounts is None:
        return {}
    amt_arr = np.asarray(amounts, dtype=float)
    fraud_mask = y_true_arr == 1
    tp_mask = fraud_mask & (y_pred_arr == 1)
    fn_mask = fraud_mask & (y_pred_arr == 0)
    fp_count = int(((y_true_arr == 0) & (y_pred_arr == 1)).sum())

    total_fraud_amt = float(amt_arr[fraud_mask].sum())
    caught_amt = float(amt_arr[tp_mask].sum())
    missed_amt = float(amt_arr[fn_mask].sum())
    recovery_rate = caught_amt / total_fraud_amt if total_fraud_amt > 0 else 0.0
    fp_cost = float(fp_count * fp_admin_cost)
    total_cost = missed_amt + fp_cost

    return {
        "fraud_amount_total": round(total_fraud_amt, 2),
        "fraud_amount_caught": round(caught_amt, 2),
        "fraud_amount_missed": round(missed_amt, 2),
        "amount_recovery_rate": round(recovery_rate, 4),
        "fp_verification_cost": round(fp_cost, 2),
        "total_financial_cost": round(total_cost, 2),
    }


def evaluate_predictions(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_label: str = "Model",
    save_plots: bool = True,
    amounts: Optional[Union[pd.Series, np.ndarray]] = None,
    fp_admin_cost: float = FP_ADMIN_COST,
) -> Dict[str, Any]:
    """Compute core imbalance, calibration, and cost-sensitive metrics from predictions."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred_arr = np.asarray(y_pred).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    precision = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    mean_prob = float(np.mean(y_prob_arr))
    base_rate = float(np.mean(y_true_arr))
    prior_shift = mean_prob / base_rate if base_rate > 0 else 1.0

    cm = confusion_matrix(y_true_arr, y_pred_arr)
    tn, fp, fn, tp = cm.ravel()

    opt_th, opt_f1, opt_rec, opt_prec = find_optimal_f1_threshold(y_true_arr, y_prob_arr)

    metrics: Dict[str, Any] = {
        "model": model_label,
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
        "precision": round(precision, 4),
        "roc_auc": round(roc_auc, 4),
        "brier_score": round(brier, 6),
        "mean_pred_prob": round(mean_prob, 6),
        "prior_shift_ratio": round(prior_shift, 2),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "opt_threshold": opt_th,
        "opt_f1_score": round(opt_f1, 4),
        "opt_recall": round(opt_rec, 4),
        "opt_precision": round(opt_prec, 4),
    }
    metrics.update(_compute_cost_metrics(y_true_arr, y_pred_arr, amounts, fp_admin_cost=fp_admin_cost))

    if save_plots:
        plot_confusion_matrix(cm, model_label=model_label)
        plot_curves(y_true_arr, y_prob_arr, model_label=model_label)

    return metrics


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_label: str = "Model",
    save_plots: bool = True,
    amounts: Optional[Union[pd.Series, np.ndarray]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute evaluation metrics (Recall, F1-score, PR-AUC, Precision, ROC-AUC) on test set."""
    y_pred, y_prob = _predict_and_proba(model, X_test)
    if amounts is None and AMOUNT_COL in X_test.columns:
        amounts = X_test[AMOUNT_COL].values
    metrics = evaluate_predictions(
        y_test,
        y_pred,
        y_prob,
        model_label=model_label,
        save_plots=save_plots,
        amounts=amounts,
    )
    return metrics, y_prob


def plot_confusion_matrix(
    cm: np.ndarray,
    model_label: str,
    output_dir: Optional[Path] = None,
) -> Path:
    """Plot and save confusion matrix figure."""
    output_dir = output_dir or FIGURES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"cm_{_safe_filename(model_label)}.png"

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Fraud (1)"],
        yticklabels=["Normal (0)", "Fraud (1)"],
    )
    plt.title(f"Confusion Matrix: {model_label}", fontsize=11, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_curves(
    y_test: Union[pd.Series, np.ndarray],
    y_prob: np.ndarray,
    model_label: str,
    output_dir: Optional[Path] = None,
) -> Path:
    """Plot Precision-Recall and ROC curves for an individual model."""
    output_dir = output_dir or FIGURES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"curves_{_safe_filename(model_label)}.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    axes[0].plot(recall_vals, precision_vals, color="#e74c3c", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title(f"Precision-Recall Curve: {model_label}", fontweight="bold", fontsize=10)
    axes[0].legend(loc="lower left")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    axes[1].plot(fpr, tpr, color="#2980b9", lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title(f"ROC Curve: {model_label}", fontweight="bold", fontsize=10)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_pr_curves_comparison(
    y_test: Union[pd.Series, np.ndarray],
    prob_map: Dict[str, np.ndarray],
    classifier_name: str,
    output_path: Optional[Path] = None,
) -> Path:
    """Plot overlay of Precision-Recall curves for all resampling methods."""
    output_path = output_path or (FIGURES_DIR / "pr_curves_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    palette = [
        "#64748b", "#f59e0b", "#3b82f6", "#06b6d4", "#8b5cf6",
        "#10b981", "#ec4899", "#22c55e", "#ef4444", "#eab308",
    ]
    plt.figure(figsize=(8.8, 5.8))

    for idx, (label, y_prob) in enumerate(prob_map.items()):
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        color = palette[idx % len(palette)]
        plt.plot(
            recall_vals,
            precision_vals,
            lw=2.0,
            color=color,
            label=f"{label} (PR-AUC = {pr_auc:.4f})",
        )

    baseline_pos_rate = float(np.mean(y_test))
    plt.axhline(
        y=baseline_pos_rate,
        color="gray",
        linestyle=":",
        lw=1.3,
        label=f"Random Baseline ({baseline_pos_rate:.4f})",
    )

    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.title(
        f"Precision-Recall Curves Comparison (Fixed Classifier: {classifier_name.upper()})",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlim([0.0, 1.02])
    plt.ylim([0.0, 1.05])
    plt.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_benchmark_summary(
    results_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate overall comparison chart across Recall, F1-score, and PR-AUC."""
    output_path = output_path or (FIGURES_DIR / "benchmark_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, max(5.2, 0.55 * len(results_df) + 1.5)), sharey=True)
    metrics_to_plot = [
        ("recall", "Recall (Fraud Detection Rate)", "#3498db"),
        ("f1_score", "F1-Score (Fraud)", "#2ecc71"),
        ("pr_auc", "PR-AUC (Avg Precision)", "#e67e22"),
    ]

    for ax, (metric_col, title, color) in zip(axes, metrics_to_plot):
        sorted_df = results_df.sort_values(by=metric_col, ascending=True)
        ax.barh(sorted_df["resampler_display"], sorted_df[metric_col], color=color, alpha=0.85)
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlim(0, 1.12)
        for i, v in enumerate(sorted_df[metric_col]):
            ax.text(v + 0.015, i, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")

    plt.suptitle(
        "So Sánh Các Phương Pháp Xử Lý Mất Cân Bằng (Recall, F1-Score, PR-AUC)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_calibration_prior_shift(
    y_true: Union[pd.Series, np.ndarray],
    prob_map: Dict[str, np.ndarray],
    results_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Plot Probability Calibration & Prior Shift (Mean Pred Prob vs Optimal Threshold)."""
    output_path = output_path or (FIGURES_DIR / "calibration_prior_shift.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_arr = np.asarray(y_true).astype(int)
    base_rate = float(np.mean(y_arr))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    palette = [
        "#64748b", "#f59e0b", "#3b82f6", "#06b6d4", "#8b5cf6",
        "#10b981", "#ec4899", "#22c55e", "#ef4444", "#eab308",
    ]

    # Left: Calibration Curves (quantile binning works well on highly imbalanced probabilities)
    for idx, (label, probs) in enumerate(prob_map.items()):
        if "Threshold Moving" in label:
            continue
        prob_true, prob_pred = calibration_curve(y_arr, probs, n_bins=8, strategy="quantile")
        brier = brier_score_loss(y_arr, probs)
        axes[0].plot(
            prob_pred,
            prob_true,
            marker="o",
            lw=1.8,
            color=palette[idx % len(palette)],
            label=f"{label} (Brier={brier:.4f})",
        )
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Hiệu chỉnh hoàn hảo (Perfect)")
    axes[0].set_title("Đường cong Hiệu chỉnh Xác suất (Calibration Curve)", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Xác suất dự đoán trung bình (Predicted Prob)")
    axes[0].set_ylabel("Tỷ lệ gian lận thực tế (Fraction of Positives)")
    axes[0].legend(fontsize=7.5, loc="upper left")

    # Right: Prior Shift (Mean Predicted Prob vs Nested Optimal Threshold)
    plot_df = results_df[results_df["resampler"] != "threshold_moving"].copy()
    th_col = "nested_opt_threshold_mean" if "nested_opt_threshold_mean" in plot_df.columns else "opt_threshold"
    plot_df = plot_df.sort_values("mean_pred_prob", ascending=True)

    y_pos = np.arange(len(plot_df))
    axes[1].barh(y_pos, plot_df["mean_pred_prob"], color="#3b82f6", alpha=0.82, label="Mean Predicted P(Fraud)")
    axes[1].axvline(base_rate, color="#ef4444", linestyle="--", lw=1.6, label=f"Tỷ lệ gốc thực tế ({base_rate:.5f})")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(plot_df["resampler_display"], fontsize=8.5)
    axes[1].set_xlabel("Xác suất dự đoán trung bình trên toàn tập")
    axes[1].set_title("Dịch chuyển Xác suất Tiên nghiệm (Prior Shift) & Ngưỡng tối ưu", fontweight="bold", fontsize=11)
    max_p = float(plot_df["mean_pred_prob"].max()) if not plot_df.empty else 0.1
    axes[1].set_xlim(0, max(max_p * 1.38, 0.05))

    for idx_bar, (_, row) in enumerate(plot_df.iterrows()):
        p_val = float(row["mean_pred_prob"])
        th_val = float(row[th_col])
        axes[1].text(
            p_val + max_p * 0.02,
            idx_bar,
            f"P={p_val:.4f} | Th*={th_val:.2f}",
            va="center",
            fontsize=8,
            fontweight="bold",
        )
    axes[1].legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_cost_sensitive_comparison(
    results_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Plot Fraud Amount Caught vs Missed and Total Financial Cost across methods."""
    output_path = output_path or (FIGURES_DIR / "cost_sensitive_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if "fraud_amount_caught" not in results_df.columns:
        return output_path

    fig, axes = plt.subplots(1, 2, figsize=(14.5, max(4.8, 0.5 * len(results_df) + 1.5)), sharey=True)

    sorted_df = results_df.sort_values("total_financial_cost", ascending=False)
    y_pos = np.arange(len(sorted_df))

    # Left: Caught vs Missed Fraud Amount
    axes[0].barh(y_pos, sorted_df["fraud_amount_caught"], color="#10b981", alpha=0.85, label="Tiền gian lận cứu được (TP)")
    axes[0].barh(
        y_pos,
        sorted_df["fraud_amount_missed"],
        left=sorted_df["fraud_amount_caught"],
        color="#ef4444",
        alpha=0.85,
        label="Tiền gian lận bỏ lọt (FN)",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sorted_df["resampler_display"], fontsize=9)
    axes[0].set_xlabel("Giá trị giao dịch (USD)")
    axes[0].set_title("Giá trị Tiền Gian lận Cứu được vs Bỏ lọt", fontweight="bold", fontsize=11)
    axes[0].legend(fontsize=8.5, loc="lower right")

    # Right: Total Financial Cost = Missed Fraud Amount + FP Verification Cost
    axes[1].barh(y_pos, sorted_df["fraud_amount_missed"], color="#ef4444", alpha=0.85, label="Thiệt hại bỏ lọt (FN Amount)")
    axes[1].barh(
        y_pos,
        sorted_df["fp_verification_cost"],
        left=sorted_df["fraud_amount_missed"],
        color="#f59e0b",
        alpha=0.85,
        label=f"Chi phí xác minh nhầm (${FP_ADMIN_COST:.0f}/FP)",
    )
    axes[1].set_xlabel("Tổng chi phí tổn thất ước tính (USD)")
    axes[1].set_title("Tổng Chi Phí Tài Chính (Càng thấp càng tốt)", fontweight="bold", fontsize=11)
    max_cost = float(sorted_df["total_financial_cost"].max()) if not sorted_df.empty else 100.0
    axes[1].set_xlim(0, max(max_cost * 1.25, 50.0))
    for i, (_, row) in enumerate(sorted_df.iterrows()):
        axes[1].text(
            float(row["total_financial_cost"]) + max_cost * 0.02,
            i,
            f"${row['total_financial_cost']:,.0f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].legend(fontsize=8.5, loc="lower right")

    plt.suptitle("Phân Tích Hiệu Quả Chi Phí Theo Giá Trị Giao Dịch (Cost-Sensitive)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_sampling_ratio_sensitivity(
    ratio_df: pd.DataFrame,
    classifier_name: str,
    output_path: Optional[Path] = None,
) -> Path:
    """Plot how Recall, F1-score, and PR-AUC evolve across sampling_strategy ratios."""
    output_path = output_path or (FIGURES_DIR / "sampling_ratio_sensitivity.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    metrics_info = [
        ("recall", "Recall vs Sampling Ratio"),
        ("f1_score", "F1-Score vs Sampling Ratio"),
        ("pr_auc", "PR-AUC vs Sampling Ratio"),
    ]
    resampler_colors = {
        "Random Undersampling": "#f59e0b",
        "SMOTE": "#3b82f6",
        "Borderline-SMOTE": "#06b6d4",
        "ADASYN": "#8b5cf6",
        "SMOTE-Tomek": "#10b981",
        "SMOTE-ENN": "#ec4899",
    }

    resampling_rows = ratio_df[ratio_df["sampling_ratio"].notna()].copy()
    baseline_row = ratio_df[ratio_df["resampler"] == "none"]
    cw_row = ratio_df[ratio_df["resampler"] == "class_weight_balanced"]
    brf_row = ratio_df[ratio_df["resampler"] == "balanced_rf"]

    for ax, (m_col, title) in zip(axes, metrics_info):
        for r_name, grp in resampling_rows.groupby("resampler_display"):
            grp_sorted = grp.sort_values("sampling_ratio")
            ax.plot(
                grp_sorted["sampling_ratio"],
                grp_sorted[m_col],
                marker="o",
                lw=2.0,
                color=resampler_colors.get(r_name, "#5ab9fc"),
                label=r_name,
            )
        if not baseline_row.empty:
            b_val = float(baseline_row.iloc[0][m_col])
            ax.axhline(b_val, color="#64748b", linestyle="--", lw=1.5, label=f"Baseline ({b_val:.3f})")
        if not cw_row.empty:
            c_val = float(cw_row.iloc[0][m_col])
            ax.axhline(c_val, color="#ef4444", linestyle=":", lw=1.5, label=f"Class-Weighted ({c_val:.3f})")
        if not brf_row.empty:
            brf_val = float(brf_row.iloc[0][m_col])
            ax.axhline(brf_val, color="#22c55e", linestyle="-.", lw=1.5, label=f"Balanced RF ({brf_val:.3f})")

        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("Sampling Strategy Ratio (Minority / Majority)")
        ax.set_ylabel(m_col.upper())
        ax.set_xticks(SAMPLING_RATIOS)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7.5, loc="lower left")

    plt.suptitle(
        f"Độ Nhạy Tỷ Lệ Resampling (Stratified CV | {classifier_name.upper()})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_k_neighbors_sensitivity(
    k_df: pd.DataFrame,
    classifier_name: str,
    output_path: Optional[Path] = None,
) -> Path:
    """Plot Recall, F1-score, and PR-AUC across k_neighbors = 3, 5, 7 for Oversamplers."""
    output_path = output_path or (FIGURES_DIR / "k_neighbors_sensitivity.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    metrics_info = [
        ("recall", "Recall vs k_neighbors"),
        ("f1_score", "F1-Score vs k_neighbors"),
        ("pr_auc", "PR-AUC vs k_neighbors"),
    ]
    colors = {
        "SMOTE": "#3b82f6",
        "Borderline-SMOTE": "#06b6d4",
        "ADASYN": "#8b5cf6",
    }

    for ax, (m_col, title) in zip(axes, metrics_info):
        for r_name, grp in k_df.groupby("resampler_display"):
            grp_sorted = grp.sort_values("k_neighbors")
            ax.plot(
                grp_sorted["k_neighbors"],
                grp_sorted[m_col],
                marker="s",
                lw=2.2,
                color=colors.get(r_name, "#5ab9fc"),
                label=r_name,
            )
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("Số láng giềng k_neighbors (trong tổng ~28 ca Fraud/fold)")
        ax.set_ylabel(m_col.upper())
        ax.set_xticks(sorted(k_df["k_neighbors"].unique()))
        ax.set_ylim(0.5, 1.02)
        ax.legend(fontsize=8.5, loc="lower left")

    plt.suptitle(
        f"Ảnh Hưởng Tham Số k_neighbors (3, 5, 7) Trên Tập Cực Ít Mẫu Thiểu Số ({classifier_name.upper()})",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def compute_threshold_sensitivity(
    y_true: Union[pd.Series, np.ndarray],
    prob_map: Dict[str, np.ndarray],
    output_csv: Optional[Path] = None,
    output_fig: Optional[Path] = None,
) -> pd.DataFrame:
    """Compute Precision, Recall, and F1-score across decision thresholds [0.10 .. 0.90]."""
    y_arr = np.asarray(y_true).astype(int)
    rows = []
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    pos_mask = y_arr == 1
    total_pos = int(pos_mask.sum())

    for label, probs in prob_map.items():
        if "Threshold Moving" in label:
            continue
        p_arr = np.asarray(probs, dtype=float)
        preds_mat = p_arr[:, None] >= thresholds[None, :]
        tp = preds_mat[pos_mask].sum(axis=0).astype(float)
        pred_pos = preds_mat.sum(axis=0).astype(float)
        recalls = tp / total_pos if total_pos > 0 else np.zeros_like(tp)
        precisions = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
        denom = 2.0 * tp + (pred_pos - tp) + (total_pos - tp)
        f1s = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
        for i, th in enumerate(thresholds):
            rows.append({
                "method": label,
                "threshold": float(th),
                "recall": round(float(recalls[i]), 4),
                "precision": round(float(precisions[i]), 4),
                "f1_score": round(float(f1s[i]), 4),
            })

    th_df = pd.DataFrame(rows)
    output_csv = output_csv or THRESHOLD_STUDY_FILE
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    th_df.to_csv(output_csv, index=False)

    output_fig = output_fig or (FIGURES_DIR / "threshold_sensitivity.png")
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    palette = [
        "#64748b", "#f59e0b", "#3b82f6", "#06b6d4", "#8b5cf6",
        "#10b981", "#ec4899", "#22c55e", "#ef4444",
    ]
    for idx, (label, grp) in enumerate(th_df.groupby("method")):
        color = palette[idx % len(palette)]
        axes[0].plot(grp["threshold"], grp["f1_score"], marker=".", lw=1.8, color=color, label=label)
        axes[1].plot(grp["threshold"], grp["recall"], marker=".", lw=1.8, color=color, label=label)

    axes[0].set_title("F1-Score theo Ngưỡng Quyết Định", fontweight="bold")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("F1-Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7.5)

    axes[1].set_title("Recall theo Ngưỡng Quyết Định", fontweight="bold")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Recall")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(output_fig, dpi=200)
    plt.close()

    return th_df


def _clean_old_figures(output_dir: Path) -> None:
    """Remove stale model-specific PNG figures before writing a fresh benchmark run."""
    if not output_dir.exists():
        return
    for pattern in ("cm_*.png", "curves_*.png", "benchmark_comparison.png", "pr_curves_comparison.png"):
        for png_file in output_dir.glob(pattern):
            try:
                png_file.unlink()
            except OSError:
                pass


def _estimate_nested_threshold(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    resampler_name: str,
    classifier_name: str,
    sampling_strategy: Optional[Union[float, str]],
    resampler_params: Optional[Dict[str, Any]],
    inner_splits: int,
    random_state: int,
) -> float:
    """Estimate optimal F1 threshold strictly inside outer training fold (zero test leakage)."""
    n_fraud_tr = int((y_tr == 1).sum())
    actual_splits = min(inner_splits, n_fraud_tr)
    if actual_splits < 2 or (n_fraud_tr * (actual_splits - 1) // actual_splits) <= 5:
        return 0.50

    inner_skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)
    inner_oof_probs = np.zeros(len(y_tr), dtype=float)

    for itr, iva in inner_skf.split(X_tr, y_tr):
        pipe = build_fraud_pipeline(
            resampler_name=resampler_name,
            classifier_name=classifier_name,
            sampling_strategy=sampling_strategy,
            resampler_params=resampler_params,
            preprocessor=FraudDataPreprocessor(),
            random_state=random_state,
        )
        pipe.fit(X_tr.iloc[itr], y_tr.iloc[itr])
        _, inner_oof_probs[iva] = _predict_and_proba(pipe, X_tr.iloc[iva])

    best_th, _, _, _ = find_optimal_f1_threshold(np.asarray(y_tr).astype(int), inner_oof_probs)
    return best_th


def _evaluate_cv_pipeline(
    X_full: pd.DataFrame,
    y_full: pd.Series,
    resampler_name: str,
    classifier_name: str,
    sampling_strategy: Optional[Union[float, str]],
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    inner_splits: int = INNER_CV_SPLITS,
    compute_nested_threshold: bool = True,
    resampler_params: Optional[Dict[str, Any]] = None,
    random_state: int = RANDOM_STATE,
    save_plots: bool = True,
    fp_admin_cost: float = FP_ADMIN_COST,
    precomputed_baseline: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, Dict[str, Any]]:
    """Run leakage-free Repeated Stratified K-Fold CV with in-fold scaling, resampling & nested thresholding."""
    r_key = resampler_name.lower()
    amounts = X_full[AMOUNT_COL].values if AMOUNT_COL in X_full.columns else None
    y_full_arr = np.asarray(y_full).astype(int)

    if r_key == "threshold_moving" and precomputed_baseline is not None:
        oof_probs_repeats = precomputed_baseline["oof_probs_repeats"]
        nested_preds_repeats = precomputed_baseline["nested_preds_repeats"]
        fold_thresholds = precomputed_baseline["fold_thresholds"]
        fold_counts = precomputed_baseline["fold_counts"]
        fold_recalls = precomputed_baseline["fold_nested_recalls"]
        fold_f1s = precomputed_baseline["fold_nested_f1s"]
        fold_pr_aucs = precomputed_baseline["fold_pr_aucs"]
        oof_preds_repeats = nested_preds_repeats.copy()
    else:
        if n_repeats > 1:
            cv_splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
        else:
            cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

        oof_probs_repeats = np.zeros((n_repeats, len(y_full)), dtype=float)
        oof_preds_repeats = np.zeros((n_repeats, len(y_full)), dtype=int)
        nested_preds_repeats = np.zeros((n_repeats, len(y_full)), dtype=int)

        fold_recalls, fold_f1s, fold_pr_aucs = [], [], []
        fold_nested_recalls, fold_nested_f1s = [], []
        fold_thresholds: List[float] = []
        fold_counts: List[Dict[str, Any]] = []

        for total_fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X_full, y_full)):
            repeat_idx = total_fold_idx // n_splits
            X_tr = X_full.iloc[train_idx]
            y_tr = y_full.iloc[train_idx]
            X_va = X_full.iloc[val_idx]
            y_va = y_full.iloc[val_idx]

            fold_prep = FraudDataPreprocessor()
            X_tr_scaled = fold_prep.fit_transform(X_tr)
            X_va_scaled = fold_prep.transform(X_va)

            if compute_nested_threshold:
                th_fold = _estimate_nested_threshold(
                    X_tr=X_tr,
                    y_tr=y_tr,
                    resampler_name=resampler_name,
                    classifier_name=classifier_name,
                    sampling_strategy=sampling_strategy,
                    resampler_params=resampler_params,
                    inner_splits=inner_splits,
                    random_state=random_state + total_fold_idx,
                )
            else:
                th_fold = 0.50
            fold_thresholds.append(th_fold)

            pipeline = build_fraud_pipeline(
                resampler_name=resampler_name,
                classifier_name=classifier_name,
                sampling_strategy=sampling_strategy,
                resampler_params=resampler_params,
                preprocessor=None,
                random_state=random_state + repeat_idx,
            )

            # Aggregate resampling counts across all folds of repeat 0 in a single pass
            # without duplicating fit_resample.
            if repeat_idx == 0:
                if r_key in NO_DATA_RESAMPLE_KEYS:
                    fold_counts.append(_summarize_resampling_counts(r_key, y_tr, y_tr))
                    pipeline.fit(X_tr_scaled, y_tr)
                    y_pred, y_prob = _predict_and_proba(pipeline, X_va_scaled)
                else:
                    resampler_step = pipeline.named_steps["resampler"]
                    clf_step = pipeline.named_steps["classifier"]
                    X_res, y_res, n_fraud_pre_clean = _fit_resample_with_probe(
                        resampler_step, r_key, X_tr_scaled, y_tr
                    )
                    fold_counts.append(
                        _summarize_resampling_counts(
                            r_key, y_tr, y_res, n_fraud_pre_clean=n_fraud_pre_clean
                        )
                    )
                    clf_step.fit(X_res, y_res)
                    y_pred, y_prob = _predict_and_proba(clf_step, X_va_scaled)
            else:
                pipeline.fit(X_tr_scaled, y_tr)
                y_pred, y_prob = _predict_and_proba(pipeline, X_va_scaled)

            y_pred_nested = (y_prob >= th_fold).astype(int)

            oof_preds_repeats[repeat_idx, val_idx] = y_pred
            oof_probs_repeats[repeat_idx, val_idx] = y_prob
            nested_preds_repeats[repeat_idx, val_idx] = y_pred_nested

            fold_recalls.append(float(recall_score(y_va, y_pred, pos_label=1, zero_division=0)))
            fold_f1s.append(float(f1_score(y_va, y_pred, pos_label=1, zero_division=0)))
            fold_pr_aucs.append(float(average_precision_score(y_va, y_prob)))
            fold_nested_recalls.append(float(recall_score(y_va, y_pred_nested, pos_label=1, zero_division=0)))
            fold_nested_f1s.append(float(f1_score(y_va, y_pred_nested, pos_label=1, zero_division=0)))

    r_display = RESAMPLER_DISPLAY_NAMES.get(r_key, resampler_name.upper())
    model_label = f"{r_display} + {classifier_name.upper()}"

    # Aggregate metrics across all repeats cleanly
    repeat_metrics = []
    nested_recalls, nested_f1s, nested_precs = [], [], []
    for r in range(n_repeats):
        m_r = evaluate_predictions(
            y_true=y_full_arr,
            y_pred=oof_preds_repeats[r],
            y_prob=oof_probs_repeats[r],
            model_label=model_label,
            save_plots=False,
            amounts=amounts,
            fp_admin_cost=fp_admin_cost,
        )
        repeat_metrics.append(m_r)
        nested_recalls.append(float(recall_score(y_full_arr, nested_preds_repeats[r], pos_label=1, zero_division=0)))
        nested_f1s.append(float(f1_score(y_full_arr, nested_preds_repeats[r], pos_label=1, zero_division=0)))
        nested_precs.append(float(precision_score(y_full_arr, nested_preds_repeats[r], pos_label=1, zero_division=0)))

    rep_df = pd.DataFrame(repeat_metrics)
    metrics: Dict[str, Any] = {"model": model_label}
    int_cols = {"true_negatives", "false_positives", "false_negatives", "true_positives"}
    for col in rep_df.columns:
        if col == "model":
            continue
        if col in int_cols:
            metrics[col] = int(round(float(rep_df[col].mean())))
        else:
            digits = 6 if col in ("brier_score", "mean_pred_prob") else (2 if col in ("opt_threshold", "prior_shift_ratio", "fraud_amount_total", "fraud_amount_caught", "fraud_amount_missed", "fp_verification_cost", "total_financial_cost") else 4)
            metrics[col] = round(float(rep_df[col].mean()), digits)

    mean_oof_probs = oof_probs_repeats.mean(axis=0)
    if save_plots:
        mean_cm = np.array([
            [metrics["true_negatives"], metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]],
        ])
        plot_confusion_matrix(mean_cm, model_label=model_label)
        plot_curves(y_full_arr, mean_oof_probs, model_label=model_label)

    metrics["nested_opt_threshold_mean"] = round(float(np.mean(fold_thresholds)), 3)
    metrics["nested_opt_f1_score"] = round(float(np.mean(nested_f1s)), 4)
    metrics["nested_opt_recall"] = round(float(np.mean(nested_recalls)), 4)
    metrics["nested_opt_precision"] = round(float(np.mean(nested_precs)), 4)

    metrics["recall_cv_mean"] = round(float(np.mean(fold_recalls)), 4)
    metrics["recall_cv_std"] = round(float(np.std(fold_recalls)), 4)
    metrics["f1_cv_mean"] = round(float(np.mean(fold_f1s)), 4)
    metrics["f1_cv_std"] = round(float(np.std(fold_f1s)), 4)
    metrics["pr_auc_cv_mean"] = round(float(np.mean(fold_pr_aucs)), 4)
    metrics["pr_auc_cv_std"] = round(float(np.std(fold_pr_aucs)), 4)
    metrics["cv_repeats"] = int(n_repeats)
    metrics["cv_total_folds"] = int(n_splits * n_repeats)

    if fold_counts:
        fc_df = pd.DataFrame(fold_counts)
        count_int_cols = [
            "train_normal_before", "train_fraud_before",
            "train_normal_after", "train_fraud_after",
            "synthetic_frauds_added", "majority_removed", "minority_removed",
        ]
        for col in count_int_cols:
            if col in fc_df.columns:
                metrics[col] = int(round(float(fc_df[col].mean())))
        for col in ("tomek_links_removed", "enn_cleaned_total"):
            if col in fc_df.columns:
                mean_val = float(fc_df[col].mean())
                metrics[col] = int(mean_val) if mean_val.is_integer() else round(mean_val, 2)
                metrics[f"{col}_sum"] = int(fc_df[col].sum())
        metrics["imbalance_ratio_after"] = fold_counts[0]["imbalance_ratio_after"]

    cache = {
        "oof_probs_repeats": oof_probs_repeats,
        "oof_preds_repeats": oof_preds_repeats,
        "nested_preds_repeats": nested_preds_repeats,
        "fold_thresholds": fold_thresholds,
        "fold_counts": fold_counts,
        "fold_recalls": fold_recalls,
        "fold_f1s": fold_f1s,
        "fold_pr_aucs": fold_pr_aucs,
        "fold_nested_recalls": fold_nested_recalls if r_key != "threshold_moving" else fold_recalls,
        "fold_nested_f1s": fold_nested_f1s if r_key != "threshold_moving" else fold_f1s,
        "mean_oof_preds": np.round(oof_preds_repeats.mean(axis=0)).astype(int),
    }
    return metrics, mean_oof_probs, cache


def analyze_missed_frauds(
    X_full: pd.DataFrame,
    y_full: pd.Series,
    prob_map: Dict[str, np.ndarray],
    pred_map: Dict[str, np.ndarray],
    output_csv: Optional[Path] = None,
    output_fig: Optional[Path] = None,
) -> pd.DataFrame:
    """Analyze all 35 actual Fraud cases: which methods missed them & geometric diagnosis (Overlap vs Outlier)."""
    output_csv = output_csv or FN_ERROR_ANALYSIS_FILE
    output_fig = output_fig or (FIGURES_DIR / "fn_error_analysis.png")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    y_arr = np.asarray(y_full).astype(int)
    fraud_indices = np.where(y_arr == 1)[0]
    normal_indices = np.where(y_arr == 0)[0]

    prep = FraudDataPreprocessor()
    X_scaled = prep.fit_transform(X_full).values

    X_normal = X_scaled[normal_indices]
    X_fraud = X_scaled[fraud_indices]

    nn_normal = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(X_normal)
    dist_to_normal, _ = nn_normal.kneighbors(X_fraud)

    nn_fraud = NearestNeighbors(n_neighbors=min(2, len(X_fraud)), n_jobs=-1).fit(X_fraud)
    dist_to_fraud, _ = nn_fraud.kneighbors(X_fraud)
    nearest_other_fraud = dist_to_fraud[:, 1] if dist_to_fraud.shape[1] > 1 else dist_to_fraud[:, 0]

    nn_all = NearestNeighbors(n_neighbors=6, n_jobs=-1).fit(X_scaled)
    _, idx_all = nn_all.kneighbors(X_fraud)
    k5_fraud_counts = np.array([int((y_arr[row[1:]] == 1).sum()) for row in idx_all])

    med_fraud_dist = float(np.median(nearest_other_fraud))
    q75_fraud_dist = float(np.percentile(nearest_other_fraud, 75))

    rows = []
    method_names = [m for m in pred_map.keys() if "Threshold Moving" not in m]

    for local_i, orig_idx in enumerate(fraud_indices):
        missed_by = [m for m in method_names if int(pred_map[m][orig_idx]) == 0]
        probs_across = [float(prob_map[m][orig_idx]) for m in method_names if m in prob_map]
        d_norm = float(dist_to_normal[local_i, 0])
        d_fraud = float(nearest_other_fraud[local_i])
        k5_f = int(k5_fraud_counts[local_i])

        if d_norm < d_fraud and k5_f == 0:
            diagnosis = "Overlap (Lẫn sâu vào cụm Class 0)"
        elif d_fraud >= q75_fraud_dist and d_norm >= med_fraud_dist:
            diagnosis = "Outlier / Cô lập (Xa cả cụm Fraud lẫn Normal)"
        elif d_norm < d_fraud:
            diagnosis = "Vùng biên sát Class 0 (Borderline Overlap)"
        else:
            diagnosis = "Thuộc cụm Fraud đặc trưng"

        row_data: Dict[str, Any] = {
            "tx_index": int(orig_idx),
            "Time": round(float(X_full.iloc[orig_idx]["Time"]), 1) if "Time" in X_full.columns else 0.0,
            "Amount": round(float(X_full.iloc[orig_idx]["Amount"]), 2) if "Amount" in X_full.columns else 0.0,
            "V14": round(float(X_full.iloc[orig_idx]["V14"]), 3),
            "V12": round(float(X_full.iloc[orig_idx]["V12"]), 3),
            "V17": round(float(X_full.iloc[orig_idx]["V17"]), 3),
            "V10": round(float(X_full.iloc[orig_idx]["V10"]), 3),
            "missed_count": len(missed_by),
            "total_methods": len(method_names),
            "mean_fraud_prob": round(float(np.mean(probs_across)), 4) if probs_across else 0.0,
            "nearest_normal_dist": round(d_norm, 3),
            "nearest_fraud_dist": round(d_fraud, 3),
            "k5_fraud_neighbors": k5_f,
            "error_diagnosis": diagnosis,
            "missed_by_methods": ", ".join(missed_by) if missed_by else "None (Bắt được bởi tất cả)",
        }
        rows.append(row_data)

    fn_df = pd.DataFrame(rows).sort_values(["missed_count", "mean_fraud_prob"], ascending=[False, True]).reset_index(drop=True)
    fn_df.to_csv(output_csv, index=False)

    # Visualization of FN error analysis
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    normal_sample = X_full.iloc[normal_indices].sample(n=min(1000, len(normal_indices)), random_state=RANDOM_STATE)
    axes[0].scatter(normal_sample["V14"], normal_sample["V12"], s=14, alpha=0.25, color="#64748b", label="Normal (Class 0 sample)")

    caught_mask = fn_df["missed_count"] == 0
    partial_mask = (fn_df["missed_count"] > 0) & (fn_df["missed_count"] < max(1, len(method_names) // 2))
    hard_mask = fn_df["missed_count"] >= max(1, len(method_names) // 2)

    if caught_mask.any():
        axes[0].scatter(fn_df.loc[caught_mask, "V14"], fn_df.loc[caught_mask, "V12"], s=60, color="#10b981", edgecolor="black", lw=0.6, label="TP (Mọi PP đều bắt được)")
    if partial_mask.any():
        axes[0].scatter(fn_df.loc[partial_mask, "V14"], fn_df.loc[partial_mask, "V12"], s=75, color="#f59e0b", edgecolor="black", lw=0.7, label="FN một phần (Một số PP bỏ sót)")
    if hard_mask.any():
        axes[0].scatter(fn_df.loc[hard_mask, "V14"], fn_df.loc[hard_mask, "V12"], s=110, marker="X", color="#ef4444", edgecolor="black", lw=0.8, label="FN khó (Đa số PP bỏ sót)")
        for _, r in fn_df.loc[hard_mask].iterrows():
            axes[0].annotate(
                f"#{int(r['tx_index'])} (${r['Amount']:.0f})",
                (r["V14"], r["V12"]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=7.5,
                fontweight="bold",
                color="#b91c1c",
            )

    axes[0].set_title("Vị trí các ca Gian lận bị bỏ sót (FN) trên mặt phẳng V14 - V12", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("PCA V14")
    axes[0].set_ylabel("PCA V12")
    axes[0].legend(fontsize=8, loc="lower left")

    # Right: nearest_normal_dist vs nearest_fraud_dist
    axes[1].scatter(fn_df.loc[caught_mask, "nearest_normal_dist"], fn_df.loc[caught_mask, "nearest_fraud_dist"], s=60, color="#10b981", edgecolor="black", lw=0.6, label="TP (Dễ nhận diện)")
    if partial_mask.any():
        axes[1].scatter(fn_df.loc[partial_mask, "nearest_normal_dist"], fn_df.loc[partial_mask, "nearest_fraud_dist"], s=75, color="#f59e0b", edgecolor="black", lw=0.7, label="FN một phần")
    if hard_mask.any():
        axes[1].scatter(fn_df.loc[hard_mask, "nearest_normal_dist"], fn_df.loc[hard_mask, "nearest_fraud_dist"], s=110, marker="X", color="#ef4444", edgecolor="black", lw=0.8, label="FN khó (Đa số bỏ sót)")
        for _, r in fn_df.loc[hard_mask].iterrows():
            axes[1].annotate(
                f"#{int(r['tx_index'])}",
                (r["nearest_normal_dist"], r["nearest_fraud_dist"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
                fontweight="bold",
                color="#b91c1c",
            )
    max_lim = max(float(fn_df["nearest_normal_dist"].max()), float(fn_df["nearest_fraud_dist"].max())) * 1.05
    axes[1].plot([0, max_lim], [0, max_lim], "k--", lw=1.2, label="Đường cân bằng (d_normal = d_fraud)")
    axes[1].set_title("Khoảng cách tới cụm Normal vs cụm Fraud (Lý giải lỗi FN)", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Khoảng cách tới giao dịch Hợp lệ gần nhất")
    axes[1].set_ylabel("Khoảng cách tới giao dịch Gian lận gần nhất")
    axes[1].legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    plt.savefig(output_fig, dpi=200)
    plt.close()
    logger.info(f"FN Error Analysis saved to: {output_csv} and {output_fig}")
    return fn_df


def run_statistical_significance_tests(
    fold_scores_map: Dict[str, Dict[str, List[float]]],
    baseline_key: str = "Baseline (None)",
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank & paired t-tests across CV folds against Baseline."""
    output_csv = output_csv or STAT_TEST_FILE
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not fold_scores_map or len(fold_scores_map) < 2:
        return pd.DataFrame()

    if baseline_key not in fold_scores_map:
        baseline_key = next(iter(fold_scores_map.keys()))

    rows: List[Dict[str, Any]] = []
    base_scores = fold_scores_map[baseline_key]

    for method_name, method_scores in fold_scores_map.items():
        if method_name == baseline_key:
            continue
        for metric_name in ("recall", "f1_score", "pr_auc"):
            m_arr = np.asarray(method_scores.get(metric_name, []), dtype=float)
            b_arr = np.asarray(base_scores.get(metric_name, []), dtype=float)
            if len(m_arr) == 0 or len(m_arr) != len(b_arr):
                continue

            diff = m_arr - b_arr
            wins = int(np.sum(diff > 1e-9))
            ties = int(np.sum(np.abs(diff) <= 1e-9))
            losses = int(np.sum(diff < -1e-9))

            if np.all(np.abs(diff) <= 1e-12):
                w_pval = 1.0
                t_pval = 1.0
            else:
                try:
                    w_pval = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
                except Exception:
                    w_pval = 1.0
                try:
                    t_pval = float(ttest_rel(m_arr, b_arr).pvalue) if np.std(diff) > 1e-12 else 1.0
                except Exception:
                    t_pval = 1.0

            rows.append({
                "method": method_name,
                "compared_against": baseline_key,
                "metric": metric_name,
                "n_folds": int(len(diff)),
                "baseline_mean": round(float(np.mean(b_arr)), 4),
                "method_mean": round(float(np.mean(m_arr)), 4),
                "mean_diff": round(float(np.mean(diff)), 4),
                "std_diff": round(float(np.std(diff)), 4),
                "win_tie_loss": f"{wins}/{ties}/{losses}",
                "wilcoxon_p_value": round(w_pval, 6),
                "paired_t_p_value": round(t_pval, 6),
                "significant_p05": bool(w_pval < 0.05),
            })

    stat_df = pd.DataFrame(rows)
    stat_df.to_csv(output_csv, index=False)
    logger.info(f"Statistical significance tests saved to: {output_csv}")
    return stat_df


def compute_feature_importance_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    classifier_name: str = "random_forest",
    resamplers: Optional[List[str]] = None,
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    output_csv: Optional[Path] = None,
    output_fig: Optional[Path] = None,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compare Random Forest feature importances before and after resampling."""
    output_csv = output_csv or FEATURE_IMPORTANCE_FILE
    output_fig = output_fig or (FIGURES_DIR / "feature_importance_comparison.png")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    target_resamplers = resamplers or ["none", "rus", "smote", "borderline_smote", "adasyn", "smote_tomek"]

    X_tr = X_train.copy()
    if "Time" in X_tr.columns or "Amount" in X_tr.columns:
        X_tr = FraudDataPreprocessor().fit_transform(X_tr)
    feature_names = list(X_tr.columns)

    imp_vectors: Dict[str, np.ndarray] = {}
    for r_key in target_resamplers:
        if r_key.lower() not in RESAMPLER_REGISTRY:
            continue
        pipe = build_fraud_pipeline(
            resampler_name=r_key,
            classifier_name=classifier_name,
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
        pipe.fit(X_tr, y_train)
        clf = pipe.named_steps.get("classifier")
        if hasattr(clf, "feature_importances_"):
            imp_vectors[r_key] = np.asarray(clf.feature_importances_, dtype=float)

    if not imp_vectors:
        return pd.DataFrame()

    baseline_vec = imp_vectors.get("none", next(iter(imp_vectors.values())))
    rows: List[Dict[str, Any]] = []
    spearman_map: Dict[str, float] = {}

    for r_key, vec in imp_vectors.items():
        rho_val, _ = spearmanr(baseline_vec, vec)
        rho_clean = round(float(rho_val), 4) if not np.isnan(rho_val) else 1.0
        spearman_map[r_key] = rho_clean
        ranks = pd.Series(vec).rank(ascending=False, method="min").astype(int).values
        r_display = RESAMPLER_DISPLAY_NAMES.get(r_key, r_key.upper())
        for feat, imp_val, rank_val in zip(feature_names, vec, ranks):
            rows.append({
                "feature": feat,
                "resampler": r_key,
                "resampler_display": r_display,
                "importance": round(float(imp_val), 6),
                "rank": int(rank_val),
                "spearman_vs_baseline": rho_clean,
            })

    fi_df = pd.DataFrame(rows)
    fi_df.to_csv(output_csv, index=False)

    # Plot Top-10 features across key resamplers
    mean_imp = fi_df.groupby("feature")["importance"].mean().sort_values(ascending=False)
    top_features = list(mean_imp.head(10).index)[::-1]
    plot_methods = [k for k in ["none", "rus", "smote", "adasyn", "smote_tomek"] if k in imp_vectors]
    palette = {
        "none": "#64748b",
        "rus": "#f59e0b",
        "smote": "#3b82f6",
        "adasyn": "#8b5cf6",
        "smote_tomek": "#10b981",
    }

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    y_base = np.arange(len(top_features))
    bar_h = 0.78 / max(len(plot_methods), 1)

    for idx, r_key in enumerate(plot_methods):
        sub = fi_df[fi_df["resampler"] == r_key].set_index("feature")
        vals = [float(sub.loc[f, "importance"]) if f in sub.index else 0.0 for f in top_features]
        offset = (idx - (len(plot_methods) - 1) / 2.0) * bar_h
        r_disp = RESAMPLER_DISPLAY_NAMES.get(r_key, r_key.upper())
        rho_str = "ref" if r_key == "none" else f"ρ={spearman_map[r_key]:.3f}"
        ax.barh(
            y_base + offset,
            vals,
            height=bar_h * 0.92,
            color=palette.get(r_key, "#5ab9fc"),
            alpha=0.88,
            label=f"{r_disp} ({rho_str})",
        )

    ax.set_yticks(y_base)
    ax.set_yticklabels(top_features, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Gini Feature Importance (Random Forest)", fontsize=10.5)
    ax.set_title(
        "So Sánh Độ Quan Trọng Đặc Trưng (Top-10) Trước và Sau Resampling",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(output_fig, dpi=200)
    plt.close()
    logger.info(f"Feature importance comparison saved to: {output_csv} and {output_fig}")
    return fi_df


def run_benchmark(
    X_train: Optional[pd.DataFrame] = None,
    y_train: Optional[pd.Series] = None,
    X_test: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series] = None,
    X_full: Optional[pd.DataFrame] = None,
    y_full: Optional[pd.Series] = None,
    resamplers: Optional[List[str]] = None,
    classifiers: Optional[List[str]] = None,
    eval_mode: str = "cv",
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    include_class_weighted: bool = True,
    include_threshold_moving: bool = True,
    fp_admin_cost: float = FP_ADMIN_COST,
) -> Tuple[pd.DataFrame, Any, str]:
    """Train and evaluate all imbalance-handling methods on fixed Random Forest."""
    resamplers = list(resamplers or BENCHMARK_RESAMPLERS)
    if include_class_weighted and "class_weight_balanced" not in resamplers and len(resamplers) > 2:
        resamplers.append("class_weight_balanced")
    if include_threshold_moving and eval_mode == "cv" and "none" in resamplers and "threshold_moving" not in resamplers and len(resamplers) > 2:
        resamplers.append("threshold_moving")

    classifiers = list(classifiers or BENCHMARK_CLASSIFIERS)

    if eval_mode == "cv" and (X_full is None or y_full is None):
        if X_train is not None and X_test is not None and y_train is not None and y_test is not None:
            X_full = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)
            y_full = pd.concat([y_train, y_test], axis=0).reset_index(drop=True)
        else:
            raise ValueError("eval_mode='cv' requires X_full/y_full or train/test splits.")

    _clean_old_figures(FIGURES_DIR)

    results = []
    prob_map: Dict[str, np.ndarray] = {}
    pred_map: Dict[str, np.ndarray] = {}
    fold_scores_map: Dict[str, Dict[str, List[float]]] = {}
    best_score = -1.0
    best_pipeline = None
    best_model_name = ""
    best_resampler_key = "none"
    best_classifier_key = classifiers[0]
    best_metrics_row: Dict[str, Any] = {}
    baseline_cache = None

    total_runs = len(resamplers) * len(classifiers)
    current = 0

    logger.info(
        f"Starting Benchmark (mode={eval_mode}, splits={n_splits}x{n_repeats}, sampling_strategy={sampling_strategy}): "
        f"{len(resamplers)} methods x {len(classifiers)} fixed classifier(s) = {total_runs} runs."
    )

    for c_name in classifiers:
        for r_name in resamplers:
            current += 1
            r_key = r_name.lower()
            r_display = RESAMPLER_DISPLAY_NAMES.get(r_key, r_name.upper())
            model_label = f"{r_display} + {c_name.upper()}"
            logger.info(f"[{current}/{total_runs}] Evaluating: {model_label}...")

            if eval_mode == "cv":
                metrics, y_prob, cache = _evaluate_cv_pipeline(
                    X_full=X_full,
                    y_full=y_full,
                    resampler_name=r_name,
                    classifier_name=c_name,
                    sampling_strategy=sampling_strategy,
                    n_splits=n_splits,
                    n_repeats=n_repeats,
                    fp_admin_cost=fp_admin_cost,
                    precomputed_baseline=baseline_cache if r_key == "threshold_moving" else None,
                )
                if r_key == "none":
                    baseline_cache = cache
                pred_map[r_display] = cache["mean_oof_preds"]
                fold_scores_map[r_display] = {
                    "recall": cache.get("fold_recalls", []),
                    "f1_score": cache.get("fold_f1s", []),
                    "pr_auc": cache.get("fold_pr_aucs", []),
                }
            else:
                res_counts = get_resampling_counts(
                    r_name, X_train, y_train, sampling_strategy=sampling_strategy
                )
                pipeline = build_fraud_pipeline(
                    resampler_name=r_name,
                    classifier_name=c_name,
                    sampling_strategy=sampling_strategy,
                )
                pipeline.fit(X_train, y_train)
                y_pred_hold, y_prob = _predict_and_proba(pipeline, X_test)
                hold_amounts = X_test[AMOUNT_COL].values if AMOUNT_COL in X_test.columns else None
                metrics = evaluate_predictions(
                    y_true=y_test,
                    y_pred=y_pred_hold,
                    y_prob=y_prob,
                    model_label=model_label,
                    save_plots=True,
                    amounts=hold_amounts,
                )
                metrics.update(res_counts)
                pred_map[r_display] = y_pred_hold

            metrics["resampler"] = r_name
            metrics["resampler_display"] = r_display
            metrics["classifier"] = c_name
            metrics["eval_mode"] = eval_mode
            metrics["sampling_strategy"] = (
                "N/A"
                if r_key in NO_DATA_RESAMPLE_KEYS
                else format_sampling_strategy_label(sampling_strategy)
            )
            results.append(metrics)

            key_name = r_display if len(classifiers) == 1 else model_label
            prob_map[key_name] = y_prob

            # Selection score prioritizing PR-AUC and F1-score, tie-broken by Recall
            score = metrics["pr_auc"] * 0.5 + metrics["f1_score"] * 0.4 + metrics["recall"] * 0.1
            if score > best_score:
                best_score = score
                best_model_name = model_label
                best_resampler_key = r_name
                best_classifier_key = c_name
                best_metrics_row = dict(metrics)
                if eval_mode == "holdout":
                    best_pipeline = pipeline

    results_df = pd.DataFrame(results)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(METRICS_SUMMARY_FILE, index=False)
    results_df.to_json(METRICS_DIR / "comparison_metrics.json", orient="records", indent=2)

    y_ref = y_full if eval_mode == "cv" else y_test
    plot_benchmark_summary(results_df)
    plot_pr_curves_comparison(y_ref, prob_map, classifier_name=classifiers[0])
    compute_threshold_sensitivity(y_ref, prob_map)
    plot_calibration_prior_shift(y_ref, prob_map, results_df)
    plot_cost_sensitive_comparison(results_df)

    if eval_mode == "cv" and X_full is not None and y_full is not None:
        analyze_missed_frauds(X_full=X_full, y_full=y_full, prob_map=prob_map, pred_map=pred_map)
        if len(fold_scores_map) >= 2:
            run_statistical_significance_tests(fold_scores_map=fold_scores_map)

    # Fit & serialize winning pipeline + preprocessor on 80% stratified train split for inference
    if eval_mode == "cv":
        if X_train is not None and y_train is not None and X_train.columns.isin(["Time", "Amount"]).sum() == 0:
            X_tr_scaled, y_tr_fit = X_train, y_train
        else:
            raw_df = X_full.copy()
            raw_df[TARGET_COL] = y_full.values
            X_tr_scaled, _, y_tr_fit, _, prep = prepare_train_test_split(raw_df)
            prep.save(PREPROCESSOR_FILE)

        if len(resamplers) > 2:
            compute_feature_importance_comparison(
                X_train=X_tr_scaled,
                y_train=y_tr_fit,
                classifier_name=best_classifier_key,
                sampling_strategy=sampling_strategy,
            )

        serialize_resampler = "none" if best_resampler_key == "threshold_moving" else best_resampler_key
        best_pipeline = build_fraud_pipeline(
            resampler_name=serialize_resampler,
            classifier_name=best_classifier_key,
            sampling_strategy=sampling_strategy,
        )
        best_pipeline.fit(X_tr_scaled, y_tr_fit)
    elif X_train is not None and y_train is not None and len(resamplers) > 2:
        compute_feature_importance_comparison(
            X_train=X_train,
            y_train=y_train,
            classifier_name=best_classifier_key,
            sampling_strategy=sampling_strategy,
        )

    if best_pipeline is not None:
        BEST_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, BEST_MODEL_FILE)
        rec_th = float(
            best_metrics_row.get(
                "nested_opt_threshold_mean",
                best_metrics_row.get("opt_threshold", 0.50),
            )
        )
        metadata = {
            "best_model_name": best_model_name,
            "resampler": best_resampler_key,
            "resampler_display": best_metrics_row.get("resampler_display", best_resampler_key),
            "classifier": best_classifier_key,
            "sampling_strategy": best_metrics_row.get("sampling_strategy", str(sampling_strategy)),
            "eval_mode": eval_mode,
            "recommended_threshold": round(rec_th, 2),
            "recall": best_metrics_row.get("recall"),
            "f1_score": best_metrics_row.get("f1_score"),
            "pr_auc": best_metrics_row.get("pr_auc"),
        }
        MODEL_METADATA_FILE.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Best pipeline ({best_model_name}) & metadata saved to: {BEST_MODEL_FILE}")

    logger.info("Benchmark completed successfully.")
    return results_df, best_pipeline, best_model_name


def run_sampling_ratio_study(
    X_full: pd.DataFrame,
    y_full: pd.Series,
    classifier_name: str = "random_forest",
    ratios: Optional[List[float]] = None,
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = 1,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate sensitivity of RUS, SMOTE, Borderline-SMOTE, ADASYN, SMOTE-Tomek, SMOTE-ENN across sampling_strategy ratios."""
    ratios = ratios or SAMPLING_RATIOS
    rows = []

    logger.info(f"Running Sampling Ratio Sensitivity Study ({ratios}) with {n_splits}-Fold x {n_repeats} CV...")

    for ref_key in ("none", "class_weight_balanced", "balanced_rf"):
        m, _, _ = _evaluate_cv_pipeline(
            X_full=X_full,
            y_full=y_full,
            resampler_name=ref_key,
            classifier_name=classifier_name,
            sampling_strategy=None,
            n_splits=n_splits,
            n_repeats=n_repeats,
            compute_nested_threshold=False,
            random_state=random_state,
            save_plots=False,
        )
        rows.append({
            "resampler": ref_key,
            "resampler_display": RESAMPLER_DISPLAY_NAMES.get(ref_key, ref_key),
            "classifier": classifier_name,
            "sampling_ratio": np.nan,
            "ratio_label": "N/A",
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "pr_auc": m["pr_auc"],
            "precision": m["precision"],
            "roc_auc": m["roc_auc"],
            "train_normal_after": m.get("train_normal_after", 0),
            "train_fraud_after": m.get("train_fraud_after", 0),
        })

    ratio_resamplers = ("rus", "smote", "borderline_smote", "adasyn", "smote_tomek", "smote_enn")
    for ratio in ratios:
        for r_key in ratio_resamplers:
            m, _, _ = _evaluate_cv_pipeline(
                X_full=X_full,
                y_full=y_full,
                resampler_name=r_key,
                classifier_name=classifier_name,
                sampling_strategy=ratio,
                n_splits=n_splits,
                n_repeats=n_repeats,
                compute_nested_threshold=False,
                random_state=random_state,
                save_plots=False,
            )
            rows.append({
                "resampler": r_key,
                "resampler_display": RESAMPLER_DISPLAY_NAMES.get(r_key, r_key),
                "classifier": classifier_name,
                "sampling_ratio": ratio,
                "ratio_label": format_sampling_strategy_label(ratio),
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "pr_auc": m["pr_auc"],
                "precision": m["precision"],
                "roc_auc": m["roc_auc"],
                "train_normal_after": m.get("train_normal_after", 0),
                "train_fraud_after": m.get("train_fraud_after", 0),
            })

    ratio_df = pd.DataFrame(rows)
    RATIO_STUDY_FILE.parent.mkdir(parents=True, exist_ok=True)
    ratio_df.to_csv(RATIO_STUDY_FILE, index=False)
    plot_sampling_ratio_sensitivity(ratio_df, classifier_name=classifier_name)
    logger.info(f"Sampling ratio study saved to: {RATIO_STUDY_FILE}")
    return ratio_df


def run_k_neighbors_study(
    X_full: pd.DataFrame,
    y_full: pd.Series,
    classifier_name: str = "random_forest",
    k_values: Optional[List[int]] = None,
    sampling_strategy: float = DEFAULT_SAMPLING_STRATEGY,
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = 1,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate effect of k_neighbors (3, 5, 7) on SMOTE, Borderline-SMOTE, and ADASYN."""
    k_values = k_values or K_NEIGHBORS_VALUES
    rows = []
    logger.info(f"Running k_neighbors Study ({k_values}) at sampling_strategy={sampling_strategy}...")

    for k_val in k_values:
        for r_key in ("smote", "borderline_smote", "adasyn"):
            param_key = "n_neighbors" if r_key == "adasyn" else "k_neighbors"
            m, _, _ = _evaluate_cv_pipeline(
                X_full=X_full,
                y_full=y_full,
                resampler_name=r_key,
                classifier_name=classifier_name,
                sampling_strategy=sampling_strategy,
                n_splits=n_splits,
                n_repeats=n_repeats,
                compute_nested_threshold=False,
                resampler_params={param_key: k_val},
                random_state=random_state,
                save_plots=False,
            )
            rows.append({
                "resampler": r_key,
                "resampler_display": RESAMPLER_DISPLAY_NAMES.get(r_key, r_key),
                "classifier": classifier_name,
                "k_neighbors": k_val,
                "sampling_strategy": sampling_strategy,
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "pr_auc": m["pr_auc"],
                "precision": m["precision"],
                "roc_auc": m["roc_auc"],
            })

    k_df = pd.DataFrame(rows)
    K_NEIGHBORS_STUDY_FILE.parent.mkdir(parents=True, exist_ok=True)
    k_df.to_csv(K_NEIGHBORS_STUDY_FILE, index=False)
    plot_k_neighbors_sensitivity(k_df, classifier_name=classifier_name)
    logger.info(f"k_neighbors study saved to: {K_NEIGHBORS_STUDY_FILE}")
    return k_df
