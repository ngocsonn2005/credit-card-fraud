"""Leakage-free exploratory diagnostics and learning curve visualizations.

All diagnostic plots strictly isolate training splits or run inside Stratified K-Fold
cross-validation with ImbPipeline (FraudDataPreprocessor + resampler + fixed RandomForest),
guaranteeing zero data leakage from validation/test samples.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib
if matplotlib.get_backend().lower() not in ("agg", "module://matplotlib_inline.backend_inline"):
    matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, learning_curve

from src.config import (
    DATASET_SAMPLE_SIZE,
    DEFAULT_SAMPLING_STRATEGY,
    FIGURES_DIR,
    FN_ERROR_ANALYSIS_FILE,
    RANDOM_STATE,
    RESAMPLER_DISPLAY_NAMES,
    TARGET_COL,
)
from src.data_loader import load_raw_data
from src.models import RESAMPLER_REGISTRY, build_fraud_pipeline
from src.preprocessor import FraudDataPreprocessor, prepare_train_test_split

logger = logging.getLogger(__name__)

plt.style.use(
    "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
)

_NO_RESAMPLE_KEYS = frozenset(
    {"none", "baseline", "class_weight_balanced", "balanced_rf", "threshold_moving"}
)


def _safe_resampler_kwargs(
    r_key: str,
    y_arr: np.ndarray,
    sampling_strategy: Optional[Union[float, str]],
    random_state: int,
    min_minority_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Build resampler kwargs while guarding small synthetic sample edge cases."""
    kwargs: Dict[str, Any] = {"random_state": random_state}
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    eff_pos = min_minority_count if min_minority_count is not None else n_pos

    if sampling_strategy is not None:
        if isinstance(sampling_strategy, float) and n_neg > 0:
            current_ratio = n_pos / n_neg
            if sampling_strategy <= current_ratio:
                adjusted = min(1.0, max(current_ratio * 1.25, sampling_strategy))
                logger.warning(
                    "Requested sampling_strategy=%.4f <= current minority/majority ratio %.4f; "
                    "clamping to %.4f.",
                    sampling_strategy,
                    current_ratio,
                    adjusted,
                )
                kwargs["sampling_strategy"] = adjusted
            else:
                kwargs["sampling_strategy"] = sampling_strategy
        else:
            kwargs["sampling_strategy"] = sampling_strategy

    if eff_pos <= 12 and r_key in ("smote", "adasyn", "borderline_smote", "smote_tomek", "smote_enn"):
        k_safe = min(3, max(1, eff_pos - 1)) if eff_pos > 5 else max(1, eff_pos - 1)
        if r_key in ("smote", "borderline_smote"):
            kwargs["k_neighbors"] = k_safe
        elif r_key == "adasyn":
            kwargs["n_neighbors"] = k_safe
        elif r_key in ("smote_tomek", "smote_enn"):
            from imblearn.over_sampling import SMOTE

            kwargs["smote"] = SMOTE(k_neighbors=k_safe, random_state=random_state)

    return kwargs


def _resample_training_data(
    X_train_scaled: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    resampler_name: str,
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series, Optional[np.ndarray]]:
    """Resample training data only and return (X_res_df, y_res_series, sample_indices_or_None)."""
    r_key = resampler_name.lower()
    if r_key not in RESAMPLER_REGISTRY:
        raise ValueError(
            f"Unknown resampler: '{resampler_name}'. Available: {list(RESAMPLER_REGISTRY.keys())}"
        )

    y_arr = np.asarray(y_train).astype(int)
    if r_key in _NO_RESAMPLE_KEYS:
        return X_train_scaled.copy(), pd.Series(y_arr, index=X_train_scaled.index, name=TARGET_COL), None

    kwargs = _safe_resampler_kwargs(r_key, y_arr, sampling_strategy, random_state)
    resampler = RESAMPLER_REGISTRY[r_key](**kwargs)
    X_res, y_res = resampler.fit_resample(X_train_scaled, y_arr)

    X_res_df = pd.DataFrame(X_res, columns=X_train_scaled.columns)
    y_res_s = pd.Series(np.asarray(y_res).astype(int), name=TARGET_COL)
    sample_indices = getattr(resampler, "sample_indices_", None)
    return X_res_df, y_res_s, sample_indices


def plot_correlation_comparison(
    X_train_scaled: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    resampler_name: str = "smote",
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    output_fig: Optional[Path] = None,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Compare feature-target correlation matrices on imbalanced vs resampled training data."""
    output_fig = Path(output_fig) if output_fig else (FIGURES_DIR / "correlation_matrix_comparison.png")
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    y_arr = np.asarray(y_train).astype(int)
    df_imb = X_train_scaled.copy()
    df_imb[TARGET_COL] = y_arr

    X_res_df, y_res_s, _ = _resample_training_data(
        X_train_scaled=X_train_scaled,
        y_train=y_arr,
        resampler_name=resampler_name,
        sampling_strategy=sampling_strategy,
        random_state=random_state,
    )
    df_res = X_res_df.copy()
    df_res[TARGET_COL] = y_res_s.values

    corr_imb = df_imb.corr(numeric_only=True)
    corr_res = df_res.corr(numeric_only=True)

    class_corr = corr_res[TARGET_COL].drop(labels=[TARGET_COL]).sort_values()
    top_neg = ", ".join(f"{k} ({v:+.2f})" for k, v in class_corr.head(3).items())
    top_pos = ", ".join(f"{k} ({v:+.2f})" for k, v in class_corr.tail(3).iloc[::-1].items())

    r_display = RESAMPLER_DISPLAY_NAMES.get(resampler_name.lower(), resampler_name.upper())
    fig, axes = plt.subplots(1, 2, figsize=(20, 8.8))

    sns.heatmap(
        corr_imb,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        cbar_kws={"shrink": 0.75},
        ax=axes[0],
    )
    axes[0].set_title(
        f"Imbalanced Train Correlation Matrix\n(n={len(df_imb):,}, Frauds={int(y_arr.sum()):,})",
        fontweight="bold",
        fontsize=12,
    )
    axes[0].tick_params(axis="both", labelsize=7.5)

    sns.heatmap(
        corr_res,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        cbar_kws={"shrink": 0.75},
        ax=axes[1],
    )
    axes[1].set_title(
        f"{r_display} Resampled Train Correlation Matrix\n"
        f"(n={len(df_res):,}, Frauds={int(y_res_s.sum()):,}, ratio={sampling_strategy})",
        fontweight="bold",
        fontsize=12,
    )
    axes[1].tick_params(axis="both", labelsize=7.5)

    fig.suptitle(
        f"Train Correlation Comparison (Zero Leakage) | Top Class Correlations — Neg: {top_neg} | Pos: {top_pos}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_fig, dpi=200)
    plt.close(fig)
    return output_fig


def plot_feature_boxplots(
    X_train_scaled: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    features: Tuple[str, ...] = ("V17", "V14", "V12", "V10", "V11", "V4"),
    output_fig: Optional[Path] = None,
) -> Path:
    """Plot class-wise boxplots for top correlated PCA features on the training split."""
    output_fig = Path(output_fig) if output_fig else (FIGURES_DIR / "feature_boxplots_top_pca.png")
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    valid_features = [f for f in features if f in X_train_scaled.columns]
    if not valid_features:
        raise ValueError(
            f"None of the requested features {features} were found in X_train_scaled columns."
        )

    y_arr = np.asarray(y_train).astype(int)
    df_plot = X_train_scaled[valid_features].copy()
    df_plot["ClassLabel"] = np.where(y_arr == 1, "Fraud (1)", "Normal (0)")
    df_plot[TARGET_COL] = y_arr

    n_feats = len(valid_features)
    ncols = min(3, n_feats)
    nrows = (n_feats + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.3 * nrows), squeeze=False)
    flat_axes = axes.ravel()

    palette = {"Normal (0)": "#3b82f6", "Fraud (1)": "#ef4444"}
    for ax, feat in zip(flat_axes, valid_features):
        r_val = float(df_plot[feat].corr(df_plot[TARGET_COL]))
        sns.boxplot(
            data=df_plot,
            x="ClassLabel",
            y=feat,
            hue="ClassLabel",
            order=["Normal (0)", "Fraud (1)"],
            hue_order=["Normal (0)", "Fraud (1)"],
            palette=palette,
            legend=False,
            ax=ax,
            flierprops={"marker": ".", "alpha": 0.25, "markersize": 3},
        )
        ax.set_xlabel("")
        ax.set_ylabel(feat)
        ax.set_title(f"{feat} vs Class (r = {r_val:+.3f})", fontweight="bold", fontsize=11)

    for ax in flat_axes[n_feats:]:
        ax.axis("off")

    fig.suptitle(
        "Class-Wise Distributions of Top Correlated PCA Features (Training Split Only)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_fig, dpi=200)
    plt.close(fig)
    return output_fig


def _identify_highlighted_mask(
    X_sub: pd.DataFrame,
    y_sub: np.ndarray,
    X_train_scaled: pd.DataFrame,
    sample_indices: Optional[np.ndarray],
    fn_indices: Optional[Sequence[int]],
) -> np.ndarray:
    """Identify rows in X_sub corresponding to provided FN/hard fraud indices."""
    mask = np.zeros(len(X_sub), dtype=bool)
    if not fn_indices:
        return mask

    fn_set = set(int(i) for i in fn_indices)
    if sample_indices is not None:
        sub_orig_idx = X_train_scaled.index[sample_indices]
        return np.asarray([int(idx) in fn_set for idx in sub_orig_idx], dtype=bool)

    matched_orig = X_train_scaled.loc[X_train_scaled.index.isin(fn_set)]
    if matched_orig.empty:
        return mask

    fn_coords = set(map(tuple, np.round(matched_orig.values, 6)))
    for i, (row_vals, label) in enumerate(zip(X_sub.values, y_sub)):
        if label == 1 and tuple(np.round(row_vals, 6)) in fn_coords:
            mask[i] = True
    return mask


def plot_dimensionality_reduction(
    X_train_scaled: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    output_fig: Optional[Path] = None,
    resampler_name: str = "rus",
    fn_indices: Optional[Sequence[int]] = None,
    max_samples: int = 2500,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Project a resampled training subset into 2D using t-SNE, PCA, and TruncatedSVD."""
    output_fig = Path(output_fig) if output_fig else (FIGURES_DIR / "dimensionality_reduction_tsne_pca_svd.png")
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    X_sub, y_sub_s, sample_indices = _resample_training_data(
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        resampler_name=resampler_name,
        sampling_strategy=sampling_strategy,
        random_state=random_state,
    )
    y_sub = y_sub_s.values

    if len(X_sub) > max_samples:
        fraud_pos = np.where(y_sub == 1)[0]
        normal_pos = np.where(y_sub == 0)[0]
        rng = np.random.RandomState(random_state)
        keep_n = max(1, max_samples - len(fraud_pos))
        chosen_norm = rng.choice(normal_pos, size=min(keep_n, len(normal_pos)), replace=False)
        keep_pos = np.sort(np.concatenate([chosen_norm, fraud_pos]))
        X_sub = X_sub.iloc[keep_pos].reset_index(drop=True)
        y_sub = y_sub[keep_pos]
        if sample_indices is not None:
            sample_indices = sample_indices[keep_pos]

    fn_mask = _identify_highlighted_mask(X_sub, y_sub, X_train_scaled, sample_indices, fn_indices)

    X_vals = X_sub.values
    perplexity = min(30.0, max(2.0, (len(X_vals) - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        n_jobs=-1,
        random_state=random_state,
    )
    pca = PCA(n_components=2, random_state=random_state)
    svd = TruncatedSVD(n_components=2, random_state=random_state)

    emb_tsne = tsne.fit_transform(X_vals)
    emb_pca = pca.fit_transform(X_vals)
    emb_svd = svd.fit_transform(X_vals)

    pca_var = float(pca.explained_variance_ratio_.sum() * 100.0)
    svd_var = float(svd.explained_variance_ratio_.sum() * 100.0)

    projections = [
        (emb_tsne, f"t-SNE (perplexity={perplexity:.1f})"),
        (emb_pca, f"PCA (Explained Var: {pca_var:.1f}%)"),
        (emb_svd, f"TruncatedSVD (Explained Var: {svd_var:.1f}%)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    normal_mask = y_sub == 0
    fraud_only_mask = (y_sub == 1) & (~fn_mask)

    for ax, (coords, title) in zip(axes, projections):
        ax.scatter(
            coords[normal_mask, 0],
            coords[normal_mask, 1],
            s=22,
            alpha=0.45,
            color="#3b82f6",
            label=f"Normal (0, n={int(normal_mask.sum())})",
        )
        if fraud_only_mask.any():
            ax.scatter(
                coords[fraud_only_mask, 0],
                coords[fraud_only_mask, 1],
                s=55,
                alpha=0.9,
                color="#ef4444",
                edgecolor="black",
                linewidth=0.6,
                label=f"Fraud (1, n={int(fraud_only_mask.sum())})",
            )
        if fn_mask.any():
            ax.scatter(
                coords[fn_mask, 0],
                coords[fn_mask, 1],
                s=110,
                marker="X",
                color="#f59e0b",
                edgecolor="black",
                linewidth=0.8,
                zorder=5,
                label=f"Missed/Hard Fraud FN (n={int(fn_mask.sum())})",
            )
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.legend(fontsize=8, loc="best")

    r_display = RESAMPLER_DISPLAY_NAMES.get(resampler_name.lower(), resampler_name.upper())
    fig.suptitle(
        f"2D Clustering Diagnostics on {r_display} Training Subset (n={len(X_vals):,}, ratio={sampling_strategy})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_fig, dpi=200)
    plt.close(fig)
    return output_fig


def plot_learning_curves(
    X_full: pd.DataFrame,
    y_full: Union[pd.Series, np.ndarray],
    resamplers: Tuple[str, ...] = ("none", "rus", "smote", "smote_tomek"),
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    output_fig: Optional[Path] = None,
    cv_splits: int = 5,
    train_sizes: Optional[Sequence[float]] = None,
    classifier_params: Optional[Dict[str, Any]] = None,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Plot leakage-free PR-AUC learning curves using StratifiedKFold + ImbPipeline."""
    output_fig = Path(output_fig) if output_fig else (FIGURES_DIR / "learning_curves_rf.png")
    output_fig.parent.mkdir(parents=True, exist_ok=True)

    y_arr = np.asarray(y_full).astype(int)
    n_pos = int((y_arr == 1).sum())
    actual_splits = min(cv_splits, max(2, n_pos // 2))
    cv = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)

    sizes = np.asarray(train_sizes if train_sizes is not None else [0.45, 0.58, 0.72, 0.86, 1.0], dtype=float)
    min_train_frauds = max(1, int(np.floor(n_pos * ((actual_splits - 1) / actual_splits) * float(sizes.min()))))

    parallel_outer = len(X_full) >= 2000
    lc_n_jobs = -1 if parallel_outer else 1
    eff_clf_params = dict(classifier_params) if classifier_params is not None else {}
    if parallel_outer:
        eff_clf_params.setdefault("n_jobs", 1)

    n_res = len(resamplers)
    ncols = min(2, n_res)
    nrows = (n_res + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 4.8 * nrows), squeeze=False)
    flat_axes = axes.ravel()

    for ax, r_name in zip(flat_axes, resamplers):
        r_key = r_name.lower()
        r_params: Dict[str, Any] = {}
        if r_key not in _NO_RESAMPLE_KEYS:
            safe_kw = _safe_resampler_kwargs(
                r_key=r_key,
                y_arr=y_arr,
                sampling_strategy=sampling_strategy,
                random_state=random_state,
                min_minority_count=min_train_frauds,
            )
            safe_kw.pop("random_state", None)
            r_params.update(safe_kw)
            if parallel_outer:
                if r_key == "smote_tomek" and "tomek" not in r_params:
                    from imblearn.under_sampling import TomekLinks

                    r_params["tomek"] = TomekLinks(sampling_strategy="all", n_jobs=1)
                elif r_key == "smote_enn" and "enn" not in r_params:
                    from imblearn.under_sampling import EditedNearestNeighbours

                    r_params["enn"] = EditedNearestNeighbours(sampling_strategy="all", n_jobs=1)
                elif r_key == "nearmiss":
                    r_params.setdefault("n_jobs", 1)

        eff_strategy = r_params.pop("sampling_strategy", sampling_strategy)
        pipeline = build_fraud_pipeline(
            resampler_name=r_name,
            classifier_name="random_forest",
            resampler_params=r_params,
            classifier_params=eff_clf_params or None,
            sampling_strategy=eff_strategy,
            preprocessor=FraudDataPreprocessor(),
            random_state=random_state,
        )

        train_sizes_abs, train_scores, val_scores = learning_curve(
            estimator=pipeline,
            X=X_full,
            y=y_arr,
            cv=cv,
            train_sizes=sizes,
            scoring="average_precision",
            shuffle=True,
            random_state=random_state,
            n_jobs=lc_n_jobs,
            error_score="raise",
        )

        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)

        ax.plot(train_sizes_abs, train_mean, "o-", color="#3b82f6", lw=2.0, label="Train PR-AUC")
        ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#3b82f6")

        ax.plot(train_sizes_abs, val_mean, "s-", color="#ef4444", lw=2.0, label="CV Validation PR-AUC")
        ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#ef4444")

        r_display = RESAMPLER_DISPLAY_NAMES.get(r_key, r_name.upper())
        ax.set_title(
            f"{r_display} (Final Val PR-AUC = {val_mean[-1]:.4f})",
            fontweight="bold",
            fontsize=11,
        )
        ax.set_xlabel("Training Fold Samples (Before Resampling)")
        ax.set_ylabel("PR-AUC (Average Precision)")
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower right", fontsize=8.5)

    for ax in flat_axes[n_res:]:
        ax.axis("off")

    fig.suptitle(
        f"Leakage-Free Learning Curves (Fixed Random Forest | {actual_splits}-Fold Stratified CV | PR-AUC)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_fig, dpi=200)
    plt.close(fig)
    return output_fig


def generate_all_diagnostics(
    n_samples: int = DATASET_SAMPLE_SIZE,
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Path]:
    """Run all 4 diagnostic visualizations on the 20,000-sample dataset."""
    df = load_raw_data(n_samples=n_samples, auto_generate_mock=True)
    X_train_scaled, _, y_train, _, _ = prepare_train_test_split(df, random_state=random_state)

    fn_indices: Optional[Sequence[int]] = None
    if FN_ERROR_ANALYSIS_FILE.exists():
        fn_df = pd.read_csv(FN_ERROR_ANALYSIS_FILE)
        if {"tx_index", "missed_count"}.issubset(fn_df.columns):
            fn_indices = fn_df.loc[fn_df["missed_count"] > 0, "tx_index"].astype(int).tolist()

    X_full = df.drop(columns=[TARGET_COL])
    y_full = df[TARGET_COL].astype(int)

    outputs = {
        "correlation_comparison": plot_correlation_comparison(
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            resampler_name="smote",
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        ),
        "feature_boxplots": plot_feature_boxplots(
            X_train_scaled=X_train_scaled,
            y_train=y_train,
        ),
        "dimensionality_reduction": plot_dimensionality_reduction(
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            sampling_strategy=sampling_strategy,
            fn_indices=fn_indices,
            random_state=random_state,
        ),
        "learning_curves": plot_learning_curves(
            X_full=X_full,
            y_full=y_full,
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        ),
    }
    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    generated = generate_all_diagnostics()
    for name, path in generated.items():
        print(f"[DIAGNOSTICS] {name}: {path}")
