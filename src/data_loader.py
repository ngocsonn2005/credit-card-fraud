"""Data Loader module for loading and stratified sampling of Credit Card Fraud dataset."""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    RAW_DATA_FILE,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLE_DATA_FILE,
    KAGGLE_DATASET_NAME,
    OPENML_PARQUET_URL,
    DATASET_SAMPLE_SIZE,
    FEATURE_COLS,
    PCA_COLS,
    TARGET_COL,
    RANDOM_STATE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RAW_PARQUET_CACHE_FILE = PROCESSED_DATA_DIR / "creditcard_raw_cache.parquet"
RAW_PARQUET_CACHE_META = PROCESSED_DATA_DIR / "creditcard_raw_cache.meta.json"


def _clear_raw_cache() -> None:
    """Remove stale Parquet cache files for RAW_DATA_FILE if present."""
    for p in (RAW_PARQUET_CACHE_FILE, RAW_PARQUET_CACHE_META):
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def _is_raw_data_file(file_path: Path) -> bool:
    """Check whether file_path points to the canonical RAW_DATA_FILE."""
    try:
        return file_path.resolve() == RAW_DATA_FILE.resolve()
    except OSError:
        return False


def stratified_subsample(
    df: pd.DataFrame,
    n_samples: int = DATASET_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Take a stratified subsample of n_samples rows preserving original Class ratio."""
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    if n_samples is None or len(df) <= n_samples:
        return df.reset_index(drop=True)

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=n_samples,
        random_state=random_state,
    )
    sample_idx, _ = next(splitter.split(df, df[TARGET_COL]))
    sampled_df = df.iloc[sample_idx].sort_index().reset_index(drop=True)
    logger.info(
        f"Stratified subsample: {len(df):,} -> {len(sampled_df):,} rows "
        f"(Frauds: {int(sampled_df[TARGET_COL].sum())}, "
        f"{sampled_df[TARGET_COL].mean() * 100:.3f}%)"
    )
    return sampled_df


def _save_sample_transactions(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> None:
    """Save 10 normal + 10 fraud rows to SAMPLE_DATA_FILE for quick inference testing."""
    normal_df = df[df[TARGET_COL] == 0].head(10)
    fraud_df = df[df[TARGET_COL] == 1].head(10)
    sample_df = (
        pd.concat([normal_df, fraud_df])
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    SAMPLE_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(SAMPLE_DATA_FILE, index=False)
    logger.info(f"Saved sample transactions for UI testing at: {SAMPLE_DATA_FILE}")


def _download_from_kaggle(target_dir: Path) -> pd.DataFrame:
    """Download raw creditcard.csv via Kaggle API (requires ~/.kaggle/kaggle.json)."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(KAGGLE_DATASET_NAME, path=str(target_dir), unzip=True)
    csv_path = target_dir / "creditcard.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Kaggle download completed but {csv_path} was not found.")
    return pd.read_csv(csv_path)


def _download_from_openml_mirror() -> pd.DataFrame:
    """Download the exact ULB Credit Card Fraud dataset (OpenML id=1597) without API keys."""
    logger.info(f"Downloading real ULB Credit Card Fraud dataset from OpenML mirror: {OPENML_PARQUET_URL}")
    df = pd.read_parquet(OPENML_PARQUET_URL)
    expected_cols = FEATURE_COLS + [TARGET_COL]
    df = df[expected_cols].copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def download_kaggle_dataset(
    target_dir: Optional[Path] = None,
    n_samples: Optional[int] = DATASET_SAMPLE_SIZE,
    overwrite: bool = False,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Download the real Credit Card Fraud dataset (mlg-ulb/creditcardfraud) and save stratified sample.

    Tries Kaggle API first if credentials exist; otherwise downloads the exact
    public ULB Credit Card Fraud mirror from OpenML (284,807 transactions, 492 frauds),
    then performs stratified subsampling to `n_samples` (default: 20,000 rows).
    """
    target_dir = target_dir or RAW_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "creditcard.csv"

    if csv_path.exists() and not overwrite:
        logger.info(f"Dataset already exists at: {csv_path}")
        return csv_path

    df_full = None
    try:
        logger.info(f"Attempting download via Kaggle API ({KAGGLE_DATASET_NAME})...")
        df_full = _download_from_kaggle(target_dir)
    except Exception as kaggle_err:
        logger.info(f"Kaggle API unavailable ({kaggle_err}). Switching to public OpenML ULB mirror...")
        df_full = _download_from_openml_mirror()

    logger.info(
        f"Downloaded full real dataset: {len(df_full):,} rows, "
        f"Frauds: {int(df_full[TARGET_COL].astype(int).sum()):,} "
        f"({df_full[TARGET_COL].astype(int).mean() * 100:.3f}%)"
    )

    df_out = stratified_subsample(df_full, n_samples=n_samples, random_state=random_state)
    df_out.to_csv(csv_path, index=False)
    if _is_raw_data_file(csv_path):
        _clear_raw_cache()
    _save_sample_transactions(df_out, random_state=random_state)
    logger.info(f"Saved real dataset ({len(df_out):,} rows) to: {csv_path}")
    return csv_path


def generate_mock_dataset(
    output_path: Optional[Path] = None,
    n_samples: int = DATASET_SAMPLE_SIZE,
    fraud_ratio: float = 0.0017,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Generate a fallback synthetic dataset matching the exact schema for offline smoke tests."""
    output_path = output_path or RAW_DATA_FILE
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(random_state)
    logger.info(f"Generating fallback synthetic dataset ({n_samples} transactions, ~{fraud_ratio*100:.2f}% fraud)...")

    n_fraud = max(int(n_samples * fraud_ratio), 30)
    n_normal = n_samples - n_fraud

    normal_pca = rng.normal(loc=0.0, scale=1.0, size=(n_normal, len(PCA_COLS)))
    normal_time = np.sort(rng.uniform(0, 172800, size=n_normal))
    normal_amount = rng.exponential(scale=88.0, size=n_normal)
    normal_class = np.zeros(n_normal, dtype=int)

    fraud_pca = rng.normal(loc=0.0, scale=1.8, size=(n_fraud, len(PCA_COLS)))
    fraud_pca[:, 3] += 3.5
    fraud_pca[:, 9] -= 4.0
    fraud_pca[:, 10] += 3.0
    fraud_pca[:, 11] -= 4.5
    fraud_pca[:, 13] -= 5.0
    fraud_pca[:, 16] -= 4.0

    fraud_time = rng.uniform(0, 172800, size=n_fraud)
    fraud_amount = rng.exponential(scale=120.0, size=n_fraud)
    fraud_class = np.ones(n_fraud, dtype=int)

    pca_all = np.vstack([normal_pca, fraud_pca])
    time_all = np.concatenate([normal_time, fraud_time])
    amount_all = np.concatenate([normal_amount, fraud_amount])
    class_all = np.concatenate([normal_class, fraud_class])

    df = pd.DataFrame(pca_all, columns=PCA_COLS)
    df.insert(0, "Time", time_all)
    df["Amount"] = np.round(amount_all, 2)
    df[TARGET_COL] = class_all

    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    if _is_raw_data_file(output_path):
        _clear_raw_cache()
    _save_sample_transactions(df, random_state=random_state)
    return output_path


def load_raw_data(
    file_path: Optional[Path] = None,
    n_samples: Optional[int] = DATASET_SAMPLE_SIZE,
    auto_generate_mock: bool = True,
) -> pd.DataFrame:
    """Load credit card dataset from disk, downloading real data if absent.

    If the loaded CSV has more than `n_samples` rows (e.g., full 284,807 Kaggle file),
    a deterministic stratified sample of `n_samples` (default 20,000) rows is returned.
    """
    file_path = Path(file_path) if file_path else RAW_DATA_FILE

    if not file_path.exists():
        logger.warning(f"Data file not found at {file_path}. Attempting real dataset download...")
        try:
            download_kaggle_dataset(
                target_dir=file_path.parent,
                n_samples=n_samples,
                overwrite=True,
            )
        except Exception as err:
            if auto_generate_mock:
                logger.warning(f"Real download failed ({err}). Falling back to synthetic mock dataset...")
                generate_mock_dataset(file_path, n_samples=n_samples or DATASET_SAMPLE_SIZE)
            else:
                raise FileNotFoundError(
                    f"File {file_path} not found and real dataset download failed: {err}"
                ) from err

    logger.info(f"Loading data from: {file_path}")
    use_parquet_cache = _is_raw_data_file(file_path)
    df = None
    if use_parquet_cache and RAW_PARQUET_CACHE_FILE.exists() and RAW_PARQUET_CACHE_META.exists():
        try:
            stat = file_path.stat()
            meta = json.loads(RAW_PARQUET_CACHE_META.read_text(encoding="utf-8"))
            if meta.get("size") == stat.st_size and meta.get("mtime_ns") == stat.st_mtime_ns:
                df = pd.read_parquet(RAW_PARQUET_CACHE_FILE)
                df[TARGET_COL] = df[TARGET_COL].astype(int)
        except Exception:
            df = None

    if df is None:
        df = pd.read_csv(file_path)
        df[TARGET_COL] = df[TARGET_COL].astype(int)
        if use_parquet_cache:
            try:
                stat = file_path.stat()
                PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
                df.to_parquet(RAW_PARQUET_CACHE_FILE, index=False)
                RAW_PARQUET_CACHE_META.write_text(
                    json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}),
                    encoding="utf-8",
                )
            except Exception as cache_err:
                logger.debug(f"Could not write Parquet cache: {cache_err}")

    if n_samples is not None and len(df) > n_samples:
        df = stratified_subsample(df, n_samples=n_samples, random_state=RANDOM_STATE)

    logger.info(
        f"Loaded dataset: {df.shape[0]:,} rows, {df.shape[1]} columns. "
        f"Fraud count: {df[TARGET_COL].sum():,} ({df[TARGET_COL].mean()*100:.3f}%)"
    )
    return df
