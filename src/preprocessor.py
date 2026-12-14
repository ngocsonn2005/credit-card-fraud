"""Preprocessing module with RobustScaler and leakage-free stratified splitting."""

import logging
from pathlib import Path
from typing import Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler

from src.config import (
    TIME_COL,
    AMOUNT_COL,
    PCA_COLS,
    TARGET_COL,
    RANDOM_STATE,
    TEST_SIZE,
    PREPROCESSOR_FILE,
)

logger = logging.getLogger(__name__)


class FraudDataPreprocessor(BaseEstimator, TransformerMixin):
    """Handles scaling and data preparation ensuring zero data leakage.

    - Fits RobustScaler on 'Time' and 'Amount' using ONLY the training split.
    - Preserves V1..V28 (already PCA-transformed and scaled).
    - Compatible with scikit-learn / imblearn Pipeline for leakage-free Stratified K-Fold CV.
    """

    def __init__(self):
        self.time_scaler = RobustScaler()
        self.amount_scaler = RobustScaler()
        self.is_fitted = False
        self.feature_names = None

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FraudDataPreprocessor":
        """Fit scalers on training features only."""
        self.time_scaler = RobustScaler()
        self.amount_scaler = RobustScaler()
        if TIME_COL in X.columns:
            self.time_scaler.fit(X[[TIME_COL]])
        if AMOUNT_COL in X.columns:
            self.amount_scaler.fit(X[[AMOUNT_COL]])

        self.feature_names = [col for col in X.columns if col != TARGET_COL]
        self.is_fitted = True
        return self

    @staticmethod
    def _scale_column(scaler: RobustScaler, X: pd.DataFrame, col: str) -> np.ndarray:
        """Scale a single feature column directly via RobustScaler center_/scale_ to avoid DataFrame validation overhead."""
        center = getattr(scaler, "center_", None)
        scale = getattr(scaler, "scale_", None)
        if center is not None and scale is not None:
            vals = X[col].to_numpy(dtype=np.float64, copy=False)
            denom = float(scale[0]) if float(scale[0]) != 0.0 else 1.0
            return (vals - float(center[0])) / denom
        return scaler.transform(X[[col]]).ravel()

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features using fitted scalers."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")

        cols_data = {}
        scaled_time_col = f"scaled_{TIME_COL}"
        scaled_amount_col = f"scaled_{AMOUNT_COL}"

        if TIME_COL in X.columns:
            cols_data[scaled_time_col] = self._scale_column(self.time_scaler, X, TIME_COL)
        elif scaled_time_col in X.columns:
            cols_data[scaled_time_col] = X[scaled_time_col].to_numpy(copy=False)

        for col in PCA_COLS:
            if col in X.columns:
                cols_data[col] = X[col].to_numpy(copy=False)

        if AMOUNT_COL in X.columns:
            cols_data[scaled_amount_col] = self._scale_column(self.amount_scaler, X, AMOUNT_COL)
        elif scaled_amount_col in X.columns:
            cols_data[scaled_amount_col] = X[scaled_amount_col].to_numpy(copy=False)

        return pd.DataFrame(cols_data, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit on X and transform X."""
        return self.fit(X, y).transform(X)

    def save(self, filepath: Optional[Path] = None) -> Path:
        """Serialize preprocessor to disk."""
        filepath = filepath or PREPROCESSOR_FILE
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        logger.info(f"Preprocessor saved to {filepath}")
        return filepath

    @staticmethod
    def load(filepath: Optional[Path] = None) -> "FraudDataPreprocessor":
        """Load serialized preprocessor from disk."""
        filepath = filepath or PREPROCESSOR_FILE
        if not filepath.exists():
            raise FileNotFoundError(f"Preprocessor file not found at: {filepath}")
        return joblib.load(filepath)


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, FraudDataPreprocessor]:
    """Perform strict stratified train/test split and fit preprocessor on train only.

    Guarantees:
    1. Stratified split preserves exact fraud/normal ratio in both splits.
    2. Scaler is fit exclusively on training data (No Data Leakage).
    3. Test set is transformed using parameters learned strictly from train set.
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    logger.info(f"Performing Stratified Split (test_size={test_size}, random_state={random_state})...")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(sss.split(X, y))

    X_train_raw = X.iloc[train_idx].copy()
    y_train = y.iloc[train_idx].copy()

    X_test_raw = X.iloc[test_idx].copy()
    y_test = y.iloc[test_idx].copy()

    logger.info(f"Train set: {len(X_train_raw):,} samples (Frauds: {y_train.sum():,}, {y_train.mean()*100:.3f}%)")
    logger.info(f"Test set:  {len(X_test_raw):,} samples (Frauds: {y_test.sum():,}, {y_test.mean()*100:.3f}%)")

    # Fit preprocessor ON TRAIN ONLY
    preprocessor = FraudDataPreprocessor()
    preprocessor.fit(X_train_raw)

    X_train_scaled = preprocessor.transform(X_train_raw)
    X_test_scaled = preprocessor.transform(X_test_raw)

    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor
