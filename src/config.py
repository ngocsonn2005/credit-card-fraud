"""Central configuration file for paths, hyperparameters, and feature definitions."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = RESULTS_DIR / "models"

# Ensure directories exist
for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Dataset specifications
RAW_DATA_FILE = RAW_DATA_DIR / "creditcard.csv"
SAMPLE_DATA_FILE = RAW_DATA_DIR / "sample_transactions.csv"
PROCESSED_TRAIN_FILE = PROCESSED_DATA_DIR / "train.parquet"
PROCESSED_TEST_FILE = PROCESSED_DATA_DIR / "test.parquet"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessor.joblib"
BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_FILE = MODELS_DIR / "model_metadata.json"
METRICS_SUMMARY_FILE = METRICS_DIR / "comparison_metrics.csv"
RATIO_STUDY_FILE = METRICS_DIR / "sampling_ratio_study.csv"
THRESHOLD_STUDY_FILE = METRICS_DIR / "threshold_sensitivity.csv"
K_NEIGHBORS_STUDY_FILE = METRICS_DIR / "k_neighbors_study.csv"
FN_ERROR_ANALYSIS_FILE = METRICS_DIR / "fn_error_analysis.csv"
STAT_TEST_FILE = METRICS_DIR / "statistical_significance.csv"
FEATURE_IMPORTANCE_FILE = METRICS_DIR / "feature_importance_comparison.csv"

KAGGLE_DATASET_NAME = "mlg-ulb/creditcardfraud"
OPENML_PARQUET_URL = "https://openml.org/datasets/0000/1597/dataset_1597.pq"
DATASET_SAMPLE_SIZE = 20000

# Data features
TARGET_COL = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLS = [TIME_COL] + PCA_COLS + [AMOUNT_COL]

# Split, CV & Reproducibility settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_N_SPLITS = 5
CV_N_REPEATS = 3
INNER_CV_SPLITS = 3

# Cost-sensitive analysis (verification cost per False Positive alert, in USD)
FP_ADMIN_COST = 10.0

# Imbalanced-learn resampling configuration
DEFAULT_SAMPLING_STRATEGY = 0.1
SAMPLING_RATIOS = [0.05, 0.1, 0.25, 0.5, 1.0]
K_NEIGHBORS_VALUES = [3, 5, 7]

# Resampling methods to benchmark
BENCHMARK_RESAMPLERS = [
    "none",
    "rus",
    "smote",
    "borderline_smote",
    "adasyn",
    "smote_tomek",
    "smote_enn",
    "balanced_rf",
]

RESAMPLER_DISPLAY_NAMES = {
    "none": "Baseline (None)",
    "rus": "Random Undersampling",
    "nearmiss": "NearMiss (v1)",
    "smote": "SMOTE",
    "borderline_smote": "Borderline-SMOTE",
    "adasyn": "ADASYN",
    "smote_tomek": "SMOTE-Tomek",
    "smote_enn": "SMOTE-ENN",
    "balanced_rf": "Balanced Random Forest",
    "class_weight_balanced": "Class-Weighted (Algorithm-level)",
    "threshold_moving": "Threshold Moving (Nested Baseline)",
}

# Fixed classifier: Random Forest
DEFAULT_CLASSIFIER = "random_forest"
BENCHMARK_CLASSIFIERS = [DEFAULT_CLASSIFIER]

PRIMARY_METRICS = ["recall", "f1_score", "pr_auc"]
