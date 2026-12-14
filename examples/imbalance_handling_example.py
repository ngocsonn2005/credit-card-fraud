"""Ví dụ xử lý mất cân bằng dữ liệu bằng Imbalanced-learn (Standalone Example).

Minh họa trực tiếp trọng tâm xử lý mất cân bằng:
1. Nạp 20,000 giao dịch thực tế từ mlg-ulb/creditcardfraud (~0.175% gian lận, tỷ lệ 1 : 570).
2. Cố định mô hình Random Forest và bọc toàn bộ RobustScaler + Resampler trong ImbPipeline
   của Stratified 5-Fold Cross-Validation (đánh giá toàn bộ 35 ca gian lận, chống rò rỉ dữ liệu).
3. So sánh Baseline với 4 kỹ thuật (Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek)
   ở cả tỷ lệ điều tiết (sampling_strategy=0.1) và tỷ lệ ép cân bằng 1:1 (sampling_strategy=1.0).
4. In phân bố lớp trước/sau khi lấy mẫu và đối chiếu Recall, F1-score, PR-AUC.
"""

import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import EditedNearestNeighbours, RandomUnderSampler, TomekLinks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from src.config import DATASET_SAMPLE_SIZE, RANDOM_STATE, TARGET_COL
from src.data_loader import load_raw_data
from src.preprocessor import FraudDataPreprocessor


def run_imbalance_example() -> pd.DataFrame:
    """Chạy ví dụ xử lý mất cân bằng bằng imbalanced-learn với Random Forest cố định."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # 1. Nạp 20,000 dữ liệu thực tế từ mlg-ulb/creditcardfraud
    df = load_raw_data(n_samples=DATASET_SAMPLE_SIZE)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    full_counts = Counter(y)
    print("\n=== ĐỘ MẤT CÂN BẰNG DỮ LIỆU BAN ĐẦU (20,000 MẪU) ===")
    print(
        f"Class 0 (Hợp lệ): {full_counts[0]:,} | Class 1 (Gian lận): {full_counts[1]:,} "
        f"| Tỷ lệ 1 : {full_counts[0] // max(full_counts[1], 1)}"
    )

    # 2. Cố định mô hình phân loại Random Forest
    def make_rf():
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=14,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    # 3. Các cấu hình xử lý mất cân bằng bằng imbalanced-learn
    configs = [
        ("Baseline (None)", "N/A", lambda: None, make_rf),
        ("RUS (ratio=0.1)", "0.1 (1:10)", lambda: RandomUnderSampler(sampling_strategy=0.1, random_state=RANDOM_STATE), make_rf),
        ("SMOTE (ratio=0.1)", "0.1 (1:10)", lambda: SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE), make_rf),
        ("Borderline-SMOTE (0.1)", "0.1 (1:10)", lambda: BorderlineSMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE), make_rf),
        ("ADASYN (ratio=0.1)", "0.1 (1:10)", lambda: ADASYN(sampling_strategy=0.1, random_state=RANDOM_STATE), make_rf),
        ("SMOTE-Tomek all (0.1)", "0.1 (1:10)", lambda: SMOTETomek(sampling_strategy=0.1, tomek=TomekLinks(sampling_strategy="all"), random_state=RANDOM_STATE), make_rf),
        ("SMOTE-ENN (0.1)", "0.1 (1:10)", lambda: SMOTEENN(sampling_strategy=0.1, enn=EditedNearestNeighbours(sampling_strategy="all"), random_state=RANDOM_STATE), make_rf),
        ("Balanced RF (Ensemble)", "1:1/tree", lambda: None, lambda: BalancedRandomForestClassifier(n_estimators=100, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1)),
        ("RUS (ratio=1.0)", "1.0 (1:1)", lambda: RandomUnderSampler(sampling_strategy=1.0, random_state=RANDOM_STATE), make_rf),
        ("SMOTE (ratio=1.0)", "1.0 (1:1)", lambda: SMOTE(sampling_strategy=1.0, random_state=RANDOM_STATE), make_rf),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    print("\n=== KẾT QUẢ XỬ LÝ MẤT CÂN BẰNG (STRATIFIED 5-FOLD CV | CỐ ĐỊNH RANDOM FOREST) ===")
    for name, ratio_label, make_sampler, make_clf in configs:
        oof_prob = np.zeros(len(y), dtype=float)
        oof_pred = np.zeros(len(y), dtype=int)
        after_counts = None

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
            X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
            X_va = X.iloc[va_idx]

            sampler = make_sampler()
            steps = [("scaler", FraudDataPreprocessor())]
            if sampler is not None:
                if fold_idx == 0:
                    X_tr_scaled = FraudDataPreprocessor().fit_transform(X_tr)
                    _, y_res = sampler.fit_resample(X_tr_scaled, y_tr)
                    after_counts = Counter(y_res)
                steps.append(("resampler", make_sampler()))
            elif fold_idx == 0:
                after_counts = Counter(y_tr)

            steps.append(("classifier", make_clf()))
            pipeline = ImbPipeline(steps=steps)
            pipeline.fit(X_tr, y_tr)

            oof_pred[va_idx] = pipeline.predict(X_va)
            oof_prob[va_idx] = pipeline.predict_proba(X_va)[:, 1]

        rows.append(
            {
                "Phương pháp": name,
                "Tỷ lệ Resample": ratio_label,
                "Train C0 (Sau)": after_counts[0],
                "Train C1 (Sau)": after_counts[1],
                "Recall": round(float(recall_score(y, oof_pred, pos_label=1, zero_division=0)), 4),
                "F1-score": round(float(f1_score(y, oof_pred, pos_label=1, zero_division=0)), 4),
                "PR-AUC": round(float(average_precision_score(y, oof_prob)), 4),
                "Precision": round(float(precision_score(y, oof_pred, pos_label=1, zero_division=0)), 4),
            }
        )

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    run_imbalance_example()
