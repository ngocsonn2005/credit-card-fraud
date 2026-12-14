# Nghiên cứu so sánh các phương pháp xử lý mất cân bằng dữ liệu trong phát hiện gian lận thẻ tín dụng

> **Đề tài tốt nghiệp**: Trích xuất **20,000 giao dịch thực tế** từ bộ dữ liệu `mlg-ulb/creditcardfraud` (tỷ lệ mất cân bằng **1 : 570**, chỉ **35 ca gian lận / 0.175%**), **cố định mô hình Random Forest** (`scikit-learn`) và nghiên cứu chuyên sâu hiệu quả của **Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek** bằng thư viện `imbalanced-learn` theo **Recall, F1-score, PR-AUC**.

---

## 1. Trọng Tâm Xử Lý Mất Cân Bằng (Core Imbalance-Handling Design)

1. **Thẩm định chuẩn cho tập cực lệch (Stratified 5-Fold CV In-Fold Resampling):**
   - Với 20,000 mẫu phân tầng, tập dữ liệu chỉ có **35 ca gian lận**. Chia hold-out 80/20 chỉ còn 7 ca Test (sai 1 ca làm Recall nhảy ±14.3%).
   - Dự án mặc định dùng **Stratified 5-Fold Cross-Validation** (`--eval-mode cv`), bọc cả `FraudDataPreprocessor` (`RobustScaler`) và `resampler` vào trong `imblearn.pipeline.Pipeline` để đánh giá toàn bộ 35 ca gian lận out-of-fold mà **tuyệt đối không rò rỉ dữ liệu**.
2. **Khảo sát độ nhạy tỷ lệ `sampling_strategy` (`0.05 → 1.0`):**
   - Ép cân bằng mặc định `1:1` từ chỉ ~28 ca gian lận trong fold train buộc RUS phải loại 99.8% dữ liệu hợp lệ, hoặc SMOTE/ADASYN sinh ~570 lần mẫu giả.
   - Hệ thống hỗ trợ tùy chỉnh và khảo sát hàng loạt (`--ratio-study`) các tỷ lệ `0.05, 0.1, 0.25, 0.5, 1.0` để tìm điểm cân bằng tối ưu cho `Recall`, `F1-score`, `PR-AUC`.
3. **Phân tích cơ chế mẫu & Ngưỡng quyết định:**
   - Trực quan hóa không gian mẫu gốc vs mẫu tổng hợp (Synthetic) của SMOTE/ADASYN/SMOTE-Tomek và đếm số cặp Tomek Links bị loại bỏ.
   - Tính đường cong **Threshold Sensitivity (`0.10 → 0.90`)** và đối chiếu phương pháp ở tầng dữ liệu (Resampling) với tầng thuật toán (`class_weight="balanced"`).

---

## 2. Cấu Trúc Dự Án (Project Architecture)

```text
credit-card-fraud/
├── data/
│   ├── raw/                  # creditcard.csv (20,000 mẫu phân tầng thực tế) & sample_transactions.csv
│   └── processed/            # Dữ liệu sau xử lý (nếu lưu)
├── examples/
│   └── imbalance_handling_example.py  # Ví dụ độc lập imbalanced-learn (so sánh ratio 0.1 vs 1.0 trên 5-Fold CV)
├── notebooks/
│   └── fraud_imbalance_study.ipynb    # Notebook thực nghiệm toàn diện (EDA chống rò rỉ, t-SNE/PCA/SVD, RUS/NearMiss/SMOTE/ADASYN/SMOTE-Tomek, Learning Curves)
├── src/
│   ├── __init__.py           # Package init
│   ├── config.py             # Cấu hình 20,000 mẫu, CV_N_SPLITS=5, SAMPLING_RATIOS, RF cố định
│   ├── data_loader.py        # Tải mlg-ulb/creditcardfraud & trích xuất 20,000 mẫu phân tầng
│   ├── preprocessor.py       # FraudDataPreprocessor (tương thích sklearn/imblearn Pipeline, RobustScaler)
│   ├── models.py             # Registry Plug & Play (None, RUS, NearMiss, SMOTE, ADASYN, SMOTE-Tomek, Class-Weighted)
│   ├── diagnostics.py        # Trực quan hóa chống rò rỉ (Correlation, Boxplots, t-SNE/PCA/SVD, Learning Curves)
│   └── evaluate.py           # Stratified K-Fold CV, Sampling Ratio Study, Threshold Tuning, Geometry Diagnostics
├── results/
│   ├── figures/              # benchmark_comparison.png, pr_curves_comparison.png, sampling_ratio_sensitivity.png, threshold_sensitivity.png
│   ├── metrics/              # comparison_metrics.csv, sampling_ratio_study.csv, threshold_sensitivity.csv
│   └── models/               # preprocessor.joblib & best_model.joblib
├── app.py                    # Giao diện Imbalance Lab (Streamlit): EDA, Benchmark, Deep Dive Resampling, Live & Batch Test
├── main.py                   # CLI thực nghiệm (--run-all, --ratio-study, --sampling-strategy, --eval-mode, --example)
└── requirements.txt          # Thư viện phụ thuộc
```

---

## 3. Hướng Dẫn Chạy Nhanh

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Giao diện Dòng lệnh (CLI)

| Câu lệnh | Mô tả |
| :--- | :--- |
| `python main.py --download-data` | Tải bộ dữ liệu thực tế `mlg-ulb/creditcardfraud` và lấy **20,000 mẫu phân tầng**. |
| `python main.py --example` | Chạy **ví dụ xử lý mất cân bằng** độc lập (`examples/imbalance_handling_example.py`). |
| `python main.py --run-all` | Chạy Benchmark bằng **Repeated Stratified 5x3-Fold CV**, Nested Threshold Tuning, Calibration & Cost-Sensitive (`Amount`) + FN Error Analysis. |
| `python main.py --run-all --cv-repeats 1` | Chạy Benchmark nhanh với 1 lần Stratified 5-Fold CV. |
| `python main.py --run-all --sampling-strategy 1.0` | Chạy Benchmark với tỷ lệ ép cân bằng **1:1 (auto)**. |
| `python main.py --run-all --eval-mode holdout` | Chạy Benchmark trên 1 lần chia Hold-out **80/20**. |
| `python main.py --ratio-study` | Khảo sát độ nhạy 5 tỷ lệ (`0.05, 0.1, 0.25, 0.5, 1.0`) qua 5-Fold CV với **Random Forest cố định**. |
| `python main.py --k-study` | Khảo sát tham số `k_neighbors` (`3, 5, 7`) cho SMOTE, Borderline-SMOTE và ADASYN. |

### Chạy Giao diện Web Streamlit
```bash
streamlit run app.py
```

### Notebook Thực Nghiệm & Module Chẩn Đoán (`src/diagnostics.py`)
- **Notebook nghiên cứu (`notebooks/fraud_imbalance_study.ipynb`)**: Tổng hợp quy trình thực nghiệm không rò rỉ dữ liệu trên 20,000 mẫu phân tầng với `RandomForestClassifier` cố định (Accuracy Paradox, EDA & cảnh báo lỗi xóa IQR mù quáng, đối chiếu `RUS`, `NearMiss (v1)`, `SMOTE`, `ADASYN`, `SMOTE-Tomek`, `Class-Weighted RF` ở tỷ lệ `0.1` vs `1.0`, đường cong PR-AUC, Confusion Matrix và Learning Curves).
  ```bash
  jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_imbalance_study.ipynb
  ```
- **Module trực quan hóa chống rò rỉ (`src/diagnostics.py`)**: Cung cấp 4 hàm tái sử dụng (`plot_correlation_comparison`, `plot_feature_boxplots`, `plot_dimensionality_reduction`, `plot_learning_curves`) chỉ thao tác trên tập Train/CV fold và xuất trực tiếp 4 biểu đồ (`correlation_matrix_comparison.png`, `feature_boxplots_top_pca.png`, `dimensionality_reduction_tsne_pca_svd.png`, `learning_curves_rf.png`) vào `results/figures/`:
  ```bash
  python -m src.diagnostics
  ```
