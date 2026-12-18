# Giải Thích Chi Tiết & Ngắn Gọn Các Kết Quả Trong `fraud_imbalance_study.ipynb`

> **Mục đích khi chạy Notebook:** Trình bày toàn bộ quy trình nghiên cứu từng bước từ EDA, chứng minh nghịch lý Accuracy, kiểm tra chống rò rỉ dữ liệu cho tới huấn luyện so sánh 12 cấu hình và đối chiếu với kết quả benchmark chính trong một tài liệu tương tác duy nhất.

Tài liệu tổng hợp **toàn bộ kết quả chạy thực tế** qua từng cell của [fraud_imbalance_study.ipynb](file:///e:/DoAnTotNghiep/credit-card-fraud/notebooks/fraud_imbalance_study.ipynb) trên **20,000 giao dịch** (`mlg-ulb/creditcardfraud`) với mô hình cố định `RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)`.

---

## 1. Nạp Dữ Liệu, Thống Kê Mô Tả & Nghịch Lý Accuracy (Cells 02–04)

* **Thiết lập (`Cell 02`):** Tự động định vị `PROJECT_ROOT = E:\DoAnTotNghiep\credit-card-fraud` và `FIGURES_DIR = ...\results\figures`.
* **Tổng quan dữ liệu (`Cell 03`):** `20,000 rows × 31 columns`, `0` giá trị thiếu.
  * **Normal (`Class = 0`):** `19,965` (`99.825%`) | **Fraud (`Class = 1`):** `35` (`0.175%`) → Tỷ lệ mất cân bằng **`1 : 570.4 (~1 : 570)`**.
  * **Bảng 1 (`df.head(5)`):** Kiểm tra 5 giao dịch đầu tiên (`index 0–4`, đều `Class = 0`, `Time` từ `0.0s → 32.0s`, `Amount` từ `\$0.89 → \$149.62`, các biến `V1–V28` đã chuẩn hóa PCA quanh `0`).
  * **Bảng 2 (`describe().T` 7 cột trọng yếu trên 20,000 mẫu):**

| Biến | Mean | Std | Min | 25% | 50% (Median) | 75% | Max | Nhận xét trọng tâm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Time` | 94,899.16 | 47,363.26 | 0.00 | 54,633.00 | 84,644.00 | 139,188.75 | 172,768.00 | Trải dài ~48 giờ (2 ngày) |
| `Amount` | 86.28 | 217.82 | 0.00 | 5.34 | 21.60 | 75.96 | 6,511.00 | Lệch phải mạnh → cần `RobustScaler` |
| `V14` | -0.0040 | 0.9574 | -18.4938 | -0.4257 | 0.0511 | 0.4947 | 5.4927 | Đuôi âm rất sâu (tín hiệu Fraud) |
| `V12` | 0.0100 | 0.9890 | -17.2287 | -0.4021 | 0.1513 | 0.6232 | 3.9609 | Đuôi âm sâu bất thường |
| `V17` | 0.0048 | 0.8468 | -25.1628 | -0.4842 | -0.0587 | 0.4040 | 8.5382 | Đuôi âm sâu tới `-25.16` |
| `V10` | -0.0065 | 1.0968 | -24.5883 | -0.5397 | -0.0961 | 0.4536 | 11.7681 | Đuôi âm sâu tới `-24.59` |
| `Class` | 0.0018 | 0.0418 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | Cực lệch (`35 / 20,000 = 0.175%`) |

* **Minh họa Nghịch lý Accuracy (`Cell 04`):**

| Mô hình | Accuracy | Recall (Class 1) | F1-score (Class 1) | PR-AUC | Frauds Caught |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy All-Normal (Dự đoán toàn bộ `Class=0`) | **0.9982** | **0.0000** | **0.0000** | **0.0018** | **0 / 35** |

→ Chứng minh `Accuracy` vô nghĩa khi lệch `1 : 570`; bắt buộc dùng **Recall, F1-score, PR-AUC**.

---

## 2. Phân Bố Dữ Liệu & Chống Rò Rỉ Dữ Liệu (Cells 07–09)

![Phân bố lớp, Amount và Time](notebook_figures/01_eda_distributions.png)

* **Bảng so sánh `Amount` giữa 2 lớp (`Cell 07`):**

| Nhóm giao dịch | Count | Mean ($) | Median ($) | Std ($) | Max ($) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Normal (0)** | 19,965 | 86.2664 | 21.70 | 217.8744 | 6,511.00 |
| **Fraud (1)** | 35 | 96.1963 | 9.82 | 188.0386 | 730.86 |

* **Ý nghĩa biểu đồ:** Lớp `0` áp đảo tuyệt đối; `Amount` lệch phải mạnh (giao dịch gian lận có `median` nhỏ `\$9.82` nhưng `mean` cao `\$96.20`); `Time` có 2 chu kỳ ngày/đêm rõ rệt.
* **Chia tách 80/20 & Kiểm tra lọc ngoại lai IQR (`Cell 09`):**
  * **Train:** `16,000` mẫu (`15,972` Normal, `28` Fraud — `0.175%`). **Test:** `4,000` mẫu (`3,993` Normal, `7` Fraud — `0.175%`).
  * `RobustScaler` fit **duy nhất trên Train**: `Amount center = 21.12, scale = 69.91`.
  * **IQR Audit (`1.5×IQR` trên 28 ca Fraud của Train):** `V14` (`[-13.74, 2.60]`) gắn cờ **`5/28` ca**; `V12` (`[-22.63, 7.94]`) gắn cờ `0/28`; `V10` (`[-25.00, 10.64]`) gắn cờ `0/28` → Nếu lọc IQR mù quáng sẽ **xóa nhầm `5/28` ca Fraud thật**, nên đồ án giữ nguyên 100% dữ liệu.

---

## 3. Ma Trận Tương Quan & Boxplot PCA Trên Tập Train (Cell 11)

![So sánh ma trận tương quan trước và sau SMOTE](notebook_figures/02_correlation_matrix_comparison.png)

* **Tương quan (`Imbalanced n=16,000, Frauds=28` vs `SMOTE n=17,569, Frauds=1,597, ratio=0.1`):** Trên tập gốc, tương quan với `Class` bị làm mờ; sau `SMOTE (0.1)` trên Train, các cặp tương quan mạnh hiện rõ: âm ở `V14 (-0.78)`, `V12 (-0.75)`, `V17 (-0.72)` và dương ở `V4 (+0.66)`, `V11 (+0.65)`, `V2 (+0.51)`.

![Boxplot 6 đặc trưng PCA phân tách lớp tốt nhất](notebook_figures/03_feature_boxplots_top_pca.png)

* **Boxplot 6 đặc trưng hàng đầu:** Phân phối của `Fraud (1)` lệch rõ sang âm ở `V17 (r = -0.382)`, `V12 (r = -0.289)`, `V14 (r = -0.287)`, `V10 (r = -0.268)` và sang dương ở `V11 (r = +0.161)`, `V4 (r = +0.154)`.

---

## 4. Giảm Chiều 2D (`t-SNE`, `PCA`, `TruncatedSVD`) & Bảng Top 10 Ca FN (Cell 13)

![Giảm chiều 2D t-SNE, PCA, TruncatedSVD gắn với các ca FN](notebook_figures/04_dimensionality_reduction_tsne_pca_svd.png)

* **Trực quan hóa 2D (`RUS ratio=0.1`, `n=308`: `280` Normal, `16` Fraud dễ bắt, `12` FN dấu `X` cam):** `PCA` giữ `70.3%` phương sai, `TruncatedSVD` giữ `70.2%`. Phần lớn Fraud tách cụm riêng, nhưng các ca FN nằm lẫn vào đám mây `Normal (0)`.
* **Bảng Top 10 ca gian lận bị bỏ sót (`fn_error_analysis.csv` — tổng `35` ca Fraud, `14` ca từng bị ≥1/9 phương pháp bỏ sót):**

| `tx_index` | Amount ($) | V14 | V12 | V17 | V10 | Bị sót | Dist Normal | Dist Fraud | Chẩn đoán hình học |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| **3943** | 0.76 | -1.044 | 0.655 | 1.143 | -0.586 | **9/9** | 0.440 | 6.136 | Overlap (Lẫn sâu vào cụm Class 0) |
| **13410** | 7.18 | 0.275 | -0.709 | 0.473 | 1.714 | **9/9** | 3.635 | 6.899 | Overlap (Lẫn sâu vào cụm Class 0) |
| **10170** | 323.77 | -1.509 | 1.000 | 2.270 | -2.070 | **9/9** | 4.777 | 10.176 | Overlap (Lẫn sâu vào cụm Class 0) |
| **8628** | 1.00 | -4.684 | -0.945 | 4.134 | -2.101 | **8/9** | 2.569 | 6.136 | Overlap (Lẫn sâu vào cụm Class 0) |
| **18345** | 45.51 | -6.066 | -3.502 | 0.334 | -2.223 | 3/9 | 6.928 | 6.058 | Thuộc cụm Fraud đặc trưng |
| **10884** | 0.01 | 0.797 | -9.128 | -13.033 | -24.588 | 2/9 | 63.064 | 38.823 | Outlier / Cô lập |
| **1153** | 730.86 | -3.182 | -3.835 | -5.841 | -3.651 | 2/9 | 7.720 | 8.451 | Vùng biên sát Class 0 |
| **4110** | 19.73 | -3.455 | -3.530 | -7.140 | -2.496 | 2/9 | 4.266 | 4.483 | Vùng biên sát Class 0 |
| **12943** | 25.00 | -5.749 | -3.273 | -2.705 | -3.216 | 1/9 | 7.181 | 6.350 | Thuộc cụm Fraud đặc trưng |
| **14280** | 0.00 | -10.516 | -4.548 | 0.463 | -4.070 | 1/9 | 8.870 | 4.677 | Thuộc cụm Fraud đặc trưng |

→ **4 ca cứng đầu nhất** (`#3943, #13410, #10170, #8628`) có khoảng cách tới `Normal` gần hơn hẳn tới `Fraud`, giải thích vì sao không thể đạt `Recall = 100%` mà không gây bùng nổ cảnh báo giả.

---

## 5. So Sánh 12 Cấu Hình Trên Stratified 5-Fold CV (Cells 16–17)

| Phương pháp | Tỷ lệ | Train C0 → Sau | Train C1 → Sau | Recall | F1-score | PR-AUC | Precision | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (None)** | N/A | 15,972 | 28 | 0.7429 | 0.8125 | 0.7848 | 0.8966 | 26 / 3 / 9 |
| **Class-Weighted** | balanced | 15,972 | 28 | 0.7429 | 0.8254 | 0.8017 | **0.9286** | 26 / 2 / 9 |
| **Random Undersampling** | 0.10 | 280 | 28 | 0.8857 | 0.7126 | 0.8123 | 0.5962 | 31 / 21 / 4 |
| **NearMiss (v1)** | 0.10 | 280 | 28 | 0.8857 | 0.2594 | 0.8010 | 0.1520 | 31 / 173 / 4 |
| **SMOTE** | 0.10 | 15,972 | 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 | 31 / 4 / 4 |
| **ADASYN** | 0.10 | 15,972 | 1,596 | 0.8571 | 0.8824 | **0.8209** | 0.9091 | 30 / 3 / 5 |
| **SMOTE-Tomek** | 0.10 | 15,972 | 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 | 31 / 4 / 4 |
| **Random Undersampling** | 1.00 | 28 | 28 | 0.8857 | 0.2263 | 0.8008 | 0.1297 | 31 / 208 / 4 |
| **NearMiss (v1)** | 1.00 | 28 | 28 | **0.9143** | 0.0131 | 0.7548 | 0.0066 | 32 / 4,809 / 3 |
| **SMOTE** | 1.00 | 15,972 | 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 | 29 / 3 / 6 |
| **ADASYN** | 1.00 | 15,972 | 15,974 | 0.7143 | 0.7937 | 0.7688 | 0.8929 | 25 / 3 / 10 |
| **SMOTE-Tomek** | 1.00 | 15,972 | 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 | 29 / 3 / 6 |

![So sánh tỷ lệ sampling_strategy = 0.1 vs 1.0](notebook_figures/05_ratio_01_vs_10_comparison.png)

* **Kết luận chính:** Tỷ lệ **`0.10 (~1:10)` vượt trội `1.00 (1:1)`** ở cả Undersampling (ép `1:1` chỉ giữ 28 mẫu Normal làm FP vọt lên `208` ở RUS và `4,809` ở NearMiss) lẫn Oversampling (ép `1:1` sinh ~15,944 mẫu giả làm Recall của `SMOTE` giảm còn `0.8286` và `ADASYN` tụt còn `0.7143`). Ở `0.10`, `SMOTE` và `SMOTE-Tomek` cân bằng tốt nhất (`31 TP, 4 FP, 4 FN`).

---

## 6. Đường Cong PR-AUC, Ma Trận Nhầm Lẫn & Learning Curves (Cells 18–19)

![Đường cong Precision-Recall 5-Fold CV](notebook_figures/06_pr_curves_5fold_cv.png)

![Lưới ma trận nhầm lẫn của 8 cấu hình tiêu biểu](notebook_figures/07_confusion_matrices_grid.png)

* **PR-AUC & Confusion Matrix (`Cell 18`):** Tất cả kỹ thuật ở `0.10` (`ADASYN 0.8209`, `RUS 0.8123`, `SMOTE/SMOTE-Tomek 0.8101`, `Class-Weighted 0.8017`, `NearMiss 0.8010`) đều nằm cao hơn `Baseline (0.7848)` và cách xa mốc ngẫu nhiên (`0.00175`). Trên lưới 8 ma trận nhầm lẫn, `SMOTE (0.1)` và `SMOTE-Tomek (0.1)` cho cặp lỗi thấp nhất (`4 FP / 4 FN`), còn `SMOTE (1.0)` làm `FN` tăng lên `6`.

![Learning Curves PR-AUC trên 5-Fold Stratified CV](notebook_figures/08_learning_curves_rf.png)

* **Learning Curves chống rò rỉ (`Cell 19`):** Tại mốc `16,000` mẫu/fold train, **`SMOTE-Tomek`** đạt `CV Validation PR-AUC = 0.8539` cao nhất (`RUS = 0.8489`, `Baseline = 0.8424`, `SMOTE = 0.8402`). Dải độ lệch chuẩn còn rộng do mỗi fold test chỉ có `7` ca Fraud.

---

## 7. Đối Chiếu Benchmark Chuẩn 5×3-Fold CV & Kiểm Định Wilcoxon (Cell 21)

### 7.1. Bảng Benchmark chuẩn (`15 folds`, `comparison_metrics.csv`)

| Phương pháp | Tỷ lệ | Recall | F1-score | PR-AUC | Precision | Nested Opt F1 | Chi phí tài chính ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **Baseline (None)** | — | 0.7048 | 0.7910 | 0.8029 | 0.9032 | 0.8326 | 1,369.17 |
| **Random Undersampling** | 0.10 (~1:10) | 0.8857 | 0.7127 | 0.8316 | 0.5963 | 0.8087 | 542.71 |
| **SMOTE** | 0.10 (~1:10) | 0.8857 | 0.8900 | 0.8432 | 0.8944 | 0.8737 | 369.38 |
| **Borderline-SMOTE** | 0.10 (~1:10) | 0.8476 | **0.8944** | 0.8235 | **0.9472** | **0.8878** | 413.05 |
| **ADASYN** | 0.10 (~1:10) | 0.8571 | 0.8825 | **0.8453** | 0.9097 | 0.8734 | 371.05 |
| **SMOTE-Tomek (Vô địch)** | 0.10 (~1:10) | 0.8857 | 0.8900 | 0.8444 | 0.8944 | 0.8737 | **369.38** |
| **SMOTE-ENN** | 0.10 (~1:10) | 0.8857 | 0.8815 | 0.8428 | 0.8775 | 0.8762 | 376.04 |
| **Balanced Random Forest** | — | **0.9048** | 0.4427 | 0.8263 | 0.2934 | 0.8255 | 1,098.71 |
| **Class-Weighted** | — | 0.7048 | 0.8039 | 0.8173 | 0.9376 | 0.8774 | 1,194.81 |
| **Threshold Moving (Nested)** | — | 0.8286 | 0.8326 | 0.8029 | 0.8367 | 0.8326 | 672.87 |

### 7.2. Kiểm định ý nghĩa thống kê Wilcoxon Signed-Rank so với Baseline (`15 folds`)

| Phương pháp (vs Baseline) | Recall (Δ / p-val) | F1-score (Δ / p-val) | PR-AUC (Δ / p-val) | Đạt `p < 0.05` cả 3? |
| :--- | :---: | :---: | :---: | :---: |
| **SMOTE** | +0.1810 (`0.0048`) | +0.1077 (`0.0076`) | +0.0259 (`0.0015`) | **Có (3/3)** |
| **SMOTE-Tomek** | +0.1810 (`0.0048`) | +0.1077 (`0.0076`) | +0.0259 (`0.0015`) | **Có (3/3)** |
| **ADASYN** | +0.1524 (`0.0167`) | +0.0967 (`0.0330`) | +0.0229 (`0.0042`) | **Có (3/3)** |
| **SMOTE-ENN** | +0.1810 (`0.0048`) | +0.0995 (`0.0186`) | +0.0177 (`0.0330`) | **Có (3/3)** |
| **Borderline-SMOTE** | +0.1429 (`0.0197`) | +0.1075 (`0.0120`) | +0.0115 (`0.1167`) | 2/3 (trừ PR-AUC) |
| **Random Undersampling** | +0.1810 (`0.0048`) | -0.0518 (`0.1094`) | +0.0128 (`0.0413`) | 2/3 (giảm F1) |
| **Balanced Random Forest** | +0.2000 (`0.0021`) | -0.3181 (`0.0008`) | +0.0138 (`0.2787`) | 2/3 (F1 giảm mạnh) |
| **Class-Weighted** | 0.0000 (`0.8375`) | +0.0152 (`0.7896`) | +0.0173 (`0.0505`) | **Không (0/3)** |
| **Threshold Moving** | +0.1238 (`0.0066`) | +0.0501 (`0.2390`) | 0.0000 (`1.0000`) | 1/3 (chỉ Recall) |

* **Tổng kết (`Cell 22`):** `SMOTE-Tomek` (và `SMOTE`) ở tỷ lệ `0.10` đạt cân bằng toàn diện nhất, cải thiện có ý nghĩa thống kê (`p < 0.05`) trên cả 3 thước đo chính và giảm tổng tổn thất tài chính từ `\$1,369.17` xuống chỉ còn **`\$369.38`**.
