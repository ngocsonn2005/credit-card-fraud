# Giải Thích Kết Quả `fraud_imbalance_study.ipynb`

> [!NOTE]
> **Mục đích Notebook:** Trình bày trọn vẹn quy trình thực nghiệm từ khám phá dữ liệu, chứng minh nghịch lý Accuracy, xử lý chống rò rỉ đến so sánh trực tiếp **Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek** (cố định `Random Forest`).

| Thông số thiết lập | Giá trị thực nghiệm |
| :--- | :--- |
| **Dữ liệu (`Cell 03`)** | `20,000` giao dịch (`19,965` hợp lệ / `35` gian lận = **`0.175%`** · tỷ lệ **`1 : 570`** · `0` missing) |
| **Mô hình cố định** | `RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)` |
| **Đánh giá & Chống rò rỉ** | `Stratified 5-Fold CV` bọc `RobustScaler` + `Resampler` bên trong `ImbPipeline` |

---

## 1. Tại Sao Không Dùng Accuracy? (`Cells 03–04`)

* **Đặc trưng nổi bật:** Nhóm gian lận có `V14, V12, V17, V10` lệch âm sâu (`-17` đến `-25`); biến `Amount` lệch phải mạnh (`median $21.60`, `max $6,511`) nên chuẩn hóa bằng `RobustScaler`.
* **Thử nghiệm mô hình "lười"** (đoán 100% là giao dịch hợp lệ):

| Mô hình | Accuracy | Recall (Class 1) | F1-score | PR-AUC | Bắt được Fraud |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy All-Normal | **99.82%** | **0.0000** | **0.0000** | **0.0018** | **0 / 35** |

> [!IMPORTANT]
> `Accuracy = 99.82%` nhưng **bỏ lọt 100% gian lận**. Do đó bắt buộc đánh giá bằng **Recall**, **F1-score** và **PR-AUC**.

---

## 2. Phân Bố Dữ Liệu & Chống Rò Rỉ (`Cells 07–13`)

### 2.1. Phân bố lớp, `Amount`, `Time` & Quy tắc chia Train/Test
![Phân bố lớp, Amount và Time](notebook_figures/01_eda_distributions.png)

* **Phân bố (`Cell 07`):** Gian lận có `median` nhỏ (`\$9.82`) nhưng `mean` cao (`\$96.20` vs `\$86.27` ở Normal); `Time` có 2 chu kỳ ngày/đêm rõ rệt.
* **Chống rò rỉ (`Cell 09`):** Chia `80/20` (`Train 16,000` gồm `28` Fraud · `Test 4,000` gồm `7` Fraud) rồi mới fit `RobustScaler` **duy nhất trên Train**.
* **Giữ nguyên 100% dữ liệu:** Kiểm tra `1.5×IQR` trên `V14` sẽ **xóa nhầm `5/28` ca Fraud thật**, nên không lọc bỏ ngoại lai.

### 2.2. Tương quan trước vs sau `SMOTE (0.1)` (`Cell 11`)
![So sánh ma trận tương quan trước và sau SMOTE](notebook_figures/02_correlation_matrix_comparison.png)

* Trên Train gốc (`1:570`), tương quan với `Class` bị pha loãng; sau khi cân bằng cục bộ bằng `SMOTE (0.1)`, tín hiệu âm (`V14 = -0.78`, `V12 = -0.75`, `V17 = -0.72`) và dương (`V4 = +0.66`, `V11 = +0.65`) hiện rất rõ.

### 2.3. Boxplot 6 đặc trưng PCA phân tách tốt nhất (`Cell 11`)
![Boxplot 6 đặc trưng PCA phân tách lớp tốt nhất](notebook_figures/03_feature_boxplots_top_pca.png)

* Phân phối `Fraud (1)` tách khỏi `Normal (0)` rõ rệt: lệch âm ở `V17, V12, V14, V10` và lệch dương ở `V11, V4`.

### 2.4. Không gian 2D & Giải thích 4 ca bỏ sót cứng đầu (`Cell 13`)
![Giảm chiều 2D t-SNE, PCA, TruncatedSVD gắn với các ca FN](notebook_figures/04_dimensionality_reduction_tsne_pca_svd.png)

* Phần lớn ca Fraud tách cụm riêng (`PCA` giữ `70.3%` phương sai), nhưng **4 ca cứng đầu nhất** (`#3943`, `#13410`, `#10170` sót `9/9`; `#8628` sót `8/9`) nằm lẫn sâu trong cụm Normal (`nearest_normal_dist = 0.44–4.78` nhỏ hơn `nearest_fraud_dist = 6.14–10.18`), giải thích vì sao không thể kéo `Recall = 100%` mà không bùng nổ báo động giả.

---

## 3. So Sánh Các Phương Pháp Xử Lý Mất Cân Bằng (`Cells 16–19`)

### 3.1. Đối chiếu 12 cấu hình trên Stratified 5-Fold CV (`Cell 16`)

**Nhóm tỷ lệ điều tiết `0.10 (~1:10)` & Đối chứng:**

| Phương pháp | Tỷ lệ | Train C0 → C1 | Recall | F1-score | PR-AUC | Precision | TP / FP / FN | Đánh giá nhanh |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline (None) | N/A | 15,972 → 28 | 0.7429 | 0.8125 | 0.7848 | 0.8966 | 26 / 3 / 9 | Bỏ sót nhiều (`9 FN`) |
| Class-Weighted | balanced | 15,972 → 28 | 0.7429 | 0.8254 | 0.8017 | **0.9286** | 26 / 2 / 9 | Precision cao, Recall chưa tăng |
| Random Undersampling | `0.10` | 280 → 28 | 0.8857 | 0.7126 | 0.8123 | 0.5962 | 31 / 21 / 4 | Mất dữ liệu gốc (`21 FP`) |
| NearMiss (v1) | `0.10` | 280 → 28 | 0.8857 | 0.2594 | 0.8010 | 0.1520 | 31 / 173 / 4 | Rất nhiều báo động giả |
| **SMOTE** | `0.10` | 15,972 → 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 | **31 / 4 / 4** | **Cân bằng tốt nhất** |
| ADASYN | `0.10` | 15,972 → 1,596 | 0.8571 | 0.8824 | **0.8209** | 0.9091 | 30 / 3 / 5 | PR-AUC cao nhất |
| **SMOTE-Tomek** | `0.10` | 15,972 → 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 | **31 / 4 / 4** | **Cân bằng tốt nhất** |

**Nhóm ép cân bằng `1.00 (1:1)` (chỉ để đối chứng tác hại):**

| Phương pháp | Tỷ lệ | Train C0 → C1 | Recall | F1-score | PR-AUC | Precision | TP / FP / FN | Hệ quả khi ép `1:1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Random Undersampling | `1.00` | 28 → 28 | 0.8857 | 0.2263 | 0.8008 | 0.1297 | 31 / 208 / 4 | Vứt 99.8% Normal → `208 FP` |
| NearMiss (v1) | `1.00` | 28 → 28 | 0.9143 | 0.0131 | 0.7548 | 0.0066 | 32 / 4,809 / 3 | Sụp đổ Precision (`4,809 FP`) |
| SMOTE | `1.00` | 15,972 → 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 | 29 / 3 / 6 | Quá khớp mẫu giả → giảm Recall |
| ADASYN | `1.00` | 15,972 → 15,974 | 0.7143 | 0.7937 | 0.7688 | 0.8929 | 25 / 3 / 10 | Tụt Recall xuống dưới Baseline |
| SMOTE-Tomek | `1.00` | 15,972 → 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 | 29 / 3 / 6 | Quá khớp mẫu giả → giảm Recall |

### 3.2. Biểu đồ so sánh `0.10` vs `1.00` (`Cell 17`)
![So sánh tỷ lệ sampling_strategy = 0.1 vs 1.0](notebook_figures/05_ratio_01_vs_10_comparison.png)

* **Nhận xét:** Các cột xanh (`0.10`) cao và ổn định vượt trội các cột vàng (`1.00`) ở cả Undersampling (`F1-score`) lẫn Oversampling (`Recall`).

### 3.3. Đường cong Precision-Recall & Ma trận nhầm lẫn (`Cell 18`)
![Đường cong Precision-Recall 5-Fold CV](notebook_figures/06_pr_curves_5fold_cv.png)

![Lưới ma trận nhầm lẫn của 8 cấu hình tiêu biểu](notebook_figures/07_confusion_matrices_grid.png)

* Cả 4 kỹ thuật ở `0.10` đều nằm cao hơn `Baseline (0.7848)` và cách xa mốc ngẫu nhiên (`0.00175`); trên lưới Confusion Matrix, **`SMOTE (0.1)`** và **`SMOTE-Tomek (0.1)`** đạt cặp lỗi thấp nhất (`4 FP / 4 FN`).

### 3.4. Learning Curves chống rò rỉ (`Cell 19`)
![Learning Curves PR-AUC trên 5-Fold Stratified CV](notebook_figures/08_learning_curves_rf.png)

* Tại `16,000` mẫu/fold, **`SMOTE-Tomek`** đạt `Validation PR-AUC = 0.8539` cao nhất (`RUS 0.8489`, `Baseline 0.8424`, `SMOTE 0.8402`).

---

## 4. Đối Chiếu Benchmark 5×3-Fold CV & Kết Luận (`Cells 21–22`)

| Phương pháp (`0.10`, 15 folds) | Recall | F1-score | PR-AUC | Wilcoxon (`p < 0.05` cả 3?) | Chi phí tài chính ($) |
| :--- | :---: | :---: | :---: | :---: | ---: |
| Baseline (None) | 0.7048 | 0.7910 | 0.8029 | — | 1,369.17 |
| Random Undersampling | 0.8857 | 0.7127 | 0.8316 | 2/3 (`F1` giảm, `p=0.1094`) | 542.71 |
| **SMOTE** | 0.8857 | **0.8900** | 0.8432 | **Có (3/3)** | **369.38** |
| ADASYN | 0.8571 | 0.8825 | **0.8453** | **Có (3/3)** | 371.05 |
| **SMOTE-Tomek (Vô địch)** | **0.8857** | **0.8900** | **0.8444** | **Có (3/3)** | **369.38** |

> [!TIP]
> **3 ý chốt khi trình bày / bảo vệ:**
> 1. **Không dùng Accuracy** ở bài toán lệch `1:570`; phải dùng **Recall, F1-score, PR-AUC** và giữ chuẩn hóa + resample hoàn toàn trong `ImbPipeline`.
> 2. **Chọn tỷ lệ `0.10 (~1:10)` thay vì ép `1:1`** để vừa bắt thêm gian lận vừa không làm bùng nổ báo động giả hay quá khớp mẫu tổng hợp.
> 3. **`SMOTE-Tomek` (và `SMOTE`) ở `0.10` là tối ưu nhất:** Cải thiện có ý nghĩa thống kê (`p < 0.05`) trên cả 3 thước đo và giảm thiệt hại tài chính từ **`\$1,369.17` xuống `\$369.38`** (`-73%`).
