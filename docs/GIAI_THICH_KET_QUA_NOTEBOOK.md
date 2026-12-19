# Giải Thích Ngắn Gọn Kết Quả `fraud_imbalance_study.ipynb` (Bản Dễ Trình Bày)

> **Mục đích khi chạy Notebook:** Trình bày trọn vẹn quy trình thực nghiệm từ phân tích dữ liệu, chứng minh nghịch lý Accuracy, xử lý chống rò rỉ đến so sánh trực tiếp **Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek** (cố định `Random Forest`) trong một tài liệu tương tác duy nhất.

* **Dữ liệu (`Cell 03`):** `20,000` giao dịch (`19,965` Normal / `35` Fraud = **`0.175%`**, mất cân bằng **`1 : 570`**), không có giá trị thiếu.
* **Mô hình cố định:** `RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)`.

---

## 1. Tại Sao Không Dùng Accuracy? (`Cells 03–04`)

* Các đặc trưng `V14, V12, V17, V10` của nhóm gian lận lệch âm sâu (`-17` tới `-25`); còn `Amount` lệch phải mạnh (`median $21.60`, `mean $86.28`, `max $6,511`) nên cần chuẩn hóa bằng `RobustScaler`.
* Nếu một mô hình "lười" dự đoán **toàn bộ là Normal (`Class = 0`)**:

| Mô hình | Accuracy | Recall (Class 1) | F1-score | PR-AUC | Bắt được Fraud |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy All-Normal | **99.82%** | **0.0000** | **0.0000** | **0.0018** | **0 / 35** |

→ **Điểm trình bày:** `Accuracy = 99.82%` nhưng **bỏ lọt 100% gian lận**. Vì vậy bắt buộc đánh giá bằng **Recall**, **F1-score** và **PR-AUC**.

---

## 2. Phân Bố Dữ Liệu & Chống Rò Rỉ (`Cells 07–13`)

![Phân bố lớp, Amount và Time](notebook_figures/01_eda_distributions.png)

* **Phân bố lớp & `Amount` (`Cell 07`):** Gian lận có `median` nhỏ (`\$9.82`) nhưng `mean` cao (`\$96.20` vs `\$86.27` ở Normal); `Time` có 2 chu kỳ ngày/đêm rõ rệt.
* **Chống rò rỉ dữ liệu (`Cell 09`):** Chia `80/20` (`Train 16,000` gồm `28` Fraud; `Test 4,000` gồm `7` Fraud) rồi mới fit `RobustScaler` **chỉ trên Train**. Không lọc ngoại lai IQR vì `1.5×IQR` trên `V14` sẽ **xóa nhầm `5/28` ca Fraud thật**.

![So sánh ma trận tương quan trước và sau SMOTE](notebook_figures/02_correlation_matrix_comparison.png)

![Boxplot 6 đặc trưng PCA phân tách lớp tốt nhất](notebook_figures/03_feature_boxplots_top_pca.png)

* **Tương quan & Boxplot (`Cell 11`):** Trên Train gốc, tín hiệu `Class` bị mờ do tỷ lệ `1:570`; sau `SMOTE (0.1)` trên Train, các biến phân tách nổi rõ: âm mạnh ở `V14 (-0.78)`, `V12 (-0.75)`, `V17 (-0.72)` và dương ở `V4 (+0.66)`, `V11 (+0.65)`.

![Giảm chiều 2D t-SNE, PCA, TruncatedSVD gắn với các ca FN](notebook_figures/04_dimensionality_reduction_tsne_pca_svd.png)

* **Không gian 2D & Giải thích ca bị bỏ sót FN (`Cell 13`):** Trên tập con `RUS (0.1)` (`n=308`), phần lớn Fraud tách cụm riêng (`PCA` giữ `70.3%` phương sai). Tuy nhiên **4 ca cứng đầu nhất** (`#3943`, `#13410`, `#10170` sót `9/9`; `#8628` sót `8/9`) nằm lẫn sâu trong cụm Normal (`k5_fraud_neighbors = 0`, khoảng cách tới Normal `0.44–4.78` gần hơn tới Fraud `6.14–10.18`), giải thích vì sao không thể đạt `Recall = 100%` mà không tăng vọt cảnh báo giả.

---

## 3. So Sánh Các Phương Pháp Xử Lý Mất Cân Bằng (`Cells 16–19`)

Toàn bộ được bọc trong `ImbPipeline` (fit `RobustScaler` + Resampler riêng từng fold Train của **Stratified 5-Fold CV**).

### 3.1. Bảng kết quả đối chiếu 12 cấu hình (`Cell 16`)

| Phương pháp | Tỷ lệ | Train C0 → C1 | Recall | F1-score | PR-AUC | Precision | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (None)** | N/A | 15,972 → 28 | 0.7429 | 0.8125 | 0.7848 | 0.8966 | 26 / 3 / 9 |
| **Class-Weighted** | balanced | 15,972 → 28 | 0.7429 | 0.8254 | 0.8017 | **0.9286** | 26 / 2 / 9 |
| **Random Undersampling** | `0.10` | 280 → 28 | 0.8857 | 0.7126 | 0.8123 | 0.5962 | 31 / 21 / 4 |
| **NearMiss (v1)** | `0.10` | 280 → 28 | 0.8857 | 0.2594 | 0.8010 | 0.1520 | 31 / 173 / 4 |
| **SMOTE** | `0.10` | 15,972 → 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 | 31 / 4 / 4 |
| **ADASYN** | `0.10` | 15,972 → 1,596 | 0.8571 | 0.8824 | **0.8209** | 0.9091 | 30 / 3 / 5 |
| **SMOTE-Tomek** | `0.10` | 15,972 → 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 | 31 / 4 / 4 |
| Random Undersampling | `1.00` | 28 → 28 | 0.8857 | 0.2263 | 0.8008 | 0.1297 | 31 / 208 / 4 |
| NearMiss (v1) | `1.00` | 28 → 28 | **0.9143** | 0.0131 | 0.7548 | 0.0066 | 32 / 4,809 / 3 |
| SMOTE | `1.00` | 15,972 → 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 | 29 / 3 / 6 |
| ADASYN | `1.00` | 15,972 → 15,974 | 0.7143 | 0.7937 | 0.7688 | 0.8929 | 25 / 3 / 10 |
| SMOTE-Tomek | `1.00` | 15,972 → 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 | 29 / 3 / 6 |

![So sánh tỷ lệ sampling_strategy = 0.1 vs 1.0](notebook_figures/05_ratio_01_vs_10_comparison.png)

* **Điểm trình bày 1 (`0.10` thắng `1.00`):** Ép tỷ lệ `1:1` làm **RUS/NearMiss** vứt >99.8% mẫu hợp lệ (FP vọt lên `208` / `4,809`), còn **SMOTE/ADASYN** phải sinh ~16,000 mẫu giả làm `Recall` tụt xuống `0.8286` và `0.7143`.
* **Điểm trình bày 2 (So sánh 4 phương pháp ở `0.10`):** **`SMOTE`** và **`SMOTE-Tomek`** đạt cân bằng tốt nhất (`Recall 0.8857`, `F1 0.8857`, chỉ `4 FP / 4 FN`), nhỉnh hơn `ADASYN` (`F1 0.8824`, `PR-AUC 0.8209` cao nhất) và bỏ xa `RUS` (`F1 0.7126` do `21 FP`).

### 3.2. Đường cong PR-AUC, Ma trận nhầm lẫn & Learning Curves (`Cells 18–19`)

![Đường cong Precision-Recall 5-Fold CV](notebook_figures/06_pr_curves_5fold_cv.png)

![Lưới ma trận nhầm lẫn của 8 cấu hình tiêu biểu](notebook_figures/07_confusion_matrices_grid.png)

* **PR-AUC & Confusion Matrix (`Cell 18`):** Cả 4 phương pháp ở `0.10` (`ADASYN 0.8209`, `RUS 0.8123`, `SMOTE/SMOTE-Tomek 0.8101`) đều vượt `Baseline (0.7848)`. Trên lưới ma trận nhầm lẫn, `SMOTE (0.1)` và `SMOTE-Tomek (0.1)` có cặp lỗi thấp nhất (`4 FP / 4 FN`).

![Learning Curves PR-AUC trên 5-Fold Stratified CV](notebook_figures/08_learning_curves_rf.png)

* **Learning Curves (`Cell 19`):** Tại mốc `16,000` mẫu/fold, **`SMOTE-Tomek`** đạt `Validation PR-AUC = 0.8539` cao nhất (`RUS 0.8489`, `Baseline 0.8424`, `SMOTE 0.8402`). Dải std rộng do mỗi fold test chỉ có `7` ca Fraud.

---

## 4. Đối Chiếu Benchmark Chuẩn 5×3-Fold CV & Kết Luận Trình Bày (`Cells 21–22`)

| Phương pháp (tỷ lệ `0.10`, 15 folds) | Recall | F1-score | PR-AUC | Wilcoxon (`p < 0.05` cả 3?) | Chi phí tài chính ($) |
| :--- | :---: | :---: | :---: | :---: | ---: |
| **Baseline (None)** | 0.7048 | 0.7910 | 0.8029 | — | 1,369.17 |
| **Random Undersampling** | 0.8857 | 0.7127 | 0.8316 | 2/3 (`F1` giảm, `p=0.1094`) | 542.71 |
| **SMOTE** | 0.8857 | **0.8900** | 0.8432 | **Có (3/3)** | **369.38** |
| **ADASYN** | 0.8571 | 0.8825 | **0.8453** | **Có (3/3)** | 371.05 |
| **SMOTE-Tomek (Vô địch)** | **0.8857** | **0.8900** | **0.8444** | **Có (3/3)** | **369.38** |

*(Tham khảo thêm trong hệ thống: `Borderline-SMOTE` F1 `0.8944`, `SMOTE-ENN` F1 `0.8815`, `Balanced RF` Recall `0.9048` nhưng F1 `0.4427`, `Class-Weighted` F1 `0.8039`, `Threshold Moving` F1 `0.8326`.)*

### 3 Ý Chốt Khi Trình Bày / Bảo Vệ (`Cell 22`):
1. **Không chọn theo Accuracy:** Trên dữ liệu lệch `1:570`, phải dùng `Recall`, `F1-score`, `PR-AUC` và giữ chuẩn hóa + resampling **hoàn toàn bên trong CV/Train** để tránh rò rỉ.
2. **Không ép tỷ lệ `1:1`:** Tỷ lệ điều tiết **`0.10 (~1:10)`** giúp tránh bùng nổ báo động giả (ở RUS) và tránh sinh nhiễu quá khớp (ở SMOTE/ADASYN).
3. **Phương pháp tối ưu là `SMOTE-Tomek` (cùng `SMOTE`) ở `0.10`:** Cải thiện đồng thời cả 3 chỉ số chính với ý nghĩa thống kê (`p < 0.05` trên 15 folds) và giảm thiệt hại tài chính từ **`\$1,369.17`** xuống còn **`\$369.38`** (giảm ~`73%`).
