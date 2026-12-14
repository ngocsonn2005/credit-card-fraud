# Giải Thích Chi Tiết & Ngắn Gọn Các Kết Quả Trong `fraud_imbalance_study.ipynb`

Tài liệu này tổng hợp và giải thích toàn bộ kết quả thực nghiệm thu được từ [fraud_imbalance_study.ipynb](file:///e:/DoAnTotNghiep/credit-card-fraud/notebooks/fraud_imbalance_study.ipynb) trên **20,000 giao dịch thực tế** (`mlg-ulb/creditcardfraud`) với mô hình cố định `RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)`.

---

## 1. Dữ liệu đầu vào & Nghịch lý Accuracy (Cells 03–04)

* **Quy mô dữ liệu:** `20,000` giao dịch × `31` cột, `0` giá trị thiếu (`missing = 0`).
  * **Hợp lệ (`Class = 0`):** `19,965` (`99.825%`).
  * **Gian lận (`Class = 1`):** `35` (`0.175%`) → Tỷ lệ mất cân bằng **`1 : 570.4 (~1 : 570)`**.
* **Nghịch lý Accuracy (*Accuracy Paradox*):**
  * Mô hình dự đoán toàn bộ là bình thường (`Class = 0`) vẫn đạt **`Accuracy = 99.82%`**, nhưng **`Recall = 0.0`**, **`F1-score = 0.0`**, **`PR-AUC = 0.0018`** (bắt `0 / 35` ca gian lận).
  * **Ý nghĩa:** Không thể dùng `Accuracy` để đánh giá bài toán lệch `1 : 570`; bắt buộc dùng **Recall**, **F1-score** và **PR-AUC**.

---

## 2. Phân bố dữ liệu & Nguyên tắc chống rò rỉ (Cells 07–09)

![Phân bố lớp, Amount và Time](notebook_figures/01_eda_distributions.png)

* **Giải thích biểu đồ (`Cell 07`):**
  * **Class:** Lớp `0` áp đảo tuyệt đối lớp `1` (`19,965` vs `35`).
  * **Amount:** Lệch phải rất mạnh (`mean = $86.27`, `median = $21.70`, `max = $6,511.00` ở Normal; `mean = $96.20`, `median = $9.82`, `max = $730.86` ở Fraud) → dùng `RobustScaler` (theo Median & IQR) thay vì `StandardScaler`.
  * **Time:** Phân bố theo 2 chu kỳ ngày/đêm trong khoảng `0 – 172,768s`.
* **Chống rò rỉ dữ liệu & Bảo toàn ngoại lai (`Cell 09`):**
  * Chia phân tầng 80/20 trước: **Train** `16,000` (`28` Fraud), **Test** `4,000` (`7` Fraud). `RobustScaler` chỉ `fit` trên Train (`Amount center = 21.12, scale = 69.91`).
  * Nếu lọc ngoại lai `1.5×IQR` mù quáng trên tập 28 ca Fraud của Train, riêng biến `V14` đã gắn cờ xóa nhầm **`5 / 28` ca Fraud thật** → đồ án giữ nguyên 100% các ca này vì cực trị PCA chính là tín hiệu gian lận.

---

## 3. Tương quan đặc trưng & Boxplot các biến PCA trọng yếu (Cell 11)

![So sánh ma trận tương quan trước và sau SMOTE](notebook_figures/02_correlation_matrix_comparison.png)

* **Ma trận tương quan (`Imbalanced` vs `SMOTE ratio=0.1` trên tập Train):**
  * Ở tập gốc (`16,000` mẫu, chỉ `28` Fraud), tương quan với `Class` bị làm mờ bởi lớp `0`.
  * Sau khi cân bằng cục bộ trên Train bằng `SMOTE (0.1)` (`17,569` mẫu, `1,597` Fraud), các đặc trưng phân biệt gian lận hiện lên rất rõ: **tương quan âm mạnh** ở `V14 (-0.78)`, `V12 (-0.75)`, `V17 (-0.72)` và **tương quan dương mạnh** ở `V4 (+0.66)`, `V11 (+0.65)`, `V2 (+0.51)`.

![Boxplot 6 đặc trưng PCA phân tách lớp tốt nhất](notebook_figures/03_feature_boxplots_top_pca.png)

* **Boxplot 6 đặc trưng hàng đầu:** Trên tập Train, phân phối của `Fraud (1)` (đỏ) tách biệt rõ rệt về phía giá trị âm ở `V17 (r = -0.382)`, `V14 (r = -0.287)`, `V12 (r = -0.289)`, `V10 (r = -0.268)` và về phía dương ở `V11 (r = +0.161)`, `V4 (r = +0.154)` so với `Normal (0)` (xanh).

---

## 4. Giảm chiều 2D (`t-SNE`, `PCA`, `TruncatedSVD`) & Phân tích lỗi bỏ sót FN (Cell 13)

![Giảm chiều 2D t-SNE, PCA, TruncatedSVD gắn với các ca FN](notebook_figures/04_dimensionality_reduction_tsne_pca_svd.png)

* **Giải thích hình ảnh & bảng FN (`35` ca Fraud, `14` ca từng bị ≥1 phương pháp bỏ sót):**
  * Trên tập con Train lấy mẫu `RUS (0.1)` (`n = 308`, gồm `280` Normal, `16` Fraud dễ bắt và `12` Fraud từng bị bỏ sót — dấu `X` màu cam), `PCA` giữ `70.3%` và `TruncatedSVD` giữ `70.2%` phương sai.
  * Phần lớn ca Fraud tách thành cụm riêng, nhưng có **4 ca khó nhất** (`#3943`, `#13410`, `#10170` bị **9/9** phương pháp bỏ sót; `#8628` bị **8/9** phương pháp bỏ sót) nằm **chồng lấn sâu vào cụm `Class 0` (Overlap)** — ví dụ ca `#3943` cách điểm Normal gần nhất chỉ `0.440` nhưng cách điểm Fraud gần nhất tới `6.136`. Ngoài ra có ca `#10884` là **Outlier cô lập** (bị `2/9` phương pháp bỏ sót).
  * **Kết luận:** Không thể ép `Recall = 100%` bằng resampling thuần túy mà không làm bùng phát cảnh báo giả trên vùng chồng lấn.

---

## 5. So sánh các phương pháp xử lý mất cân bằng trên Stratified 5-Fold CV (Cells 16–17)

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

* **Ý nghĩa chính:**
  * **Tỷ lệ `0.10 (~1:10)` vượt trội hoàn toàn `1.00 (1:1)`:**
    * Ép `1:1` bằng Undersampling chỉ giữ lại `28` mẫu Normal (vứt >99.8% dữ liệu hợp lệ), khiến báo động giả bùng nổ (`RUS 1.0`: `208` FP, `F1 = 0.2263`; `NearMiss 1.0`: `4,809` FP, `F1 = 0.0131`).
    * Ép `1:1` bằng Oversampling sinh tới ~15,944 mẫu Fraud giả khiến cây quyết định bị bão hòa/lệch vùng học, làm Recall của `SMOTE` giảm từ `0.8857` xuống `0.8286` và `ADASYN` tụt mạnh xuống `0.7143`.
  * Ở mức `0.10`: **`SMOTE`** và **`SMOTE-Tomek`** cân bằng tốt nhất (`Recall = 0.8857`, `F1 = 0.8857`, `Precision = 0.8857`, bắt `31/35` ca Fraud và chỉ nhầm `4` ca). `Class-Weighted` có `Precision` cao (`0.9286`) nhưng không cải thiện được `Recall` (`0.7429`).

---

## 6. Đường cong PR-AUC & Ma trận nhầm lẫn Out-of-Fold (Cell 18)

![Đường cong Precision-Recall 5-Fold CV](notebook_figures/06_pr_curves_5fold_cv.png)

* **Đường cong Precision-Recall:** Mọi phương pháp xử lý mất cân bằng ở tỷ lệ `0.10` (`ADASYN 0.8209`, `RUS 0.8123`, `SMOTE 0.8101`, `SMOTE-Tomek 0.8101`, `Class-Weighted 0.8017`, `NearMiss 0.8010`) đều nằm phía trên đường `Baseline (0.7848)` và cao hơn rất xa đường ngẫu nhiên (`0.00175`).

![Lưới ma trận nhầm lẫn của 8 cấu hình tiêu biểu](notebook_figures/07_confusion_matrices_grid.png)

* **Lưới Ma trận nhầm lẫn (`20,000` giao dịch, `35` Fraud):**
  * `Baseline`: bắt `26`, sót `9`, nhầm `3`.
  * `SMOTE (0.1)` và `SMOTE-Tomek (0.1)`: bắt `31`, sót đúng `4` ca Overlap, chỉ nhầm `4` → **điểm cân bằng tốt nhất**.
  * `RUS (0.1)` và `NearMiss (0.1)`: cùng bắt `31` nhưng đánh đổi tới `21` FP (`RUS`) và `173` FP (`NearMiss`).
  * `SMOTE (1.0)`: số ca bỏ sót tăng lại lên `6` (`TP = 29`).

---

## 7. Đường cong học chống rò rỉ (Cell 19)

![Learning Curves PR-AUC trên 5-Fold Stratified CV](notebook_figures/08_learning_curves_rf.png)

* **Giải thích:** Khi kích thước tập huấn luyện tăng dần đến `16,000` mẫu trong `ImbPipeline`:
  * **`SMOTE-Tomek`** đạt `CV Validation PR-AUC = 0.8539` (cao nhất trong 4 đường, nhỉnh hơn `RUS = 0.8489`, `Baseline = 0.8424` và `SMOTE = 0.8402`).
  * Vùng dải màu hồng (độ lệch chuẩn giữa các fold) còn tương đối rộng vì mỗi fold kiểm thử chỉ có đúng `7` ca Fraud (sai 1 ca tương ứng ±14.3% Recall).

---

## 8. Đối chiếu Benchmark 5×3-Fold CV & Kiểm định Wilcoxon (Cell 21)

* **Bảng Benchmark chuẩn (`Repeated Stratified 5×3 = 15 folds`, `comparison_metrics.csv`):**
  * **`SMOTE-Tomek` (Dẫn đầu toàn diện):** `Recall = 0.8857`, `F1-score = 0.8900`, `PR-AUC = 0.8444`, `Precision = 0.8944`, tổng chi phí tài chính thấp nhất **`$369.38`** (giảm mạnh so với Baseline **`$1,369.17`**).
  * `SMOTE`: `Recall = 0.8857`, `F1 = 0.8900`, `PR-AUC = 0.8432`, chi phí `$369.38`.
  * `ADASYN`: `Recall = 0.8571`, `F1 = 0.8825`, `PR-AUC = 0.8453`, chi phí `$371.05`.
  * `Borderline-SMOTE`: `Recall = 0.8476`, `F1 = 0.8944`, `PR-AUC = 0.8235`, `Precision = 0.9472`, chi phí `$413.05`.
  * `Balanced Random Forest`: `Recall` cao nhất (`0.9048`) nhưng `Precision = 0.2934` khiến `F1 = 0.4427` và chi phí tăng lên `$1,098.71`.
* **Kiểm định ý nghĩa thống kê Wilcoxon Signed-Rank (15 folds so với Baseline):**
  * **`SMOTE` và `SMOTE-Tomek`** cùng đạt mức cải thiện **có ý nghĩa thống kê (`p < 0.05`) trên cả 3 chỉ số**:
    * `Recall`: tăng `+0.1810` (`p = 0.0048`, `Win/Tie/Loss = 10/5/0`).
    * `F1-score`: tăng `+0.1077` (`p = 0.0076`, `10/4/1`).
    * `PR-AUC`: tăng `+0.0259` (`p = 0.0015`, `11/4/0`).
  * `Random Undersampling` cải thiện `Recall` (`p = 0.0048`) và `PR-AUC` (`p = 0.0413`) nhưng làm giảm `F1-score` (`-0.0518`, `p = 0.1094` — không có ý nghĩa).
  * `Class-Weighted` không cải thiện có ý nghĩa thống kê ở cả 3 chỉ số (`p = 0.8375`, `0.7896`, `0.0505`).
