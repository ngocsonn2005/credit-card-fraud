# Giải Thích Kết Quả Thực Nghiệm Chính (`main.py --run-all`)

> **Mục đích khi chạy lệnh:** Huấn luyện và đánh giá công bằng 10 chiến lược xử lý mất cân bằng trên mô hình cố định `Random Forest` (Repeated Stratified 5×3 CV), kiểm định thống kê Wilcoxon, phân tích chi phí tài chính / lỗi bỏ sót và xuất ra bộ model tốt nhất (`best_model.joblib`) cùng toàn bộ biểu đồ cho báo cáo và web Streamlit.

Tài liệu tổng hợp ngắn gọn, đầy đủ kết quả chạy lệnh:

```powershell
D:\anaconda3\python.exe main.py --run-all
```

* **Dữ liệu & mô hình cố định:** `20,000` giao dịch (`19,965` Normal / `35` Fraud = `0.175%`, tỷ lệ `1 : 570`), đánh giá bằng **Repeated Stratified 5×3-Fold CV (`15 folds`)** trên `RandomForestClassifier` (cố định) với tỷ lệ resample mặc định `sampling_strategy = 0.10 (~1:10)`.
* **Pipeline chiến thắng:** **`SMOTE-Tomek + RANDOM_FOREST`** (lưu tại `results/models/best_model.joblib`, ngưỡng khuyến nghị `0.43` trong `results/models/model_metadata.json`).

---

## 0. Kết Quả Sau Khi Chạy Xong Sẽ Ở Đâu?

Mỗi lần chạy lại lệnh `D:\anaconda3\python.exe main.py --run-all`, kết quả được hiển thị **vừa trên Terminal vừa tự động lưu đè (cập nhật mới)** vào 3 thư mục con trong `results/`:

| Nơi lưu / hiển thị | Nội dung cụ thể được tạo ra |
| :--- | :--- |
| **1. Trên Terminal** | Log chạy `1/10 → 10/10`, bảng tổng kết 10 phương pháp, dòng `[BEST PIPELINE] SMOTE-Tomek + RANDOM_FOREST` và danh sách đường dẫn file đã lưu. |
| **2. Số liệu (`results/metrics/`)** | • `comparison_metrics.csv` (và `comparison_metrics.json`) — bảng chỉ số chính 10 phương pháp<br>• `statistical_significance.csv` — kiểm định Wilcoxon & paired t-test trên `15` folds<br>• `feature_importance_comparison.csv` — độ quan trọng 30 đặc trưng & Spearman `ρ`<br>• `threshold_sensitivity.csv` — biến thiên `Recall, Precision, F1` theo ngưỡng `0.10 → 0.90`<br>• `fn_error_analysis.csv` — chẩn đoán hình học toàn bộ `35` ca Fraud |
| **3. Biểu đồ PNG (`results/figures/`)** | • `benchmark_comparison.png`, `pr_curves_comparison.png`, `calibration_prior_shift.png`<br>• `cost_sensitive_comparison.png`, `threshold_sensitivity.png`, `feature_importance_comparison.png`, `fn_error_analysis.png`<br>• Bộ ảnh chi tiết từng phương pháp: `cm_*.png` (ma trận nhầm lẫn) & `curves_*.png` (đường cong PR/ROC) |
| **4. Mô hình (`results/models/`)** | • `best_model.joblib` — pipeline tốt nhất (`SMOTE-Tomek + Random Forest`)<br>• `preprocessor.joblib` — bộ chuẩn hóa `RobustScaler` fit riêng trên tập Train<br>• `model_metadata.json` — thông tin phương pháp thắng & ngưỡng khuyến nghị (`0.43`) |

> **Ghi chú:** Giao diện web Streamlit (`app.py`) tự động đọc các file mới nhất trong `results/` ở trên để hiển thị; còn các file tài liệu `docs/GIAI_THICH_*.md` chỉ là bản tóm tắt tĩnh để bạn đọc/báo cáo (không tự sửa khi chạy Python).

---

## 1. Bảng So Sánh 10 Phương Pháp (`comparison_metrics.csv`)

![So sánh 10 phương pháp theo Recall, F1-Score và PR-AUC](../results/figures/benchmark_comparison.png)

| Phương pháp | Tỷ lệ | Recall | F1-score | PR-AUC | Precision | ROC-AUC | TP / FP / FN | Nested Opt Th* / F1 | Tổng chi phí (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **Baseline (None)** | N/A | 0.7048 | 0.7910 | 0.8029 | 0.9032 | 0.9656 | 25 / 3 / 10 | 0.300 / 0.8326 | 1,369.17 |
| **Random Undersampling** | 0.10 | 0.8857 | 0.7127 | 0.8316 | 0.5963 | **0.9790** | 31 / 21 / 4 | 0.623 / 0.8087 | 542.71 |
| **SMOTE** | 0.10 | 0.8857 | 0.8900 | 0.8432 | 0.8944 | 0.9660 | 31 / 4 / 4 | 0.433 / 0.8737 | **369.38** |
| **Borderline-SMOTE** | 0.10 | 0.8476 | **0.8944** | 0.8235 | **0.9472** | 0.9654 | 30 / 2 / 5 | 0.403 / **0.8878** | 413.05 |
| **ADASYN** | 0.10 | 0.8571 | 0.8825 | **0.8453** | 0.9097 | 0.9674 | 30 / 3 / 5 | 0.380 / 0.8734 | 371.05 |
| **SMOTE-Tomek (Tốt nhất)** | 0.10 | 0.8857 | 0.8900 | 0.8444 | 0.8944 | 0.9663 | 31 / 4 / 4 | 0.433 / 0.8737 | **369.38** |
| **SMOTE-ENN** | 0.10 | 0.8857 | 0.8815 | 0.8428 | 0.8775 | 0.9673 | 31 / 4 / 4 | 0.510 / 0.8762 | 376.04 |
| **Balanced Random Forest** | 1:1/cây | **0.9048** | 0.4427 | 0.8263 | 0.2934 | 0.9768 | 32 / 77 / 3 | 0.723 / 0.8255 | 1,098.71 |
| **Class-Weighted** | N/A | 0.7048 | 0.8039 | 0.8173 | 0.9376 | 0.9658 | 25 / 2 / 10 | 0.217 / 0.8774 | 1,194.81 |
| **Threshold Moving (Nested)** | N/A | 0.8286 | 0.8326 | 0.8029 | 0.8367 | 0.9656 | 29 / 6 / 6 | 0.300 / 0.8326 | 672.87 |

> **Chú ý biểu đồ `benchmark_comparison.png`:** Ba cột con (`Recall`, `F1-Score`, `PR-AUC`) sắp xếp thứ tự giá trị riêng cho từng cột nên cần đối chiếu trực tiếp với bảng số liệu trên theo đúng tên phương pháp.

### Ý nghĩa từng nhóm phương pháp:
* **Baseline & Algorithm-level (`Class-Weighted`):** Giữ nguyên phân phối gốc (`15,972 : 28`) nên bỏ sót nặng (`10` ca Fraud, `Recall = 0.7048`), thiệt hại tài chính cao nhất (`\$1,369.17` và `\$1,194.81`).
* **Threshold Moving (Nested):** Không đổi dữ liệu, chỉ hạ ngưỡng từ `0.5 → 0.30` giúp `Recall` tăng từ `0.7048 → 0.8286`, nhưng `PR-AUC` không đổi (`0.8029`) vì xác suất xếp hạng của mô hình không thay đổi.
* **Nhóm Undersampling (`RUS`, `Balanced RF`):** Kéo `Recall` lên rất cao (`0.8857 – 0.9048`), nhưng mất thông tin lớp hợp lệ khiến báo động giả (`FP`) tăng vọt (`21` ở RUS, `77` ở Balanced RF), làm `Precision` và `F1-score` sụt giảm mạnh.
* **Nhóm Oversampling & Hybrid (`SMOTE`, `SMOTE-Tomek`, `SMOTE-ENN`, `ADASYN`, `Borderline-SMOTE`):** Đều giữ `F1 > 0.88` và `Recall ~0.85–0.89`. **`SMOTE-Tomek`** đạt cân bằng toàn diện nhất: `Recall = 0.8857`, `F1 = 0.8900`, `PR-AUC = 0.8444` (nhỉnh hơn `SMOTE` thuần `0.8432`), cứu được `90.12%` giá trị tiền gian lận.

---

## 2. Đường Cong Precision-Recall & Kiểm Định Wilcoxon

![Đường cong Precision-Recall trên 10 phương pháp](../results/figures/pr_curves_comparison.png)

* Trên biểu đồ PR tổng hợp từ 15 fold CV (`pr_curves_comparison.png`), mọi đường cong đều vượt rất xa mốc ngẫu nhiên (`0.0018`). Các phương pháp Oversampling/Hybrid giữ Precision > 0.90 tới vùng `Recall ~0.85–0.89`. *(Lưu ý: giá trị trên legend là PR-AUC trên toàn vector dự đoán ghép fold, hơi khác nhẹ so với trung bình cộng 15 fold trong bảng `pr_auc_cv_mean`.)*

### Kiểm định ý nghĩa thống kê Wilcoxon Signed-Rank vs Baseline (`statistical_significance.csv`, 15 folds)

| Phương pháp (vs Baseline) | Recall (Δ / Win-Tie-Loss / p) | F1-score (Δ / Win-Tie-Loss / p) | PR-AUC (Δ / Win-Tie-Loss / p) | Đạt `p < 0.05` cả 3? |
| :--- | :---: | :---: | :---: | :---: |
| **SMOTE** | +0.1810 (`10/5/0`, **0.0048**) | +0.1077 (`10/4/1`, **0.0076**) | +0.0259 (`11/4/0`, **0.0015**) | **Có (3/3)** |
| **SMOTE-Tomek** | +0.1810 (`10/5/0`, **0.0048**) | +0.1077 (`10/4/1`, **0.0076**) | +0.0259 (`11/4/0`, **0.0015**) | **Có (3/3)** |
| **ADASYN** | +0.1524 (`10/2/3`, **0.0167**) | +0.0967 (`11/0/4`, **0.0330**) | +0.0229 (`9/6/0`, **0.0042**) | **Có (3/3)** |
| **SMOTE-ENN** | +0.1810 (`10/5/0`, **0.0048**) | +0.0995 (`9/3/3`, **0.0186**) | +0.0177 (`9/4/2`, **0.0330**) | **Có (3/3)** |
| **Borderline-SMOTE** | +0.1429 (`9/4/2`, **0.0197**) | +0.1075 (`10/3/2`, **0.0120**) | +0.0115 (`8/4/3`, 0.1167) | 2/3 (trừ PR-AUC) |
| **Random Undersampling** | +0.1810 (`10/5/0`, **0.0048**) | -0.0518 (`5/1/9`, 0.1094) | +0.0128 (`10/3/2`, **0.0413**) | 2/3 (F1 giảm) |
| **Balanced Random Forest** | +0.2000 (`12/3/0`, **0.0021**) | -0.3181 (`1/0/14`, **0.0008**) | +0.0138 (`9/3/3`, 0.2787) | 2/3 (F1 giảm mạnh) |
| **Class-Weighted** | 0.0000 (`5/5/5`, 0.8375) | +0.0152 (`6/4/5`, 0.7896) | +0.0173 (`9/4/2`, **0.0414**) | 1/3 (chỉ PR-AUC) |
| **Threshold Moving** | +0.1238 (`9/6/0`, **0.0066**) | +0.0501 (`8/3/4`, 0.2390) | 0.0000 (`0/15/0`, 1.0000) | 1/3 (chỉ Recall) |

→ Chỉ **4 phương pháp Oversampling/Hybrid (`SMOTE`, `SMOTE-Tomek`, `ADASYN`, `SMOTE-ENN`)** cải thiện **đồng thời cả 3 chỉ số với `p < 0.05`**.

---

## 3. Hiệu Chỉnh Xác Suất (Prior Shift) & Độ Nhạy Ngưỡng

![Calibration và dịch chuyển xác suất tiên nghiệm](../results/figures/calibration_prior_shift.png)

![Độ nhạy F1-Score và Recall theo ngưỡng quyết định](../results/figures/threshold_sensitivity.png)

* **Hiện tượng Prior Shift:** Tỷ lệ gian lận thực tế là `0.00175`.
  * `Balanced Random Forest` ép tỷ lệ `1:1` mỗi cây đẩy `mean_pred_prob` lên **`0.0880`** (gấp `50.31×` thực tế, `Brier = 0.015118`), `RUS (0.10)` đẩy lên **`0.0209`** (`11.92×`, `Brier = 0.003174`). Do đó ngưỡng mặc định `0.5` tạo hàng loạt FP; phải nâng ngưỡng lên `0.62–0.72` mới khôi phục F1.
  * Ngược lại, `SMOTE` và `SMOTE-Tomek` ở tỷ lệ `0.10` giữ `mean_pred_prob ≈ 0.0035` (`~2×`) và `Brier = 0.00048`, rất sát hiệu chỉnh thực tế và đạt đỉnh F1 ngay quanh ngưỡng `0.43–0.55` (`threshold_sensitivity.csv`: đạt đỉnh `F1 = 0.8986` tại ngưỡng `0.55`, nested CV chọn `0.433`).

---

## 4. Hiệu Quả Chi Phí Tài Chính (`cost_sensitive_comparison.png`)

![Phân tích chi phí tài chính theo giá trị giao dịch](../results/figures/cost_sensitive_comparison.png)

* Mô hình chi phí: mỗi ca bỏ sót (`FN`) mất đúng giá trị tiền giao dịch, mỗi cảnh báo giả (`FP`) tốn chi phí xác minh `\$10`. Tổng tiền gian lận thực tế trên tập đánh giá: **`\$3,366.87`**.
* **`SMOTE` & `SMOTE-Tomek`** cứu được **`\$3,034.16` (`90.12%`)**, chỉ tốn `\$36.67` chi phí xác minh (`FP`) và mất `\$332.71` (`FN`) → **Tổng chi phí thấp nhất: `\$369.38`**, giảm **`73.0%`** thiệt hại so với `Baseline` (`\$1,369.17`).
* `Balanced Random Forest` tuy cứu tiền cao (`\$3,034.83`), nhưng phải trả `\$766.67` cho 77 cảnh báo giả nên tổng chi phí đội lên `\$1,098.71`.

---

## 5. Phân Tích Lỗi Bỏ Sót (FN) & Độ Quan Trọng Đặc Trưng

![Vị trí 35 ca Fraud và nguyên nhân lỗi FN](../results/figures/fn_error_analysis.png)

* **Phân tích 35 ca Fraud (`fn_error_analysis.csv`):** Có `21/35` ca bị tất cả mô hình bắt gọn (`0/9` sót), `14/35` ca từng bị ít nhất 1/9 phương pháp bỏ sót. Đáng chú ý có **4 ca "cứng đầu" nhất** (`#3943`, `#13410`, `#10170` bị sót `9/9`, `#8628` bị sót `8/9`): tất cả đều có khoảng cách tới cụm hợp lệ (`0.44 – 4.78`) nhỏ hơn hẳn khoảng cách tới cụm gian lận (`6.14 – 10.18`), nằm sâu trong đám mây `Normal (0)` (`k5_fraud_neighbors = 0`).

![So sánh độ quan trọng đặc trưng trước và sau resampling](../results/figures/feature_importance_comparison.png)

* **Ổn định đặc trưng (`feature_importance_comparison.csv`):** Top-5 biến quyết định vẫn giữ vững vị thế sau khi tái lấy mẫu gồm **`V10, V17, V14, V12, V16`**. Hệ số tương quan hạng **Spearman so với Baseline** rất cao ở `SMOTE` và `SMOTE-Tomek` (**`ρ = 0.8585`**), chứng minh việc sinh mẫu tổng hợp không làm biến dạng cấu trúc học của Random Forest (nhỉnh hơn `Borderline-SMOTE 0.8265`, `ADASYN 0.8216`, và `RUS 0.7775`).
