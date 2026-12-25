# Giải Thích Chi Tiết 10 Phương Pháp & Lý Do `SMOTE-Tomek` Tốt Nhất

> [!NOTE]
> Toàn bộ 10 phương pháp trong [`src/models.py`](../src/models.py) đều **cố định `RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)`** (riêng `Balanced Random Forest` dùng biến thể cân bằng nội bộ của `imbalanced-learn`) và thẩm định bằng **`Repeated Stratified 5×3-Fold CV` (`15` folds)** chống rò rỉ dữ liệu trên `20,000` giao dịch (`1 : 570`, `35` ca Fraud).

---

## 1. Chi Tiết 10 Phương Pháp (Theo 4 Nhóm Kỹ Thuật)

### Nhóm A — Đối chứng gốc (Không đổi dữ liệu)

1. **`Baseline (None)`**
   * **Cơ chế:** Huấn luyện thẳng Random Forest trên dữ liệu gốc lệch `1 : 570` (`15,972` hợp lệ / `28` gian lận mỗi Train fold), ngưỡng mặc định `0.50`.
   * **Ưu / Nhược:** `Precision` cao (`0.9032`, chỉ `3` báo nhầm), nhưng thiên hẳn về lớp hợp lệ nên bỏ sót `10/35` ca gian lận (`Recall = 0.7048`, thiệt hại cao nhất `$1,369.17`).

### Nhóm B — Tầng dữ liệu (`Data-level Resampling`, tỷ lệ `0.10 ~ 1 : 10`)

2. **`Random Undersampling (RUS)`**
   * **Cơ chế:** Xóa ngẫu nhiên lớp hợp lệ từ `15,972` xuống còn **`280`** mẫu để khớp tỷ lệ `1 : 10` với `28` ca gian lận.
   * **Ưu / Nhược:** Chạy rất nhanh, kéo `Recall` lên `0.8857`; nhưng **mất `98.2%` dữ liệu hợp lệ** (`15,692` mẫu), khiến `Precision` tụt còn `0.5963` (`21` FP), lệch xác suất `11.92x` và méo thứ hạng đặc trưng (`Spearman ρ = 0.7775`).

3. **`SMOTE`** *(Synthetic Minority Over-sampling Technique)*
   * **Cơ chế:** Giữ nguyên toàn bộ `15,972` mẫu hợp lệ; chọn 1 ca gian lận và 1 láng giềng `k = 5` gần nhất để **nội suy tuyến tính** sinh thêm **`1,569`** mẫu gian lận tổng hợp (tổng `1,597` Fraud).
   * **Ưu / Nhược:** Bảo toàn 100% dữ liệu gốc, hiệu năng mạnh (`Recall = 0.8857`, `F1 = 0.8900`, `PR-AUC = 0.8432`, chi phí `$369.38`). Nhược điểm lý thuyết: có thể nội suy điểm mới gần vùng chồng lấn.

4. **`Borderline-SMOTE`**
   * **Cơ chế:** Tương tự SMOTE nhưng **chỉ nội suy từ các ca gian lận nằm sát ranh giới** giữa hai lớp (nhóm khó phân loại).
   * **Ưu / Nhược:** `F1` (`0.8944`), `Precision` (`0.9472`, chỉ `2` FP) và `Brier` (`0.000408`) rất đẹp; nhưng bỏ sót thêm ca (`Recall = 0.8476`) và **`PR-AUC = 0.8235`** (`Wilcoxon p = 0.1167`, *không* có ý nghĩa thống kê so với Baseline).

5. **`ADASYN`** *(Adaptive Synthetic Sampling)*
   * **Cơ chế:** Sinh nhiều mẫu tổng hợp hơn tại các ca gian lận **khó học** (xung quanh có mật độ mẫu hợp lệ cao).
   * **Ưu / Nhược:** Đạt **`PR-AUC = 0.8453`** (cao nhất xét riêng `PR-AUC`) và `Precision = 0.9097`; nhưng thua `SMOTE-Tomek` về `Recall` (`0.8571`), `F1` (`0.8825`) và nhạy nhiễu hơn khi ép tỷ lệ `1.0`.

### Nhóm C — Lai ghép (`Hybrid`: Over-sampling + Làm sạch biên)

6. **`SMOTE-Tomek`** *(TomekLinks `sampling_strategy="all"`)*
   * **Cơ chế (2 bước):** (1) Chạy `SMOTE (0.10)` sinh `1,569` mẫu gian lận → (2) Dò và xóa **cặp Tomek Links** (2 điểm khác lớp nhưng lại là láng giềng gần nhất của nhau) nhằm làm rõ ranh giới quyết định.
   * **Ưu / Nhược:** Giữ trọn dữ liệu gốc như `SMOTE`, lọc thêm nhiễu giáp ranh → đạt **`Recall = 0.8857`, `F1 = 0.8900`, `PR-AUC = 0.8444`, `Brier = 0.000480`**, chi phí thấp nhất **`$369.38`**.

7. **`SMOTE-ENN`** *(Edited Nearest Neighbours `sampling_strategy="all"`)*
   * **Cơ chế (2 bước):** Chạy `SMOTE (0.10)` → xóa mọi điểm có nhãn khác đa số `3` láng giềng gần nhất (làm sạch **mạnh tay** hơn Tomek Links, loại trung bình `~11.6` mẫu/fold).
   * **Ưu / Nhược:** Giữ được `Recall = 0.8857`, nhưng dọn biên mạnh trên tập cực ít Fraud khiến `F1` (`0.8815`), `PR-AUC` (`0.8428`) và `Precision` (`0.8775`) giảm nhẹ so với `SMOTE-Tomek`.

### Nhóm D — Tầng thuật toán & Hậu xử lý (Không sinh/xóa mẫu tập Train ngoài)

8. **`Balanced Random Forest`** *(Ensemble-level)*
   * **Cơ chế:** Trên **mỗi cây quyết định** (`100` cây), tự động undersample lớp hợp lệ xuống **`1 : 1`** với lớp gian lận trước khi chia nhánh.
   * **Ưu / Nhược:** **`Recall` cao nhất (`0.9048`, bắt `32/35` ca)**; nhưng ở ngưỡng `0.50` bị **lệch xác suất rất nặng (`Prior Shift = 50.31x`)**, nổ **`77` báo động giả** (`Precision = 0.2934`, `F1 = 0.4427`, chi phí `$1,098.71`).

9. **`Class-Weighted (Algorithm-level)`** *(Tầng thuật toán)*
   * **Cơ chế:** Giữ nguyên dữ liệu gốc, gán `class_weight="balanced"` để **tăng trọng số phạt** khi đoán sai lớp gian lận.
   * **Ưu / Nhược:** Xác suất rất ổn định (`Shift = 0.85x`, `Precision = 0.9376`, chỉ `2` FP); nhưng tại ngưỡng `0.50` **`Recall` không tăng (`0.7048`)**, thiệt hại vẫn cao (`$1,194.81`) nếu không hạ ngưỡng xuống `~0.22`.

10. **`Threshold Moving (Nested Baseline)`** *(Hậu xử lý)*
    * **Cơ chế:** Giữ nguyên mô hình `Baseline`, chỉ **dò lại ngưỡng cắt** tối ưu `F1` bên trong Train fold (`Nested CV`, ngưỡng trung bình giảm từ `0.50` → **`0.30`**).
    * **Ưu / Nhược:** Không sinh dữ liệu giả, giữ nguyên xác suất (`Shift = 1.00x`), tăng `Recall` lên `0.8286` và giảm một nửa chi phí (`$1,369.17` → `$672.87`); tuy nhiên **`PR-AUC` không đổi (`0.8029`)** vì mô hình gốc không đổi.

---

## 2. Bảng Xếp Hạng 10 Phương Pháp

Hệ thống trong [`src/evaluate.py`](../src/evaluate.py) và [`app.py`](../app.py) chọn phương pháp dẫn đầu theo công thức tổng hợp ưu tiên bài toán mất cân bằng:

$$\text{Score} = 0.5 \times \text{PR-AUC} + 0.4 \times \text{F1-Score} + 0.1 \times \text{Recall}$$

| Hạng | Phương pháp | Recall | F1-Score | PR-AUC | Precision | Brier | Shift (x) | Chi phí (`$`) | `Score` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`SMOTE-Tomek`** | **0.8857** | **0.8900** | **0.8444** | **0.8944** | **0.000480** | **1.99** | **`$369.38`** | **`0.86677`** |
| 2 | `SMOTE` | 0.8857 | 0.8900 | 0.8432 | 0.8944 | 0.000482 | 2.00 | `$369.38` | `0.86617` |
| 3 | `SMOTE-ENN` | 0.8857 | 0.8815 | 0.8428 | 0.8775 | 0.000498 | 2.07 | `$376.04` | `0.86257` |
| 4 | `ADASYN` | 0.8571 | 0.8825 | 0.8453 | 0.9097 | 0.000466 | 1.94 | `$371.05` | `0.86136` |
| 5 | `Borderline-SMOTE` | 0.8476 | 0.8944 | 0.8235 | 0.9472 | 0.000408 | 1.11 | `$413.05` | `0.85427` |
| 6 | `Threshold Moving` | 0.8286 | 0.8326 | 0.8029 | 0.8367 | 0.000527 | 1.00 | `$672.87` | `0.81735` |
| 7 | `Class-Weighted` | 0.7048 | 0.8039 | 0.8173 | 0.9376 | 0.000470 | 0.85 | `$1,194.81` | `0.80069` |
| 8 | `Random Undersampling` | 0.8857 | 0.7127 | 0.8316 | 0.5963 | 0.003174 | 11.92 | `$542.71` | `0.78945` |
| 9 | `Baseline (None)` | 0.7048 | 0.7910 | 0.8029 | 0.9032 | 0.000527 | 1.00 | `$1,369.17` | `0.78833` |
| 10 | `Balanced Random Forest` | 0.9048 | 0.4427 | 0.8263 | 0.2934 | 0.015118 | 50.31 | `$1,098.71` | `0.68071` |

*(Nguồn: [`results/metrics/comparison_metrics.csv`](../results/metrics/comparison_metrics.csv).)*

---

## 3. Vì Sao `SMOTE-Tomek` Là Phương Pháp Tốt Nhất?

1. **Cân bằng toàn diện nhất (không lệch về 1 chỉ số duy nhất):**
   * `Balanced RF` có `Recall` cao nhất (`0.9048`) nhưng nổ `77` FP (`Precision = 0.2934`).
   * `Borderline-SMOTE` có `F1/Precision` cao nhất (`0.8944 / 0.9472`) nhưng bỏ sót thêm ca gian lận và `PR-AUC` không có ý nghĩa thống kê (`p = 0.1167`).
   * `ADASYN` nhỉnh `PR-AUC` đúng `0.0009` (`0.8453` vs `0.8444`) nhưng thua cả `Recall` (`-2.86%`) lẫn `F1` (`-0.0075`).
   * **`SMOTE-Tomek` xếp hạng #1 (`Score = 0.86677`)** vì đồng thời giữ top đầu ở cả `Recall`, `F1-Score`, `PR-AUC` và `Precision`.

2. **Có ý nghĩa thống kê rõ ràng (`Wilcoxon Signed-Rank`, `15` folds CV):**
   * **`PR-AUC`:** thắng Baseline **`11/15`** fold (hòa `4`, thua `0`), **`p = 0.0015 < 0.05`**.
   * **`Recall`:** thắng **`10/15`** fold (hòa `5`, thua `0`), **`p = 0.0048 < 0.05`**.
   * **`F1-Score`:** thắng **`10/15`** fold (hòa `4`, thua `1`), **`p = 0.0076 < 0.05`**.
   *(Nguồn: [`results/metrics/statistical_significance.csv`](../results/metrics/statistical_significance.csv).)*

3. **Tối ưu chi phí nghiệp vụ & độ ổn định đặc trưng:**
   * Chi phí tài chính thấp nhất: **`$369.38`** (tiết kiệm **`73%`** so với `$1,369.17` của Baseline; thu hồi `$3,034.16 / $3,366.87` tiền gian lận).
   * Bảo toàn thứ hạng đặc trưng quan trọng rất tốt (**`Spearman ρ = 0.8585`**, cao hơn hẳn `RUS = 0.7775`).
   * Xác suất dự báo chỉ dịch chuyển nhẹ (**`1.99x`** so với `11.92x` của `RUS` và `50.31x` của `Balanced RF`).

4. **Lưu ý học thuật trung thực khi phản biện (`SMOTE-Tomek` vs `SMOTE`):**
   * Hai phương pháp rất sát nhau (`0.86677` vs `0.86617`) vì mỗi Train fold chỉ có `28` ca Fraud gốc nên `TomekLinks` chỉ xuất hiện rất ít cặp biên để xóa. Dù vậy, `SMOTE-Tomek` vẫn nhỉnh nhẹ ở `PR-AUC` (`0.8444` vs `0.8432`) và `Brier Score` (`0.000480` vs `0.000482`), đồng thời có thêm cơ chế làm sạch biên an toàn hơn khi mở rộng sang dữ liệu lớn hơn.
