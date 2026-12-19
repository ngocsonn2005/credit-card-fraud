# Giải Thích Toàn Bộ Giao Diện Streamlit (`app.py`)

> [!NOTE]
> **Mục đích chạy Streamlit:** Trình diễn trực quan toàn bộ nghiên cứu, tương tác tham số theo thời gian thực và demo chấm điểm giao dịch gian lận qua web (`http://localhost:8501`).
> **Lệnh khởi chạy:** `D:\anaconda3\Scripts\streamlit.exe run app.py`

---

## 0. Khung Điều Hướng Chung (Sidebar & Thanh Trạng Thái)

| Thành phần | Nội dung hiển thị & Ý nghĩa |
| :--- | :--- |
| **Thanh trên (Command Bar)** | Cho biết tab đang mở, tổng mẫu (`20,000` giao dịch · `0.175%` Fraud), phương pháp dẫn đầu (`SMOTE-Tomek · PR-AUC 0.8444`) và đèn trạng thái nạp model. |
| **Menu trái (4 Workspace)** | Chuyển giữa 4 màn hình: `01 · Tổng quan & EDA`, `02 · Benchmark Imbalanced-learn`, `03 · Phân tích chuyên sâu`, `04 · Chấm điểm Live & Batch`. |
| **Thẻ Champion Pipeline** | Tóm tắt pipeline tốt nhất trên `5×3 Stratified CV`: **`SMOTE-Tomek`**, `PR-AUC = 0.8444`, `F1-Score = 0.8900`, `Ngưỡng khuyến nghị = 0.43`. |
| **Đặc trưng & Artifacts** | Thông số cố định (`Random Forest`, `In-Fold Fit Only`) + 4 đèn kiểm tra file đầu vào (`Dữ liệu thô`, `Pipeline dự báo`, `Bảng đối chiếu`, `Khảo sát tỷ lệ`). |

---

## 1. Tab `01 · Tổng quan & EDA` (Khám Phá Dữ Liệu Gốc)

* **Hero Banner & Hộp Nghịch lý Accuracy:**
  * Giải thích bài toán lệch **`1 : 570`**: nếu đoán 100% là hợp lệ vẫn đạt **`Accuracy = 99.825%`**, nhưng **`Fraud Recall = 0.0000`** (bỏ sót `35/35` ca gian lận) → buộc phải dùng **Recall, F1-score, PR-AUC**.
* **4 Thẻ KPI đầu trang:**
  * `Tổng giao dịch`: `20,000` mẫu (`28` đặc trưng PCA `V1–V28` + `Time`, `Amount`).
  * `Hợp lệ (Class 0)`: `99.82%` (`19,965` giao dịch, trung bình `\$86.27`).
  * `Gian lận (Class 1)`: `35` giao dịch (`0.175%`, tỷ lệ lệch `1 : 570`).
  * `Giá trị gian lận TB`: Trung bình giá trị mỗi ca gian lận (`\$96.20`, cao hơn nhóm hợp lệ).

### 4 Biểu đồ Altair + Bảng kiểm tra bản ghi:
1. **Phân bố hai lớp (Thang Symlog):** Biểu đồ cột ngang dùng thang `symlog` để nhìn rõ đồng thời thanh rất dài (`19,965`) và thanh rất nhỏ (`35`).
2. **Phân tán giá trị giao dịch (`Amount`):** Boxplot thang `symlog` đối chiếu mẫu `1,200` giao dịch bình thường với `35` ca gian lận.
3. **Tần suất gian lận theo chu kỳ 24 giờ:** Biểu đồ vùng/đường tính `(Time // 3600) % 24` theo giờ UTC để thấy khung giờ phát sinh gian lận.
4. **Biên phân tách không gian ẩn (`V14` & `V12`):** Biểu đồ chấm giữa `650` điểm Normal (xám) và `35` điểm Fraud (đỏ) — các ca gian lận thường dồn về vùng âm sâu của `V14`, `V12`.
5. **Kiểm tra bản ghi dữ liệu gốc:** Radio lọc `Tất cả / Chỉ gian lận (Class 1) / Chỉ hợp lệ (Class 0)`, hiển thị tối đa `50` dòng (`Time`, `V1–V28`, `Amount`, `Class`).

---

## 2. Tab `02 · Benchmark Imbalanced-learn` (So Sánh 10 Phương Pháp)

* **Sơ đồ 4 bước (`In-Fold ImbPipeline`):** `Dữ liệu lệch 1:570` → `RobustScaler (In-Fold)` → `Imbalanced-learn` → `Random Forest (100 trees)` — nhấn mạnh chống rò rỉ dữ liệu trong từng fold.
* **Khung điều khiển chạy lại:**
  * `Mô hình cố định`: `Random Forest (scikit-learn)`.
  * `Chế độ thẩm định`: `Repeated Stratified 5×3-Fold CV` (`15` folds) hoặc `Hold-out 80/20` (`7` ca Test).
  * `Tỷ lệ sampling_strategy`: `0.05 (~1:20)`, `0.10 (~1:10 · Tối ưu)`, `0.25`, `0.50`, `1.00 (1:1)`.
  * Checkbox `Class-Weighted` + nút `Chạy Benchmark` (nếu muốn huấn luyện lại trực tiếp từ web).
* **4 Thẻ KPI Dẫn đầu:** Hiển thị phương pháp thắng (`SMOTE-Tomek`), `Recall`, `F1-Score`, `PR-AUC`, `TP/FP/FN` kèm nhãn chênh lệch `+... vs Base` so với `Baseline (None)`.

### Các bảng & biểu đồ trong Tab 02:
1. **Bảng tổng hợp hiệu năng (`comparison_metrics.csv`):**
   * Các cột chỉ số: `Recall`, `F1-Score`, `PR-AUC`, `Precision` (có thanh tiến độ `0 → 1`), `Ngưỡng` (trung bình ngưỡng tối ưu Nested CV), `Chi phí ($)` (`FN mất tiền thật + $10/FP`), `TP / FN / FP`, `Brier` (sai số xác suất dự báo — càng nhỏ càng chuẩn), `Thu hồi ($)` (tiền gian lận cứu được).
2. **Biểu đồ cột ngang so sánh chỉ số:** Dropdown đổi giữa `Recall`, `F1-Score`, `PR-AUC`, `Precision`, `ROC-AUC`; đường đỏ đứt nét là mức `Baseline (None)`.
3. **Bảng tác động lên tập Train (`C0/C1 Trước → Sau`):** Theo dõi chính xác mỗi phương pháp đã sinh thêm bao nhiêu `C1 Tổng hợp (+)`, loại bỏ bao nhiêu `C0/C1`, và xóa bao nhiêu cặp biên `Tomek` / `ENN` (kèm expander xem code Python `ImbPipeline`).
4. **Đường biên đánh đổi `Precision vs Recall` (Pareto):** Trục ngang `Recall`, trục dọc `Precision`, **kích thước chấm tròn tỷ lệ thuận với `F1-Score`** (kèm expander mở ảnh `pr_curves_comparison.png`).
5. **Ma trận nhầm lẫn 2×2 & Đường cong chẩn đoán:** Chọn từng phương pháp để xem chi tiết:
   * `TN` (`TNR`: tỷ lệ nhận đúng hợp lệ) | `FP` (`FPR`: tỷ lệ báo động giả)
   * `FN` (`FNR`: tỷ lệ bỏ sót gian lận) | `TP` (`Recall`: tỷ lệ bắt đúng gian lận)
   * Bên phải là ảnh High-DPI `curves_*.png` gồm đường cong PR và ROC.
6. **Kiểm định Ý nghĩa Thống kê Wilcoxon (`statistical_significance.csv`):** Chọn chỉ số `PR-AUC / F1-Score / Recall` để xem `Baseline TB`, `Phương pháp TB`, `Chênh lệch (Δ)`, tỷ số `Thắng/Hòa/Thua` trên `15` folds và cột **`Wilcoxon p < 0.05` (`✓ Có ý nghĩa` / `— Không`)**.

---

## 3. Tab `03 · Phân tích chuyên sâu` (4 Sub-tab Chi Tiết)

| Sub-tab | Biểu đồ / Dữ liệu hiển thị | Cách đọc & Ý nghĩa |
| :--- | :--- | :--- |
| **01 · Không gian mẫu & Tỷ lệ** | • **Scatter `V14 vs V12` (4 màu):** Hợp lệ gốc (xám), Giữ lại RUS (xanh), Tổng hợp Synthetic (vàng), Gian lận gốc (đỏ) + 4 thẻ đếm số mẫu sau resample.<br>• **Đường độ nhạy `sampling_strategy (0.05 → 1.0)` + Bảng 33 cấu hình** (nút chạy lại `5-Fold CV`). | Thấy trực tiếp vùng `SMOTE/ADASYN` nội suy thêm điểm vàng và thấy đường đỏ/cam (`RUS` F1, `ADASYN` Recall) lao dốc khi kéo tỷ lệ từ `0.10` lên `1.00`. |
| **02 · Ngưỡng & Chi phí tài chính** | • **2 Biểu đồ đường theo Ngưỡng (`0.10 → 0.90`):** `F1-Score` và `Recall` (đường đứt nét tại `0.50`).<br>• **Cột chồng Chi phí Tài chính:** `Thiệt hại bỏ sót (FN)` + `Chi phí xác minh ($10/FP)`.<br>• **Biểu đồ Prior Shift (thang Symlog):** Đường đứt nét `1.0x` (đỏ: lệch `>= 5x`, vàng: `1.5–5x`, xanh: `~1x`) + expander `calibration_prior_shift.png`, `cost_sensitive_comparison.png`. | Lý giải vì sao `Balanced RF` bị lệch xác suất `50.31x` (cần ngưỡng ~`0.72`), còn `SMOTE-Tomek` giữ chi phí thấp nhất (`\$369.38` vs `\$1,369.17` Baseline). |
| **03 · `k_neighbors` & Đặc trưng** | • **Biểu đồ đường `k = 3, 5, 7` + Bảng 9 cấu hình** (`SMOTE`, `Borderline-SMOTE`, `ADASYN` ở `0.10`).<br>• **Thẻ Spearman `ρ vs Baseline`** (`>= 0.85` xanh lá).<br>• **Heatmap Top-10 PCA Importance** (`V10, V17, V14, V12, V16...`) + ảnh `feature_importance_comparison.png`. | Chứng minh `k = 5` ổn định nhất và `SMOTE/SMOTE-Tomek` giữ thứ tự biến quan trọng giống Baseline (`ρ = 0.8585`). |
| **04 · Phân tích lỗi bỏ sót (`FN`)** | • **4 KPI phân loại 35 ca Fraud:** `Tổng 35 ca`, `Hard Overlap (>= 8/9 PP)`, `Vùng biên`, `Outlier`.<br>• **Scatter khoảng cách (`nearest_normal_dist` vs `nearest_fraud_dist`):** có đường chéo `y = x`.<br>• **Bảng chi tiết 35 ca Fraud** (`fn_error_analysis.csv`) + ảnh `fn_error_analysis.png`. | Điểm nằm **trên đường chéo `y = x`** gần cụm Normal hơn cụm Fraud (`4` ca sót `8–9/9` phương pháp), nên không thể bắt `100%` mà không nổ `FP`. |

---

## 4. Tab `04 · Chấm điểm Live & Batch` (Demo Ứng Dụng Thực Tế)

Dùng radio phía trên để chuyển giữa **2 chế độ** chạy bằng `best_model.joblib` (`SMOTE-Tomek + Random Forest`) và `preprocessor.joblib`:

### 4A. Chấm điểm giao dịch đơn lẻ (`Live Inference`)
* **Cột trái (Đầu vào & Tham số):**
  * **3 nút kịch bản nạp nhanh:** `Hợp lệ · $42.5` (từ mẫu Class 0), `Đêm · $750` (từ mẫu Fraud 1), `Thử thẻ · $2.99` (từ mẫu Fraud nhỏ).
  * **Thông số cơ bản:** `Giá trị giao dịch ($)`, `Mốc thời gian (giây)`.
  * **Thanh trượt `Ngưỡng kích hoạt cảnh báo` (`0.10 – 0.90`):** Mặc định tại **`0.43`** (ngưỡng tối ưu Nested CV); có nút **`Tối ưu (0.43)`** để đưa về mặc định.
  * **Tín hiệu PCA:** Hiển thị trực tiếp 4 biến nhạy nhất **`V14, V12, V10, V17`** và expander chỉnh toàn bộ `V1–V28` + nút `Đánh giá lại giao dịch`.
* **Cột phải (Kết quả dự báo tức thời):**
  * **Đồng hồ bán nguyệt SVG (`0% – 100%`) + vạch kim ngưỡng chặn + độ trễ (`ms`)**:
    * **`CHẶN GIAO DỊCH (GIAN LẬN)`** (đỏ): khi `P(Fraud) >= Ngưỡng`.
    * **`XEM XÉT (NGHI NGỜ)`** (vàng): khi `P(Fraud) >= max(0.25, 0.6 × Ngưỡng)` nhưng chưa vượt ngưỡng chặn.
    * **`PHÊ DUYỆT (HỢP LỆ)`** (xanh dương): khi xác suất thấp dưới mức xem xét.
  * **Bảng tóm tắt nhanh:** Ngưỡng quyết định, giá trị giao dịch, `V14 / V12` và khuyến nghị xử lý (chặn sinh trắc học / 3D-Secure OTP / thông qua).
  * **Biểu đồ `Tín hiệu rủi ro cục bộ` (Top-8):** Tính đóng góp theo **`|Z-score| × Feature Importance`** — thanh **đỏ** là biến lệch khỏi chuẩn Normal từ `|Z| >= 1.5` trở lên (đẩy tăng rủi ro), thanh **xanh** là gần mức bình thường.

### 4B. Quét lô giao dịch CSV (`Batch Audit`)
* **Đầu vào:** Tải lên file `.csv` chứa đủ `30` cột đặc trưng (`Time`, `V1–V28`, `Amount`), hoặc nhấn **`Nạp tệp giao dịch mẫu`** + chỉnh thanh trượt **`Ngưỡng phân loại lô` (`0.10 – 0.90`)**.
* **4 Thẻ KPI:** `Tổng giao dịch quét`, `Giao dịch bị gắn cờ` (% tổng lô), `Giá trị rủi ro chặn được ($)`, `Tổng giá trị lô ($)`.
* **Biểu đồ Histogram xác suất toàn lô:** Chia cột bước `5%` (`0–100%`), tô xanh (`Hợp lệ`) vs đỏ (`Gian lận`) kèm đường đứt nét tại ngưỡng cắt.
* **Bảng kiểm toán & Xuất file:** Lọc `Tất cả bản ghi / Chỉ ca gian lận / Chỉ giao dịch hợp lệ` (kèm thanh `Risk (%)`) và nút **`Xuất báo cáo kiểm toán CSV`** tải về file `audit_report.csv`.
