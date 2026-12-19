# Giải Thích Chi Tiết Giao Diện Streamlit (`app.py`)

> [!NOTE]
> **Mục đích của giao diện web (`Imbalance Lab`):** Trực quan hóa toàn bộ nghiên cứu xử lý mất cân bằng dữ liệu gian lận thẻ tín dụng, cho phép tinh chỉnh tham số thực nghiệm và thử nghiệm chấm điểm giao dịch theo thời gian thực (`Live & Batch`).
> **Lệnh chạy nhanh:** `& "D:\anaconda3\python.exe" -m streamlit run app.py` (tại thư mục `credit-card-fraud/`, mở tại `http://localhost:8501`).

---

## Mục Lục Nhanh

| Trang / Thành phần | Nội dung chính |
| :--- | :--- |
| [**0. Khung điều hướng chung**](#0-khung-điều-hướng-chung-sidebar--command-bar) | Thanh trạng thái trên cùng, menu 4 workspace, thẻ Champion và trạng thái file artifacts. |
| [**1. Tab `01 · Tổng quan & EDA`**](#1-tab-01--tổng-quan--eda-khám-phá-dữ-liệu-gốc) | Nghịch lý Accuracy (`1 : 570`), 4 KPI dữ liệu, 4 biểu đồ phân bố & bảng soi bản ghi gốc. |
| [**2. Tab `02 · Benchmark Imbalanced-learn`**](#2-tab-02--benchmark-imbalanced-learn-so-sánh-10-phương-pháp) | Pipeline chống rò rỉ 4 bước, bảng đối chiếu 10 phương pháp, Pareto, ma trận 2×2 & Wilcoxon. |
| [**3. Tab `03 · Phân tích chuyên sâu`**](#3-tab-03--phân-tích-chuyên-sâu-4-sub-tab) | Không gian mẫu `V14–V12`, độ nhạy tỷ lệ, tối ưu ngưỡng & chi phí, `k_neighbors` & lỗi bỏ sót FN. |
| [**4. Tab `04 · Chấm điểm Live & Batch`**](#4-tab-04--chấm-điểm-live--batch-demo-ứng-dụng) | Chấm điểm đơn lẻ bằng đồng hồ SVG + giải thích cục bộ và quét hàng loạt tệp CSV. |
| [**5. Từ điển nhanh thông số**](#5-từ-điển-nhanh-các-thông-số-quan-trọng) | Giải thích dễ hiểu ý nghĩa các chỉ số đánh giá và tham số mô hình. |

---

## 0. Khung Điều Hướng Chung (Sidebar & Command Bar)

* **Thanh trạng thái trên cùng (`Command Bar`):** Luôn hiển thị tên trang đang mở, quy mô mẫu (`20,000 giao dịch · 0.175% Fraud`), phương pháp dẫn đầu (`Champion: SMOTE-Tomek · PR-AUC 0.8444`) và đèn báo nạp mô hình (`Mô hình sẵn sàng`).
* **Menu trái (`Midnight Navy Rail`):**
  * **Điều hướng Workspace:** Chuyển đổi giữa 4 màn hình chức năng (`01` → `04`).
  * **Thẻ Champion Pipeline (`5×3 Stratified CV`):** Tóm tắt kết quả pipeline tốt nhất: **`SMOTE-Tomek`**, `PR-AUC = 0.8444`, `F1-Score = 0.8900`, `Ngưỡng = 0.43`.
  * **Đặc trưng dữ liệu:** Nhắc lại thiết lập cố định của thí nghiệm (`20,000` mẫu, `35` ca Fraud, mô hình `Random Forest`, nguyên tắc chống rò rỉ `In-Fold Fit Only`).
  * **Trạng thái Artifacts:** 4 đèn kiểm tra nhanh các tệp đầu vào/đầu ra (`Dữ liệu thô`, `Pipeline dự báo`, `Bảng đối chiếu`, `Khảo sát tỷ lệ`).

---

## 1. Tab `01 · Tổng quan & EDA` (Khám Phá Dữ Liệu Gốc)

![Giao diện Tab 01 - Tổng quan và Khám phá dữ liệu EDA](streamlit_figures/01_eda_overview.png)

### A. Hero Banner & Hộp Nghịch Lý Accuracy
* Trình bày tên đề tài nghiên cứu và minh họa lý do không thể dùng `Accuracy` trên dữ liệu mất cân bằng **`1 : 570`**:
  * Nếu một mô hình "lười" đoán **100% giao dịch là hợp lệ**, nó vẫn đạt **`Accuracy ngây thơ = 99.825%`**, nhưng **`Fraud Recall = 0.0000`** (bỏ lọt toàn bộ `35/35` ca gian lận).
  * Vì vậy, toàn bộ nghiên cứu bắt buộc đánh giá bằng bộ chỉ số **`Recall`**, **`F1-Score`** và **`PR-AUC`** trên **`5×3 Stratified CV`**.

### B. 4 Thẻ KPI Đầu Trang
* **`Tổng giao dịch`:** `20,000` mẫu lấy phân tầng từ bộ `mlg-ulb/creditcardfraud` (`28` đặc trưng ẩn danh PCA `V1–V28` + `Time`, `Amount`).
* **`Hợp lệ (Class 0)`:** `99.83%` (`19,965` giao dịch bình thường, giá trị trung bình `$86.27`).
* **`Gian lận (Class 1)`:** `35` giao dịch (`0.175%`, tỷ lệ chênh lệch `1 : 570`).
* **`Giá trị gian lận TB`:** `$96.20` — cao hơn giao dịch hợp lệ `+$9.93`.

### C. 4 Biểu Đồ Altair & Bảng Kiểm Tra Dữ Liệu
1. **Phân bố hai lớp (Thang Symlog):** Biểu đồ cột ngang dùng thang đo phi tuyến `symlog` để mắt thường nhìn thấy đồng thời thanh `19,965` (xanh dương) và thanh `35` (đỏ) mà thanh nhỏ không bị biến mất.
2. **Phân tán giá trị giao dịch (`Amount`):** Boxplot thang `symlog ($)` so sánh toàn dải `min–max` giữa mẫu `1,200` giao dịch Bình thường (xanh dương) và `35` ca Gian lận (đỏ).
3. **Tần suất gian lận theo chu kỳ 24 giờ:** Biểu đồ đường/vùng màu đỏ quy đổi `(Time // 3600) % 24` để quan sát số ca gian lận xuất hiện theo từng khung giờ (`0–23h` UTC).
4. **Biên phân tách không gian ẩn (`V14 & V12`):** Biểu đồ phân tán giữa `650` mẫu Bình thường (xám) và `35` ca Gian lận (đỏ). Nhóm gian lận có xu hướng tách về vùng **giá trị âm sâu** của `V14` và `V12`.
5. **Kiểm tra bản ghi dữ liệu gốc:** Nằm ngay dưới 4 biểu đồ, có radio lọc `Tất cả giao dịch` / `Chỉ gian lận (Class 1)` / `Chỉ hợp lệ (Class 0)` và hiển thị tối đa `50` dòng đầu (`Time (s)`, `V1–V28`, `Amount ($)`, `Class`).

---

## 2. Tab `02 · Benchmark Imbalanced-learn` (So Sánh 10 Phương Pháp)

![Giao diện Tab 02 - Phần trên gồm Pipeline, Bảng điều khiển, KPI và Bảng tổng hợp](streamlit_figures/02_benchmark_top.png)

### A. Sơ Đồ Quy Trình 4 Bước & Bộ Điều Khiển Thực Nghiệm
* **Luồng `In-Fold ImbPipeline`:** `01 Dữ liệu lệch 1:570` → `02 RobustScaler (In-Fold)` → `03 Imbalanced-learn` → `04 Random Forest (100 trees)`. Việc đặt cả `RobustScaler` lẫn bộ resample vào trong từng fold đảm bảo **không rò rỉ dữ liệu tập Test**.
* **Khung cấu hình chạy lại trực tiếp trên web:**
  * `Mô hình cố định`: `Random Forest (scikit-learn)`.
  * `Chế độ thẩm định`: `Repeated Stratified 5×3-Fold CV` (`15` folds, mặc định) hoặc `Hold-out 80/20` (`7` ca Test).
  * `Tỷ lệ sampling_strategy`: `0.05 (~1:20)`, `0.10 (~1:10 · Tối ưu)`, `0.25 (~1:4)`, `0.50 (~1:2)`, `1.00 (1:1 · Mặc định)`.
  * Checkbox `Đối chiếu thêm Class-Weighted` + nút xanh **`Chạy Benchmark`** để huấn luyện lại nếu muốn đổi cấu hình.
* **4 Thẻ KPI Dẫn Đầu:** Hiển thị phương pháp thắng (`SMOTE-Tomek`, tỷ lệ `0.10`), đạt `Recall = 0.8857` (`TP 31/35`, `+18.1% vs Base`), `F1-Score = 0.8900` (`+0.0990 vs Base`), `PR-AUC = 0.8444` (`FN 4 · FP 4`, `+0.0415 vs Base`).

### B. Bảng Tổng Hợp Hiệu Năng (`comparison_metrics.csv`)
Đối chiếu **10 phương pháp** (`Baseline`, `Random Undersampling`, `SMOTE`, `Borderline-SMOTE`, `ADASYN`, `SMOTE-Tomek`, `SMOTE-ENN`, `Balanced Random Forest`, `Class-Weighted`, `Threshold Moving`):
* **`Recall`, `F1-Score`, `PR-AUC`, `Precision`:** Hiển thị kèm thanh tiến độ `0 → 1`.
* **`Ngưỡng`:** Trung bình ngưỡng quyết định tối ưu thu được từ *Nested CV* (thay vì cố định `0.50`).
* **`Chi phí ($)` & `Thu hồi ($)`:** Tổng thiệt hại tài chính (`tổng tiền ca Fraud bỏ sót FN + $10 × số ca báo động giả FP`) và tổng số tiền gian lận mô hình chặn được.
* **`TP / FN / FP`:** Số ca bắt đúng (`TP`), bỏ sót (`FN`), và báo nhầm (`FP`) cộng gộp out-of-fold trên `20,000` giao dịch (`SMOTE-Tomek`: bắt `31/35`, sót `4`, nhầm `4`, chi phí thấp nhất `$369`).
* **`Brier`:** Sai số xác suất dự báo (`Brier Score`) — số càng nhỏ nghĩa là xác suất mô hình đưa ra càng đáng tin cậy.

### C. Biểu Đồ So Sánh, Pareto, Ma Trận Nhầm Lẫn & Kiểm Định Thống Kê

![Giao diện Tab 02 - Biểu đồ cột ngang, tác động mẫu Train, Pareto và Ma trận nhầm lẫn](streamlit_figures/03_benchmark_charts.png)

1. **Biểu đồ cột ngang so sánh chỉ số:** Dùng dropdown đổi giữa `Recall`, `F1-Score`, `PR-AUC`, `Precision`, `ROC-AUC`. Thanh xám là `Baseline (None)`, đường đỏ đứt nét đánh dấu mức Baseline để thấy ngay phương pháp nào vượt trội hơn.
2. **Bảng Tác động lên phân bố lớp tập Train (`C0/C1 Trước → Sau`):** Theo dõi trên mỗi train fold (`15,972` Normal / `28` Fraud), từng kỹ thuật đã tạo thêm bao nhiêu `C1 Tổng hợp (+)`, loại bỏ bao nhiêu `C0 / C1` hay dọn bao nhiêu cặp biên `Tomek` / `ENN` (kèm expander xem code `ImbPipeline`).
3. **Đường biên đánh đổi `Precision vs Recall` (Pareto):** Trục ngang `Recall`, trục dọc `Precision`, **kích thước chấm tròn tỷ lệ thuận với `F1-Score`**. Điểm càng sát **góc trên bên phải** càng lý tưởng (vừa bắt nhiều gian lận, vừa ít báo nhầm). Có expander mở ảnh gốc `pr_curves_comparison.png`.
4. **Ma trận nhầm lẫn 2×2 & Đường cong PR/ROC:** Dropdown chọn từng pipeline để đọc 4 ô `TN (TNR)`, `FP (FPR)`, `FN (FNR)`, `TP (Recall)` ngay cạnh đồ thị `curves_<model>.png`.
5. **Kiểm định Ý nghĩa Thống kê Wilcoxon (`statistical_significance.csv`):** Chọn chỉ số `PR-AUC / F1-Score / Recall` để xem trung bình Baseline vs Phương pháp, chênh lệch `Δ`, tỷ số `Thắng/Hòa/Thua` qua `15` folds và cột `Ý nghĩa (p < 0.05)` (`✓ Có ý nghĩa` nếu `p < 0.05`).

---

## 3. Tab `03 · Phân tích chuyên sâu` (4 Sub-Tab)

Trang này chia thành **4 sub-tab** để đào sâu bản chất hình học, ngưỡng quyết định, tham số và nguyên nhân sai số của mô hình.

### Sub-tab 01 · Không gian mẫu & Tỷ lệ

![Sub-tab 01 - Không gian mẫu V14 vs V12 sau Resampling và Độ nhạy tỷ lệ](streamlit_figures/04_deep_dive_geometry.png)

* **Không gian mẫu Train (`V14 vs V12`):** Chọn kỹ thuật resampling (`SMOTE`, `Borderline-SMOTE`, `ADASYN`, `SMOTE-Tomek`, `SMOTE-ENN`, `RUS`, `Baseline`) và tỷ lệ (`0.05 → 1.00`) để xem:
  * **4 KPI đếm mẫu:** `Train Class 0 (Sau)`, `Train Class 1 (Sau)`, `Tỷ lệ sau Resample` (`1 : 10.0` so với gốc `1 : 570`), và số mẫu `Làm sạch biên`.
  * **Scatter 4 màu:** **Xám** (`Hợp lệ gốc`), **Xanh dương** (`Hợp lệ giữ lại của RUS`), **Vàng cam** (`Gian lận tổng hợp Synthetic`), **Đỏ** (`Gian lận gốc`). Nhìn rõ cách `SMOTE` nội suy các điểm vàng nối giữa các ca gian lận gốc.
* **Khảo sát độ nhạy tỷ lệ `sampling_strategy (0.05 → 1.0)`:** Biểu đồ đường (đổi giữa `PR-AUC`, `F1-Score`, `Recall`, `Precision`), bảng `33` dòng (`sampling_ratio_study.csv`) và nút chạy lại `5-Fold CV`. Kết quả cho thấy giữ tỷ lệ vừa phải (`0.10 ~ 1:10`) ổn định hơn việc ép cân bằng `1.00 (1:1)` vốn dễ sinh nhiễu từ `28` ca gốc.

### Sub-tab 02 · Ngưỡng & Chi phí tài chính

![Sub-tab 02 - Tối ưu ngưỡng quyết định, Chi phí tài chính và Prior Shift](streamlit_figures/05_deep_dive_threshold_cost.png)

* **2 Biểu đồ đường `Threshold Tuning (0.10 → 0.90)`:** Quét đồng thời `F1-Score` (trái) và `Recall` (phải), có đường xám đứt nét tại ngưỡng mặc định `0.50` — chứng minh **không thể dùng chung ngưỡng `0.50`** cho mọi phương pháp sau resampling.
* **Chi phí Tài chính theo Amount (`$`):** Biểu đồ cột chồng gồm **Đỏ** (`Thiệt hại bỏ sót FN`) + **Vàng cam** (`Chi phí xác minh $10/ca FP`). `SMOTE` và `SMOTE-Tomek` đạt tổng chi phí thấp nhất (`$369.38`), tiết kiệm hơn `73%` so với `Baseline ($1,369.17)`.
* **Dịch chuyển Xác suất (`Prior Shift`, thang `symlog`):** So sánh hệ số phóng đại xác suất trung bình so với tỷ lệ thật (đường đứt nét `1.0x`):
  * **Đỏ (`>= 5x`):** Lệch mạnh (`Balanced Random Forest` tới `50.31x`, `RUS` `11.92x`) nên phải đẩy ngưỡng cắt lên cao (`0.62–0.72`).
  * **Vàng cam (`1.5–5x`):** Lệch vừa phải (`SMOTE / SMOTE-Tomek / ADASYN ~ 2.0x`).
  * **Xanh dương (`~1x`):** Xác suất ổn định (`Borderline-SMOTE`, `Baseline`, `Class-Weighted`).
  * Kèm expander xem ảnh tĩnh `calibration_prior_shift.png` và `cost_sensitive_comparison.png`.

### Sub-tab 03 · `k_neighbors` & Đặc trưng

![Sub-tab 03 - Khảo sát k_neighbors và Ảnh hưởng lên Feature Importance](streamlit_figures/06_deep_dive_k_features.png)

* **Khảo sát `k_neighbors` (`3, 5, 7`):** So sánh độ nhạy của `SMOTE`, `Borderline-SMOTE`, `ADASYN` ở `sampling_strategy = 0.10` qua biểu đồ đường + bảng `9` cấu hình (`k_neighbors_study.csv`), kèm nút chạy lại và expander `k_neighbors_sensitivity.png`. Giá trị `k = 5` cân bằng ổn định giữa `Recall` và `PR-AUC` cho `SMOTE`.
* **Ảnh hưởng lên Feature Importance:**
  * **Dãy thẻ Spearman `ρ vs Baseline`:** Đo mức độ giữ nguyên thứ tự quan trọng của đặc trưng so với mô hình gốc (`SMOTE` & `SMOTE-Tomek` đạt `ρ = 0.8585` rất sát gốc; `RUS` giảm xuống `ρ = 0.7775` vì bị mất quá nhiều mẫu hợp lệ).
  * **Heatmap Top-10 PCA:** Màu xanh càng đậm nghĩa là biến càng đóng góp lớn vào quyết định chia nhánh của Random Forest (nổi bật nhất là `V14`, `V17`, `V10`, `V12`, `V16`). Có expander xem `feature_importance_comparison.png`.

### Sub-tab 04 · Phân tích lỗi bỏ sót (`FN`)

![Sub-tab 04 - Phân tích các ca Gian lận bị bỏ sót False Negative](streamlit_figures/07_deep_dive_fn_errors.png)

* **4 KPI phân loại toàn bộ `35` ca Fraud (`fn_error_analysis.csv`):** `Tổng ca Fraud (35)`, **`Hard Overlap (4 ca)`** (bị `8–9/9` phương pháp bỏ sót vì lẫn sâu vào cụm hợp lệ), **`Vùng biên (3 ca)`**, và **`Outlier / Cô lập (7 ca)`**.
* **Biểu đồ Scatter khoảng cách (`symlog`):** Trục ngang là khoảng cách tới giao dịch Bình thường gần nhất; trục dọc là khoảng cách tới ca Gian lận gần nhất; chấm càng lớn càng bị nhiều phương pháp bỏ sót. Các chấm **nằm phía trên đường chéo `y = x`** gần lớp Bình thường hơn lớp Gian lận, lý giải giới hạn tự nhiên khiến mô hình không thể kéo Recall lên `100%` mà không nổ báo động giả `FP`.
* **Bảng chi tiết `35` ca Fraud** kèm xác suất trung bình `Mean P(Fraud)`, số phương pháp bỏ sót và cột chẩn đoán lỗi + expander `fn_error_analysis.png`.

---

## 4. Tab `04 · Chấm điểm Live & Batch` (Demo Ứng Dụng)

Sử dụng bộ đôi artifact đã huấn luyện tốt nhất: `best_model.joblib` (`SMOTE-Tomek + Random Forest`) và `preprocessor.joblib` (`RobustScaler`), mặc định nạp ngưỡng khuyến nghị **`0.43`**. Chuyển đổi giữa **2 chế độ** bằng thanh radio phía trên cùng.

### 4A. Chấm Điểm Giao Dịch Đơn Lẻ (`Live Inference`)

| Trạng thái Phê duyệt (Hợp lệ) | Trạng thái Cảnh báo Chặn (Gian lận) |
| :---: | :---: |
| ![Live Inference - Trường hợp Hợp lệ 0.00%](streamlit_figures/08_live_inference_legit.png) | ![Live Inference - Trường hợp Gian lận 99.00%](streamlit_figures/09_live_inference_fraud.png) |

* **Cột trái (Đầu vào & Tham số):**
  * **3 nút kịch bản nạp nhanh:** `Hợp lệ · $42.5`, `Đêm · $750` (mẫu Fraud thực tế), `Thử thẻ · $2.99` (mẫu Fraud giá trị nhỏ).
  * **Thông số & Ngưỡng:** Nhập `Giá trị giao dịch ($)`, `Mốc thời gian (giây)`, kéo thanh trượt `Ngưỡng kích hoạt cảnh báo (0.10 – 0.90)` hoặc nhấn **`Tối ưu (0.43)`** để đưa về ngưỡng khuyến nghị.
  * **Tín hiệu PCA:** Chỉnh nhanh 4 biến nhạy nhất **`V14, V12, V10, V17`**, hoặc mở `Các thành phần phụ (V1–V28)` rồi nhấn **`Đánh giá lại giao dịch`**.
* **Cột phải (Kết luận & Giải thích tức thời):**
  * **Đồng hồ bán nguyệt SVG (`0% – 100%`) + vạch kim ngưỡng + độ trễ (`ms`):**
    * **`CHẶN GIAO DỊCH (GIAN LẬN)`** (đỏ): khi `P(Fraud) >= Ngưỡng` → khuyến nghị chặn tức thời & xác thực sinh trắc học.
    * **`XEM XÉT (NGHI NGỜ)`** (vàng): khi `P(Fraud) >= max(0.25, 0.6 × Ngưỡng)` nhưng dưới ngưỡng chặn → yêu cầu 3D-Secure OTP.
    * **`PHÊ DUYỆT (HỢP LỆ)`** (xanh dương): xác suất thấp → thông qua tự động.
  * **Bảng tóm tắt nhanh:** Đối chiếu `Ngưỡng quyết định`, `Giá trị giao dịch` và cặp `V14 / V12`.
  * **Biểu đồ `Tín hiệu rủi ro cục bộ` (Top-8):** Tính tỷ trọng đóng góp theo **`|Z-score| × Feature Importance`**. Thanh **đỏ** chỉ biến có độ lệch chuẩn hóa `|Z| >= 1.5` (đẩy tăng rủi ro); thanh **xanh dương** chỉ biến nằm gần vùng bình thường.

### 4B. Quét Lô Giao Dịch CSV (`Batch Audit`)

![Chấm điểm theo lô CSV - Batch Audit](streamlit_figures/10_batch_audit.png)

* **Đầu vào:** Kéo/tải lên tệp `.csv` có đủ `30` cột (`Time`, `V1–V28`, `Amount`), hoặc nhấn **`Nạp tệp giao dịch mẫu`** (`20` giao dịch trong `sample_transactions.csv`) rồi điều chỉnh thanh trượt **`Ngưỡng phân loại lô` (`0.10 – 0.90`)**.
* **4 Thẻ KPI:** `Tổng giao dịch quét`, `Giao dịch bị gắn cờ` (`%` trên lô), `Giá trị rủi ro chặn được ($)`, `Tổng giá trị lô ($)`.
* **Histogram phân bố xác suất toàn lô (`%`):** Gom cột theo bước `5%` (`0–100%`), tách màu **Xanh dương** (`Hợp lệ`) và **Đỏ** (`Bị gắn cờ (Gian lận)`), kèm đường đen đứt nét đánh dấu ngưỡng cắt hiện tại.
* **Bảng kiểm toán & Xuất file:** Bộ lọc `Tất cả bản ghi / Chỉ ca gian lận / Chỉ giao dịch hợp lệ` (hiển thị thanh `Risk (%)`, `Probability`, `Amount ($)`, `Status`) và nút **`Xuất báo cáo kiểm toán CSV`** tải trực tiếp `audit_report.csv`.

---

## 5. Từ Điển Nhanh Các Thông Số Quan Trọng

| Thông số / Khái niệm | Giải thích ngắn gọn, dễ hiểu |
| :--- | :--- |
| **`Recall` (Độ phủ bắt gian lận)** | Trong toàn bộ ca gian lận thật (`TP + FN`), mô hình bắt trúng được bao nhiêu phần trăm (`TP / (TP + FN)`). Bỏ sót càng ít, `Recall` càng cao. |
| **`Precision` (Độ chuẩn cảnh báo)** | Trong các giao dịch bị hệ thống gắn cờ (`TP + FP`), có bao nhiêu phần trăm là gian lận thật. Cao nghĩa là ít làm phiền khách hàng hợp lệ (`FP` thấp). |
| **`F1-Score`** | Trung bình điều hòa giữa `Precision` và `Recall` (`2·P·R / (P+R)`), chỉ cao khi cả bắt gian lận lẫn hạn chế báo nhầm đều tốt. |
| **`PR-AUC` (Precision–Recall AUC)** | Diện tích dưới đường cong Precision–Recall; thước đo tin cậy nhất cho bài toán cực lệch vì không bị làm đẹp bởi hàng chục nghìn `TN`. |
| **`ROC-AUC`** | Khả năng phân tách hai lớp trên toàn bộ ngưỡng, nhưng dễ cho cảm giác "ảo" rất cao (`> 0.96`) khi lớp âm áp đảo. |
| **`Brier Score` & `Prior Shift`** | `Brier` đo sai số xác suất dự đoán (càng gần `0` càng chuẩn). `Prior Shift` đo mức độ xác suất trung bình bị thổi phồng sau khi cân bằng lại tập Train (`50.31x` ở Balanced RF). |
| **`Ngưỡng Nested CV`** | Ngưỡng cắt xác suất được dò **bên trong tập Train của mỗi fold** nhằm tối ưu `F1-Score` mà không nhìn trộm nhãn tập Test. |
| **`Chi phí tài chính ($)`** | Thước đo nghiệp vụ thực tế: `Tổng tiền bị mất do bỏ sót (FN) + ($10 × số ca phải gọi xác minh nhầm FP)`. |
| **`Wilcoxon p < 0.05`** | Kiểm định thống kê phi tham số ghép cặp qua `15` folds CV; `p < 0.05` chứng tỏ sự cải thiện so với Baseline là có thật, không phải do may rủi chia fold. |
| **`Spearman ρ`** | Mức độ bảo toàn thứ hạng quan trọng các biến `V1–V28` sau resampling so với dữ liệu gốc (`ρ` càng gần `1.0`, cấu trúc đặc trưng càng ít bị méo). |
