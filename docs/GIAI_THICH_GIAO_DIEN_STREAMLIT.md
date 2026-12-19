# Giải Thích Chi Tiết Từng Khung Giao Diện Streamlit (`app.py`)

> [!NOTE]
> **Mục đích tài liệu:** Cắt riêng **từng khung thành phần** (thanh điều hướng, KPI, từng biểu đồ, bảng số liệu, thẻ kết luận, công cụ lọc) để đọc đến đâu nhìn đúng ảnh phần đó — ngắn gọn, trực quan, dễ hiểu.
> **Lệnh chạy app:** `& "D:\anaconda3\python.exe" -m streamlit run app.py` (trong thư mục `credit-card-fraud/`, mở tại `http://localhost:8501`).

---

## Mục Lục Nhanh

| Phần | Nội dung | Số khung ảnh |
| :--- | :--- | :---: |
| [**0. Khung điều hướng chung**](#0-khung-điều-hướng-chung) | Thanh trạng thái trên (`Command Bar`) & Sidebar trái | 2 |
| [**1. Tab `01 · Tổng quan & EDA`**](#1-tab-01--tổng-quan--eda) | Hero & Nghịch lý Accuracy, 4 KPI, 4 biểu đồ phân bố & bảng dữ liệu gốc | 7 |
| [**2. Tab `02 · Benchmark Imbalanced-learn`**](#2-tab-02--benchmark-imbalanced-learn) | Pipeline 4 bước, bộ cấu hình, 4 KPI, bảng 10 PP, biểu đồ cột, Pareto, ma trận `2×2` & Wilcoxon | 9 |
| [**3. Tab `03 · Phân tích chuyên sâu`**](#3-tab-03--phân-tích-chuyên-sâu) | Không gian mẫu `V14–V12`, độ nhạy tỷ lệ, ngưỡng & chi phí, Prior Shift, `k_neighbors`, Feature Importance, FN & 4 biểu đồ chẩn đoán | 14 |
| [**4. Tab `04 · Chấm điểm Live & Batch`**](#4-tab-04--chấm-điểm-live--batch) | Chấm điểm đơn lẻ (đầu vào, đồng hồ SVG, tín hiệu cục bộ) & quét lô CSV | 8 |
| [**5. Từ điển nhanh thông số**](#5-từ-điển-nhanh-các-thông-số-quan-trọng) | Giải thích dễ nhớ các chỉ số đánh giá mô hình | — |

---

## 0. Khung Điều Hướng Chung

### 0.1. Thanh trạng thái trên cùng (`Command Bar`)
![Thanh trạng thái Command Bar](streamlit_figures/00_command_bar.png)
* Hiển thị cố định trên cả 4 trang: **trang đang mở**, quy mô mẫu (**`20,000` giao dịch · `0.175%` Fraud**), pipeline dẫn đầu (**`SMOTE-Tomek · PR-AUC 0.8444`**) và đèn báo **`Mô hình sẵn sàng`** (đã nạp thành công file model `.joblib`).

### 0.2. Thanh menu bên trái (`Sidebar`)
![Sidebar điều hướng bên trái](streamlit_figures/00_sidebar.png)
* **Điều hướng Workspace:** Chuyển giữa 4 màn hình chức năng (`01` → `04`).
* **Thẻ `Champion Pipeline`:** Tóm tắt mô hình tốt nhất trên `5×3 Stratified CV` (`SMOTE-Tomek`, `PR-AUC = 0.8444`, `F1-Score = 0.8900`, `Ngưỡng = 0.43`).
* **Đặc trưng dữ liệu:** Cố định `20,000` mẫu, `35` ca Fraud, thuật toán `Random Forest`, chống rò rỉ `In-Fold Fit Only`.
* **Trạng thái Artifacts:** 4 đèn xanh xác nhận đã có đủ dữ liệu thô, pipeline dự báo, bảng đối chiếu và kết quả khảo sát tỷ lệ.

---

## 1. Tab `01 · Tổng quan & EDA`

### 1.1. Hero Banner & Hộp Nghịch Lý Accuracy
![Hero Banner và Nghịch lý Accuracy](streamlit_figures/01_hero_paradox.png)
* Giới thiệu tên đề tài và minh họa vì sao **`Accuracy` vô nghĩa** trên dữ liệu cực lệch **`1 : 570`**:
  * Nếu mô hình đoán bừa **100% là hợp lệ**, nó vẫn đạt **`Accuracy = 99.825%`**, nhưng **`Fraud Recall = 0.0000`** (bỏ lọt `35/35` ca gian lận).
  * Vì vậy phải dùng **`Recall`, `F1-Score`, `PR-AUC`** trên **`5×3 Stratified CV`**.

### 1.2. Bốn thẻ KPI tổng quan dữ liệu
![4 thẻ KPI tổng quan](streamlit_figures/01_kpi_overview.png)
* **`Tổng giao dịch`:** `20,000` mẫu lấy phân tầng từ `mlg-ulb/creditcardfraud` (`28` đặc trưng PCA `V1–V28` + `Time`, `Amount`).
* **`Hợp lệ (Class 0)`:** `19,965` giao dịch (`99.83%`), giá trị trung bình `$86.27`.
* **`Gian lận (Class 1)`:** `35` giao dịch (`0.175%`), chênh lệch `1 : 570`.
* **`Giá trị gian lận TB`:** `$96.20` (cao hơn giao dịch hợp lệ `+$9.93`).

### 1.3. Phân bố hai lớp (Thang `Symlog`)
![Biểu đồ phân bố hai lớp thang Symlog](streamlit_figures/01_chart_class_dist.png)
* Dùng thang đo phi tuyến **`symlog`** để hiển thị cùng lúc thanh rất lớn (`19,965`, xanh dương) và thanh rất nhỏ (`35`, đỏ) mà không làm biến mất lớp thiểu số.

### 1.4. Phân tán giá trị giao dịch (`Amount`)
![Boxplot phân tán giá trị giao dịch](streamlit_figures/01_chart_amount_box.png)
* Boxplot `min–max` thang `symlog ($)` đối chiếu `1,200` mẫu ngẫu nhiên **Bình thường** (xanh dương) với toàn bộ `35` ca **Gian lận** (đỏ) để thấy độ trải rộng và trung vị tiền giao dịch của hai nhóm.

### 1.5. Tần suất gian lận theo chu kỳ 24 giờ
![Biểu đồ tần suất gian lận theo 24 giờ UTC](streamlit_figures/01_chart_hourly_fraud.png)
* Quy đổi `Time` sang khung giờ trong ngày `(Time // 3600) % 24` (`0–23h` UTC). Các đỉnh nhọn chỉ ra khung giờ tập trung nhiều giao dịch gian lận nhất (ví dụ đỉnh `6` ca lúc `11h`, `4` ca lúc `13h`).

### 1.6. Biên phân tách không gian ẩn (`V14` & `V12`)
![Scatter biên phân tách PCA V14 và V12](streamlit_figures/01_chart_pca_scatter.png)
* Đối chiếu `650` điểm **Bình thường** (xám) và `35` điểm **Gian lận** (đỏ). Đa số ca gian lận tách rõ về phía **âm sâu** của hai thành phần `V14` và `V12`; một vài điểm đỏ lẫn trong cụm xám là các ca khó (*Overlap*).

### 1.7. Bảng kiểm tra bản ghi dữ liệu gốc
![Bảng kiểm tra bản ghi dữ liệu gốc](streamlit_figures/01_table_raw_inspector.png)
* Cho phép chọn lọc **`Tất cả giao dịch` / `Chỉ gian lận (Class 1)` / `Chỉ hợp lệ (Class 0)`** và soi trực tiếp tối đa `50` dòng (`Time (s)`, `V1–V28`, `Amount ($)`, `Class`). Kéo ngang bảng để xem tới `V28`, `Amount`, `Class`.

---

## 2. Tab `02 · Benchmark Imbalanced-learn`

### 2.1. Sơ đồ quy trình 4 bước (`In-Fold ImbPipeline`)
![Sơ đồ luồng xử lý chống rò rỉ 4 bước](streamlit_figures/02_pipeline_stepper.png)
* **`01 Dữ liệu lệch 1:570`** → **`02 RobustScaler (In-Fold)`** (chỉ fit trên Train fold) → **`03 Imbalanced-learn`** (`RUS / SMOTE / ADASYN / Tomek...`) → **`04 Random Forest (100 trees)`** (giữ cố định để so sánh công bằng).

### 2.2. Khung điều khiển chạy lại Benchmark
![Bảng điều khiển chạy lại Benchmark](streamlit_figures/02_controls.png)
* Cho phép chọn **Chế độ thẩm định** (`Repeated Stratified 5×3-Fold CV` = `15` folds hoặc `Hold-out 80/20`), **Tỷ lệ `sampling_strategy`** (`0.05` → `1.00`), bật/tắt **`Class-Weighted`**, rồi nhấn **`Chạy Benchmark`** để huấn luyện lại trực tiếp trên web.

### 2.3. Bốn thẻ KPI phương pháp dẫn đầu
![4 thẻ KPI phương pháp dẫn đầu](streamlit_figures/02_kpi_champion.png)
* Tóm tắt phương pháp chiến thắng **`SMOTE-Tomek (0.10)`** và mức tăng so với `Baseline (None)`:
  * `Recall = 0.8857` (`TP 31/35`, **`+18.1% vs Base`**)
  * `F1-Score = 0.8900` (`Precision = 0.8944`, **`+0.0990 vs Base`**)
  * `PR-AUC = 0.8444` (`FN 4 · FP 4`, **`+0.0415 vs Base`**)

### 2.4. Bảng tổng hợp hiệu năng 10 phương pháp (`comparison_metrics.csv`)
![Bảng tổng hợp hiệu năng 10 phương pháp](streamlit_figures/02_table_leaderboard.png)
* **`Recall`, `F1-Score`, `PR-AUC`, `Precision`:** Kèm thanh tiến độ `0 → 1` để liếc nhanh mô hình mạnh.
* **`Ngưỡng`:** Ngưỡng cắt xác suất tối ưu trung bình thu được qua *Nested CV*.
* **`Chi phí ($)` & `Thu hồi ($)`:** Tổng thiệt hại (`tiền Fraud bỏ sót FN + $10 × số ca FP`) — `SMOTE` và `SMOTE-Tomek` thấp nhất (**`$369`** vs **`$1,369`** của Baseline).
* **`TP / FN / FP`:** Số ca bắt đúng / bỏ sót / báo nhầm out-of-fold trên `20,000` giao dịch.
* **`Brier`:** Độ sai số xác suất (kéo ngang sang phải để xem thêm `Brier` và `Thu hồi ($)`).

### 2.5. Biểu đồ cột ngang so sánh chỉ số
![Biểu đồ cột ngang so sánh các chỉ số](streamlit_figures/02_chart_metric_bar.png)
* Dropdown đổi giữa **`Recall`, `F1-Score`, `PR-AUC`, `Precision`, `ROC-AUC`**.
* **Thanh xanh đậm:** cao nhất · **Thanh xám:** `Baseline (None)` · **Đường đỏ đứt nét:** mốc Baseline để nhận diện ngay phương pháp nào cải thiện thật sự.

### 2.6. Bảng tác động lên phân bố lớp tập Train
![Bảng tác động lên phân bố lớp tập Train](streamlit_figures/02_table_train_dist.png)
* Theo dõi mỗi train fold (`15,972` `C0` / `28` `C1`) thay đổi thế nào sau resampling: giữ/loại bao nhiêu `C0`, sinh thêm bao nhiêu **`C1 Tổng hợp (+)`**, và dọn bao nhiêu cặp biên **`Tomek` / `ENN`**.
* Bên dưới có expander xem code Python mẫu dùng `ImbPipeline`.

### 2.7. Đường biên đánh đổi `Precision vs Recall` (Pareto)
![Biểu đồ Pareto Precision vs Recall](streamlit_figures/02_chart_pareto.png)
* **Trục ngang:** `Recall` (bắt được nhiều gian lận) · **Trục dọc:** `Precision` (ít báo động giả) · **Kích thước chấm:** tỷ lệ thuận với `F1-Score`.
* Điểm càng gần **góc trên bên phải** càng tốt (`SMOTE-Tomek` cân bằng hơn hẳn `RUS` hay `Balanced RF`). Có expander xem ảnh gốc `pr_curves_comparison.png`.

### 2.8. Ma trận nhầm lẫn `2×2` & Đường cong PR / ROC
![Ma trận nhầm lẫn 2x2 và đường cong PR ROC](streamlit_figures/02_confusion_matrix_curves.png)
* Dropdown chọn từng pipeline để xem chi tiết:
  * **`TN (TNR)`:** Hợp lệ đoán đúng | **`FP (FPR)`:** Báo động giả (làm phiền khách)
  * **`FN (FNR)`:** Gian lận bị bỏ sót | **`TP (Recall)`:** Gian lận bắt đúng
* Bên phải là ảnh High-DPI **`PR & ROC Curve`** tương ứng (`curves_<model>.png`).

### 2.9. Kiểm định Ý nghĩa Thống kê (`Wilcoxon Signed-Rank Test`)
![Bảng kiểm định Wilcoxon Signed-Rank Test](streamlit_figures/02_table_wilcoxon.png)
* Dropdown chọn chỉ số kiểm định (`PR-AUC`, `F1-Score`, `Recall`).
* Cột **`Thắng/Hòa/Thua`** đếm trên `15` folds CV; **`Wilcoxon p < 0.05` (`✓ Có ý nghĩa`)** chứng tỏ cải thiện so với Baseline là ổn định về mặt thống kê (ví dụ `SMOTE` & `SMOTE-Tomek`: thắng `11/15` fold, hòa `4/15`, thua `0/15`, `p = 0.0015`).

---

## 3. Tab `03 · Phân tích chuyên sâu`

### 3.1. Sub-tab 01 — Không gian mẫu Train (`V14 vs V12`)
![Không gian mẫu Train V14 vs V12 sau Resampling](streamlit_figures/03a_geometry_v14_v12.png)
* Chọn **kỹ thuật Resampling** và **tỷ lệ `sampling_strategy`** để xem 4 KPI đếm mẫu (`C0 Sau`, `C1 Sau`, `Tỷ lệ sau Resample`, `Làm sạch biên`) và biểu đồ Scatter 4 màu:
  * **Xám:** Hợp lệ gốc · **Xanh dương:** Hợp lệ giữ lại (`RUS`) · **Vàng cam:** Gian lận tổng hợp (`Synthetic`) · **Đỏ:** Gian lận gốc.
  * Minh họa rõ cách `SMOTE` tạo điểm vàng nội suy giữa các điểm đỏ lân cận.

### 3.2. Sub-tab 01 — Khảo sát độ nhạy tỷ lệ `sampling_strategy (0.05 → 1.0)`
![Khảo sát độ nhạy tỷ lệ sampling_strategy](streamlit_figures/03a_ratio_sensitivity.png)
* Biểu đồ đường (đổi `PR-AUC`, `F1-Score`, `Recall`, `Precision`, đường đỏ đứt nét là Baseline) + bảng **`sampling_ratio_study.csv`** (`5-Fold CV`) + nút chạy lại.
* Cho thấy ép cân bằng **`1.00 (1:1)`** từ chỉ `28` ca gốc dễ làm giảm hiệu năng do quá nhiều mẫu nội suy/nhiễu (điển hình `ADASYN` giảm rõ khi tăng lên `1.0`).

### 3.3. Sub-tab 02 — Tối ưu ngưỡng quyết định (`Threshold Tuning`)
![Biểu đồ tối ưu ngưỡng quyết định F1 và Recall](streamlit_figures/03b_threshold_tuning.png)
* Hai biểu đồ đường quét ngưỡng từ `0.10 → 0.90` cho **`F1-Score`** (trái) và **`Recall`** (phải), có đường đứt nét tại ngưỡng mặc định **`0.50`**.
* Đường cong của `Balanced Random Forest` và `RUS` lệch mạnh sang phải → bắt buộc **dò ngưỡng riêng** cho từng phương pháp.

### 3.4. Sub-tab 02 — Chi phí Tài chính theo `Amount ($)`
![Biểu đồ chi phí tài chính theo Amount](streamlit_figures/03b_financial_cost.png)
* Cột chồng ngang xếp từ phương pháp **rẻ nhất (trên)** tới **đắt nhất (dưới)**:
  * **Đỏ:** Thiệt hại tiền mất thật do bỏ sót (`FN`).
  * **Vàng cam:** Chi phí gọi điện xác minh báo nhầm (`$10 / ca FP`).
* `SMOTE` & `SMOTE-Tomek` có tổng chi phí thấp nhất (**`$369.38`**), giảm mạnh so với `Baseline` (**`$1,369.17`**) và `Balanced RF` (**`$1,098.71`** do nổ `FP`).

### 3.5. Sub-tab 02 — Dịch chuyển Xác suất (`Prior Shift`)
![Biểu đồ dịch chuyển xác suất Prior Shift](streamlit_figures/03b_prior_shift.png)
* Thang `symlog` so sánh độ phồng xác suất trung bình so với tỷ lệ thật (**đường đứt nét `1.0x`**):
  * **Đỏ (`>= 5x`):** Lệch mạnh (`Balanced RF = 50.31x`, `RUS = 11.92x`).
  * **Vàng cam (`1.5–5x`):** Lệch vừa (`SMOTE / SMOTE-Tomek / ADASYN ~ 2.0x`).
  * **Xanh dương (`~1x`):** Ổn định (`Borderline-SMOTE`, `Baseline`, `Class-Weighted`).

### 3.6. Sub-tab 03 — Khảo sát tham số `k_neighbors (3, 5, 7)`
![Khảo sát tham số k_neighbors](streamlit_figures/03c_k_neighbors.png)
* So sánh `SMOTE`, `Borderline-SMOTE`, `ADASYN` ở tỷ lệ `0.10` qua biểu đồ đường (đổi `PR-AUC`, `F1-Score`, `Recall`, `Precision`) + bảng `9` cấu hình (`k_neighbors_study.csv`) + nút chạy lại.
* `k = 5` (mặc định) cho kết quả cân bằng và ổn định nhất cho `SMOTE`.

### 3.7. Sub-tab 03 — Ảnh hưởng lên `Feature Importance`
![Tương quan Spearman và Heatmap Feature Importance](streamlit_figures/03c_feature_importance.png)
* **Hàng thẻ `Spearman ρ`:** Đo mức độ giữ nguyên thứ hạng quan trọng đặc trưng so với Baseline (`SMOTE / SMOTE-Tomek` đạt **`0.8585`** rất sát gốc; `RUS` tụt còn **`0.7775`** vì xóa mất quá nhiều mẫu hợp lệ).
* **Heatmap Top-10 PCA:** Ô xanh càng đậm là đặc trưng càng quan trọng với Random Forest (dẫn đầu là **`V17`, `V14`, `V10`, `V12`, `V16`**).

### 3.8. Sub-tab 04 — Thẻ KPI phân loại `35` ca Fraud
![4 thẻ KPI phân loại 35 ca gian lận](streamlit_figures/03d_fn_kpis.png)
* Phân rã toàn bộ **`35`** ca gian lận trong `fn_error_analysis.csv`: **`4` ca `Hard Overlap`** (bị `≥ 8/9` phương pháp bỏ sót), **`3` ca `Vùng biên`**, và **`7` ca `Outlier / Cô lập`**.

### 3.9. Sub-tab 04 — Scatter & Bảng phân tích lỗi bỏ sót (`FN`)
![Phân tích lỗi bỏ sót False Negative](streamlit_figures/03d_fn_error_analysis.png)
* **Biểu đồ trên (thang `symlog`):** So sánh khoảng cách tới mẫu **Bình thường gần nhất** (trục ngang) và mẫu **Gian lận gần nhất** (trục dọc); chấm càng lớn càng bị nhiều phương pháp bỏ sót. Các chấm **phía trên đường chéo `y = x`** nằm gần lớp hợp lệ hơn nên khó bắt tuyệt đối mà không nổ `FP`.
* **Bảng dưới:** Liệt kê chi tiết `35` ca (`tx_index`, `Time`, `Amount`, `V14/V12/V17/V10`, `Bỏ sót`, `Mean P(Fraud)`, khoảng cách gần nhất).

### 3.10. Sub-tab 05 — Ma trận tương quan trước & sau SMOTE
![Ma trận tương quan trước và sau SMOTE](streamlit_figures/03e_diag_corr.png)
* Lấy từ `src/diagnostics.py` (`correlation_matrix_comparison.png`, **chỉ tính trên tập Train**). Khi dữ liệu gốc lệch `1 : 570`, tín hiệu tương quan với `Class` bị pha loãng; sau khi `SMOTE` lên tỷ lệ `0.1`, các biến phân tách mạnh hiện rõ: âm **`V14 (-0.78), V12 (-0.75), V17 (-0.72)`** và dương **`V4 (+0.66), V11 (+0.65), V2 (+0.51)`**.

### 3.11. Sub-tab 05 — Giảm chiều 2D (`t-SNE · PCA · TruncatedSVD`)
![Giảm chiều 2D t-SNE PCA TruncatedSVD](streamlit_figures/03e_diag_dim.png)
* Lấy từ `dimensionality_reduction_tsne_pca_svd.png` trên tập con `RUS (n = 308, ratio = 0.1)`. Đa số ca gian lận (đỏ) tách cụm riêng, trong khi **`12` ca `FN` khó (dấu `X` cam)** nằm lẫn hoặc sát đám mây `Normal` (xanh nhạt).

### 3.12. Sub-tab 05 — Boxplot Top-6 đặc trưng PCA
![Boxplot 6 đặc trưng PCA tách lớp mạnh nhất](streamlit_figures/03e_diag_box.png)
* Lấy từ `feature_boxplots_top_pca.png` (chỉ trên Train). Nhóm `Fraud (1)` lệch sâu về **phía âm** ở **`V17, V14, V12, V10`** và lệch **phía dương** ở **`V11, V4`**.

### 3.13. Sub-tab 05 — Đường cong học tập PR-AUC (`5-Fold CV`)
![Đường cong học tập PR-AUC chống rò rỉ](streamlit_figures/03e_diag_lc.png)
* Lấy từ `learning_curves_rf.png` (resample **bên trong từng fold**). **`SMOTE-Tomek`** dẫn đầu (`0.8539`) so với `RUS` (`0.8489`), `Baseline` (`0.8424`), `SMOTE` (`0.8402`); dải mờ `±1 std` rộng do mỗi fold chỉ có đúng `7` ca Fraud kiểm tra.

### 3.14. Sub-tab 05 — Thư viện biểu đồ đối chiếu riêng từ Notebook (`.ipynb`)
![Thư viện biểu đồ Notebook có NearMiss v1](streamlit_figures/03e_diag_nb.png)
* Nằm trong expander cuối Sub-tab 05 để tra cứu 3 biểu đồ riêng của `fraud_imbalance_study.ipynb` (`docs/notebook_figures/`): so sánh **`0.10` vs `1.00`** (có **`NearMiss (v1)`**), đường cong **`PR 5-Fold CV`**, và **lưới ma trận nhầm lẫn**. *(Không ghi đè lên kết quả `5×3 CV` chính của `app.py`.)*

---

## 4. Tab `04 · Chấm điểm Live & Batch`

Sử dụng bộ đôi artifact đã huấn luyện tốt nhất: `best_model.joblib` (`SMOTE-Tomek + Random Forest`) và `preprocessor.joblib` (`RobustScaler`), mặc định nạp ngưỡng tối ưu **`0.43`**.

### 4A.1. Khung tham số giao dịch đầu vào (`Live Inference`)
![Tham số giao dịch đầu vào Live Inference](streamlit_figures/04a_live_inputs.png)
* **3 nút nạp kịch bản nhanh:** `Hợp lệ · $42.5`, `Đêm · $750` (mẫu Fraud thật), `Thử thẻ · $2.99` (mẫu Fraud giá trị nhỏ).
* **Số tiền, thời gian & ngưỡng chặn:** Nhập `Giá trị giao dịch ($)`, `Mốc thời gian (giây)`, kéo thanh trượt `Ngưỡng kích hoạt cảnh báo (0.10–0.90)` hoặc bấm **`Tối ưu (0.43)`**.
* **Biến PCA:** Chỉnh nhanh 4 tín hiệu nhạy nhất **`V14, V12, V10, V17`**, hoặc mở expander `V1–V28` rồi nhấn **`Đánh giá lại giao dịch`**.

### 4A.2. Thẻ kết luận đồng hồ rủi ro SVG (`Phê duyệt` vs `Chặn`)

| Trạng thái Hợp lệ (`0.00%`) | Trạng thái Gian lận (`99.00%`) |
| :---: | :---: |
| ![Thẻ kết luận Phê duyệt hợp lệ](streamlit_figures/04a_verdict_legit.png) | ![Thẻ kết luận Chặn gian lận](streamlit_figures/04a_verdict_fraud.png) |

* **3 mức quyết định tự động** kèm độ trễ suy luận (`ms`) và vạch kim ngưỡng chặn trên cung tròn:
  * **Xanh dương (`PHÊ DUYỆT`):** Xác suất thấp → thông qua tự động.
  * **Vàng cam (`XEM XÉT`):** `P(Fraud) >= max(0.25, 0.6 × Ngưỡng)` nhưng chưa vượt ngưỡng → yêu cầu 3D-Secure OTP.
  * **Đỏ (`CHẶN GIAO DỊCH`):** `P(Fraud) >= Ngưỡng` → chặn tức thời và xác thực sinh trắc học.
* **Bảng tóm tắt phía dưới:** Ngưỡng quyết định, giá trị giao dịch và cặp `V14 / V12`.

### 4A.3. Biểu đồ `Tín hiệu rủi ro cục bộ` (Top-8)
![Biểu đồ tín hiệu rủi ro cục bộ Top-8](streamlit_figures/04a_drivers_fraud.png)
* Giải thích **vì sao** giao dịch bị gắn cờ theo công thức **`|Z-score| × Feature Importance`** (quy đổi sang `%`).
* **Thanh đỏ:** biến lệch khỏi phân phối Normal từ `|Z| >= 1.5` trở lên (đẩy tăng rủi ro — trong ca `Đêm · $750`, `V14, V12, V17, V10` chiếm gần `78%`). **Thanh xanh dương:** biến gần mức bình thường.

### 4B.1. Khung tải CSV & Ngưỡng phân loại lô (`Batch Audit`)
![Khung tải file CSV và nạp dữ liệu mẫu](streamlit_figures/04b_batch_upload.png)
* Kéo/tải tệp `.csv` chứa đủ `30` cột (`Time`, `V1–V28`, `Amount`), hoặc bấm **`Nạp tệp giao dịch mẫu`** (`20` dòng trong `sample_transactions.csv`) và kéo thanh trượt **`Ngưỡng phân loại lô`** (`0.10–0.90`).

### 4B.2. Bốn thẻ KPI thống kê toàn lô
![4 thẻ KPI thống kê quét lô CSV](streamlit_figures/04b_batch_kpis.png)
* Tóm tắt tức thời: **`Tổng giao dịch quét`** (`20`), **`Giao dịch bị gắn cờ`** (`5` ca = `25%`), **`Giá trị rủi ro chặn được`** (`$432.80`), và **`Tổng giá trị lô`** (`$1,718.19`).

### 4B.3. Histogram phân bố xác suất rủi ro toàn lô (`%`)
![Biểu đồ Histogram xác suất toàn lô](streamlit_figures/04b_batch_hist.png)
* Chia cột theo từng bước `5%` (`0–100%`), tách **Xanh dương (`Hợp lệ`)** và **Đỏ (`Bị gắn cờ`)**. Đường đen đứt nét là ngưỡng cắt hiện tại (`43%`) — kéo slider sẽ thấy cột đổi màu ngay lập tức.

### 4B.4. Bảng kiểm toán & Nút xuất báo cáo CSV
![Bảng kết quả kiểm toán và nút xuất CSV](streamlit_figures/04b_batch_table.png)
* Radio lọc **`Tất cả bản ghi` / `Chỉ ca gian lận` / `Chỉ giao dịch hợp lệ`** (kéo ngang bảng để xem cột `Probability`, thanh `Risk (%)` và `Status`).
* Nút **`Xuất báo cáo kiểm toán CSV`** tải trực tiếp tệp kết quả `audit_report.csv`.

---

## 5. Từ Điển Nhanh Các Thông Số Quan Trọng

| Thông số | Giải thích ngắn gọn, dễ hiểu |
| :--- | :--- |
| **`Recall`** | Bắt trúng bao nhiêu % trong tổng số ca gian lận thật (`TP / (TP + FN)`). |
| **`Precision`** | Trong số các ca bị báo động gian lận, có bao nhiêu % là gian lận thật (`TP / (TP + FP)`). |
| **`F1-Score`** | Điểm cân bằng giữa `Precision` và `Recall` (`2·P·R / (P+R)`). |
| **`PR-AUC`** | Chỉ số tin cậy nhất cho dữ liệu mất cân bằng — không bị "làm đẹp" bởi hàng chục nghìn `TN`. |
| **`ROC-AUC`** | Khả năng phân tách tổng quát nhưng dễ cao ảo (`> 0.96`) khi lớp bình thường áp đảo. |
| **`Brier Score`** | Sai số xác suất dự báo (càng gần `0` càng chính xác và đáng tin). |
| **`Prior Shift`** | Mức độ xác suất trung bình bị phóng đại sau resampling (`1.0x` = giữ nguyên tỷ lệ thật). |
| **`Ngưỡng Nested CV`** | Ngưỡng cắt tối ưu `F1-Score` được dò **bên trong Train fold** để không nhìn trộm tập Test. |
| **`Chi phí tài chính ($)`** | `Tiền mất do bỏ sót (FN) + ($10 × số ca báo nhầm FP)`. |
| **`Wilcoxon p < 0.05`** | Kiểm chứng qua `15` folds CV rằng mức cải thiện so với Baseline là có thật, không do may rủi. |
| **`Spearman ρ`** | Mức độ giữ nguyên thứ tự quan trọng các biến `V1–V28` sau resampling (`gần 1.0` = ít méo). |
