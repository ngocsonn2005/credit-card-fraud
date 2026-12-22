# Giải Thích Biểu Đồ, Số Liệu & Hướng Dẫn Sử Dụng Streamlit

> [!NOTE]
> Tài liệu tóm tắt **số liệu, cách đọc từng biểu đồ và thao tác demo** phục vụ thuyết trình với giảng viên.
> **Nguồn số liệu:** Đọc trực tiếp từ `data/raw/creditcard.csv`, `results/metrics/*.csv`, `results/models/best_model.joblib` (chạy bằng `main.py`).

---

## Hướng Dẫn Chạy & Trình Diễn Nhanh

```powershell
cd e:\DoAnTotNghiep\credit-card-fraud
& "D:\anaconda3\python.exe" -m streamlit run app.py
```

Mở `http://localhost:8501`. Nhiệm vụ chính của từng **Tab** và **Sub-tab**:

| Tab / Sub-tab | Nhiệm vụ chính |
| :--- | :--- |
| **`01 · Tổng quan & EDA`** | Khám phá dữ liệu gốc, chứng minh mức độ mất cân bằng **`1 : 570`** và giải thích vì sao phải dùng `Recall / F1 / PR-AUC` thay cho `Accuracy`. |
| **`02 · Benchmark Imbalanced-learn`** | So sánh công bằng **10 phương pháp** (cố định `Random Forest`, `5×3 CV`, chống rò rỉ) để chọn ra pipeline tốt nhất (**`SMOTE-Tomek`**) và kiểm chứng bằng `Wilcoxon`. |
| **`03 · Phân tích chuyên sâu`** | Giải thích **cơ chế bên trong** và **tối ưu tham số** gồm 5 sub-tab: |
| ↳ `Sub-tab 01 · Không gian mẫu & Tỷ lệ` | Cho thấy resampling tạo/xóa điểm dữ liệu ra sao trên `V14–V12` và vì sao chọn tỷ lệ **`0.10`** thay vì ép **`1.00 (1:1)`**. |
| ↳ `Sub-tab 02 · Ngưỡng & Chi phí` | Chứng minh cần dò ngưỡng riêng (`0.43`), đánh giá **lỗ/lãi thực tế theo `$`** và mức lệch xác suất **`Prior Shift`**. |
| ↳ `Sub-tab 03 · k_neighbors & Đặc trưng` | Kiểm tra độ ổn định theo tham số **`k = 3, 5, 7`** và xem resampling có làm méo thứ hạng đặc trưng quan trọng (`Spearman ρ`) không. |
| ↳ `Sub-tab 04 · Lỗi bỏ sót (FN)` | Chẩn đoán nguyên nhân **vì sao mô hình vẫn sót 4 ca gian lận** (chồng lấn tự nhiên giữa 2 lớp). |
| ↳ `Sub-tab 05 · Chẩn đoán & Học tập` | Tổng hợp 4 biểu đồ chẩn đoán chống rò rỉ từ `src/diagnostics.py` (tương quan, giảm chiều 2D, boxplot, learning curves) và ảnh đối chiếu từ `.ipynb` (`NearMiss v1`). |
| **`04 · Chấm điểm Live & Batch`** | **Demo ứng dụng thực tế** bằng mô hình đã chọn: chấm từng giao dịch tức thời (`Live`) hoặc quét hàng loạt file CSV (`Batch Audit`) và xuất báo cáo. |

---

## 1. Tổng Quan Dữ Liệu & EDA (`01 · Tổng quan & EDA`)

> **Nhiệm vụ chính:** Giới thiệu bộ dữ liệu `creditcard.csv` (`20,000` giao dịch), cho thấy mức độ mất cân bằng **`1 : 570`**, giải thích **nghịch lý `Accuracy`** và chỉ ra các dấu hiệu phân biệt ban đầu (`Amount`, giờ giao dịch, `V14/V12`).

### 1.1. Nghịch lý Accuracy
![Nghịch lý Accuracy trên dữ liệu 1:570](streamlit_figures/01_hero_paradox.png)
* **Số liệu:** `20,000` giao dịch (`mlg-ulb/creditcardfraud`), tỷ lệ lệch **`1 : 570`** (`35` gian lận / `19,965` hợp lệ).
* **Ý chính khi thuyết trình:** Nếu đoán tất cả là hợp lệ, mô hình vẫn đạt **`Accuracy = 99.825%`** nhưng **`Fraud Recall = 0.0000`** (bỏ lọt `35/35` ca). Do đó bắt buộc đánh giá bằng **`Recall`, `F1-Score`, `PR-AUC`** trên **`5×3 Stratified CV`**.

### 1.2. Thống kê tổng quan bộ dữ liệu
![4 chỉ số tổng quan dữ liệu](streamlit_figures/01_kpi_overview.png)
* `Tổng giao dịch`: **`20,000`** (`28` đặc trưng PCA `V1–V28`, `Time`, `Amount`).
* `Hợp lệ (Class 0)`: **`19,965`** (`99.83%`), trung bình **`$86.27`**.
* `Gian lận (Class 1)`: **`35`** (`0.175%`), chênh lệch **`1 : 570`**.
* `Giá trị gian lận TB`: **`$96.20`** (cao hơn hợp lệ **`+$9.93`**).

### 1.3. Phân bố hai lớp (Thang `Symlog`)
![Phân bố hai lớp theo thang Symlog](streamlit_figures/01_chart_class_dist.png)
* **Cách đọc:** Trục ngang dùng thang phi tuyến `symlog` để nhìn rõ cả hai lớp chênh lệch 570 lần.
* **Ý chính:** Lớp gian lận quá ít (`35` ca), nếu chia Hold-out `80/20` chỉ còn `7` ca Test (sai `1` ca làm Recall nhảy `±14.3%`) → phải dùng **Cross-Validation phân tầng**.

### 1.4. Phân tán giá trị giao dịch (`Amount`)
![Boxplot giá trị giao dịch](streamlit_figures/01_chart_amount_box.png)
* **Cách đọc:** Boxplot `min–max` thang `symlog ($)` so sánh `1,200` mẫu hợp lệ với toàn bộ `35` ca gian lận.
* **Ý chính:** Tiền gian lận có dải phân tán rộng (cả giao dịch thử thẻ rất nhỏ lẫn giao dịch lớn), nên không thể chỉ lọc gian lận bằng ngưỡng số tiền.

### 1.5. Tần suất gian lận theo 24 giờ
![Tần suất gian lận theo giờ UTC](streamlit_figures/01_chart_hourly_fraud.png)
* **Cách đọc:** Quy đổi `(Time // 3600) % 24` theo giờ UTC (`0–23h`).
* **Ý chính:** Các ca gian lận không rải đều mà xuất hiện thành cụm ở một số khung giờ (đỉnh `6` ca lúc `11h`, `4` ca lúc `13h`).

### 1.6. Biên phân tách trên hai đặc trưng `V14` & `V12`
![Biên phân tách PCA V14 và V12](streamlit_figures/01_chart_pca_scatter.png)
* **Cách đọc:** `650` điểm bình thường (xám) và `35` điểm gian lận (đỏ).
* **Ý chính:** Phần lớn gian lận dồn về phía **giá trị âm sâu** của `V14`, `V12`; một vài điểm đỏ lẫn trong cụm xám là các ca khó (*Overlap*).

### 1.7. Kiểm tra dữ liệu gốc (Cách sử dụng)
![Bảng dữ liệu gốc](streamlit_figures/01_table_raw_inspector.png)
* **Thao tác:** Chọn lọc **`Tất cả giao dịch` / `Chỉ gian lận (Class 1)` / `Chỉ hợp lệ (Class 0)`** (hiển thị tối đa `50` dòng); kéo ngang bảng để xem hết `V1–V28`, `Amount`, `Class`.

---

## 2. Benchmark 10 Phương Pháp (`02 · Benchmark Imbalanced-learn`)

> **Nhiệm vụ chính:** Cố định `Random Forest` và chạy thực nghiệm chống rò rỉ (`In-Fold ImbPipeline`, `5×3 CV`) để **chấm điểm, xếp hạng 10 kỹ thuật** xử lý mất cân bằng và **chọn ra mô hình tốt nhất** (`SMOTE-Tomek`, tỷ lệ `0.10`) có kiểm định thống kê `Wilcoxon`.

### 2.1. Quy trình thực nghiệm chống rò rỉ dữ liệu
![Quy trình In-Fold ImbPipeline 4 bước](streamlit_figures/02_pipeline_stepper.png)
* **Luồng xử lý:** `Dữ liệu lệch 1:570` → `RobustScaler` → `Imbalanced-learn` → `Random Forest (100 cây)`.
* **Ý chính khi thuyết trình:** Cả chuẩn hóa (`RobustScaler`) lẫn lấy mẫu lại đều nằm **bên trong từng Train fold** (`In-Fold ImbPipeline`). Tập Validation/Test giữ nguyên tỷ lệ thật `1 : 570` nên **không rò rỉ dữ liệu**.

### 2.2. Cách chạy lại Benchmark với cấu hình khác
![Bộ điều khiển Benchmark](streamlit_figures/02_controls.png)
* **Thao tác:** Giữ cố định `Random Forest`; chọn **chế độ đánh giá** (`Repeated Stratified 5×3-Fold CV` = `15` folds hoặc `Hold-out 80/20`), **tỷ lệ `sampling_strategy`** (`0.05` → `1.00`), tùy chọn `Class-Weighted`, rồi bấm **`Chạy Benchmark`**.

### 2.3. Kết quả phương pháp dẫn đầu
![4 KPI phương pháp dẫn đầu](streamlit_figures/02_kpi_champion.png)
* **Pipeline tốt nhất:** **`SMOTE-Tomek (0.10)`**
  * **`Recall = 0.8857`** (bắt đúng **`31/35`** ca, **`+18.1%`** so với Baseline)
  * **`F1-Score = 0.8900`** (`Precision = 0.8944`, **`+0.0990`** so với Baseline)
  * **`PR-AUC = 0.8444`** (`FN = 4`, `FP = 4`, **`+0.0415`** so với Baseline)

### 2.4. Bảng tổng hợp 10 phương pháp (`comparison_metrics.csv`)
![Bảng tổng hợp 10 phương pháp](streamlit_figures/02_table_leaderboard.png)
* **Các cột chính:** `Recall`, `F1-Score`, `PR-AUC`, `Precision`, `Ngưỡng` (tối ưu Nested CV), `Chi phí ($)` (`FN mất tiền thật + $10 × FP`), `TP / FN / FP`, kéo ngang xem thêm `Brier` và `Thu hồi ($)`.
* **Điểm nhấn:** `SMOTE` và `SMOTE-Tomek` có **chi phí tài chính thấp nhất (`$369`)**, giảm **`73%`** so với `Baseline ($1,369)`.

### 2.5. So sánh trực quan theo từng chỉ số
![Biểu đồ cột ngang so sánh chỉ số](streamlit_figures/02_chart_metric_bar.png)
* **Thao tác:** Chọn dropdown đổi giữa **`Recall`, `F1-Score`, `PR-AUC`, `Precision`, `ROC-AUC`**.
* **Cách đọc:** Đường đỏ đứt nét là mức **`Baseline (None)`**; cột nào vượt sang phải đường đỏ nghĩa là có cải thiện. `Balanced RF` có `Recall` cao nhất (`0.9048`) nhưng **`Precision` tụt còn `0.2934`** (nổ `77` báo động giả).

### 2.6. Tác động lên số lượng mẫu tập Train
![Tác động lên phân bố tập Train](streamlit_figures/02_table_train_dist.png)
* **Cách đọc:** Trên mỗi train fold (`15,972` hợp lệ / `28` gian lận), bảng ghi rõ mỗi kỹ thuật xóa bao nhiêu `C0`, sinh bao nhiêu **`C1 Tổng hợp (+)`**, và dọn bao nhiêu cặp biên **`Tomek / ENN`** *(bên dưới có expander xem code Python mẫu)*.
* **Ý chính:** `RUS` phải vứt bỏ **`15,692 / 15,972`** giao dịch hợp lệ để về `1:10`; còn `SMOTE / SMOTE-Tomek` giữ nguyên toàn bộ dữ liệu gốc và bổ sung **`1,569`** mẫu gian lận tổng hợp.

### 2.7. Đánh đổi `Precision vs Recall` (Pareto)
![Đường biên Pareto Precision vs Recall](streamlit_figures/02_chart_pareto.png)
* **Cách đọc:** Trục ngang `Recall`, trục dọc `Precision`, kích thước chấm tròn tương ứng `F1-Score` *(bấm expander bên dưới nếu muốn mở ảnh `pr_curves_comparison.png`)*.
* **Ý chính:** Càng gần **góc trên bên phải** càng tốt. **`SMOTE-Tomek`** đạt cân bằng tối ưu giữa bắt trúng gian lận và không làm phiền khách hàng.

### 2.8. Ma trận nhầm lẫn `2×2` & Đường cong PR/ROC
![Ma trận nhầm lẫn và đường cong PR ROC](streamlit_figures/02_confusion_matrix_curves.png)
* **Thao tác:** Chọn từng pipeline ở dropdown để đối chiếu số ca **`TN / FP / FN / TP`** đi kèm đường cong **`PR & ROC Curve`**.

### 2.9. Kiểm định ý nghĩa thống kê (`Wilcoxon`)
![Bảng kiểm định Wilcoxon](streamlit_figures/02_table_wilcoxon.png)
* **Thao tác:** Chọn `PR-AUC`, `F1-Score` hoặc `Recall` ở dropdown.
* **Ý chính:** Trên **`15` folds CV**, **`SMOTE`** và **`SMOTE-Tomek`** thắng Baseline **`11` lần, hòa `4`, thua `0`** với **`p = 0.0015 < 0.05`** → sự cải thiện có ý nghĩa thống kê rõ rệt, không phải do may rủi.

---

## 3. Phân Tích Chuyên Sâu (`03 · Phân tích chuyên sâu`)

> **Nhiệm vụ chính:** Trả lời các câu hỏi **"Tại sao?"** của giảng viên sau bảng Benchmark — tại sao chọn tỷ lệ `0.10`, tại sao đổi ngưỡng `0.43`, tại sao chọn `k = 5`, tại sao vẫn sót `4` ca gian lận, và kiểm chứng dữ liệu qua 4 biểu đồ chẩn đoán chống rò rỉ.

### 3.1. Sub-tab 01 — Không gian mẫu trước & sau Resampling (`V14 vs V12`)

> **Nhiệm vụ Sub-tab 01:** Minh họa trực quan cơ chế sinh/xóa mẫu trong tập Train và lý do không nên ép cân bằng `1 : 1`.
![Không gian mẫu V14 vs V12 sau resampling](streamlit_figures/03a_geometry_v14_v12.png)
* **Thao tác:** Đổi kỹ thuật (`SMOTE`, `Borderline-SMOTE`, `ADASYN`, `SMOTE-Tomek`, `SMOTE-ENN`, `RUS`, `Baseline`) và tỷ lệ (`0.05 → 1.00`).
* **Cách đọc:** Xám = hợp lệ gốc · Xanh = hợp lệ giữ lại (`RUS`) · **Vàng = gian lận tổng hợp (`Synthetic`)** · Đỏ = gian lận gốc. Thấy trực tiếp `SMOTE` nội suy điểm mới dọc theo các cặp điểm gian lận thật.

### 3.2. Sub-tab 01 — Độ nhạy tỷ lệ `sampling_strategy (0.05 → 1.0)`
![Khảo sát độ nhạy tỷ lệ sampling_strategy](streamlit_figures/03a_ratio_sensitivity.png)
* **Thao tác:** Chọn chỉ số (`PR-AUC`, `F1-Score`, `Recall`, `Precision`) hoặc bấm `Chạy khảo sát tỷ lệ (5-Fold CV)`. Đường đỏ đứt nét là mức Baseline.
* **Ý chính:** Không nên ép mặc định **`1.0 (1:1)`** khi chỉ có `28` ca gian lận gốc vì dễ sinh nhiễu và làm tụt `PR-AUC` (rõ nhất ở `ADASYN`). Tỷ lệ **`0.10 (~1:10)`** là điểm cân bằng hợp lý.

### 3.3. Sub-tab 02 — Tối ưu ngưỡng quyết định (`Threshold Tuning`)

> **Nhiệm vụ Sub-tab 02:** Tìm ngưỡng cắt xác suất phù hợp cho từng phương pháp, quy đổi hiệu quả sang **chi phí tài chính (`$`)** và kiểm tra độ lệch xác suất (`Prior Shift`).
![Biểu đồ tối ưu ngưỡng quyết định](streamlit_figures/03b_threshold_tuning.png)
* **Cách đọc:** Hai biểu đồ quét ngưỡng từ `0.10 → 0.90` cho **`F1-Score`** và **`Recall`**; đường đứt nét đánh dấu ngưỡng mặc định **`0.50`**.
* **Ý chính:** Resampling làm đổi xác suất dự báo nên **không thể dùng chung ngưỡng `0.50`** (`RUS` và `Balanced RF` cần ngưỡng cao `0.62–0.72` để đạt F1 tốt nhất).

### 3.4. Sub-tab 02 — Chi phí tài chính theo `Amount ($)`
![Chi phí tài chính theo Amount](streamlit_figures/03b_financial_cost.png)
* **Cách đọc:** `Tổng chi phí = Thiệt hại bỏ sót (FN, đỏ) + Chi phí xác minh ($10/ca FP, vàng cam)`.
* **Ý chính:** **`SMOTE / SMOTE-Tomek`** tốn ít nhất (**`$369.38`**), trong khi `Baseline` mất **`$1,369.17`** do bỏ sót ca lớn và `Balanced RF` tốn **`$1,098.71`** do nổ báo động giả (`77` ca `FP`).

### 3.5. Sub-tab 02 — Dịch chuyển xác suất (`Prior Shift`)
![Dịch chuyển xác suất Prior Shift](streamlit_figures/03b_prior_shift.png)
* **Cách đọc:** Thang `symlog` đo xác suất trung bình bị phóng đại bao nhiêu lần so với tỷ lệ thật (**đường `1.0x`**).
* **Ý chính:** `Balanced RF` lệch tới **`50.31x`**, `RUS` lệch **`11.92x`** (đỏ); `SMOTE / SMOTE-Tomek` chỉ lệch nhẹ **`~2.0x`** (vàng cam), ổn định hơn nhiều cho nghiệp vụ.

### 3.6. Sub-tab 03 — Khảo sát tham số `k_neighbors (3, 5, 7)`

> **Nhiệm vụ Sub-tab 03:** Đánh giá độ nhạy của siêu tham số `k_neighbors` (`3, 5, 7`) và kiểm tra xem resampling có làm thay đổi thứ hạng đặc trưng quan trọng của mô hình (`Feature Importance`) hay không.
![Khảo sát k_neighbors](streamlit_figures/03c_k_neighbors.png)
* **Thao tác:** Đổi chỉ số quan sát ở dropdown (`PR-AUC`, `F1-Score`, `Recall`, `Precision`) hoặc bấm `Chạy khảo sát k_neighbors (3, 5, 7)`.
* **Ý chính:** So sánh `SMOTE`, `Borderline-SMOTE`, `ADASYN` ở `sampling_strategy = 0.10`; giá trị mặc định **`k = 5`** ổn định nhất cho `SMOTE`.

### 3.7. Sub-tab 03 — Ảnh hưởng lên `Feature Importance`
![Spearman và Heatmap Feature Importance](streamlit_figures/03c_feature_importance.png)
* **Cách đọc:** Thẻ **`Spearman ρ`** đo độ giống thứ hạng biến quan trọng so với Baseline; Heatmap càng đậm là biến càng quan trọng.
* **Ý chính:** `SMOTE` và `SMOTE-Tomek` bảo toàn tốt cấu trúc đặc trưng (**`ρ = 0.8585`**), còn `RUS` bị méo xuống **`ρ = 0.7775`** do mất quá nhiều mẫu hợp lệ. Các biến cốt lõi nhất là **`V17`, `V14`, `V10`, `V12`, `V16`**.

### 3.8. Sub-tab 04 — Phân loại `35` ca gian lận (`FN`)

> **Nhiệm vụ Sub-tab 04:** Điều tra nguyên nhân gốc rễ khiến một số ca gian lận bị hầu hết phương pháp bỏ sót (`False Negative`).
![4 chỉ số phân loại 35 ca gian lận](streamlit_figures/03d_fn_kpis.png)
* Trong tổng `35` ca gian lận: **`4` ca `Hard Overlap`** (bị `≥ 8/9` phương pháp bỏ sót), **`3` ca vùng biên (`Borderline`)**, **`7` ca ngoại lai (`Outlier`)**.

### 3.9. Sub-tab 04 — Vì sao vẫn còn ca gian lận bị bỏ sót?
![Phân tích lỗi bỏ sót FN](streamlit_figures/03d_fn_error_analysis.png)
* **Cách đọc:** Trục ngang = khoảng cách tới mẫu bình thường gần nhất; trục dọc = khoảng cách tới ca gian lận gần nhất; chấm càng lớn càng bị nhiều phương pháp bỏ sót.
* **Ý chính:** Các điểm nằm **trên đường chéo `y = x`** gần lớp hợp lệ hơn lớp gian lận → đây là giới hạn chồng lấn tự nhiên của dữ liệu, không thể ép Recall lên `100%` mà không nổ hàng loạt `FP`.

### 3.10. Sub-tab 05 — Ma trận tương quan trước & sau SMOTE (Tập Train)

> **Nhiệm vụ Sub-tab 05:** Quy tụ **4 biểu đồ chẩn đoán chống rò rỉ** từ `src/diagnostics.py` (tương quan, giảm chiều 2D, boxplot, đường cong học tập) cùng thư viện đối chiếu riêng từ `.ipynb` (`NearMiss v1`).
![Ma trận tương quan trước và sau SMOTE](streamlit_figures/03e_diag_corr.png)
* **Ý chính:** Ở dữ liệu gốc lệch `1 : 570`, tín hiệu tương quan với `Class` bị mờ; sau `SMOTE (0.10)` hiện rõ tương quan **âm** (`V14 = -0.78`, `V12 = -0.75`, `V17 = -0.72`) và **dương** (`V4 = +0.66`, `V11 = +0.65`, `V2 = +0.51`).

### 3.11. Sub-tab 05 — Giảm chiều 2D (`t-SNE · PCA · TruncatedSVD`)
![Giảm chiều 2D t-SNE PCA TruncatedSVD](streamlit_figures/03e_diag_dim.png)
* **Ý chính:** Dựng trên tập con `RUS (n = 308, ratio = 0.1)`. Đa số ca gian lận tách cụm rõ, trong khi **`12` ca `FN` khó (dấu `X` cam)** trộn vào đám mây hợp lệ — trùng khớp với kết quả phân tích `FN`.

### 3.12. Sub-tab 05 — Boxplot Top-6 đặc trưng PCA
![Boxplot 6 đặc trưng PCA mạnh nhất](streamlit_figures/03e_diag_box.png)
* **Ý chính:** Giao dịch gian lận lệch sâu về phía **âm** ở **`V17, V14, V12, V10`** và phía **dương** ở **`V11, V4`**.

### 3.13. Sub-tab 05 — Đường cong học tập PR-AUC (`5-Fold CV`)
![Đường cong học tập PR-AUC](streamlit_figures/03e_diag_lc.png)
* **Ý chính:** Resample ngay trong từng fold khi tăng dữ liệu Train. **`SMOTE-Tomek`** đạt Validation `PR-AUC` cao nhất (**`0.8539`**) so với `RUS` (`0.8489`), `Baseline` (`0.8424`), `SMOTE` (`0.8402`). Dải bóng mờ `±1 std` rộng do mỗi fold chỉ có `7` ca Fraud kiểm tra.

### 3.14. Sub-tab 05 — Biểu đồ đối chiếu từ Notebook (`.ipynb`)
![Thư viện biểu đồ Notebook](streamlit_figures/03e_diag_nb.png)
* **Ghi chú khi thuyết trình:** Expander này lưu 3 ảnh riêng của `fraud_imbalance_study.ipynb` có khảo sát thêm **`NearMiss (v1)`** ở tỷ lệ `0.1` vs `1.0` (`5-Fold CV`); không ghi đè lên bảng chính `5×3 CV` ở Tab 02.

---

## 4. Demo Chấm Điểm Thực Tế (`04 · Chấm điểm Live & Batch`)

> **Nhiệm vụ chính:** Đưa mô hình tốt nhất đã huấn luyện (`SMOTE-Tomek + Random Forest`, ngưỡng `0.43`) vào **vận hành mô phỏng** — chấm điểm từng giao dịch lẻ kèm giải thích nguyên nhân (`Live`) và rà soát hàng loạt tệp CSV để xuất báo cáo (`Batch Audit`).

### 4A.1. Nhập giao dịch đơn lẻ (`Live Inference`)

> **Nhiệm vụ 4A (Live):** Mô phỏng kiểm tra tức thời 1 giao dịch khi quẹt thẻ (chặn / xem xét OTP / phê duyệt) và chỉ ra những biến PCA nào đẩy tăng rủi ro.
![Tham số đầu vào Live Inference](streamlit_figures/04a_live_inputs.png)
* **Cách demo trước giảng viên:**
  1. Bấm **`Hợp lệ · $42.5`** (hoặc giữ mặc định) → thấy xác suất thấp, **`PHÊ DUYỆT`**.
  2. Bấm **`Đêm · $750`** → nạp mẫu gian lận thật, nhảy vọt **`99.00%` (`CHẶN GIAO DỊCH`)**.
  3. Kéo thanh trượt **`Ngưỡng kích hoạt cảnh báo`** (mặc định tối ưu **`0.43`**) hoặc bấm **`Tối ưu (0.43)`** để quay lại.
  4. Có thể sửa trực tiếp `V14, V12, V10, V17` (hoặc mở `V1–V28`) rồi nhấn **`Đánh giá lại giao dịch`**.

### 4A.2. Đọc kết quả dự báo & ngưỡng chặn

| Trường hợp Hợp lệ (`0.00%`) | Trường hợp Gian lận (`99.00%`) |
| :---: | :---: |
| ![Kết quả hợp lệ 0.00%](streamlit_figures/04a_verdict_legit.png) | ![Kết quả gian lận 99.00%](streamlit_figures/04a_verdict_fraud.png) |

* **3 mức quyết định:** `P(Fraud) >= Ngưỡng` → **Chặn giao dịch** · `P(Fraud) >= max(0.25, 0.6 × Ngưỡng)` → **Xem xét (OTP)** · Thấp hơn → **Phê duyệt tự động**.
* **Độ trễ suy luận:** Chỉ ~`15–25 ms` cho một giao dịch (`SMOTE-Tomek + Random Forest`).

### 4A.3. Giải thích lý do cảnh báo (`Tín hiệu rủi ro cục bộ`)
![Biểu đồ tín hiệu rủi ro cục bộ](streamlit_figures/04a_drivers_fraud.png)
* **Cách đọc:** Tính đóng góp tương đối theo **`|Z-score| × Feature Importance`**. Cột đỏ là biến lệch khỏi phân phối bình thường (`|Z| >= 1.5`) — ở ca `Đêm · $750`, **`V14, V12, V17, V10`** chiếm tới **`~78%`** rủi ro.

### 4B. Quét lô giao dịch CSV (`Batch Audit`)

> **Nhiệm vụ 4B (Batch):** Rà soát cùng lúc nhiều giao dịch từ file CSV, lọc nhanh các ca vượt ngưỡng rủi ro và xuất file `audit_report.csv` phục vụ kiểm toán.

![Tải tệp CSV và ngưỡng phân loại lô](streamlit_figures/04b_batch_upload.png)
![4 KPI quét lô CSV](streamlit_figures/04b_batch_kpis.png)
![Histogram phân bố xác suất toàn lô](streamlit_figures/04b_batch_hist.png)
![Bảng kiểm toán và nút xuất CSV](streamlit_figures/04b_batch_table.png)

* **Cách sử dụng:**
  1. Bấm **`Nạp tệp giao dịch mẫu`** (`20` dòng, dễ nhìn biểu đồ), hoặc tải lên file `.csv` có đủ `30` cột (`Time`, `V1–V28`, `Amount`).
  2. Kéo thanh trượt **`Ngưỡng phân loại lô`** (`0.10–0.90`, mặc định `0.43`) để thấy số ca bị gắn cờ và đường đen đứt nét thay đổi ngay lập tức.
  3. Dùng nút lọc **`Chỉ ca gian lận`** / **`Chỉ giao dịch hợp lệ`** và bấm **`Xuất báo cáo kiểm toán CSV`** để tải `audit_report.csv`.
* **Lưu ý khi thuyết trình:** Nếu tải cả `creditcard.csv` (`20,000` dòng), trục Y tuyến tính khiến `35` ca đỏ rất nhỏ (`< 1 pixel`) — nhìn số `35` ở thẻ KPI và lọc **`Chỉ ca gian lận`** ở bảng dưới để kiểm chứng.

---

## 5. Bảng Tra Nhanh Chỉ Số Khi Trả Lời Giảng Viên

| Chỉ số | Ý nghĩa ngắn gọn |
| :--- | :--- |
| **`Recall`** | Trong toàn bộ ca gian lận thật, bắt trúng bao nhiêu % (`TP / (TP + FN)`). |
| **`Precision`** | Trong các ca bị báo động, có bao nhiêu % là gian lận thật (`TP / (TP + FP)`). |
| **`F1-Score`** | Điểm cân bằng giữa `Precision` và `Recall` (`2·P·R / (P+R)`). |
| **`PR-AUC`** | Chỉ số chuẩn nhất cho dữ liệu cực lệch (không bị `TN` làm đẹp). |
| **`ROC-AUC`** | Dễ cao ảo (`> 0.96`) khi lớp hợp lệ áp đảo nên chỉ xem tham khảo. |
| **`Brier Score`** | Sai số xác suất dự báo (càng gần `0` càng tin cậy). |
| **`Prior Shift`** | Xác suất trung bình bị phóng đại bao nhiêu lần sau resampling (`1.0x` = không lệch). |
| **`Ngưỡng Nested CV`** | Ngưỡng tối ưu `F1-Score` dò **trong Train fold**, không nhìn trộm Test. |
| **`Chi phí ($)`** | `Tổng tiền mất do bỏ sót (FN) + ($10 × số ca báo nhầm FP)`. |
| **`Wilcoxon p < 0.05`** | Chứng minh cải thiện trên `15` folds CV có ý nghĩa thống kê. |
| **`Spearman ρ`** | Mức độ bảo toàn thứ hạng quan trọng đặc trưng (`gần 1.0` = ít bị méo). |
