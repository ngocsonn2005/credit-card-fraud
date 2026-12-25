# Cẩm Nang Học Sâu & Bảo Vệ Đồ Án: 10 Phương Pháp Xử Lý Mất Cân Bằng & Vì Sao `SMOTE-Tomek` Đứng #1

> [!IMPORTANT]
> **Mục tiêu của tài liệu:** Đọc một lần hiểu bản chất từ gốc tới ngọn (có ví dụ đời thường, công thức trực quan, sơ đồ luồng, số liệu thật, biểu đồ minh họa và bộ **6 câu hỏi phản biện hội đồng** kèm đáp án). Toàn bộ số liệu lấy trực tiếp từ [`comparison_metrics.csv`](../results/metrics/comparison_metrics.csv), [`statistical_significance.csv`](../results/metrics/statistical_significance.csv) và [`feature_importance_comparison.csv`](../results/metrics/feature_importance_comparison.csv).

---

## Phần 1. Bức Tranh Toàn Cảnh Trong 1 Phút

### 1.1. Bài toán thực tế khó ở đâu?
Hãy tưởng tượng bạn là nhân viên bảo mật ngân hàng đang soi **20,000 giao dịch**:
* Có **19,965 viên sỏi xanh** (giao dịch hợp lệ — `99.825%`).
* Chỉ có **35 viên kim cương đỏ** (giao dịch gian lận — `0.175%`, tỷ lệ **`1 : 570`**).

Nếu một thuật toán "lười biếng" nhắm mắt đoán **mọi giao dịch đều là hợp lệ**:
* Nó vẫn đạt **`Accuracy = 99.825%`** (nghe cực kỳ ấn tượng!).
* Nhưng nó **để lọt toàn bộ 35/35 vụ lừa đảo** (`Recall = 0.0000`).

Đó gọi là **Nghịch lý Accuracy (Accuracy Paradox)**. Vì vậy, trong đề tài này ta phải:
1. Dùng đúng thước đo: **`Recall`**, **`F1-Score`**, **`PR-AUC`** (không dùng `Accuracy` làm tiêu chí chọn).
2. **Cố định mô hình** `RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)` (trong [`src/models.py`](../src/models.py)) để so sánh công bằng giữa các kỹ thuật xử lý mất cân bằng.
3. Đánh giá bằng **`Repeated Stratified 5×3-Fold CV` (`15` folds)**: mỗi Train fold có **`15,972` hợp lệ + `28` gian lận**; tập Validation/Test **giữ nguyên tỷ lệ thật `1 : 570`**.

### 1.2. Bản đồ 4 nhóm kỹ thuật & vị trí chống rò rỉ dữ liệu

```mermaid
flowchart LR
    A["Train Fold Gốc<br/>(15,972 C0 : 28 C1)"] --> B["RobustScaler<br/>(Fit riêng trên Train)"]
    B --> C{"4 Hướng Xử Lý<br/>Mất Cân Bằng"}
    C -->|"Nhóm A: Đối chứng"| D1["Baseline (None)"]
    C -->|"Nhóm B: Sửa dữ liệu<br/>(tỷ lệ 0.10 ~ 1:10)"| D2["RUS / SMOTE /<br/>Borderline / ADASYN"]
    C -->|"Nhóm C: Lai ghép<br/>(Sinh mẫu + Dọn biên)"| D3["SMOTE-Tomek /<br/>SMOTE-ENN"]
    C -->|"Nhóm D: Thuật toán<br/>& Hậu xử lý"| D4["Balanced RF / Class-Weight /<br/>Threshold Moving"]
    D1 & D2 & D3 & D4 --> E["Random Forest<br/>(100 cây, max_depth=14)"]
    E --> F["Chấm điểm Val Fold<br/>(Giữ nguyên 1:570)"]
```

> [!TIP]
> **Quy tắc vàng chống rò rỉ dữ liệu (Zero Data Leakage):** Mọi bước `RobustScaler`, `SMOTE`, `RUS`, hay dò ngưỡng tối ưu đều chỉ chạy trên **Train Fold**. Tuyệt đối **không bao giờ** sinh dữ liệu giả trước khi chia Train/Test — nếu không mô hình sẽ "nhìn trộm đề thi" và điểm sẽ cao ảo.

---

## Phần 2. Hiểu Tận Gốc Từng Phương Pháp Trong 10 Phương Pháp

---

### Nhóm A — Đối chứng gốc (Để biết "không làm gì" thì tệ tới mức nào)

#### 1. `Baseline (None)`
* **Hình dung đời thường:** Giống như đi thi không ôn phần bài khó (gian lận), chỉ học thuộc phần dễ (hợp lệ) chiếm 99.8% đề.
* **Cơ chế hoạt động:** Đưa nguyên dữ liệu lệch `15,972 : 28` vào `Random Forest`, giữ ngưỡng quyết định mặc định `0.50` (chỉ khi mô hình tin ≥ `50%` là gian lận mới báo động).
* **Tác động lên Train Fold:** `C0: 15,972 → 15,972` | `C1: 28 → 28` (không đổi).
* **Kết quả (`5×3 CV`):** `TP = 25`, **`FN = 10` (bỏ sót nhiều)**, `FP = 3` | `Recall = 0.7048`, `Precision = 0.9032`, `F1 = 0.7910`, `PR-AUC = 0.8029` | Chi phí: **`$1,369.17`** *(mất `$1,342.50` tiền gian lận lọt lưới + `$26.67` phí xác minh)*.
* **Ưu / Nhược:** Ít báo động giả (`3` ca), xác suất gốc chuẩn (`Shift = 1.00x`). Nhưng **bỏ sót gần 30% vụ gian lận** → không dùng được ngoài thực tế.

---

### Nhóm B — Tầng dữ liệu (`Data-level Resampling`, đều đưa về tỷ lệ `0.10 ~ 1 : 10`)

> **Tại sao lại chọn `0.10 (~1 : 10)` mà không phải `1.00 (1 : 1)`?**
> Vì mỗi Train fold chỉ có đúng **`28` ca gian lận gốc**. Nếu ép cân bằng `1 : 1`, `RUS` phải vứt bỏ **`99.8%`** giao dịch hợp lệ (chỉ giữ `28` mẫu bình thường!), còn `SMOTE/ADASYN` phải "nhân bản" giả gấp **`570` lần** từ `28` ca gốc → cực kỳ dễ sinh nhiễu và overfit. Tỷ lệ `0.10` (`15,972 : 1,597` hoặc `280 : 28`) là điểm cân bằng thực nghiệm tốt nhất.

#### 2. `Random Undersampling (RUS)`
* **Hình dung đời thường:** Lớp hợp lệ đông quá (`15,972` người), lớp gian lận ít quá (`28` người) → bốc ngẫu nhiên bỏ bớt `15,692` người hợp lệ, chỉ giữ **`280` người**.
* **Cơ chế hoạt động:** Dùng `RandomUnderSampler(sampling_strategy=0.1, random_state=42)` chọn ngẫu nhiên không hoàn lại `280` mẫu thuộc lớp `0`, giữ nguyên `28` mẫu lớp `1`.
* **Tác động lên Train Fold:** `C0: 15,972 → 280` *(xóa **`15,692`** mẫu hợp lệ = **`98.2%`**!)* | `C1: 28 → 28`.
* **Kết quả (`5×3 CV`):** `TP = 31`, `FN = 4`, **`FP = 21`** | `Recall = 0.8857`, `Precision = 0.5963`, `F1 = 0.7127`, `PR-AUC = 0.8316`, `ROC-AUC = 0.9790` *(cao nhất nhưng gây hiểu lầm!)* | `Shift = 11.92x` | Chi phí: **`$542.71`** *(tốn `$210` tiền gọi xác minh nhầm)*.
* **Ưu / Nhược:**
  * *Ưu:* Siêu nhanh, không tạo dữ liệu giả, bắt được `31/35` ca gian lận.
  * *Nhược:* **Vứt bỏ gần như toàn bộ tri thức về giao dịch bình thường**, khiến mô hình nhìn nhầm nhiều giao dịch lạ là gian lận (`21` FP), làm méo nặng thứ hạng đặc trưng (**`Spearman ρ = 0.7775`**, thấp nhất trong nhóm được đo).

#### 3. `SMOTE` *(Synthetic Minority Over-sampling Technique)*
* **Hình dung đời thường:** Thay vì copy-paste y hệt `28` tờ tiền giả, ta vẽ thêm các điểm mới **nằm trên đoạn thẳng nối giữa 2 ca gian lận gần nhau** — giống như pha màu đỏ đậm và đỏ nhạt để được các sắc đỏ trung gian hợp lý.
* **Cơ chế & công thức lõi:** Với mỗi mẫu gian lận $x_i$, tìm $k = 5$ láng giềng gian lận gần nhất, chọn ngẫu nhiên một điểm $x_{zi}$ rồi sinh điểm tổng hợp mới:
  $$x_{\text{new}} = x_i + \lambda \cdot (x_{zi} - x_i), \quad \lambda \in [0, 1]$$
* **Tác động lên Train Fold:** `C0: 15,972 → 15,972` *(giữ nguyên 100%!)* | `C1: 28 → 1,597` *(sinh thêm **`+1,569`** mẫu tổng hợp)*.
* **Kết quả (`5×3 CV`):** `TP = 31`, `FN = 4`, `FP = 4` | `Recall = 0.8857`, `Precision = 0.8944`, `F1 = 0.8900`, `PR-AUC = 0.8432`, `Brier = 0.000482`, `Shift = 2.00x`, `Spearman ρ = 0.8585` | Chi phí: **`$369.38`**.
* **Ưu / Nhược:**
  * *Ưu:* Bảo toàn toàn bộ `15,972` mẫu hợp lệ, tăng mạnh cả `Recall` lẫn `F1` lẫn `PR-AUC` mà báo nhầm vẫn chỉ `4` ca.
  * *Nhược lý thuyết:* Nếu 1 ca gian lận bị lẫn sâu vào vùng hợp lệ, đoạn thẳng nối từ nó sang ca khác có thể **vắt ngang qua vùng bình thường**, tạo điểm giả gây nhiễu biên.

![Minh họa trực quan SMOTE tạo điểm tổng hợp vàng nối giữa các ca gian lận đỏ trên mặt phẳng V14–V12](streamlit_figures/03a_geometry_v14_v12.png)

#### 4. `Borderline-SMOTE`
* **Hình dung đời thường:** Không sinh thêm học sinh giỏi đã rõ ràng ở cuối lớp — chỉ tập trung bồi dưỡng **những ca gian lận đứng sát ranh giới** (dễ bị nhầm thành hợp lệ).
* **Cơ chế hoạt động:** Xét các láng giềng xung quanh mỗi điểm gian lận $x_i$:
  * Nếu quá nửa láng giềng là hợp lệ (nhưng chưa phải toàn bộ) → xếp vào nhóm **`Danger` (vùng biên)** và **chỉ sinh điểm SMOTE từ nhóm này**.
  * Nếu tất cả láng giềng đều là hợp lệ → coi là nhiễu (`Noise`), bỏ qua.
* **Tác động lên Train Fold:** `C0: 15,972 → 15,972` | `C1: 28 → 1,597` *(sinh **`+1,569`** mẫu quanh vùng biên)*.
* **Kết quả (`5×3 CV`):** `TP = 30`, `FN = 5`, **`FP = 2`** | `Recall = 0.8476`, **`Precision = 0.9472`**, **`F1 = 0.8944`**, `PR-AUC = 0.8235`, **`Brier = 0.000408`** *(tốt nhất)*, `Shift = 1.11x`, `Spearman ρ = 0.8265` | Chi phí: **`$413.05`**.
* **Ưu / Nhược:**
  * *Ưu:* Vẽ ranh giới sắc nét, ít báo động giả nhất (`2` FP), hiệu chuẩn xác suất tốt nhất (`Brier = 0.000408`).
  * *Nhược:* Trên dữ liệu chỉ có `28` ca gốc, tập `Danger` rất nhỏ → dễ bỏ qua các vùng gian lận khác, làm tụt `Recall` (`0.8476`) và **`PR-AUC = 0.8235`** (*Wilcoxon `p = 0.1167`, không có ý nghĩa thống kê so với Baseline!*).

#### 5. `ADASYN` *(Adaptive Synthetic Sampling)*
* **Hình dung đời thường:** Tự động "bơm thuốc" nhiều hơn vào chỗ khó — ca gian lận nào bị bao vây bởi càng nhiều giao dịch hợp lệ thì được sinh càng nhiều điểm giả quanh nó.
* **Cơ chế & công thức lõi:** Tính độ "khó" $r_i = \frac{\Delta_i}{K}$ ($\Delta_i$ là số láng giềng thuộc lớp hợp lệ trong $K$ láng giềng gần nhất), chuẩn hóa $\hat{r}_i = \frac{r_i}{\sum r_i}$, rồi sinh số mẫu tỷ lệ thuận $g_i = \hat{r}_i \cdot G$ quanh từng ca khó.
* **Tác động lên Train Fold:** `C0: 15,972 → 15,972` | `C1: 28 → 1,598` *(sinh **`+1,570`** mẫu, nhiều hơn ở vùng khó)*.
* **Kết quả (`5×3 CV`):** `TP = 30`, `FN = 5`, `FP = 3` | `Recall = 0.8571`, `Precision = 0.9097`, `F1 = 0.8825`, **`PR-AUC = 0.8453`** *(cao nhất riêng cột `PR-AUC`)*, `Brier = 0.000466`, `Shift = 1.94x`, `Spearman ρ = 0.8216` | Chi phí: **`$371.05`**.
* **Ưu / Nhược:**
  * *Ưu:* Tập trung tốt vào vùng khó nên xếp hạng xác suất rất mạnh (`PR-AUC = 0.8453`, `Wilcoxon p = 0.0042`).
  * *Nhược:* Nếu một ca gian lận là **nhiễu/ngoại lai** nằm hẳn trong cụm hợp lệ, `ADASYN` lại đẻ ra **rất nhiều điểm giả ngay trong vùng bình thường** → rất nhạy khi tăng tỷ lệ lên `1.0` (lao dốc rõ trong khảo sát tỷ lệ!) và thua `SMOTE-Tomek` về `Recall` (`-2.86%`) & `F1` (`-0.0075`).

---

### Nhóm C — Lai ghép (`Hybrid`: Sinh thêm mẫu + Làm sạch ranh giới)

```text
  Trước khi dọn (SMOTE):       Sau khi dọn Tomek Link:       Sau khi dọn ENN (mạnh tay):
    ● ● ●   ○ ○ ○                ● ● ●     ○ ○ ○               ● ●       ○ ○ ○
    ● ● ● ○ ● ○ ○                ● ● ●     ○ ○ ○               ● ●         ○ ○
    ● ● ●   ○ ○ ○                ● ● ●     ○ ○ ○               ● ●       ○ ○ ○
          ↑                                                          ↑
    Cặp khác lớp sát nhau        Xóa cặp Tomek Link           Xóa mọi điểm lệch đa số
    gây mờ ranh giới             → ranh giới sạch hơn          3 láng giềng gần nhất
```

#### 6. `SMOTE-Tomek` *(Quán quân thực nghiệm!)*
* **Hình dung đời thường:** Đầu tiên gọi thêm nhân chứng gian lận cho đủ quân số (`SMOTE`), sau đó đi **dọn rác vùng giáp ranh** bằng cách bỏ các cặp "mơ hồ" đứng sát nhau mà trái nhãn (`Tomek Links`).
* **Cơ chế 2 bước (trong [`src/models.py`](../src/models.py)):**
  1. `SMOTE(sampling_strategy=0.1, random_state=42)` → tạo `1,569` mẫu gian lận tổng hợp.
  2. `TomekLinks(sampling_strategy="all", n_jobs=-1)` → kiểm tra mọi cặp điểm $(a, b)$ khác nhãn: nếu $b$ là láng giềng gần nhất của $a$ **và** $a$ cũng là láng giềng gần nhất của $b$, thì $(a, b)$ là một **Tomek Link** gây nhiễu biên và sẽ bị loại bỏ.
* **Tác động lên Train Fold:** `C0: 15,972 → 15,972` | `C1: 28 → 1,597` *(ghi nhận `0` link ở repeat 1; các fold repeat 2/3 có sự tinh chỉnh nhẹ khiến `PR-AUC`, `ROC-AUC`, `Brier` nhỉnh hơn `SMOTE` thuần).*
* **Kết quả (`5×3 CV`):** `TP = 31`, `FN = 4`, `FP = 4` | **`Recall = 0.8857`**, `Precision = 0.8944`, **`F1 = 0.8900`**, **`PR-AUC = 0.8444`**, `Brier = 0.000480`, `Shift = 1.99x`, **`Spearman ρ = 0.8585`** | Chi phí thấp nhất: **`$369.38`**.
* **Ưu / Nhược:**
  * *Ưu:* Kế thừa 100% sức mạnh của `SMOTE`, không mất thông tin gốc, thêm cơ chế dọn nhiễu giáp ranh nhẹ nhàng nên an toàn và bền vững.
  * *Nhược:* Tốn thêm một chút thời gian quét láng giềng so với `SMOTE` thuần; trên tập cực ít mẫu (`28` Fraud/fold), số Tomek Links xuất hiện ít nên mức chênh so với `SMOTE` chưa lớn.

#### 7. `SMOTE-ENN` *(Edited Nearest Neighbours)*
* **Hình dung đời thường:** Giống `SMOTE-Tomek` nhưng **"chổi quét" mạnh hơn nhiều** — ai đứng lạc lõng giữa đám đông khác phe (lệch đa số 3 hàng xóm gần nhất) đều bị mời ra ngoài.
* **Cơ chế 2 bước:**
  1. `SMOTE(sampling_strategy=0.1)` sinh `1,569` mẫu gian lận.
  2. `EditedNearestNeighbours(sampling_strategy="all")` xóa bất kỳ điểm nào có nhãn khác đa số $k = 3$ láng giềng xung quanh.
* **Tác động lên Train Fold:** `C0: 15,972 → 15,961` *(loại trung bình **`11.6`** mẫu/fold; tổng `58` mẫu qua 5 folds repeat 1)* | `C1: 28 → 1,597`.
* **Kết quả (`5×3 CV`):** `TP = 31`, `FN = 4`, `FP = 4` | `Recall = 0.8857`, `Precision = 0.8775`, `F1 = 0.8815`, `PR-AUC = 0.8428`, `Brier = 0.000498`, `Shift = 2.07x` | Chi phí: **`$376.04`**.
* **Ưu / Nhược:**
  * *Ưu:* Làm sạch mạnh hơn `TomekLinks`, giữ nguyên `Recall = 0.8857`, phù hợp với dữ liệu có nhiều nhiễu nhãn (label noise).
  * *Nhược:* Trên dữ liệu ít mẫu sạch, việc xóa `~11.6` điểm thật cạnh biên hơi "quá tay" → làm `Precision`, `F1`, `PR-AUC` và `Brier` đều tụt nhẹ so với `SMOTE-Tomek`.

---

### Nhóm D — Tầng thuật toán & Hậu xử lý (Không dùng `SMOTE` hay `RUS` ở ngoài)

#### 8. `Balanced Random Forest` *(Ensemble-level)*
* **Hình dung đời thường:** Thay vì một lớp học cố định, ta mở **100 lớp học riêng (100 cây)**; mỗi lớp lấy đủ `28` bạn gian lận và bốc đúng **`28` bạn hợp lệ** (`1 : 1`) để mọi cây đều đối xử công bằng hai phe.
* **Cơ chế hoạt động:** Dùng `BalancedRandomForestClassifier(n_estimators=100, max_depth=14)` — mỗi cây bootstrap nội bộ cân bằng **`1 : 1`**.
* **Tác động lên Train Fold (bên ngoài):** `15,972 : 28` *(chỉ undersample `1:1` ở bên trong từng cây).*
* **Kết quả (`5×3 CV`, ngưỡng `0.50`):** **`TP = 32`, `FN = 3`** *(bắt nhiều nhất!)* nhưng **`FP = 77` (nổ báo động giả!)** | **`Recall = 0.9048`**, `Precision = 0.2934`, `F1 = 0.4427`, `PR-AUC = 0.8263`, `Brier = 0.015118` *(tệ nhất)*, **`Shift = 50.31x`** *(lệch nặng nhất!)* | Chi phí: **`$1,098.71`** *(tốn `$766.67` tiền gọi nhầm cho `77` khách hàng!)*.
* **Ưu / Nhược:**
  * *Ưu:* Rất giỏi "lùng" gian lận (`Recall = 0.9048`).
  * *Nhược:* Vì mỗi cây train theo tỷ lệ `1 : 1` (50% gian lận) trong khi thực tế chỉ `0.175%`, xác suất bị **thổi phồng gấp 50 lần**. Nếu giữ ngưỡng mặc định `0.50` thì không thể triển khai được — bắt buộc phải nâng ngưỡng lên **`~0.72`** (`Nested opt F1 = 0.8255`, vẫn thấp hơn `SMOTE-Tomek = 0.8737`).

![Biểu đồ Prior Shift cho thấy Balanced Random Forest bị thổi phồng xác suất gấp 50.31x](streamlit_figures/03b_prior_shift.png)

#### 9. `Class-Weighted (Algorithm-level)` *(Trọng số phạt lệch)*
* **Hình dung đời thường:** Không thêm bớt người học, nhưng thầy giáo đặt luật: *"Chấm sai 1 câu hợp lệ bị trừ **1 điểm**, nhưng bỏ sót 1 vụ gian lận bị trừ tới **~285 điểm**!"*
* **Cơ chế & công thức lõi:** Đặt `class_weight="balanced"` trong `RandomForestClassifier`, tự động gán trọng số nghịch đảo tần suất lớp:
  $$w_c = \frac{N}{2 \cdot N_c}$$
  Với `15,972` hợp lệ và `28` gian lận: $w_0 \approx 0.50$, $w_1 \approx 285.7$ (tỷ lệ phạt **`~570 : 1`**).
* **Tác động lên Train Fold:** Giữ nguyên `15,972 : 28`.
* **Kết quả (`5×3 CV`, ngưỡng `0.50`):** `TP = 25`, `FN = 10`, **`FP = 2`** | `Recall = 0.7048`, `Precision = 0.9376`, `F1 = 0.8039`, `PR-AUC = 0.8173`, `Brier = 0.000470`, `Shift = 0.85x` | Chi phí: **`$1,194.81`**.
* **Ưu / Nhược:**
  * *Ưu:* Không tốn bộ nhớ sinh mẫu giả, xác suất cực sát thực tế (`Shift = 0.85x`).
  * *Nhược:* Ở ngưỡng mặc định `0.50`, mô hình vẫn quá dè dặt (cùng `Recall = 0.7048` với Baseline). Nhưng chú ý cột **`Nested Th* = 0.22`** đạt **`F1* = 0.8774`** — chứng tỏ `Class-Weighted` chỉ thật sự mạnh **khi hạ ngưỡng cắt xuống `~0.22`**.

#### 10. `Threshold Moving (Nested Baseline)` *(Hậu xử lý dịch ngưỡng)*
* **Hình dung đời thường:** Không sửa cách chấm điểm, chỉ **hạ thanh chắn báo động**: thay vì đợi nghi ngờ ≥ `50%` mới chặn thẻ, chỉ cần nghi ngờ ≥ **`30%`** là kích hoạt kiểm tra ngay!
* **Cơ chế hoạt động:** Giữ nguyên mô hình `Baseline (None)`, chạy `Nested CV` (dò ngưỡng bên trong Train fold để tối ưu `F1-Score`, trung bình được ngưỡng **`0.30`** rồi áp dụng sang Validation fold — không nhìn trộm Test!).
* **Tác động lên Train Fold:** Giữ nguyên `15,972 : 28`.
* **Kết quả (`5×3 CV`):** `TP = 29`, `FN = 6`, `FP = 6` | `Recall = 0.8286`, `Precision = 0.8367`, `F1 = 0.8326`, **`PR-AUC = 0.8029`** *(bằng hệt Baseline)*, `Shift = 1.00x` | Chi phí: **`$672.87`** *(giảm một nửa so với Baseline `$1,369.17`)*.
* **Ưu / Nhược:**
  * *Ưu:* Cách rẻ và sạch nhất để cứu một mô hình đang chạy thực tế mà không cần huấn luyện lại hay sinh dữ liệu giả.
  * *Nhược:* **Không cải thiện năng lực phân tách gốc** của mô hình (`PR-AUC` đứng yên ở `0.8029`), nên vẫn kém hẳn nhóm `SMOTE` (`PR-AUC ~ 0.844`).

---

## Phần 3. Bảng Tổng Hợp So Sánh Toàn Diện 10 Phương Pháp

Công thức xếp hạng tự động trong [`src/evaluate.py`](../src/evaluate.py) và [`app.py`](../app.py):

$$\text{Score} = 0.5 \times \text{PR-AUC} + 0.4 \times \text{F1-Score} + 0.1 \times \text{Recall}$$

*(Ưu tiên `PR-AUC` vì không bị lớp hợp lệ làm đẹp ảo; tiếp theo là `F1` để cân bằng bắt gian lận & hạn chế báo nhầm; cuối cùng `Recall` để phá thế cân bằng và ưu tiên giảm bỏ sót.)*

| Hạng | Phương pháp | TP / FN / FP | Recall | Prec | F1-Score | PR-AUC | Th* | Brier | Shift | `ρ` vs Base | Chi phí (`$`) | Wilcoxon `p` (PR-AUC) | **`Score`** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`SMOTE-Tomek`** | `31 / 4 / 4` | **0.8857** | 0.8944 | **0.8900** | **0.8444** | 0.43 | 0.000480 | 1.99x | **0.8585** | **`$369.38`** | **`0.0015` (✓)** | **`0.86677`** |
| 2 | `SMOTE` | `31 / 4 / 4` | 0.8857 | 0.8944 | 0.8900 | 0.8432 | 0.43 | 0.000482 | 2.00x | 0.8585 | `$369.38` | `0.0015` (✓) | `0.86617` |
| 3 | `SMOTE-ENN` | `31 / 4 / 4` | 0.8857 | 0.8775 | 0.8815 | 0.8428 | 0.51 | 0.000498 | 2.07x | — | `$376.04` | `0.0330` (✓) | `0.86257` |
| 4 | `ADASYN` | `30 / 5 / 3` | 0.8571 | 0.9097 | 0.8825 | **0.8453** | 0.38 | 0.000466 | 1.94x | 0.8216 | `$371.05` | `0.0042` (✓) | `0.86136` |
| 5 | `Borderline-SMOTE` | `30 / 5 / 2` | 0.8476 | **0.9472** | **0.8944** | 0.8235 | 0.40 | **0.000408** | 1.11x | 0.8265 | `$413.05` | `0.1167` (—) | `0.85427` |
| 6 | `Threshold Moving` | `29 / 6 / 6` | 0.8286 | 0.8367 | 0.8326 | 0.8029 | 0.30 | 0.000527 | 1.00x | — | `$672.87` | `1.0000` (—) | `0.81735` |
| 7 | `Class-Weighted` | `25 / 10 / 2` | 0.7048 | 0.9376 | 0.8039 | 0.8173 | 0.22 | 0.000470 | 0.85x | — | `$1,194.81` | `0.0414` (✓) | `0.80069` |
| 8 | `RUS` | `31 / 4 / 21` | 0.8857 | 0.5963 | 0.7127 | 0.8316 | 0.62 | 0.003174 | 11.92x | 0.7775 | `$542.71` | `0.0413` (✓) | `0.78945` |
| 9 | `Baseline (None)` | `25 / 10 / 3` | 0.7048 | 0.9032 | 0.7910 | 0.8029 | 0.30 | 0.000527 | 1.00x | 1.0000 | `$1,369.17` | — | `0.78833` |
| 10 | `Balanced RF` | `32 / 3 / 77` | **0.9048** | 0.2934 | 0.4427 | 0.8263 | 0.72 | 0.015118 | 50.31x | — | `$1,098.71` | `0.2787` (—) | `0.68071` |

*(Ghi chú: `✓` là `p < 0.05` có ý nghĩa thống kê qua 15 folds CV; `—` ở cột `ρ` là phương pháp không nằm trong bảng xuất Feature Importance.)*

---

## Phần 4. Vì Sao `SMOTE-Tomek` Là Phương Pháp Tốt Nhất?

### 4.1. Biểu đồ đánh đổi `Precision vs Recall` & Chi phí tài chính

| Đường biên Pareto (`Precision vs Recall`) | Chi phí tài chính theo `Amount ($)` |
| :---: | :---: |
| ![Đường biên đánh đổi Precision vs Recall](streamlit_figures/02_chart_pareto.png) | ![So sánh chi phí tài chính theo Amount](streamlit_figures/03b_financial_cost.png) |

Nhìn vào hai biểu đồ trên là hiểu ngay câu chuyện:
* Trên biểu đồ **Pareto**, **`SMOTE-Tomek`** nằm ngay **góc trên bên phải** — không bị rơi xuống đáy `Precision` như `RUS` (`0.5963`) hay `Balanced RF` (`0.2934`), cũng không tụt về bên trái `Recall` như `Baseline` (`0.7048`) hay `Class-Weighted` (`0.7048`).
* Trên biểu đồ **Chi phí tài chính**, **`SMOTE-Tomek`** đứng **ngắn nhất (rẻ nhất)**: chỉ **`$369.38`** — giảm **`73%`** thiệt hại so với `Baseline ($1,369.17)` và thu hồi được **`$3,034.16 / $3,366.87` (`90.12%`)** tổng số tiền gian lận.

### 4.2. So kè trực tiếp 4 trụ cột chứng minh chiến thắng

1. **Đứng #1 tổng hợp (`0.86677`) — toàn diện, không "lệch tủ":**
   * Luôn nằm trong top đầu cả `Recall (0.8857)`, `F1 (0.8900)`, `PR-AUC (0.8444)`, `Precision (0.8944)` lẫn `Chi phí ($369.38)`.
2. **Kiểm định thống kê thuyết phục (`Wilcoxon`, `15` folds CV):**
   * **`PR-AUC`:** thắng Baseline **`11/15` fold**, hòa `4`, thua `0` (**`p = 0.0015 < 0.05`**).
   * **`Recall`:** thắng **`10/15` fold**, hòa `5`, thua `0` (**`p = 0.0048 < 0.05`**).
   * **`F1-Score`:** thắng **`10/15` fold**, hòa `4`, thua `1` (**`p = 0.0076 < 0.05`**).
3. **Giữ nguyên cấu trúc đặc trưng tốt nhất (`Feature Importance`):**
   * Đạt tương quan hạng **`Spearman ρ = 0.8585`** so với Baseline (cao hơn `Borderline-SMOTE = 0.8265`, `ADASYN = 0.8216` và vượt xa `RUS = 0.7775`).
4. **Hiệu chuẩn xác suất ổn định cho triển khai thực tế:**
   * `Brier Score = 0.000480` (sai số xác suất cực thấp) và `Prior Shift = 1.99x` — dễ chọn ngưỡng tối ưu **`0.43`** qua `Nested CV` để đưa lên app demo Live & Batch.

![So sánh độ ổn định đặc trưng Spearman rho và Heatmap Feature Importance](streamlit_figures/03c_feature_importance.png)

---

## Phần 5. Bộ 6 Câu Hỏi "Xoáy" Của Hội Đồng & Cách Trả Lời Ghi Điểm

### Câu 1: *"Tại sao `ADASYN` có `PR-AUC = 0.8453` cao hơn `SMOTE-Tomek (0.8444)`, sao không chọn `ADASYN`?"*
> **Trả lời:** Chênh lệch `PR-AUC` chỉ là **`0.0009`**, trong khi `SMOTE-Tomek` **bắt nhiều gian lận hơn** (`Recall = 0.8857` vs `0.8571`, tức cứu thêm ca gian lận), đạt **`F1` cao hơn** (`0.8900` vs `0.8825`), **chi phí thấp hơn** (`$369.38` vs `$371.05`), **giữ thứ hạng đặc trưng tốt hơn** (`ρ = 0.8585` vs `0.8216`), và điểm tổng hợp cao hơn (`0.86677` vs `0.86136`). Ngoài ra `ADASYN` nhạy nhiễu hơn hẳn khi kéo tỷ lệ lên `1.0`.

### Câu 2: *"Tại sao `Borderline-SMOTE` có `F1 = 0.8944` và `Precision = 0.9472` cao hơn, mà vẫn chọn `SMOTE-Tomek`?"*
> **Trả lời:** Trong phát hiện gian lận, `Borderline-SMOTE` đánh đổi quá nhiều `Recall` (`0.8476`, bỏ sót `5` ca so với `4` ca) nên thiệt hại tài chính cao hơn (`$413.05` vs `$369.38`). Quan trọng hơn, **`PR-AUC` của `Borderline-SMOTE` chỉ là `0.8235`** và kiểm định **`Wilcoxon p = 0.1167 > 0.05`** (chưa chứng minh được cải thiện rõ ràng trên toàn đường cong Precision–Recall so với Baseline), trong khi `SMOTE-Tomek` đạt `p = 0.0015`.

### Câu 3: *"`SMOTE-Tomek` với `SMOTE` gần như bằng nhau (`0.86677` vs `0.86617`), vậy bước `TomekLinks` có thực sự tác dụng không?"*
> **Trả lời (điểm cộng trung thực khoa học!):** Em xin ghi nhận rất thẳng thắn rằng trên bộ trích `20,000` mẫu này, mỗi Train fold chỉ có `28` ca Fraud gốc nên số cặp `Tomek Links` phát sinh rất ít (bằng `0` ở repeat đầu tiên). Tuy nhiên, trung bình qua `15` folds, `SMOTE-Tomek` vẫn nhỉnh nhẹ hơn `SMOTE` ở `PR-AUC` (`0.8444` vs `0.8432`), `ROC-AUC` (`0.9663` vs `0.9660`), `Brier` (`0.000480` vs `0.000482`) và `Shift` (`1.99x` vs `2.00x`). Hơn nữa, giữ bước `TomekLinks` giúp pipeline an toàn và sạch biên hơn khi mở rộng lên tập dữ liệu gốc `284,807` giao dịch có nhiều ca giáp ranh hơn.

### Câu 4: *"Sao `Balanced Random Forest` bắt được `32/35` ca (`Recall = 0.9048` cao nhất) mà lại xếp hạng 10?"*
> **Trả lời:** Vì ở ngưỡng mặc định `0.50`, việc undersample `1:1` bên trong mỗi cây đẩy xác suất trung bình phồng lên **`50.31` lần**, tạo ra **`77` báo động giả** (`Precision = 0.2934`, `F1 = 0.4427`, phí xác minh vọt lên `$766.67`). Ngay cả khi nâng ngưỡng tối ưu bằng `Nested CV` lên **`0.72`**, `F1*` cũng chỉ đạt `0.8255` — vẫn thấp hơn rõ so với `SMOTE-Tomek` (`0.8737`).

### Câu 5: *"Tại sao không dùng `Accuracy` hay `ROC-AUC` (khi `RUS` đạt `ROC-AUC = 0.9790` cao nhất)?"*
> **Trả lời:** Do dữ liệu lệch `1 : 570`, `Accuracy` đạt `99.825%` ngay cả khi không bắt được ca nào. Tương tự, `ROC-AUC` tính `FPR = FP / (FP + TN)` nên dù `RUS` báo nhầm **`21` ca** (gấp `5` lần `SMOTE-Tomek`), mẫu số `19,965` quá lớn vẫn khiến `FPR` trông nhỏ xíu (`0.1%`) và `ROC-AUC` vẫn cao `0.9790`. Ngược lại, **`PR-AUC`** bỏ qua `TN` nên phơi bày thẳng việc `Precision` của `RUS` sụp xuống **`0.5963`**.

### Câu 6: *"Tại sao `SMOTE-Tomek` vẫn bỏ sót `4/35` ca gian lận (`FN`)? Có cách nào bắt hết `35/35` không?"*
> **Trả lời:** Khi phân tích khoảng cách ở mục `FN Error Analysis`, cả `4` ca này đều là **`Hard Overlap`** (bị **`8–9/9` phương pháp cùng bỏ sót**) vì đặc trưng `V14, V12, V17, V10` của chúng nằm lẫn sâu trong cụm giao dịch bình thường (gần mẫu `Normal` hơn cả mẫu `Fraud`). Nếu cố hạ ngưỡng để bắt `100%`, số lượng báo động giả `FP` sẽ bùng nổ và làm hỏng trải nghiệm khách hàng lẫn chi phí vận hành.

![Phân tích 4 ca Hard Overlap nằm lẫn sâu vào cụm giao dịch hợp lệ](streamlit_figures/03d_fn_error_analysis.png)

---

## Phần 6. Cheat-Sheet 30 Giây (Thuộc Lòng Trước Khi Bước Vào Phòng Bảo Vệ)

* **Đề tài:** So sánh **10 phương pháp** xử lý mất cân bằng (`1 : 570`, `20,000` mẫu, `35` Fraud), cố định **Random Forest**, chống rò rỉ dữ liệu bằng **`In-Fold ImbPipeline`** trên **`5×3 Stratified CV` (`15` folds)**.
* **Tỷ lệ tốt nhất:** **`0.10 (~1 : 10)`** — không ép `1 : 1` vì chỉ có `28` ca Fraud gốc mỗi fold.
* **Quán quân:** **`SMOTE-Tomek (0.10)`** (`Score = 0.86677`, ngưỡng tối ưu Nested CV = **`0.43`**).
* **4 con số vàng:**
  * `Recall = 0.8857` (bắt **`31/35`** ca, `+18.1%` vs Baseline)
  * `F1-Score = 0.8900` (`Precision = 0.8944`, chỉ `4` báo nhầm)
  * `PR-AUC = 0.8444` (Wilcoxon thắng `11/15` fold, **`p = 0.0015 < 0.05`**)
  * Chi phí tài chính thấp nhất: **`$369.38`** (tiết kiệm **`73%`** so với Baseline `$1,369.17`).
* **Điểm cộng sâu sắc:** Bảo toàn cấu trúc đặc trưng (**`Spearman ρ = 0.8585`** vs `RUS = 0.7775`), lệch xác suất nhẹ (**`1.99x`** vs `Balanced RF = 50.31x`), và thẳng thắn nhìn nhận `SMOTE-Tomek` rất sát `SMOTE` vì chỉ có `28` ca Fraud/fold.
