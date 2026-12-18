# Giải Thích Kết Quả Khảo Sát Tham Số & Ví Dụ Minh Họa

> **Mục đích khi chạy các lệnh:**
> * **`--ratio-study`:** Tìm tỷ lệ tái lấy mẫu tối ưu (`0.05 → 1.0`), chứng minh không nên ép cân bằng cứng `1:1`.
> * **`--k-study`:** Chọn số láng giềng `k_neighbors` (`3, 5, 7`) ổn định nhất khi dữ liệu chỉ có ~28 ca gian lận mỗi fold.
> * **`--example`:** Chạy minh họa nhanh thư viện `imbalanced-learn`, đối chiếu trực tiếp tỷ lệ `0.1 (1:10)` và `1.0 (1:1)` trong terminal.

Tài liệu tổng hợp ngắn gọn kết quả 3 lệnh thực nghiệm tham số và minh họa `imbalanced-learn`:
1. `D:\anaconda3\python.exe main.py --ratio-study` (`results/metrics/sampling_ratio_study.csv`)
2. `D:\anaconda3\python.exe main.py --k-study` (`results/metrics/k_neighbors_study.csv`)
3. `D:\anaconda3\python.exe main.py --example` (`examples/imbalance_handling_example.py`)

---

## 1. Khảo Sát Độ Nhạy Tỷ Lệ `sampling_strategy` (`--ratio-study`)

Đánh giá **33 cấu hình** (3 cấu hình không đổi tỷ lệ + 6 resamplers × 5 mức `0.05, 0.10, 0.25, 0.50, 1.00`) trên **Stratified 5-Fold CV** với `RandomForestClassifier` cố định.

![Độ nhạy Recall, F1-Score và PR-AUC theo tỷ lệ resampling](../results/figures/sampling_ratio_sensitivity.png)

### 1.1. Nhóm đối chứng (không phụ thuộc `sampling_strategy`)

| Phương pháp | Tỷ lệ | Train C0 → C1 | Recall | F1-score | PR-AUC | Precision | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (None)** | N/A | 15,972 → 28 | 0.7429 | 0.8125 | 0.7848 | 0.8966 | 0.9562 |
| **Class-Weighted** | N/A | 15,972 → 28 | 0.7429 | 0.8254 | 0.8017 | 0.9286 | 0.9704 |
| **Balanced Random Forest** | 1:1/cây | 15,972 → 28 | 0.8857 | 0.4627 | 0.8132 | 0.3131 | 0.9749 |

### 1.2. Biến thiên theo 5 mức `sampling_strategy` (30 cấu hình còn lại)

| Tỷ lệ | Phương pháp | Train C0 → C1 | Recall | F1-score | PR-AUC | Precision |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.05 (~1:20)** | Random Undersampling | 560 → 28 | 0.8857 | 0.7750 | 0.8178 | 0.6889 |
| **0.05 (~1:20)** | SMOTE | 15,972 → 798 | 0.8857 | 0.8732 | 0.8148 | 0.8611 |
| **0.05 (~1:20)** | Borderline-SMOTE | 15,972 → 798 | 0.8571 | 0.8824 | 0.8170 | 0.9091 |
| **0.05 (~1:20)** | ADASYN | 15,972 → 800 | **0.8857** | **0.8986** | 0.8177 | 0.9118 |
| **0.05 (~1:20)** | SMOTE-Tomek | 15,972 → 798 | 0.8857 | 0.8732 | 0.8148 | 0.8611 |
| **0.05 (~1:20)** | SMOTE-ENN | 15,961 → 798 | 0.8857 | 0.8732 | **0.8287** | 0.8611 |
| **0.10 (~1:10)** | Random Undersampling | 280 → 28 | 0.8857 | 0.7126 | 0.8123 | 0.5962 |
| **0.10 (~1:10)** | SMOTE | 15,972 → 1,597 | **0.8857** | 0.8857 | 0.8101 | 0.8857 |
| **0.10 (~1:10)** | Borderline-SMOTE | 15,972 → 1,597 | 0.8571 | **0.8955** | 0.8053 | **0.9375** |
| **0.10 (~1:10)** | ADASYN | 15,972 → 1,598 | 0.8571 | 0.8824 | **0.8209** | 0.9091 |
| **0.10 (~1:10)** | SMOTE-Tomek | 15,972 → 1,597 | **0.8857** | 0.8857 | 0.8101 | 0.8857 |
| **0.10 (~1:10)** | SMOTE-ENN | 15,961 → 1,597 | **0.8857** | 0.8732 | 0.8184 | 0.8611 |
| **0.25 (~1:4)** | Random Undersampling | 112 → 28 | 0.8857 | 0.6200 | 0.8235 | 0.4769 |
| **0.25 (~1:4)** | SMOTE | 15,972 → 3,993 | 0.8857 | 0.8857 | 0.8073 | 0.8857 |
| **0.25 (~1:4)** | Borderline-SMOTE | 15,972 → 3,993 | 0.8286 | 0.8788 | 0.8111 | 0.9355 |
| **0.25 (~1:4)** | ADASYN | 15,972 → 3,995 | 0.8286 | 0.8657 | 0.8066 | 0.9062 |
| **0.25 (~1:4)** | SMOTE-Tomek | 15,972 → 3,993 | 0.8857 | 0.8857 | 0.8073 | 0.8857 |
| **0.25 (~1:4)** | SMOTE-ENN | 15,961 → 3,993 | **0.8857** | **0.8986** | 0.8162 | 0.9118 |
| **0.50 (~1:2)** | Random Undersampling | 56 → 28 | 0.8857 | 0.4106 | 0.8097 | 0.2672 |
| **0.50 (~1:2)** | SMOTE | 15,972 → 7,986 | 0.8286 | 0.8657 | 0.8022 | 0.9062 |
| **0.50 (~1:2)** | Borderline-SMOTE | 15,972 → 7,986 | 0.8000 | 0.8615 | **0.8413** | 0.9333 |
| **0.50 (~1:2)** | ADASYN | 15,972 → 7,986 | 0.7714 | 0.8308 | 0.7917 | 0.9000 |
| **0.50 (~1:2)** | SMOTE-Tomek | 15,972 → 7,986 | 0.8286 | 0.8657 | 0.8022 | 0.9062 |
| **0.50 (~1:2)** | SMOTE-ENN | 15,960 → 7,986 | 0.8571 | 0.8696 | 0.8275 | 0.8824 |
| **1.00 (1:1)** | Random Undersampling | 28 → 28 | **0.8857** | 0.2263 | 0.8008 | 0.1297 |
| **1.00 (1:1)** | SMOTE | 15,972 → 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 |
| **1.00 (1:1)** | Borderline-SMOTE | 15,972 → 15,972 | 0.7714 | 0.8438 | 0.8011 | 0.9310 |
| **1.00 (1:1)** | ADASYN | 15,972 → 15,974 | 0.7143 | 0.7937 | 0.7688 | 0.8929 |
| **1.00 (1:1)** | SMOTE-Tomek | 15,972 → 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 |
| **1.00 (1:1)** | SMOTE-ENN | 15,960 → 15,972 | 0.8286 | 0.8529 | 0.8167 | 0.8788 |

### Kết luận rút ra từ `--ratio-study`:
* **Vùng tối ưu là `0.05 – 0.10` (`~1:20` tới `~1:10`):** Các phương pháp Oversampling/Hybrid giữ `Recall = 0.8571 – 0.8857`, `F1 = 0.8732 – 0.8986` mà không làm bùng nổ mẫu tổng hợp.
* **Tác hại của việc ép `1:1 (auto)`:**
  * Với **Random Undersampling**: số mẫu hợp lệ giữ lại giảm từ `560 → 28` mẫu/fold, khiến `F1` tụt thẳng từ `0.7750 → 0.2263` (`Precision` rơi xuống `0.1297`).
  * Với **Oversampling**: phải nội suy từ `28` ca gốc lên gần `16,000` ca giả (~570×), gây méo phân phối; `SMOTE` tụt `Recall` từ `0.8857 → 0.8286`, còn `ADASYN` tụt xuống `0.7143` (thậm chí thua cả `Baseline 0.7429`).

---

## 2. Khảo Sát Tham Số Láng Giềng `k_neighbors = 3, 5, 7` (`--k-study`)

Chạy trên `sampling_strategy = 0.10` (Stratified 5-Fold CV, mỗi fold chỉ có `~28` mẫu Fraud thật).

![Ảnh hưởng tham số k_neighbors lên hiệu năng phân loại](../results/figures/k_neighbors_sensitivity.png)

| Phương pháp | `k_neighbors` | Recall | F1-score | PR-AUC | Precision | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMOTE** | 3 | 0.8857 | 0.8732 | 0.8026 | 0.8611 | 0.9620 |
| **SMOTE** | **5** | **0.8857** | **0.8857** | 0.8101 | **0.8857** | 0.9665 |
| **SMOTE** | 7 | 0.8857 | 0.8732 | **0.8119** | 0.8611 | **0.9771** |
| **Borderline-SMOTE** | 3 | 0.8571 | 0.8955 | 0.8035 | 0.9375 | 0.9560 |
| **Borderline-SMOTE** | **5** | 0.8571 | 0.8955 | 0.8053 | 0.9375 | 0.9699 |
| **Borderline-SMOTE** | 7 | 0.8571 | 0.8955 | **0.8258** | 0.9375 | **0.9701** |
| **ADASYN** | 3 | 0.8571 | 0.8696 | 0.8141 | 0.8824 | 0.9536 |
| **ADASYN** | **5** | 0.8571 | **0.8824** | **0.8209** | **0.9091** | **0.9676** |
| **ADASYN** | 7 | 0.8571 | 0.8571 | 0.8052 | 0.8571 | 0.9669 |

* **Nhận xét:** **`k_neighbors = 5`** là điểm cân bằng tốt nhất: với `SMOTE` và `ADASYN`, `k = 5` đều đạt `F1-score` và `Precision` cao nhất (tránh nội suy quá cục bộ như `k = 3`, cũng tránh kéo cầu nối sang các cụm Fraud xa như `k = 7` trên tập chỉ ~28 mẫu thiểu số).

---

## 3. Kết Quả Ví Dụ Minh Họa Imbalanced-learn (`main.py --example`)

Lệnh chạy script độc lập [imbalance_handling_example.py](file:///e:/DoAnTotNghiep/credit-card-fraud/examples/imbalance_handling_example.py) đối chiếu trực tiếp `0.1 (1:10)` và `1.0 (1:1)` trên `20,000` mẫu (`Class 0: 19,965`, `Class 1: 35`):

| Phương pháp | Tỷ lệ Resample | Train C0 (Sau) | Train C1 (Sau) | Recall | F1-score | PR-AUC | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (None) | N/A | 15,972 | 28 | 0.7429 | 0.8125 | 0.7848 | 0.8966 |
| RUS (`ratio=0.1`) | 0.1 (1:10) | 280 | 28 | 0.8857 | 0.7126 | 0.8123 | 0.5962 |
| **SMOTE (`ratio=0.1`)** | 0.1 (1:10) | 15,972 | 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 |
| Borderline-SMOTE (`0.1`) | 0.1 (1:10) | 15,972 | 1,597 | 0.8571 | **0.8955** | 0.8053 | **0.9375** |
| ADASYN (`ratio=0.1`) | 0.1 (1:10) | 15,972 | 1,596 | 0.8571 | 0.8824 | **0.8209** | 0.9091 |
| **SMOTE-Tomek all (`0.1`)** | 0.1 (1:10) | 15,972 | 1,597 | **0.8857** | **0.8857** | 0.8101 | 0.8857 |
| SMOTE-ENN (`0.1`) | 0.1 (1:10) | 15,959 | 1,596 | 0.8857 | 0.8732 | 0.8184 | 0.8611 |
| Balanced RF (Ensemble) | 1:1/tree | 15,972 | 28 | 0.8857 | 0.4627 | 0.8132 | 0.3131 |
| RUS (`ratio=1.0`) | 1.0 (1:1) | 28 | 28 | 0.8857 | 0.2263 | 0.8008 | 0.1297 |
| SMOTE (`ratio=1.0`) | 1.0 (1:1) | 15,972 | 15,972 | 0.8286 | 0.8657 | 0.8002 | 0.9062 |

* **Điểm rút gọn:** Ví dụ tái xác nhận nguyên lý cốt lõi của đồ án: **`0.1 (1:10)` vượt trội `1.0 (1:1)`** cả về khả năng bắt gian lận (`Recall`) lẫn kiểm soát cảnh báo giả (`Precision/F1`).
