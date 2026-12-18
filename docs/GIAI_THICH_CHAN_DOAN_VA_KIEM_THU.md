# Giải Thích Kết Quả Chẩn Đoán & Kiểm Thử Hệ Thống

> **Mục đích khi chạy các lệnh:**
> * **`python -m src.diagnostics`:** Xuất 4 biểu đồ chẩn đoán trực quan (tương quan, boxplot, 2D t-SNE/PCA/SVD, Learning Curves) đảm bảo không rò rỉ dữ liệu từ tập Test.
> * **`pytest -v`:** Kiểm tra tự động toàn bộ pipeline, quy tắc chống rò rỉ và hợp đồng suy luận của model trước khi demo hoặc đóng gói.

Tài liệu tổng hợp kết quả chạy 2 lệnh kiểm chứng hình học dữ liệu và chất lượng phần mềm:
1. `D:\anaconda3\python.exe -m src.diagnostics` ([diagnostics.py](file:///e:/DoAnTotNghiep/credit-card-fraud/src/diagnostics.py))
2. `D:\anaconda3\Scripts\pytest.exe -v` ([tests/](file:///e:/DoAnTotNghiep/credit-card-fraud/tests))

---

## 1. Kết Quả 4 Biểu Đồ Chẩn Đoán Chống Rò Rỉ (`python -m src.diagnostics`)

Toàn bộ biểu đồ được dựng **duy nhất trên tập Train (`16,000` mẫu: `15,972` Normal, `28` Fraud)** hoặc trong từng fold Stratified CV, giữ sạch `4,000` mẫu Test (`3,993` Normal, `7` Fraud).

### 1.1. Ma trận tương quan trước & sau SMOTE
![So sánh ma trận tương quan trước và sau SMOTE trên tập Train](../results/figures/correlation_matrix_comparison.png)

* **Trái (`n = 16,000, Frauds = 28`):** Do chỉ có `0.175%` mẫu dương, tín hiệu tương quan với biến mục tiêu `Class` bị pha loãng mạnh.
* **Phải (`SMOTE n = 17,569, Frauds = 1,597, ratio = 0.1`):** Khi mật độ Fraud tăng lên 10%, các biến phân tách mạnh hiện rõ tương quan **âm** (`V14 = -0.78`, `V12 = -0.75`, `V17 = -0.72`) và **dương** (`V4 = +0.66`, `V11 = +0.65`, `V2 = +0.51`).

### 1.2. Phân phối 6 đặc trưng PCA quan trọng nhất
![Boxplot 6 đặc trưng PCA phân tách lớp mạnh nhất](../results/figures/feature_boxplots_top_pca.png)

* Giao dịch gian lận (`Fraud 1`) dịch chuyển rất rõ khỏi miền trung tâm của `Normal (0)`: lệch sâu về **phía âm** ở `V17 (r = -0.382)`, `V12 (r = -0.289)`, `V14 (r = -0.287)`, `V10 (r = -0.268)` và lệch về **phía dương** ở `V11 (r = +0.161)`, `V4 (r = +0.154)`.

### 1.3. Trực quan hóa không gian 2D (`t-SNE`, `PCA`, `TruncatedSVD`)
![Giảm chiều 2D gắn với 12 ca gian lận khó](../results/figures/dimensionality_reduction_tsne_pca_svd.png)

* Thực hiện trên tập con `RUS (ratio = 0.1, n = 308)`: `280` Normal, `16` Fraud dễ nhận diện và `12` ca FN khó (dấu `X` cam).
* `PCA` giữ `70.3%` phương sai và `TruncatedSVD` giữ `70.2%`. Đa số ca Fraud tách cụm rõ, trong khi các ca `FN` (dấu `X` cam) nằm sát hoặc trộn lẫn vào đám mây điểm `Normal (0)` — trùng khớp với phân tích khoảng cách trong `fn_error_analysis.csv`.

### 1.4. Đường cong học tập chống rò rỉ (`Learning Curves`)
![Learning Curves PR-AUC trên Stratified 5-Fold CV](../results/figures/learning_curves_rf.png)

* Thực hiện resample **bên trong mỗi fold** theo kích thước dữ liệu gốc tăng dần (`~7,000 → 16,000` mẫu/fold):
  * `SMOTE-Tomek`: **Validation PR-AUC = `0.8539`** (cao nhất trong 4 đường cong)
  * `Random Undersampling`: `0.8489`
  * `Baseline (None)`: `0.8424`
  * `SMOTE`: `0.8402`
* Dải bóng mờ (`±1 std`) còn rộng do mỗi fold kiểm tra 20% chỉ chứa đúng `7` ca Fraud; chỉ cần thêm/bớt 1 ca bắt được là điểm fold thay đổi `~14%`.

---

## 2. Kết Quả Kiểm Thử Tự Động (`pytest -v`)

Toàn bộ **`18/18` test cases PASSED trong `14.43 giây`** (`0 failed`, thoát mã `0`):

| Nhóm kiểm thử | Số test | Kết quả | Nội dung đảm bảo |
| :--- | :---: | :---: | :--- |
| [test_inference_contract.py](file:///e:/DoAnTotNghiep/credit-card-fraud/tests/test_inference_contract.py) | **2** | **PASSED** | Kiểm tra vòng đời lưu/nạp `FraudDataPreprocessor` + classifier và xác thực artifact thực tế `best_model.joblib`, `preprocessor.joblib`, `model_metadata.json` (`expected_features` khớp 30 cột, xác suất dự đoán nằm trong `[0, 1]`). |
| [test_pipeline_and_leakage.py](file:///e:/DoAnTotNghiep/credit-card-fraud/tests/test_pipeline_and_leakage.py) | **16** | **PASSED** | • Chia dữ liệu phân tầng giữ nguyên tỷ lệ gian lận.<br>• **Zero Leakage:** `RobustScaler` fit độc lập trên Train, không rò thống kê Test.<br>• Tất cả **10 resampler** (`none, rus, smote, borderline_smote, adasyn, smote_tomek, smote_enn, balanced_rf, class_weight_balanced, nearmiss`) đều fit & predict hợp lệ.<br>• Đảm bảo bất biến số lượng mẫu sau resample, thống kê Wilcoxon + Feature Importance và tạo 4 biểu đồ diagnostics không rò rỉ. |

---

## 3. Liên Kết Hệ Sinh Thái Tài Liệu Kết Quả Trong `docs/`

* **Thực nghiệm chính (`--run-all`):** [GIAI_THICH_KET_QUA_THUC_NGHIEM_CHINH.md](GIAI_THICH_KET_QUA_THUC_NGHIEM_CHINH.md)
* **Khảo sát tỷ lệ, láng giềng `k` & Ví dụ (`--ratio-study`, `--k-study`, `--example`):** [GIAI_THICH_KHAO_SAT_THAM_SO_VA_VI_DU.md](GIAI_THICH_KHAO_SAT_THAM_SO_VA_VI_DU.md)
* **Notebook chi tiết từng Cell (`fraud_imbalance_study.ipynb`):** [GIAI_THICH_KET_QUA_NOTEBOOK.md](GIAI_THICH_KET_QUA_NOTEBOOK.md)
