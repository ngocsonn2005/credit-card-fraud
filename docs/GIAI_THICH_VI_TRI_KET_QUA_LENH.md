# Vị Trí Kết Quả Sau Khi Chạy Các Lệnh Quan Trọng

> **Mục đích tài liệu:** Giúp tra cứu nhanh **vì sao cần chạy từng lệnh** và **kết quả sau khi chạy nằm ở Terminal, Web hay thư mục nào** trên ổ đĩa (`e:\DoAnTotNghiep\credit-card-fraud`).

> **Lưu ý:** Luôn chạy Python qua `D:\anaconda3\python.exe` (không dùng `python` mặc định của hệ thống).

| Lệnh chạy | Mục đích chính | Hiện ở Terminal / Web | File được lưu & ghi đè trên ổ đĩa |
| :--- | :--- | :--- | :--- |
| **`D:\anaconda3\Scripts\streamlit.exe run app.py`** | Demo hệ thống tương tác & dự đoán thử giao dịch | Mở giao diện Web tương tác tại `http://localhost:8501` | Không tạo báo cáo mới; **đọc trực tiếp** các file có sẵn trong `results/` (và cache đọc nhanh dữ liệu vào `data/processed/`). |
| **`D:\anaconda3\python.exe main.py --run-all`** | Chạy benchmark chính 10 phương pháp & lưu model tốt nhất | In log tiến trình + bảng tổng kết 10 phương pháp | • **Số liệu (`results/metrics/`):** `comparison_metrics.csv`, `comparison_metrics.json`, `statistical_significance.csv`, `feature_importance_comparison.csv`, `threshold_sensitivity.csv`, `fn_error_analysis.csv`<br>• **Biểu đồ (`results/figures/`):** `benchmark_comparison.png`, `pr_curves_comparison.png`, `feature_importance_comparison.png`, `calibration_prior_shift.png`, `cost_sensitive_comparison.png`, `threshold_sensitivity.png`, `fn_error_analysis.png`, `cm_*.png`, `curves_*.png`<br>• **Model (`results/models/`):** `best_model.joblib`, `preprocessor.joblib`, `model_metadata.json` |
| **`D:\anaconda3\python.exe main.py --ratio-study`** | Tìm tỷ lệ resampling tối ưu (`0.05 → 1.0`) | In bảng 33 cấu hình theo tỷ lệ `0.05 → 1.0` | • `results/metrics/sampling_ratio_study.csv`<br>• `results/figures/sampling_ratio_sensitivity.png` |
| **`D:\anaconda3\python.exe main.py --k-study`** | Chọn tham số `k_neighbors` (`3, 5, 7`) ổn định | In bảng 9 cấu hình theo `k_neighbors = 3, 5, 7` | • `results/metrics/k_neighbors_study.csv`<br>• `results/figures/k_neighbors_sensitivity.png` |
| **`D:\anaconda3\python.exe -m src.diagnostics`** | Xuất 4 biểu đồ phân tích dữ liệu chống rò rỉ | Chỉ in 4 dòng đường dẫn ảnh vừa xuất | • `results/figures/correlation_matrix_comparison.png`<br>• `results/figures/feature_boxplots_top_pca.png`<br>• `results/figures/dimensionality_reduction_tsne_pca_svd.png`<br>• `results/figures/learning_curves_rf.png` |
| **`D:\anaconda3\python.exe main.py --example`** | Chạy ví dụ minh họa `imbalanced-learn` (`0.1` vs `1.0`) | In bảng so sánh 10 cấu hình (`0.1` vs `1.0`) ra Terminal | **Không lưu file** (chỉ xem ở Terminal). |
| **`D:\anaconda3\Scripts\pytest.exe -v`** | Kiểm thử tự động toàn bộ pipeline & chống rò rỉ | In kết quả `PASSED / FAILED` của 18 unit tests ra Terminal | **Không lưu báo cáo** (chỉ ghi cache nội bộ `.pytest_cache/`). |
| **`D:\anaconda3\python.exe main.py --download-data`** | Tải/trích xuất lại 20,000 mẫu dữ liệu phân tầng | In thông báo tải xong dữ liệu | • `data/raw/creditcard.csv` (`20,000` mẫu phân tầng). |
| **`D:\anaconda3\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/fraud_imbalance_study.ipynb`** | Chạy lại toàn bộ các cell phân tích trong Notebook | In log thực thi từng cell | Ghi lại toàn bộ bảng/ảnh kết quả **ngay bên trong file** `notebooks/fraud_imbalance_study.ipynb`. |

---

## Tóm tắt nhanh
1. **Chạy lại code (`main.py`, `src.diagnostics`):** Kết quả mới nhất luôn tự động ghi đè vào **`results/`** (`metrics/`, `figures/`, `models/`).
2. **Chỉ xem trên Terminal:** `main.py --example` và `pytest -v`.
3. **Các file giải thích trong `docs/` (`GIAI_THICH_*.md`):** Do người soạn tổng hợp thủ công từ kết quả đã chạy, **không tự động thay đổi** khi bạn chạy lại Python.
