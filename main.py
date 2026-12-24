import argparse
import sys
import logging

# Fix Windows console UTF-8 encoding for Vietnamese
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.config import (
    RAW_DATA_FILE,
    DATASET_SAMPLE_SIZE,
    BENCHMARK_RESAMPLERS,
    DEFAULT_CLASSIFIER,
    DEFAULT_SAMPLING_STRATEGY,
    CV_N_SPLITS,
    CV_N_REPEATS,
    TARGET_COL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def print_table(df, columns, headers=None, floatfmt=None):
    """Print dataframe cleanly in terminal without wide line-wrapping."""
    avail = [c for c in columns if c in df.columns]
    tbl = df[avail].copy().fillna("N/A")
    if headers:
        tbl = tbl.rename(columns={c: headers.get(c, c) for c in avail})
    try:
        from tabulate import tabulate
        print(
            tabulate(
                tbl,
                headers="keys",
                tablefmt="simple",
                showindex=False,
                floatfmt=floatfmt if floatfmt is not None else ".4f",
            )
        )
    except ImportError:
        print(tbl.to_string(index=False))


def _parse_sampling_strategy(value: str):
    """Parse sampling_strategy CLI string ('auto', '1.0', '0.1', etc.)."""
    val = value.strip().lower()
    if val == "auto":
        return "auto"
    parsed = float(val)
    if not (0.0 < parsed <= 1.0):
        raise argparse.ArgumentTypeError("sampling-strategy phải nằm trong (0.0, 1.0] hoặc 'auto'.")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Nghiên cứu xử lý mất cân bằng dữ liệu (Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek) "
            "trên 20,000 mẫu Credit Card Fraud với mô hình cố định."
        )
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Chạy so sánh Baseline, RUS, SMOTE, ADASYN, SMOTE-Tomek (+ Class-Weighted) với mô hình cố định.",
    )
    parser.add_argument(
        "--ratio-study",
        action="store_true",
        help="Khảo sát độ nhạy tỷ lệ sampling_strategy (0.05, 0.1, 0.25, 0.5, 1.0) bằng Stratified CV.",
    )
    parser.add_argument(
        "--k-study",
        action="store_true",
        help="Khảo sát tham số k_neighbors (3, 5, 7) cho SMOTE, Borderline-SMOTE và ADASYN.",
    )
    parser.add_argument(
        "--cv-repeats",
        type=int,
        default=CV_N_REPEATS,
        help=f"Số lần lặp RepeatedStratifiedKFold (mặc định: {CV_N_REPEATS}; đặt 1 để chạy 5-Fold đơn).",
    )
    parser.add_argument(
        "--eval-mode",
        type=str,
        choices=["cv", "holdout"],
        default="cv",
        help="Chế độ đánh giá: 'cv' (Stratified 5-Fold CV, mặc định) hoặc 'holdout' (chia 80/20).",
    )
    parser.add_argument(
        "--sampling-strategy",
        type=_parse_sampling_strategy,
        default=DEFAULT_SAMPLING_STRATEGY,
        help=f"Tỷ lệ Minority/Majority khi resample (mặc định: {DEFAULT_SAMPLING_STRATEGY}; hoặc 'auto' cho 1:1).",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Chạy kiểm thử nhanh (Baseline vs SMOTE trên Random Forest) để kiểm tra pipeline.",
    )
    parser.add_argument(
        "--example",
        action="store_true",
        help="Chạy ví dụ minh họa xử lý mất cân bằng dữ liệu bằng Imbalanced-learn.",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        choices=["random_forest"],
        default=DEFAULT_CLASSIFIER,
        help=f"Mô hình phân loại cố định (mặc định: {DEFAULT_CLASSIFIER}).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=DATASET_SAMPLE_SIZE,
        help=f"Số lượng mẫu lấy từ dataset (mặc định: {DATASET_SAMPLE_SIZE}).",
    )
    parser.add_argument(
        "--generate-mock",
        action="store_true",
        help="Tạo bộ dữ liệu mô phỏng chuẩn schema (chỉ dùng khi không có mạng).",
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Tải bộ dữ liệu thực tế mlg-ulb/creditcardfraud và trích xuất 20,000 mẫu phân tầng.",
    )
    parser.add_argument(
        "--list-components",
        action="store_true",
        help="Liệt kê danh sách các thuật toán Resampling và Classifiers được hỗ trợ.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(RAW_DATA_FILE),
        help=f"Đường dẫn đến file CSV dataset (mặc định: {RAW_DATA_FILE}).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_components:
        from src.models import list_available_components
        components = list_available_components()
        print("\n=== THÀNH PHẦN HỆ THỐNG ĐÃ ĐĂNG KÝ ===")
        print("Resamplers :", ", ".join(sorted(components["resamplers"])))
        print("Classifiers:", ", ".join(sorted(components["classifiers"])))
        return

    if args.download_data:
        from src.data_loader import download_kaggle_dataset
        print(f"\n[INFO] Đang tải dữ liệu thực tế Credit Card Fraud (lấy {args.n_samples:,} mẫu phân tầng)...")
        download_kaggle_dataset(n_samples=args.n_samples, overwrite=True)
        print("[SUCCESS] Hoàn thành tải và trích xuất dữ liệu.")
        return

    if args.generate_mock:
        from src.data_loader import generate_mock_dataset
        print(f"\n[INFO] Đang tạo bộ dữ liệu giả lập ({args.n_samples:,} mẫu)...")
        generate_mock_dataset(n_samples=args.n_samples)
        print("[SUCCESS] Đã tạo thành công mock dataset tại data/raw/creditcard.csv.")
        return

    if args.example:
        from examples.imbalance_handling_example import run_imbalance_example
        run_imbalance_example()
        return

    if not args.run_all and not args.quick_test and not args.ratio_study and not args.k_study:
        print("\nVui lòng chọn một tùy chọn thực thi. Xem hướng dẫn bằng cách chạy:")
        print("  python main.py --help")
        print("Ví dụ:")
        print("  python main.py --run-all                         # Repeated Stratified 5x3 CV + Nested Threshold + Cost & FN Analysis")
        print("  python main.py --run-all --sampling-strategy 1.0 # So sánh ép cân bằng 1:1")
        print("  python main.py --ratio-study                     # Khảo sát tỷ lệ 0.05 -> 1.0")
        print("  python main.py --k-study                         # Khảo sát k_neighbors = 3, 5, 7")
        print("  python main.py --example                         # Chạy ví dụ Imbalanced-learn")
        return

    from src.data_loader import load_raw_data
    from src.preprocessor import prepare_train_test_split
    from src.evaluate import run_benchmark, run_sampling_ratio_study, run_k_neighbors_study

    # Step 1: Load Data (20,000 samples)
    print("\n" + "=" * 75)
    print(f" BƯỚC 1: NẠP {args.n_samples:,} MẪU DỮ LIỆU CREDIT CARD FRAUD")
    print("=" * 75)
    df = load_raw_data(file_path=args.data_path, n_samples=args.n_samples, auto_generate_mock=True)
    X_full = df.drop(columns=[TARGET_COL])
    y_full = df[TARGET_COL].astype(int)

    if args.ratio_study:
        print("\n" + "=" * 75)
        print(f" KHẢO SÁT ĐỘ NHẠY TỶ LỆ RESAMPLING (STRATIFIED {CV_N_SPLITS}-FOLD CV | {args.classifier.upper()})")
        print("=" * 75)
        ratio_df = run_sampling_ratio_study(X_full=X_full, y_full=y_full, classifier_name=args.classifier)
        print_table(
            ratio_df,
            ["resampler_display", "ratio_label", "train_normal_after", "train_fraud_after", "recall", "f1_score", "pr_auc", "precision"],
        )
        print("\n[DONE] Đã lưu kết quả khảo sát tại: results/metrics/sampling_ratio_study.csv")
        print("[DONE] Biểu đồ độ nhạy tỷ lệ tại : results/figures/sampling_ratio_sensitivity.png")

    if args.k_study:
        print("\n" + "=" * 75)
        print(f" KHẢO SÁT THAM SỐ k_neighbors = 3, 5, 7 (STRATIFIED {CV_N_SPLITS}-FOLD CV | {args.classifier.upper()})")
        print("=" * 75)
        k_df = run_k_neighbors_study(
            X_full=X_full,
            y_full=y_full,
            classifier_name=args.classifier,
            sampling_strategy=args.sampling_strategy if args.sampling_strategy != "auto" else 0.1,
        )
        print_table(
            k_df,
            ["resampler_display", "k_neighbors", "recall", "f1_score", "pr_auc", "precision"],
        )
        print("\n[DONE] Đã lưu kết quả k_neighbors tại: results/metrics/k_neighbors_study.csv")
        print("[DONE] Biểu đồ k_neighbors tại     : results/figures/k_neighbors_sensitivity.png")

    if not args.run_all and not args.quick_test:
        return

    classifiers = [args.classifier]
    if args.quick_test:
        logger.info(f"Chế độ chạy nhanh (--quick-test): Baseline vs SMOTE với {args.classifier}.")
        resamplers = ["none", "smote"]
        include_cw = False
        include_tm = False
    else:
        logger.info(
            f"Chế độ chạy chuẩn (--run-all, mode={args.eval_mode}, repeats={args.cv_repeats}, ratio={args.sampling_strategy}): "
            f"So sánh các phương pháp Imbalanced-learn với {args.classifier}."
        )
        resamplers = BENCHMARK_RESAMPLERS
        include_cw = True
        include_tm = True

    # Step 2: Preprocess & Split (for holdout evaluation & inference artifact export)
    print("\n" + "=" * 75)
    print(f" BƯỚC 2: CHUẨN BỊ TIỀN XỬ LÝ ROBUSTSCALER (CHỐNG RÒ RỈ · MODE: {args.eval_mode.upper()})")
    print("=" * 75)
    X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_split(df)
    preprocessor.save()

    # Step 3: Run Benchmark
    print("\n" + "=" * 75)
    print(f" BƯỚC 3: THỰC NGHIỆM IMBALANCED-LEARN (CỐ ĐỊNH: {args.classifier.upper()} | RATIO: {args.sampling_strategy})")
    print("=" * 75)
    results_df, _, best_model_name = run_benchmark(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_full=X_full,
        y_full=y_full,
        resamplers=resamplers,
        classifiers=classifiers,
        eval_mode=args.eval_mode,
        n_repeats=args.cv_repeats,
        sampling_strategy=args.sampling_strategy,
        include_class_weighted=include_cw,
        include_threshold_moving=include_tm,
    )

    # Step 4: Display Results
    eval_desc = (
        f"REPEATED STRATIFIED {CV_N_SPLITS}x{args.cv_repeats}-FOLD CV"
        if args.eval_mode == "cv"
        else "HOLD-OUT TEST 20% (7 FRAUDS)"
    )
    print("\n" + "=" * 105)
    print(f" BẢNG KẾT QUẢ XỬ LÝ MẤT CÂN BẰNG (CỐ ĐỊNH: {args.classifier.upper()} | {eval_desc})")
    print("=" * 105)
    perf_cols = [
        "resampler_display",
        "sampling_strategy",
        "recall",
        "f1_score",
        "pr_auc",
        "precision",
        "nested_opt_threshold_mean",
        "nested_opt_f1_score",
    ]
    perf_headers = {
        "resampler_display": "Phương pháp",
        "sampling_strategy": "Tỷ lệ",
        "recall": "Recall",
        "f1_score": "F1",
        "pr_auc": "PR-AUC",
        "precision": "Prec",
        "nested_opt_threshold_mean": "Th*",
        "nested_opt_f1_score": "F1*",
    }
    print_table(
        results_df,
        perf_cols,
        headers=perf_headers,
        floatfmt=("", "", ".4f", ".4f", ".4f", ".4f", ".2f", ".4f"),
    )

    cost_cols = [
        "resampler_display",
        "brier_score",
        "mean_pred_prob",
        "prior_shift_ratio",
        "fraud_amount_caught",
        "total_financial_cost",
    ]
    cost_headers = {
        "resampler_display": "Phương pháp",
        "brier_score": "Brier",
        "mean_pred_prob": "Mean P",
        "prior_shift_ratio": "Shift (x)",
        "fraud_amount_caught": "Thu hồi ($)",
        "total_financial_cost": "Chi phí ($)",
    }
    print("\n--- Hiệu chuẩn xác suất & Chi phí tài chính ---")
    print_table(
        results_df,
        cost_cols,
        headers=cost_headers,
        floatfmt=("", ".6f", ".6f", ".2f", ",.2f", ",.2f"),
    )

    print(f"\n[BEST PIPELINE] Phương pháp đạt hiệu quả tốt nhất: {best_model_name}")
    print("Báo cáo và biểu đồ đã được lưu trữ tại:")
    print(" - Bảng chỉ số            : results/metrics/comparison_metrics.csv")
    print(" - Kiểm định thống kê     : results/metrics/statistical_significance.csv")
    print(" - Độ quan trọng đặc trưng: results/metrics/feature_importance_comparison.csv")
    print(" - Độ nhạy ngưỡng         : results/metrics/threshold_sensitivity.csv")
    print(" - Phân tích lỗi 35 ca FN : results/metrics/fn_error_analysis.csv")
    print(" - Biểu đồ 3 chỉ số       : results/figures/benchmark_comparison.png")
    print(" - Đường cong PR-AUC      : results/figures/pr_curves_comparison.png")
    print(" - Feature Importance     : results/figures/feature_importance_comparison.png")
    print(" - Calibration & Prior    : results/figures/calibration_prior_shift.png")
    print(" - Chi phí tài chính ($)  : results/figures/cost_sensitive_comparison.png")
    print(" - Phân tích FN (PNG)     : results/figures/fn_error_analysis.png")
    print(" - Pipeline tốt nhất      : results/models/best_model.joblib")
    print(" - Metadata mô hình       : results/models/model_metadata.json")
    print("=" * 105)


if __name__ == "__main__":
    main()
