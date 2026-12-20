# `evidence/` — 15+6 Compliance Verification Evidence Bundle (EN / VI)

## English
Stores reproducible verification artifacts produced by `scripts/run_15_test_benchmark.py` and `scripts/verify_streamlit_ui.py`:
- Per-test JSON & Markdown reports (`F01`–`F06`, `B01`–`B06`, `D01`–`D03`, `H01`–`H06`) recording exact input, actual routing, retrieved evidence scores, verified citations, and latencies.
- `benchmark_full_raw.json`: Full 5× run raw measurements (`Peak RSS = 195.3 MB`, `15/15` primary + `6/6` holdout PASS).
- `streamlit_apptest_verification.json` & `ui_verification_summary.png`: End-to-end Streamlit UI verification via `streamlit.testing.v1.AppTest`.

## Tiếng Việt
Lưu toàn bộ minh chứng thực nghiệm tái lập từ `scripts/run_15_test_benchmark.py` và `scripts/verify_streamlit_ui.py`:
- Báo cáo JSON & Markdown cho từng test (`F01`–`F06`, `B01`–`B06`, `D01`–`D03`, `H01`–`H06`) ghi rõ đầu vào, route thực tế, điểm bằng chứng, trích dẫn xác thực và độ trễ.
- `benchmark_full_raw.json`: Log thô 5 lần chạy/test (`Peak RSS = 195.3 MB`, `15/15` chính + `6/6` holdout PASS).
- `streamlit_apptest_verification.json` & `ui_verification_summary.png`: Minh chứng xác minh giao diện Streamlit qua `streamlit.testing.v1.AppTest`.
