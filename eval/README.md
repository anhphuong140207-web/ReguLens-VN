# Evaluation

Chứa các chương trình chạy đánh giá retrieval và pipeline, tách khỏi test tự động.

- `run.py`: entry point đánh giá tổng quát.
- `run_legal.py`: đánh giá theo dữ liệu pháp luật.
- `benchmark_retrieval.py`: benchmark các chiến lược retrieval.

Input chuẩn nằm trong `data/eval/`; output sinh tự động nên đặt trong thư mục bị ignore, không commit nếu không có mục đích báo cáo.
