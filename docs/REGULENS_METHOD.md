# ReguLens VN — Method triển khai và đánh giá

## 1. Mục đích

ReguLens là công cụ nghiên cứu kiểm tra mệnh đề chính sách lao động bằng evidence đã kiểm duyệt. Kết quả không thay thế tư vấn pháp lý và không tự xác nhận hiệu lực văn bản.

## 2. Pipeline thực tế

```text
Văn bản/query
  → NFC + casefold + tokenization Unicode
  → BM25 hoặc dense retrieval
  → Hybrid RRF (1 / (60 + rank)) nếu được chọn
  → deduplicate theo provision_id
  → Top-K raw_top_k
  → mở rộng parent/related context
  → evidence bundle
  → LLM provider tùy chọn
  → JSON/schema/citation validation
  → UI
```

`raw_top_k` được giữ riêng với `expanded_evidence_bundle` để phân biệt lỗi truy xuất và lỗi mở rộng context.

## 3. Retrieval

- BM25 dùng cùng một hàm chuẩn hóa cho corpus và query.
- NFC được áp dụng trước khi token hóa; không loại bỏ số điều, khoản, ngày hoặc thuật ngữ pháp lý.
- Dense vector được L2-normalize để dot product tương đương cosine similarity.
- Không âm thầm truncate query/chunk.
- Hybrid chỉ fusion thứ hạng, không cộng trực tiếp điểm BM25 với cosine.
- Deduplicate theo `provision_id` trước khi chốt Top-K.

## 4. Generation

LLM chỉ chạy sau khi retrieval tạo được evidence. Provider hiện hỗ trợ Kaggle Model Proxy và Groq theo cấu hình môi trường. Lỗi provider trả `generation_failed`, không biến thành `insufficient_evidence`, và evidence vẫn được hiển thị.

Các lỗi JSON được retry tối đa một lần với yêu cầu chỉ trả JSON hợp lệ. Citation chỉ hợp lệ khi ID nằm trong evidence bundle.

## 5. Benchmark hiện tại

Benchmark dùng 9 query pháp lý, trong đó 7 query có gold evidence và 2 query dùng để đo khả năng abstain. Kết quả gần nhất:

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Latency |
|---|---:|---:|---:|---:|---:|
| BM25 | 42.86% | 100% | 100% | 0.6905 | 1.29 ms |
| Dense | 71.43% | 100% | 100% | 0.8571 | 41.01 ms |
| Hybrid RRF | 57.14% | 100% | 100% | 0.7857 | 39.70 ms |

Trên tập hiện tại, Dense K=3 đạt độ chính xác tốt nhất; BM25 K=3 là lựa chọn nhanh nhất.

## 6. Chạy local

```powershell
pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8502
```

Mở trên cùng mạng LAN bằng `http://<machine-ip>:8502`. Muốn public Internet cần tunnel/deployment có kiểm soát; không đưa API key vào repository.

## 7. Tái lập kiểm thử

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe eval\benchmark_retrieval.py
```
