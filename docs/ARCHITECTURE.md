# Kiến trúc ReguLens VN

## Nguyên tắc phân lớp

| Lớp | Vị trí | Trách nhiệm | Không nên làm |
|---|---|---|---|
| Presentation | `app.py` | Nhận input, hiển thị kết quả, điều phối workflow | Đặt thuật toán retrieval hoặc parsing lớn |
| Domain | `src/` | Corpus, retrieval, analysis, schema và provider | Phụ thuộc trực tiếp vào UI |
| Data pipeline | `scripts/` | OCR, extract, review, validate, rebuild | Ghi đè corpus không có kiểm tra |
| Evidence | `data/` | Lưu nguồn, candidate, corpus và metadata | Coi draft/survey là evidence đã duyệt |
| Evaluation | `eval/`, `data/eval/`, `tests/` | Đo retrieval, kiểm thử contract và regression | Trộn output benchmark vào source |
| Documentation | `docs/`, `report/` | Thiết kế, hướng dẫn vận hành và báo cáo | Lưu secret hoặc dữ liệu runtime |

## Luồng xử lý request

1. `app.py` nhận câu hỏi/chính sách.
2. `src/legal_corpus.py` nạp và lọc evidence hợp lệ.
3. `src/retrieval.py` chạy BM25, dense hoặc hybrid RRF.
4. Context được mở rộng theo quan hệ parent/neighbor nếu bật cấu hình.
5. `src/analysis.py` gọi provider tùy chọn và kiểm tra schema/citation.
6. UI hiển thị nhận định cùng evidence để người dùng tự kiểm tra.

## Trạng thái dữ liệu

`survey` và `review` là vùng nghiên cứu. Chúng không được dùng làm evidence mặc định. `data/legal_corpus.jsonl` là đầu vào chính của ứng dụng và phải có provenance, trạng thái review và trạng thái hiệu lực. Các file dưới `data/index/`, `data/runs/` và output benchmark là artifact có thể tạo lại.

## Quy ước mở rộng

- Thêm provider mới: tạo adapter trong `src/providers/`, không gọi SDK trực tiếp từ UI.
- Thêm pipeline dữ liệu: tạo CLI trong `scripts/`, có `--help`, log và đường dẫn output rõ ràng.
- Thêm schema: cập nhật validation và test contract tương ứng.
- Thay đổi corpus: ghi snapshot/ngày kiểm tra và chạy toàn bộ validation + tests.
