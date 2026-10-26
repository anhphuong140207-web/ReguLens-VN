# ReguLens VN — kế hoạch triển khai v2

## Thay đổi so với đề án ban đầu

| Hạng mục | Đề án ban đầu | Kế hoạch v2 |
|---|---|---|
| Corpus | Demo Markdown và JSONL pháp lý cùng luồng | JSONL đã `approved` là nguồn evidence chính; Markdown demo chỉ dùng fallback/test |
| Khởi động | Luôn tải Sentence-Transformer | Lazy-load Dense; BM25 khởi động không cần tải model |
| Index | Tạo lại index trong bộ nhớ | Lưu artifact tại `data/index/`: BM25, embedding và manifest |
| Retrieval | BM25, Dense, Hybrid ngang nhau | BM25 là đường nhanh mặc định; Dense/Hybrid bật theo nhu cầu |
| Generation | Gọi LLM sau mỗi lần truy xuất | Retrieval-only mặc định; LLM là tùy chọn vì phụ thuộc quota/model-proxy |
| Auth | OpenAI key là đường chính | Kaggle `kaggle.json`/Model Proxy là provider ưu tiên; OpenAI là fallback cấu hình |
| An toàn pháp lý | Review có citation | Chỉ nạp record `approved` + `effective/partially_effective`, citation phải khớp evidence |

## Mục tiêu hiệu năng

- BM25 query: dưới 50 ms trên corpus cục bộ hiện tại.
- Không tải model Dense khi người dùng chọn BM25.
- Dense model chỉ khởi tạo một lần trong Streamlit process nhờ `st.cache_resource`.
- UI không gọi mạng khi generation tắt.
- Mọi lỗi LLM phải chuyển thành trạng thái có giải thích và vẫn giữ citation retrieval.

## Luồng v2

1. Xác thực credential Kaggle từ `kaggle.json` chuẩn của CLI.
2. Validate JSONL và lọc record theo trạng thái review/hiệu lực.
3. Nạp BM25 ngay; chỉ nạp Sentence-Transformer khi chọn Dense/Hybrid.
4. Truy xuất top-k, lọc theo chủ đề và mở rộng parent context.
5. Mặc định trả review retrieval-only có citation.
6. Nếu bật generation, thử provider Kaggle; khi provider lỗi, trả trạng thái lỗi có citation, không làm hỏng UI.
7. Ghi kết quả smoke/evaluation và manifest index để tái lập.

## Các mốc tiếp theo

1. Hoàn thiện provision model Kaggle và đo latency/cost generation thực tế.
2. Bổ sung article-level corpus cho nhóm thử việc, làm thêm, nghỉ phép.
3. Thêm cache theo `snapshot_id` và hash nội dung để chỉ rebuild index khi corpus đổi.
4. Đánh giá Recall@K/MRR trên bộ query đã gán nhãn trước khi mở rộng phạm vi pháp luật.
5. Thêm health check cho Kaggle Model Proxy và circuit breaker theo thời gian.
