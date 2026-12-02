# ReguLens VN

ReguLens VN là ứng dụng RAG hỗ trợ tra cứu và rà soát chính sách lao động Việt Nam dựa trên bằng chứng. Hệ thống truy xuất các điều khoản đã được duyệt, mở rộng ngữ cảnh và có thể dùng LLM để tạo nhận định có trích dẫn.

> Đây là công cụ nghiên cứu/hỗ trợ tra cứu, không phải tư vấn pháp lý và không thay thế việc kiểm tra văn bản chính thức.

## 1. Chạy nhanh

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Mở `http://localhost:8501`.

Kiểm tra trước khi commit:

```powershell
python scripts/healthcheck.py --json
python scripts/validate_legal_json.py data/legal_corpus.jsonl
python -m pytest -q
```

## 2. Kiến trúc và vai trò thư mục

```text
ReguLens VN/
├── app.py                 # Giao diện Streamlit và điều phối request
├── src/                   # Mã nguồn nghiệp vụ có thể tái sử dụng
│   ├── providers/         # Adapter cho các nhà cung cấp LLM
│   └── sft/               # Pipeline fine-tuning tùy chọn
├── scripts/               # CLI cho ingest, OCR, review, validation và rebuild
├── data/                  # Corpus, nguồn, review bundle và tập đánh giá
│   ├── legal_corpus.jsonl # Evidence chính đã được duyệt
│   ├── legal_documents/   # Metadata theo văn bản pháp luật
│   ├── review/            # Candidate/quarantine/chờ người duyệt
│   ├── survey/            # Nguồn khảo sát, PDF và OCR draft
│   ├── corpus/            # Ví dụ corpus nhỏ phục vụ test/demo
│   └── eval/              # Query, annotation và benchmark
├── eval/                  # Chương trình chạy đánh giá retrieval
├── tests/                 # Unit, integration và end-to-end tests
├── configs/               # Cấu hình mặc định, không chứa secret
├── docs/                  # Thiết kế, hướng dẫn triển khai và tham chiếu
├── report/                # Source LaTeX và báo cáo nghiên cứu
└── tools/                 # Utility hỗ trợ một lần, không phải runtime core
```

Chi tiết trách nhiệm và quy ước nằm trong README của từng thư mục.

## 3. Luồng dữ liệu

```text
PDF/text nguồn
  → data/survey hoặc data/raw
  → OCR/extract
  → data/review (candidate)
  → kiểm tra nguồn, điều khoản và hiệu lực
  → data/legal_corpus.jsonl (approved evidence)
  → validation/index
  → retrieval
  → analysis có citation
  → app.py
```

Chỉ record có `review_state=approved` và `validity_status=effective` hoặc `partially_effective` mới được nạp mặc định làm evidence.

## 4. Cấu hình

Không commit `.env`, API key, token hoặc dữ liệu nhạy cảm. Bắt đầu từ `.env.example`.

Ví dụ dùng Groq:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your-key
GROQ_MODEL=openai/gpt-oss-20b
```

Khi không có LLM, retrieval-only vẫn có thể chạy để kiểm tra evidence.

## 5. Quy tắc đóng góp

- Logic nghiệp vụ đặt trong `src/`; CLI đặt trong `scripts/`; `app.py` chỉ giữ UI và orchestration.
- Candidate đặt trong `data/review/`; không đưa thẳng draft vào `data/legal_corpus.jsonl`.
- Không sửa tay file index hoặc output sinh tự động; hãy chạy script rebuild tương ứng.
- File tiếng Việt dùng UTF-8 và phải chỉ rõ encoding khi đọc/ghi.
- Tạo backup hoặc snapshot trước khi thay đổi corpus.
- Chạy healthcheck, validation và test trước khi push.

## 6. Tài liệu liên quan

- [Kiến trúc hệ thống](docs/ARCHITECTURE.md)
- [Tài liệu dữ liệu](data/README.md)
- [Tài liệu scripts](scripts/README.md)
- [Tài liệu mã nguồn](src/README.md)
- [Tài liệu kiểm thử](tests/README.md)
- [Tài liệu triển khai](docs/STREAMLIT_DEPLOY.md)
- [Báo cáo dự án](report/README.md)
