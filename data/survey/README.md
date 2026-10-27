# Survey data

Thư mục này lưu bộ survey danh mục luật, bộ luật, văn bản hợp nhất và nghị định liên quan đến pháp luật lao động.

## Thành phần

- `survey_labor_laws.pdf`: bản PDF survey gốc.
- `survey_catalog_utf8.txt`: bản văn bản UTF-8 đã sửa lỗi mã hóa để tra cứu.
- `survey_draft_corpus.jsonl`: 51 chunk draft được tạo từ toàn bộ catalog, chỉ bật khi `REGULENS_INCLUDE_SURVEY_DRAFTS=true`.
- `google_sheet_missing_registry.json`: 10 metadata nguồn còn thiếu được nhập read-only từ Google Sheet registry; chưa phải evidence approved.

## Trạng thái dữ liệu

Đây là **survey/reference data**, không phải evidence đã approved. Nội dung chỉ được đưa vào `data/legal_corpus.jsonl` sau khi đối chiếu văn bản chính thức, xác định điều/khoản, snapshot/version và được reviewer phê duyệt.

## Quy trình bổ sung vào corpus

```text
survey catalog
→ xác định văn bản/nguồn chính thức
→ trích article/clause có provenance
→ kiểm tra hiệu lực và phiên bản
→ review human
→ approval
→ legal_corpus.jsonl
```

Không dùng trực tiếp file survey này để kết luận pháp lý hoặc tự động đánh dấu record là `approved`.
