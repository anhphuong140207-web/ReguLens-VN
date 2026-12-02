# Trạng thái OCR dữ liệu survey

Ngày cập nhật: 2026-10-27

- PDF nguồn trong `data/survey/sources` đã được chuẩn hóa tên và loại bản trùng.
- `LUAT109_2025_TNCN_OCR_DRAFT.txt`: OCR hoàn tất 15/15 trang.
- `ND12_2022_XU_PHAT_LAO_DONG_OCR_DRAFT.txt`: OCR hoàn tất 83/83 trang.
- `ocr_draft_corpus_LUAT109_2025_TNCN.jsonl`: 15 chunk từ Luật Thuế TNCN 109/2025.
- `ocr_draft_corpus_ND12_2022_XU_PHAT_LAO_DONG.jsonl`: 83 chunk từ Nghị định 12/2022.
- Nghị định 12/2022 được gắn `validity_status=superseded`; chỉ dùng đối chiếu lịch sử.
- Các chunk OCR là draft/navigation evidence; không tự chuyển thành approved.

Khi `REGULENS_INCLUDE_SURVEY_DRAFTS=true`, app sẽ nạp cả survey draft và OCR draft. Cache corpus được fingerprint theo các file draft để dữ liệu mới được nhận diện sau khi app reload.
