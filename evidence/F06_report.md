# Evidence Report — `F06` (`FAST`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Out of scope` → `Out of scope`
- **Expected / Actual Route:** `early_abstain` → `early_abstain`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `none (early_abstain)` / `none (early_abstain)`
- **Latency (ms):** Retrieval=`0.0`, Generation=`0.0`, E2E=`0.05`
- **Token Usage:** prompt=`0`, completion=`0`

## Input
```text
Điều 1. Máy chủ lưu hồ sơ nhân sự được sao lưu mỗi đêm. Điều 2. Bản sao được kiểm tra checksum SHA-256. Hãy giải thích quy trình kỹ thuật sao lưu, không đánh giá pháp lý.
```

## 1. Kết luận tuân thủ
Out of scope — Yêu cầu nằm ngoài phạm vi rà soát tuân thủ pháp luật lao động Việt Nam (explicit_non_legal_request). Hệ thống từ chối sớm trước khi truy xuất và gọi LLM.

### Yêu cầu 1 (`Out of scope` | route=`early_abstain`)
- Lý do từ chối sớm: `explicit_non_legal_request` (không truy xuất, không gọi LLM).
