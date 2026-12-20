# Evidence Report — `F03` (`FAST`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Out of scope` → `Out of scope`
- **Expected / Actual Route:** `early_abstain` → `early_abstain`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `none (early_abstain)` / `none (early_abstain)`
- **Latency (ms):** Retrieval=`0.0`, Generation=`0.0`, E2E=`0.04`
- **Token Usage:** prompt=`0`, completion=`0`

## Input
```text
Viết chương trình Python tính tiền lương thử việc từ số giờ và đơn giá do người dùng nhập.
```

## 1. Kết luận tuân thủ
Out of scope — Yêu cầu nằm ngoài phạm vi rà soát tuân thủ pháp luật lao động Việt Nam (programming_or_it_task). Hệ thống từ chối sớm trước khi truy xuất và gọi LLM.

### Yêu cầu 1 (`Out of scope` | route=`early_abstain`)
- Lý do từ chối sớm: `programming_or_it_task` (không truy xuất, không gọi LLM).
