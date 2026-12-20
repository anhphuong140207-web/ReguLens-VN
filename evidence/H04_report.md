# Evidence Report — `H04` (`HOLDOUT`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Vi phạm` → `Vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `openai/gpt-oss-20b`
- **Latency (ms):** Retrieval=`29.77`, Generation=`1128.17`, E2E=`1157.94`
- **Token Usage:** prompt=`2093`, completion=`669`

## Input
```text
Điều 1. Công nhân kỹ thuật yêu cầu trình độ trung cấp nghề, thỏa thuận thử việc 40 ngày.

Điều 2. Mức lương thử việc là 80% mức lương công việc (12 triệu đồng/tháng).
```

## 1. Kết luận tuân thủ
Thử việc 40 ngày vượt quá giới hạn 30 ngày và lương thử việc 80% thấp hơn 85% quy định.

### Yêu cầu 1 (`Vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 25` (`Vi phạm`): Thử việc 40 ngày > 30 ngày quy định.
- `Điều 26` (`Vi phạm`): Lương thử việc 80% < 85% quy định.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 — Điều 25 Khoản 3 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 30 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật trung cấp, công nhân kỹ thuật, nhân viên nghiệp vụ;
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 — Điều 26 Khoản 1 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Rủi ro bị phạt hành chính theo Điều 16 ND283_2026_PHU_LUC_448_D16.; Rủi ro mất uy tín và bị kiện khi vi phạm quy định thử việc.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Điều chỉnh thời gian thử việc xuống 30 ngày.; Tăng lương thử việc lên ít nhất 85% mức lương công việc.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D25` (score=1.1095), `BLLD_VBHN_2026_D26` (score=0.8604), `ND283_2026_PHU_LUC_448_D16` (score=0.8118), `BLLD_VBHN_2026_D27` (score=0.5279), `BLLD_VBHN_2026_D24` (score=0.4987)

