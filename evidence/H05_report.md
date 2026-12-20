# Evidence Report — `H05` (`HOLDOUT`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Vi phạm` → `Vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `openai/gpt-oss-120b`
- **Latency (ms):** Retrieval=`21.03`, Generation=`2112.26`, E2E=`2133.29`
- **Token Usage:** prompt=`2194`, completion=`1119`

## Input
```text
Điều 1. Doanh nghiệp ký hợp đồng lao động thời hạn 15 ngày với nhân viên thời vụ và yêu cầu thử việc 3 ngày.

Điều 2. Lương thử việc trả 90% mức lương công việc.
```

## 1. Kết luận tuân thủ
Hợp đồng thời hạn 15 ngày không được áp dụng thử việc, vi phạm Điều 24 khoản 3.

### Yêu cầu 1 (`Vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 24 khoản 3` (`Vi phạm`): Hợp đồng 15 ngày < 01 tháng, nên không được thử việc theo Điều 24 khoản 3.
- `Điều 25` (`Không vi phạm`): Thử việc 3 ngày ≤ 06 ngày, đáp ứng Điều 25 khoản 4.
- `Điều 26` (`Không vi phạm`): Lương thử việc 90% ≥ 85%, phù hợp với Điều 26.
- `Điều 27` (`Thiếu chứng cứ`): Không có thông tin về cách thông báo hoặc hủy thử việc, nên không đánh giá được.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D24` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 24 Khoản 3 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không áp dụng thử việc đối với người lao động giao kết hợp đồng lao động có thời hạn dưới 01 tháng.
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 4 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 06 ngày làm việc đối với công việc khác.
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
- `BLLD_VBHN_2026_D27` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 27 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Mỗi bên có quyền hủy bỏ hợp đồng thử việc ... mà không cần báo trước và không phải bồi thường.
**4. Rủi ro & hậu quả pháp lý:** Phạt tiền 500.000‑1.000.000 đồng vì thử việc với hợp đồng <01 tháng (Điều 16 a).
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có thông tin về cách thông báo kết quả hoặc hủy thử việc (Điều 27).
**6. Hành động đề xuất:** Không áp dụng thử việc cho hợp đồng dưới 01 tháng; thay thế bằng hợp đồng ngắn hạn không có kỳ thử việc.; Ghi rõ quy trình thông báo kết quả và quyền hủy thử việc để đáp ứng Điều 27.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D24` (score=1.4709), `ND283_2026_PHU_LUC_448_D16` (score=1.0991), `BLLD_VBHN_2026_D26` (score=0.8903), `BLLD_VBHN_2026_D25` (score=0.5789), `BLLD_VBHN_2026_D27` (score=0.71)

