# Evidence Report — `B06` (`BALANCED`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Vi phạm` → `Vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `qwen/qwen3.8-27b`
- **Latency (ms):** Retrieval=`167.03`, Generation=`1828.14`, E2E=`1995.17`
- **Token Usage:** prompt=`2097`, completion=`682`

## Input
```text
Điều 1. Công ty ký hợp đồng lao động có thời hạn 20 ngày và yêu cầu người lao động thử việc 5 ngày trong thời hạn này.

Điều 2. Trong thời gian thử việc, công ty trả 80% mức lương của công việc.
```

## 1. Kết luận tuân thủ
Công ty vi phạm quy định pháp luật khi áp dụng thử việc cho hợp đồng lao động có thời hạn dưới 01 tháng và trả lương thử việc thấp hơn mức tối thiểu 85%.

### Yêu cầu 1 (`Vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 1` (`Vi phạm`): Hợp đồng có thời hạn 20 ngày (dưới 01 tháng) nên không được áp dụng thử việc theo khoản 3 Điều 24 BLLD.
- `Điều 2` (`Vi phạm`): Mức lương thử việc 80% thấp hơn mức tối thiểu 85% quy định tại Điều 26 BLLD.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D24` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 24 Khoản 3 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không áp dụng thử việc đối với người lao động giao kết hợp đồng lao động có thời hạn dưới 01 tháng.
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Bị xử phạt hành chính do thử việc trái quy định với hợp đồng dưới 01 tháng.; Bị buộc trả đủ phần chênh lệch lương thử việc còn thiếu so với mức 85%.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Hủy bỏ thỏa thuận thử việc đối với hợp đồng lao động có thời hạn dưới 01 tháng.; Điều chỉnh mức lương thử việc lên tối thiểu 85% mức lương chính thức của công việc.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D24` (score=1.5683), `ND283_2026_PHU_LUC_448_D16` (score=1.0568), `BLLD_VBHN_2026_D27` (score=0.8633), `BLLD_VBHN_2026_D25` (score=0.4795), `BLLD_VBHN_2026_D26` (score=0.6502)

