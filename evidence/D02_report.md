# Evidence Report — `D02` (`DEEP`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Q1:Không vi phạm | Q2:Out of scope | Q3:Vi phạm | Q4:Không vi phạm` → `Q1:Không vi phạm | Q2:Out of scope | Q3:Vi phạm | Q4:Không vi phạm`
- **Expected / Actual Route:** `deep` → `deep`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `qwen/qwen3.8-27b`
- **Latency (ms):** Retrieval=`148.46`, Generation=`3999.29`, E2E=`4147.78`
- **Token Usage:** prompt=`6508`, completion=`1342`

## Input
```text
Yêu cầu 1. Công việc yêu cầu trình độ trung cấp, thử việc 30 ngày.

Yêu cầu 2. Tính diện tích hình tròn bán kính 5 cm.

Yêu cầu 3. Trong thời gian thử việc, người lao động muốn hủy thỏa thuận phải báo trước 15 ngày và bồi thường một tháng lương.

Yêu cầu 4. Khi thử việc đạt yêu cầu, công ty thông báo kết quả và ký hợp đồng lao động đã thỏa thuận nếu trước đó ký hợp đồng thử việc riêng.
```

## 1. Kết luận tuân thủ
Đã tách độc lập 4 yêu cầu: Yêu cầu 1 -> Không vi phạm; Yêu cầu 2 -> Out of scope; Yêu cầu 3 -> Vi phạm; Yêu cầu 4 -> Không vi phạm

### Yêu cầu 1 (`Không vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Yêu cầu 1` (`Không vi phạm`): Theo khoản 3 Điều 25 BLLD, công việc cần trình độ trung cấp được thử việc không quá 30 ngày. Mức 30 ngày đúng bằng trần quy định nên không vi phạm.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 3 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 30 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật trung cấp
**4. Rủi ro & hậu quả pháp lý:** Rủi ro thấp nếu không đảm bảo các điều kiện khác như chỉ thử việc 1 lần hoặc thông báo kết quả đúng hạn.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Đảm bảo chỉ thực hiện thử việc 01 lần duy nhất cho công việc này.; Thông báo kết quả thử việc bằng văn bản ngay khi hết 30 ngày.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D25` (score=1.1778), `VBHN18_2026_PHU_LUC_131_D16` (score=0.6701), `ND145_2020_PHU_LUC_1203_1204_D3` (score=0.6208), `ND283_2026_PHU_LUC_448_D16` (score=0.4491), `BLLD_VBHN_2026_D27` (score=0.4696)

### Yêu cầu 2 (`Out of scope` | route=`deep / early_abstain`)
- Lý do từ chối sớm: `math_or_science_task` (không truy xuất, không gọi LLM).
### Yêu cầu 3 (`Vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Yêu cầu 3` (`Vi phạm`): Khoản 2 Điều 27 BLLD 2019 quy định rõ mỗi bên có quyền hủy bỏ hợp đồng thử việc mà không cần báo trước và không phải bồi thường.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D27` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 27 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Trong thời gian thử việc, mỗi bên có quyền hủy bỏ hợp đồng thử việc hoặc hợp đồng lao động đã giao kết mà không cần báo trước và không phải bồi thường.
**4. Rủi ro & hậu quả pháp lý:** Bị xử phạt vi phạm hành chính do áp dụng điều khoản trái luật trong thỏa thuận thử việc.; Gây tranh chấp lao động và thiệt hại cho người lao động do yêu cầu bồi thường không có căn cứ.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Xóa bỏ điều khoản yêu cầu báo trước và bồi thường khi hủy thỏa thuận thử việc.; Cập nhật mẫu thỏa thuận thử việc để tuân thủ đúng quy định tại Điều 27 Bộ luật Lao động.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D27` (score=1.1586), `BLLD_VBHN_2026_D24` (score=0.7399), `ND283_2026_PHU_LUC_448_D16` (score=0.7324), `BLLD_VBHN_2026_D26` (score=0.5137), `BLLD_VBHN_2026_D25` (score=0.3466)

### Yêu cầu 4 (`Không vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Yêu cầu 4` (`Không vi phạm`): Điều 27 khoản 1 BLLD 2019 quy định rõ khi thử việc đạt yêu cầu, người sử dụng lao động phải thông báo kết quả và giao kết hợp đồng lao động đối với trường hợp đã giao kết hợp đồng thử việc.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D27` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 27 Khoản 1 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Trường hợp thử việc đạt yêu cầu thì... phải giao kết hợp đồng lao động đối với trường hợp giao kết hợp đồng thử việc.
**4. Rủi ro & hậu quả pháp lý:** Rủi ro bị xử phạt hành chính nếu không thực hiện việc thông báo kết quả thử việc đúng quy định.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Lập văn bản thông báo kết quả thử việc bằng văn bản và lưu trữ hồ sơ để làm căn cứ pháp lý.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D27` (score=1.16), `ND283_2026_PHU_LUC_448_D16` (score=0.9466), `BLLD_VBHN_2026_D24` (score=0.7823), `BLLD_VBHN_2026_D25` (score=0.3279), `BLLD_VBHN_2026_D26` (score=0.4774)

