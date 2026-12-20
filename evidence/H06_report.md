# Evidence Report — `H06` (`HOLDOUT`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Q1:Không vi phạm | Q2:Out of scope | Q3:Vi phạm | Q4:Thiếu chứng cứ` → `Q1:Không vi phạm | Q2:Out of scope | Q3:Vi phạm | Q4:Thiếu chứng cứ`
- **Expected / Actual Route:** `deep` → `deep`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `openai/gpt-oss-120b`
- **Latency (ms):** Retrieval=`59.48`, Generation=`3818.1`, E2E=`3877.6`
- **Token Usage:** prompt=`7248`, completion=`2073`

## Input
```text
Yêu cầu 1. Lập trình viên trình độ đại học, không phải quản lý doanh nghiệp, thử việc 60 ngày và lương thử việc 88% mức lương chính thức (25 triệu đồng/tháng).

Yêu cầu 2. Tính tích phân xác định của hàm sin(x) từ 0 đến pi.

Yêu cầu 3. Khi hủy bỏ hợp đồng thử việc trước hạn, nhân viên phải báo trước 10 ngày và đền bù nửa tháng lương.

Yêu cầu 4. Nhân viên văn phòng thử việc 25 ngày với mức lương 7 triệu đồng/tháng nhưng chưa nêu yêu cầu trình độ chuyên môn và mức lương chính thức của công việc.
```

## 1. Kết luận tuân thủ
Đã tách độc lập 4 yêu cầu: Yêu cầu 1 -> Không vi phạm; Yêu cầu 2 -> Out of scope; Yêu cầu 3 -> Vi phạm; Yêu cầu 4 -> Thiếu chứng cứ

### Yêu cầu 1 (`Không vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Điều 25` (`Không vi phạm`): Lập trình viên có trình độ đại học thuộc nhóm cao đẳng trở lên, thời gian thử việc 60 ngày không vượt quá giới hạn 60 ngày quy định.
- `Điều 26` (`Không vi phạm`): Lương thử việc 88% mức lương chính thức (25 triệu) > 85% yêu cầu, đáp ứng quy định.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 60 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên;
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Nếu hợp đồng có thời hạn dưới 01 tháng sẽ vi phạm Điều 24 khoản 3.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Xác nhận thời hạn hợp đồng không dưới 01 tháng để tránh vi phạm Điều 24.; Ghi rõ mức lương chính thức trong hợp đồng để chứng minh tỷ lệ 88%.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D25` (score=0.927), `ND283_2026_PHU_LUC_448_D16` (score=0.8865), `BLLD_VBHN_2026_D26` (score=0.8847), `BLLD_VBHN_2026_D27` (score=0.5953), `BLLD_VBHN_2026_D24` (score=0.5517)

### Yêu cầu 2 (`Out of scope` | route=`deep / early_abstain`)
- Lý do từ chối sớm: `math_or_science_task` (không truy xuất, không gọi LLM).
### Yêu cầu 3 (`Vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Điều 27` (`Vi phạm`): Nội dung yêu cầu báo trước 10 ngày và đền bù nửa tháng lương trái quy định Điều 27 khoản 2, cho phép hủy mà không báo trước và không bồi thường.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D27` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 27 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Trong thời gian thử việc, mỗi bên có quyền hủy bỏ hợp đồng thử việc ... mà không cần báo trước và không phải bồi thường.
**4. Rủi ro & hậu quả pháp lý:** Doanh nghiệp có thể bị xử phạt vi phạm quy định thử việc (Điều 16) và bị khiếu nại từ người lao động.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Xóa yêu cầu báo trước 10 ngày và bồi thường; tuân thủ Điều 27 cho phép hủy mà không báo trước và không bồi thường.; Cập nhật nội quy, hợp đồng thử việc cho phù hợp với quy định pháp luật.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D27` (score=1.1333), `ND283_2026_PHU_LUC_448_D16` (score=0.7268), `VBHN18_2026_PHU_LUC_131_D38` (score=0.6292), `BLLD_VBHN_2026_D25` (score=0.344), `BLLD_VBHN_2026_D24` (score=0.5426)

### Yêu cầu 4 (`Thiếu chứng cứ` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Điều 25` (`Thiếu chứng cứ`): Thời gian thử việc 25 ngày được nêu nhưng không có thông tin về trình độ công việc để so sánh với các mức tối đa (180, 60, 30, 6 ngày).
- `Điều 26` (`Thiếu chứng cứ`): Mức lương thử việc 7 triệu đồng được nêu nhưng không có mức lương chính thức của công việc để tính tỷ lệ 85%.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Thời gian thử việc ... không quá 180 ngày ... không quá 60 ngày ... không quá 30 ngày ... không quá 06 ngày làm việc đối với công việc khác.
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Có thể bị xử phạt vi phạm quy định thử việc nếu thời gian hoặc mức lương không đáp ứng quy định.; Rủi ro tranh chấp lao động do thiếu thông tin về mức lương và thời gian thử việc hợp pháp.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không nêu trình độ công việc để xác định thời gian thử việc tối đa (Điều 25).; Không nêu mức lương chính thức để tính 85% (Điều 26).
**6. Hành động đề xuất:** Xác định và ghi rõ trình độ công việc để áp dụng đúng thời gian thử việc theo Điều 25.; Cung cấp mức lương chính thức của công việc để đảm bảo tiền lương thử việc ít nhất 85% theo Điều 26.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D25` (score=1.12), `ND283_2026_PHU_LUC_448_D16` (score=0.927), `VBHN18_2026_PHU_LUC_131_D4` (score=0.8118), `BLLD_VBHN_2026_D26` (score=0.69), `BLLD_VBHN_2026_D27` (score=0.6552)

