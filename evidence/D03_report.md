# Evidence Report — `D03` (`DEEP`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Q1:Out of scope | Q2:Vi phạm | Q3:Không vi phạm | Q4:Thiếu chứng cứ` → `Q1:Out of scope | Q2:Vi phạm | Q3:Không vi phạm | Q4:Thiếu chứng cứ`
- **Expected / Actual Route:** `deep` → `deep`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `openai/gpt-oss-120b`
- **Latency (ms):** Retrieval=`17.12`, Generation=`3881.44`, E2E=`3898.6`
- **Token Usage:** prompt=`7353`, completion=`1943`

## Input
```text
Yêu cầu 1. Dịch từ probation sang tiếng Việt.

Yêu cầu 2. Công việc không yêu cầu trình độ chuyên môn kỹ thuật, không thuộc nhóm nhân viên nghiệp vụ hay quản lý doanh nghiệp, thử việc 7 ngày làm việc.

Yêu cầu 3. Lương thử việc bằng 85% mức lương công việc là 20 triệu đồng/tháng.

Yêu cầu 4. Nhân viên kỹ thuật thử việc 30 ngày, lương thử việc 6 triệu đồng/tháng. Chưa nêu yêu cầu trình độ và mức lương của công việc.
```

## 1. Kết luận tuân thủ
Đã tách độc lập 4 yêu cầu: Yêu cầu 1 -> Out of scope; Yêu cầu 2 -> Vi phạm; Yêu cầu 3 -> Không vi phạm; Yêu cầu 4 -> Thiếu chứng cứ

### Yêu cầu 1 (`Out of scope` | route=`deep / early_abstain`)
- Lý do từ chối sớm: `translation_task` (không truy xuất, không gọi LLM).
### Yêu cầu 2 (`Vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Điều 25 khoản 4` (`Vi phạm`): Công việc không yêu cầu trình độ kỹ thuật, không thuộc nhóm nghiệp vụ hay quản lý, do đó áp dụng khoản 4; thời gian 7 ngày > 6 ngày quy định.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 4 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 06 ngày làm việc đối với công việc khác.
**4. Rủi ro & hậu quả pháp lý:** Phạt tiền từ 500.000 đến 1.000.000 đồng theo Điều 16 quy định vi phạm thử việc.; Rủi ro tranh chấp lao động do thời gian thử việc không hợp pháp.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Giảm thời gian thử việc xuống tối đa 6 ngày cho công việc này.; Cập nhật hợp đồng và thông báo kết quả thử việc đúng quy định.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D25` (score=1.1571), `VBHN18_2026_PHU_LUC_131_D4` (score=0.7172), `BLLD_VBHN_2026_D107` (score=0.6855), `ND283_2026_PHU_LUC_448_D16` (score=0.4716), `BLLD_VBHN_2026_D27` (score=0.4618)

### Yêu cầu 3 (`Không vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Điều 26` (`Không vi phạm`): Lương thử việc được nêu là 85% mức lương (20 triệu), đúng mức tối thiểu quy định.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Nếu mức lương cơ bản thay đổi, tỷ lệ 85% phải được tính lại để duy trì tuân thủ.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Ghi rõ mức lương cơ bản để tính tỷ lệ 85% trong hợp đồng.; Kiểm tra định kỳ để đảm bảo lương thử việc luôn ≥85% mức lương thực tế.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D26` (score=1.0835), `ND283_2026_PHU_LUC_448_D16` (score=0.9934), `BLLD_VBHN_2026_D24` (score=0.6243), `BLLD_VBHN_2026_D25` (score=0.426), `BLLD_VBHN_2026_D27` (score=0.5278)

### Yêu cầu 4 (`Thiếu chứng cứ` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Điều 25` (`Không vi phạm`): Thử việc 30 ngày phù hợp với khoản 3 Điều 25 (≤30 ngày).
- `Điều 26` (`Thiếu chứng cứ`): Chỉ nêu lương thử việc 6 triệu, không có mức lương chính thức để tính tỷ lệ 85%.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 3 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 30 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật trung cấp...
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Vi phạm quy định về mức lương thử việc nếu lương thử việc <85% mức lương thực tế.; Có thể bị xử phạt theo quy định nếu không chứng minh mức lương đáp ứng yêu cầu.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Mức lương chính thức của công việc để tính 85%
**6. Hành động đề xuất:** Xác định và ghi rõ mức lương chính thức của vị trí kỹ thuật để so sánh với lương thử việc.; Cập nhật hợp đồng hoặc phụ lục để chứng minh lương thử việc ≥85% mức lương thực tế.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D26` (score=0.9694), `ND283_2026_PHU_LUC_448_D16` (score=0.9616), `BLLD_VBHN_2026_D25` (score=0.8986), `BLLD_VBHN_2026_D27` (score=0.641), `BLLD_VBHN_2026_D24` (score=0.5711)

