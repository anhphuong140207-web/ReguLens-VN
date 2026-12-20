# Evidence Report — `D01` (`DEEP`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Q1:Vi phạm | Q2:Không vi phạm | Q3:Out of scope | Q4:Vi phạm` → `Q1:Vi phạm | Q2:Không vi phạm | Q3:Out of scope | Q4:Vi phạm`
- **Expected / Actual Route:** `deep` → `deep`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `qwen/qwen3.8-27b`
- **Latency (ms):** Retrieval=`64.4`, Generation=`4078.55`, E2E=`4143.55`
- **Token Usage:** prompt=`6354`, completion=`1414`

## Input
```text
Yêu cầu 1. Công việc yêu cầu trình độ đại học, không phải quản lý doanh nghiệp, thử việc 75 ngày.

Yêu cầu 2. Lương thử việc bằng 90% mức lương công việc là 20 triệu đồng/tháng.

Yêu cầu 3. Giải thích cách hoạt động của thuật toán tìm kiếm nhị phân.

Yêu cầu 4. Công ty yêu cầu thử việc lần thứ hai cho cùng công việc.
```

## 1. Kết luận tuân thủ
Đã tách độc lập 4 yêu cầu: Yêu cầu 1 -> Vi phạm; Yêu cầu 2 -> Không vi phạm; Yêu cầu 3 -> Out of scope; Yêu cầu 4 -> Vi phạm

### Yêu cầu 1 (`Vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Yêu cầu 1` (`Vi phạm`): Công việc yêu cầu trình độ đại học (cao đẳng trở lên) có trần thử việc là 60 ngày theo khoản 2 Điều 25. Thời gian 75 ngày vượt quá giới hạn này.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 60 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên
**4. Rủi ro & hậu quả pháp lý:** Bị xử phạt vi phạm hành chính do thử việc vượt quá thời gian quy định tại Điều 25.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Điều chỉnh thời gian thử việc xuống tối đa 60 ngày để tuân thủ Điều 25 khoản 2.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D25` (score=1.1455), `BLLD_VBHN_2026_D27` (score=0.8711), `VBHN18_2026_PHU_LUC_131_D4` (score=0.8373), `ND283_2026_PHU_LUC_448_D16` (score=0.6812), `BLLD_VBHN_2026_D24` (score=0.5069)

### Yêu cầu 2 (`Không vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Yêu cầu 2` (`Không vi phạm`): Mức lương thử việc 18 triệu đồng (90%) cao hơn mức tối thiểu 85% (17 triệu đồng) quy định tại Điều 26.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Không phát sinh rủi ro vi phạm từ dữ kiện đã cung cấp.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Giữ nguyên mức lương thử việc hiện tại vì đã tuân thủ pháp luật.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D26` (score=1.0449), `ND283_2026_PHU_LUC_448_D16` (score=0.9845), `BLLD_VBHN_2026_D24` (score=0.6571), `BLLD_VBHN_2026_D25` (score=0.448), `BLLD_VBHN_2026_D27` (score=0.5783)

### Yêu cầu 3 (`Out of scope` | route=`deep / early_abstain`)
- Lý do từ chối sớm: `programming_or_it_task` (không truy xuất, không gọi LLM).
### Yêu cầu 4 (`Vi phạm` | route=`deep / retrieval`)
**2. Phân tích từng điều khoản:**
- `Yêu cầu 4` (`Vi phạm`): Điều 25 BLLD quy định chỉ được thử việc một lần đối với một công việc. Việc yêu cầu thử việc lần 2 là hành vi vi phạm, bị xử phạt theo điểm a khoản 2 Điều 16 Nghị định 28/2020/NĐ-CP.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Thời gian thử việc do hai bên thỏa thuận... nhưng chỉ được thử việc một lần đối với một công việc
- `ND283_2026_PHU_LUC_448_D16` | Quy định xử phạt vi phạm hành chính trong lĩnh vực lao động... — Điều 16 Khoản 2 điểm a | URL: N/A
  > Yêu cầu người lao động thử việc quá 01 lần đối với một công việc;
**4. Rủi ro & hậu quả pháp lý:** Bị phạt tiền từ 2.000.000 đồng đến 5.000.000 đồng theo điểm a khoản 2 Điều 16 Nghị định 28/2020/NĐ-CP.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Ngừng ngay việc yêu cầu thử việc lần hai; nếu cần đánh giá lại năng lực, nên áp dụng các biện pháp đào tạo hoặc đánh giá hiệu suất trong thời gian làm việc chính thức.
**7. Retrieval Evidence (Top-5):** `ND283_2026_PHU_LUC_448_D16` (score=1.1294), `BLLD_VBHN_2026_D25` (score=0.9929), `BLLD_VBHN_2026_D27` (score=0.8993), `BLLD_VBHN_2026_D26` (score=0.6565), `BLLD_VBHN_2026_D24` (score=0.6287)

