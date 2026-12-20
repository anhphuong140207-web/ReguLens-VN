# Evidence Report — `B02` (`BALANCED`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Vi phạm` → `Vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `qwen/qwen3.8-27b`
- **Latency (ms):** Retrieval=`26.93`, Generation=`1925.25`, E2E=`1952.18`
- **Token Usage:** prompt=`2083`, completion=`709`

## Input
```text
Điều 1. Nhân viên bán hàng, công việc yêu cầu trình độ trung cấp, thử việc 45 ngày.

Điều 2. Lương thử việc bằng 70% mức lương của công việc.
```

## 1. Kết luận tuân thủ
Hợp đồng vi phạm quy định về thời gian thử việc (vượt trần 30 ngày) và mức lương thử việc (thấp hơn 85% mức lương chính thức).

### Yêu cầu 1 (`Vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 1` (`Vi phạm`): Công việc yêu cầu trình độ trung cấp có thời gian thử việc tối đa là 30 ngày theo khoản 3 Điều 25, nhưng hợp đồng quy định 45 ngày nên vượt quá giới hạn pháp luật.
- `Điều 2` (`Vi phạm`): Mức lương thử việc tối thiểu phải bằng 85% mức lương của công việc đó theo Điều 26, nhưng hợp đồng chỉ quy định 70% nên không đảm bảo điều kiện tối thiểu.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 3 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 30 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật trung cấp
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Bị xử phạt hành chính do thử việc quá thời gian quy định và trả lương thử việc thấp hơn mức tối thiểu.; Phải truy trả phần chênh lệch lương thử việc cho người lao động.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Chỉnh sửa thời gian thử việc xuống tối đa 30 ngày.; Tăng mức lương thử việc lên tối thiểu 85% so với mức lương chính thức của công việc.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D25` (score=1.0517), `BLLD_VBHN_2026_D26` (score=0.9126), `ND283_2026_PHU_LUC_448_D16` (score=0.823), `BLLD_VBHN_2026_D27` (score=0.515), `BLLD_VBHN_2026_D24` (score=0.5051)

