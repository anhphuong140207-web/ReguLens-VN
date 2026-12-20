# Evidence Report — `B03` (`BALANCED`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Không vi phạm` → `Không vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `qwen/qwen3.8-27b`
- **Latency (ms):** Retrieval=`33.88`, Generation=`1719.36`, E2E=`1753.24`
- **Token Usage:** prompt=`2105`, completion=`704`

## Input
```text
Điều 1. Kế toán trưởng, công việc yêu cầu trình độ đại học, thử việc 60 ngày.

Điều 2. Lương thử việc bằng 90% mức lương của công việc (20 triệu đồng/tháng).

Điều 3. Chỉ thử việc một lần đối với công việc này.
```

## 1. Kết luận tuân thủ
Các điều khoản về thời gian, lương và số lần thử việc đều tuân thủ đúng quy định của Bộ luật Lao động 2019.

### Yêu cầu 1 (`Không vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 1` (`Không vi phạm`): Công việc cần trình độ cao đẳng trở lên được phép thử việc tối đa 60 ngày theo khoản 2 Điều 25.
- `Điều 2` (`Không vi phạm`): Mức lương 90% cao hơn mức tối thiểu 85% quy định tại Điều 26.
- `Điều 3` (`Không vi phạm`): Tuân thủ quy định chỉ được thử việc một lần đối với một công việc theo Điều 25.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 60 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Không phát sinh rủi ro vi phạm từ dữ kiện đã cung cấp.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Tiếp tục duy trì các điều khoản hiện tại vì đã tuân thủ pháp luật.
**7. Retrieval Evidence (Top-5):** `ND283_2026_PHU_LUC_448_D16` (score=0.9853), `BLLD_VBHN_2026_D26` (score=0.9241), `BLLD_VBHN_2026_D25` (score=0.8997), `BLLD_VBHN_2026_D24` (score=0.6282), `BLLD_VBHN_2026_D27` (score=0.5999)

