# Evidence Report — `B01` (`BALANCED`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Không vi phạm` → `Không vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `qwen/qwen3.8-27b`
- **Latency (ms):** Retrieval=`24.34`, Generation=`1691.45`, E2E=`1715.79`
- **Token Usage:** prompt=`2096`, completion=`662`

## Input
```text
Điều 1. Kỹ sư, công việc yêu cầu trình độ đại học, không phải người quản lý doanh nghiệp, thử việc 60 ngày.

Điều 2. Lương thử việc bằng 85% mức lương của công việc (20 triệu đồng/tháng).
```

## 1. Kết luận tuân thủ
Thời gian thử việc 60 ngày và mức lương 85% đều phù hợp với quy định pháp luật cho vị trí yêu cầu trình độ đại học.

### Yêu cầu 1 (`Không vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 1` (`Không vi phạm`): Công việc yêu cầu trình độ đại học (cao đẳng trở lên) được phép thử việc tối đa 60 ngày theo khoản 2 Điều 25.
- `Điều 2` (`Không vi phạm`): Mức lương thử việc bằng 85% mức lương chính thức đáp ứng đúng yêu cầu tối thiểu theo Điều 26.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 60 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Không có rủi ro pháp lý đáng kể nếu hợp đồng lao động có thời hạn từ 01 tháng trở lên.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Đảm bảo hợp đồng lao động có thời hạn từ 01 tháng trở lên để áp dụng thử việc hợp lệ.; Thông báo kết quả thử việc bằng văn bản khi hết thời hạn 60 ngày.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D26` (score=0.9764), `BLLD_VBHN_2026_D25` (score=0.9089), `ND283_2026_PHU_LUC_448_D16` (score=0.8976), `BLLD_VBHN_2026_D27` (score=0.5633), `BLLD_VBHN_2026_D24` (score=0.5518)

