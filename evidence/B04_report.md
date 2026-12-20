# Evidence Report — `B04` (`BALANCED`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Vi phạm` → `Vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `openai/gpt-oss-120b`
- **Latency (ms):** Retrieval=`21.07`, Generation=`1808.83`, E2E=`1829.9`
- **Token Usage:** prompt=`2435`, completion=`922`

## Input
```text
Điều 1. Chuyên viên phân tích dữ liệu yêu cầu trình độ đại học, không phải người quản lý doanh nghiệp, thử việc 90 ngày.

Điều 2. Trong thời gian thử việc, mỗi bên có quyền hủy thỏa thuận mà không cần báo trước và không phải bồi thường.

Điều 3. Nếu đạt yêu cầu, người lao động phải thử việc thêm 30 ngày cho cùng công việc trước khi ký hợp đồng lao động.
```

## 1. Kết luận tuân thủ
Nội dung vi phạm quy định thời gian và số lần thử việc.

### Yêu cầu 1 (`Vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 25` (`Vi phạm`): Vị trí yêu cầu đại học thuộc nhóm >= cao đẳng, thời gian thử việc tối đa 60 ngày, nhưng đề xuất 90 ngày.
- `Điều 25` (`Vi phạm`): Sau thử việc 90 ngày, đề nghị thêm 30 ngày nữa, tạo hai lần thử việc cho cùng công việc, trái quy định.
- `Điều 27` (`Không vi phạm`): Nội dung cho phép hủy mà không báo trước, phù hợp với Điều 27 khoản 2.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 60 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên;
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > chỉ được thử việc một lần đối với một công việc
- `BLLD_VBHN_2026_D27` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 27 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > mỗi bên có quyền hủy bỏ hợp đồng thử việc ... mà không cần báo trước và không phải bồi thường.
**4. Rủi ro & hậu quả pháp lý:** Phạt tiền từ 2.000.000 đến 5.000.000 đồng vì thời gian thử việc vượt quá quy định và thử việc quá 1 lần.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Giảm thời gian thử việc không quá 60 ngày cho vị trí đại học.; Chỉ thực hiện một lần thử việc; nếu cần đánh giá thêm, ký hợp đồng lao động chính thức.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D27` (score=1.1147), `BLLD_VBHN_2026_D25` (score=0.7964), `ND283_2026_PHU_LUC_448_D16` (score=0.7796), `BLLD_VBHN_2026_D24` (score=0.5603), `BLLD_VBHN_2026_D26` (score=0.4607)

