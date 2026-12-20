# Evidence Report — `B05` (`BALANCED`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Không vi phạm` → `Không vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `openai/gpt-oss-120b`
- **Latency (ms):** Retrieval=`9.48`, Generation=`1476.98`, E2E=`1486.46`
- **Token Usage:** prompt=`2421`, completion=`883`

## Input
```text
Điều 1. Kỹ thuật viên, công việc yêu cầu trình độ trung cấp, thử việc 30 ngày.

Điều 2. Lương thử việc bằng 90% mức lương của công việc (15 triệu đồng/tháng).

Điều 3. Trong thời gian thử việc, mỗi bên có quyền hủy thỏa thuận mà không cần báo trước và không phải bồi thường.
```

## 1. Kết luận tuân thủ
Các điều khoản về thời gian thử việc, mức lương thử việc và quyền hủy bỏ trong thời gian thử việc đều tuân thủ quy định của Bộ luật Lao động.

### Yêu cầu 1 (`Không vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 25` (`Không vi phạm`): Thử việc 30 ngày cho công việc yêu cầu trình độ trung cấp đáp ứng Điều 25 khoản 3 (≤30 ngày).
- `Điều 26` (`Không vi phạm`): Lương thử việc 90% ≥ 85% mức lương quy định tại Điều 26.
- `Điều 27` (`Không vi phạm`): Quyền hủy bỏ không báo trước được cho phép theo Điều 27 khoản 2.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 25 Khoản 3 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 30 ngày đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật trung cấp...
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 26 Toàn Điều | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
- `BLLD_VBHN_2026_D27` | Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH) — Điều 27 Khoản 2 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Trong thời gian thử việc, mỗi bên có quyền hủy bỏ hợp đồng thử việc ... không cần báo trước và không phải bồi thường.
**4. Rủi ro & hậu quả pháp lý:** Không có rủi ro pháp lý đáng kể nếu duy trì các điều kiện hiện tại.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Giữ nguyên thời gian và mức lương thử việc hiện tại.; Đảm bảo thông báo kết quả thử việc khi thời gian thử việc kết thúc để tránh vi phạm Điều 27 khoản 1.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D27` (score=1.0908), `BLLD_VBHN_2026_D25` (score=0.9799), `ND283_2026_PHU_LUC_448_D16` (score=0.9039), `BLLD_VBHN_2026_D26` (score=0.811), `BLLD_VBHN_2026_D24` (score=0.6382)

