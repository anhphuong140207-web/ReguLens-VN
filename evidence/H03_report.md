# Evidence Report — `H03` (`HOLDOUT`)

- **Status:** `PASS`
- **Expected / Actual Label:** `Không vi phạm` → `Không vi phạm`
- **Expected / Actual Route:** `balanced` → `balanced`
- **Citation Accuracy:** `100.0%` · **Evidence Recall@5:** `100.0%` · **Hallucinations:** `0`
- **Provider / Model:** `groq` / `openai/gpt-oss-20b`
- **Latency (ms):** Retrieval=`38.12`, Generation=`1023.03`, E2E=`1061.15`
- **Token Usage:** prompt=`2101`, completion=`526`

## Input
```text
Điều 1. Giám đốc điều hành (người quản lý doanh nghiệp theo Luật Doanh nghiệp) thử việc 150 ngày.

Điều 2. Tiền lương trong thời gian thử việc bằng 85% mức lương chính thức (50 triệu đồng/tháng).
```

## 1. Kết luận tuân thủ
Thử việc 150 ngày và lương 85% đều tuân thủ quy định.

### Yêu cầu 1 (`Không vi phạm` | route=`balanced`)
**2. Phân tích từng điều khoản:**
- `Điều 1` (`Không vi phạm`): 150 ngày < 180 ngày quy định cho quản lý doanh nghiệp.
- `Điều 2` (`Không vi phạm`): 85% của 50m = 42.5m, đúng yêu cầu 85%.
**3. Căn cứ pháp lý chính xác:**
- `BLLD_VBHN_2026_D25` | Bộ luật Lao động 2019 — Điều 25 Khoản 1 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Không quá 180 ngày đối với công việc của người quản lý doanh nghiệp...
- `BLLD_VBHN_2026_D26` | Bộ luật Lao động 2019 — Điều 26 Điều 26 | URL: https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160
  > Tiền lương của người lao động trong thời gian thử việc ... ít nhất phải bằng 85% mức lương của công việc đó.
**4. Rủi ro & hậu quả pháp lý:** Không phát sinh rủi ro vi phạm từ dữ kiện đã cung cấp.
**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** Không có.
**6. Hành động đề xuất:** Theo dõi thời gian thử việc và lương thực tế để đảm bảo liên tục tuân thủ.
**7. Retrieval Evidence (Top-5):** `BLLD_VBHN_2026_D26` (score=0.9722), `ND283_2026_PHU_LUC_448_D16` (score=0.9689), `BLLD_VBHN_2026_D24` (score=0.8189), `BLLD_VBHN_2026_D25` (score=0.6979), `BLLD_VBHN_2026_D27` (score=0.6494)

