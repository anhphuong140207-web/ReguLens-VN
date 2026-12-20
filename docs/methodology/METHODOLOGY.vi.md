# ReguLens VN — Phương pháp luận (Tiếng Việt)

## 1. Phát biểu bài toán
Bài toán rà soát tuân thủ pháp luật lao động Việt Nam trên phần cứng CPU giới hạn (~4.2 GB RAM) đặt ra 4 thách thức đồng thời:
1. **Độ chính xác trích dẫn nghiêm ngặt:** Kết luận pháp lý phải dẫn đúng Điều, Khoản của văn bản hiện hành (*Bộ luật Lao động 2019*, *Nghị định 145/2020/NĐ-CP*), tuyệt đối không bịa số Điều hay URL.
2. **Liên kết đa điều khoản & đa văn bản:** Nhiều tình huống thực tế (thử việc + lương thử việc, phép năm + thâm niên, làm thêm 200–300 giờ + thông báo Sở LĐTBXH) đòi hỏi tổng hợp đồng thời Bộ luật và Nghị định hướng dẫn.
3. **An toàn phạm vi & phân biệt thiếu chứng cứ:** Truy vấn ngoài phạm vi pháp luật (lập trình, toán/lý, dịch thuật, IT) cần bị từ chối sớm mà không gọi LLM; tình huống thiếu dữ kiện phải phân biệt rõ *Thiếu chứng cứ* với *Out of scope*.
4. **Hiệu quả tài nguyên CPU/RAM:** Các pipeline trích xuất đồ thị bằng LLM toàn phần trên hàng nghìn chunk vượt trần 4.2 GB RAM và hạn mức miễn phí API.

## 2. Các tầng phương pháp cốt lõi
1. **Thu thập, phân tách cấu trúc & cổng Fail-Closed (`src/document_parser.py`, `src/legal_corpus.py`, `src/integrity.py`):**
   - Giữ bất biến PDF gốc, chuẩn hóa UTF-8 Unicode NFC, chỉ kích hoạt corpus sản xuất khi đạt đủ `source_url`, `source_pdf_sha256`, `source_page`, `review_state=approved` và `validity_status` hợp lệ.
2. **3 nhánh thực thi FAST / BALANCED / DEEP (`src/adaptive_rag.py`):**
   - **FAST (`early_abstain`):** `classify_legal_scope()` kiểm tra ý định phi pháp lý *trước* từ khóa lao động, từ chối tức thì trong `~0.02–0.04 ms` với `0` lượt truy xuất/LLM.
   - **BALANCED (`balanced_hybrid` / `fast_single_hop_locator`):** Truy vấn đơn được xử lý qua `0.55 BM25 + 0.45 Dense` + mở rộng từ đồng nghĩa pháp lý + tăng trọng số số Điều tường minh + đồ thị điều khoản (`BLLĐ:24–27`, `105–108`, `113–114`, `NĐ145:55–67`).
   - **DEEP (`deep_multi_hop`):** Tài liệu nhiều yêu cầu (`Yêu cầu 1..N`) hoặc câu hỏi đa điều kiện được phân rã qua `decompose_queries()` / `decompose_multihop_query()`, truy xuất và đánh giá độc lập từng truy vấn con (không từ chối toàn bộ tài liệu chỉ vì 1 yêu cầu Out of Scope) trước khi tổng hợp.
3. **Tối ưu CPU-only & RAM thấp (~4.2 GB):**
   - Khi RAM trống `< 700 MB`, `AdaptiveLegalEngine` tự chuyển sang dense vector thuần NumPy `TF-IDF + SVD-192` (`Peak RSS = 195.3 MB`, không tải DLL PyTorch/SciPy, vẫn đạt `100%` Recall@5 trên bộ 15 test). Khi RAM trống `>= 700 MB`, hệ thống nạp snapshot offline `paraphrase-multilingual-MiniLM-L12-v2` (`batch_size=1`, `Peak RSS <= 531.5 MB`).
4. **Kiểm toán đóng & hậu kiểm trích dẫn:**
   - Sinh câu trả lời ở `temperature=0` với ngân sách ngữ cảnh đồng đều query-aware (`820` ký tự/chunk cho `ReguLens-VN`, `640` ký tự/chunk cho tiếng Anh), hậu kiểm loại bỏ mọi trích dẫn ngoài ngữ cảnh và chỉ gắn `source_url` chính thức từ bản ghi đã xác minh trong `data/legal_corpus.jsonl`.

## 3. Giao thức Đánh giá Kiểm toán & Tái lập (`experiments/audited_v2/`)
- **Không rò rỉ tập test:** Chỉ tinh chỉnh Planner trên `Dev-30`; giữ `Test-90` và `Holdout H01–H06` độc lập tuyệt đối.
- **Tách Cold-Cache và Warm-Cache:** Xóa `_q_cache` trước mỗi phương pháp; báo cáo tách riêng `retrieved_only` và `early_abstained_only`.
- **Bảo chứng Metric (`tests/test_audited_metrics.py`, 6 unit tests tính tay):**
  - Lỗi API (`valid=False`) không bao giờ được coi là abstention hợp lệ.
  - Từ chối sai trên câu trả lời được (`False Refusal`) không bao giờ được coi là faithful (`faithfulness=0`).
  - Giám khảo chéo họ ẩn danh (`openai/gpt-oss-120b`, nhãn xáo trộn `A..J`, `max_tokens=900`, xác minh 100% JSON hợp lệ).
