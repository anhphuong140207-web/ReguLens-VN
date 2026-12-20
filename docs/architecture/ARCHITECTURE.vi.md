# ReguLens VN — Kiến trúc Hệ thống (Tiếng Việt)

ReguLens VN là hệ thống **Adaptive GraphRAG cho Pháp luật Lao động Việt Nam** tối ưu chạy **CPU-only trên máy ~4.2 GB RAM**, được thiết kế xoay quanh 3 bảo chứng kỹ thuật cốt lõi:
1. **Quản trị Corpus Fail-Closed (`src/integrity.py`):** PDF gốc bất biến, tách biệt trạng thái duyệt (`review_state`) và hiệu lực pháp lý (`validity_status`), bắt buộc truy vết nguồn (`source_url`, SHA-256, `source_page`).
2. **Bộ định tuyến Độ phức tạp Thích ứng 4 hành động (`src/adaptive_rag.py`, `experiments/audited_v2/engine.py`):** Từ chối sớm chi phí ~0 ms cho câu hỏi ngoài phạm vi (`early_abstain`), tra cứu nhanh theo số Điều (`fast_single_hop_locator`), tìm kiếm lai cân bằng (`balanced_hybrid`), và phân rã đa bước + mở rộng đồ thị điều khoản (`deep_multi_hop`).
3. **Xác thực Trích dẫn Nghiêm ngặt & Fallback Đa nhà cung cấp (`src/providers/llm_router.py`, `src/review_contract.py`):** Kiểm toán điều khoản đóng (Closed-World Clause Audit) kết hợp hậu kiểm trích dẫn (`0%` ảo giác căn cứ pháp lý trên bộ kiểm thử tuân thủ 15+6).

---

## 1. Kiến trúc tổng thể hệ thống

```mermaid
flowchart TD
    User["Người dùng / Văn bản nội quy / Câu hỏi"] --> UI["Giao diện Streamlit (app.py) hoặc Python API"]
    UI --> Scope["Tầng 0: Cổng Phạm vi Pháp lý ưu tiên Ý định<br/>(classify_legal_scope)"]
    Scope -->|"Ngoài phạm vi"| EarlyAbs["Nhánh FAST: Từ chối sớm<br/>(0 ms truy xuất, 0 lượt gọi LLM, 0 trích dẫn)"]
    Scope -->|"Trong phạm vi"| Decomp["Phân rã Truy vấn Cấu trúc<br/>(Đơn truy vấn vs. DEEP đa truy vấn)"]
    Decomp --> Planner["Bộ lập kế hoạch Độ phức tạp 4 hành động"]
    Planner -->|"fast_single_hop_locator"| FastLoc["BM25 + Tăng trọng số số Điều tường minh"]
    Planner -->|"balanced_hybrid"| BalHyb["Hybrid có trọng số (0.55 BM25 + 0.45 Dense)<br/>+ Mở rộng từ đồng nghĩa pháp lý"]
    Planner -->|"deep_multi_hop"| DeepMH["Phân rã câu hỏi con + Truy xuất đa bằng chứng<br/>+ Đồ thị dẫn chiếu chéo (BLLĐ <-> NĐ 145)"]
    FastLoc --> Pack["Đóng gói Ngữ cảnh đồng đều theo truy vấn"]
    BalHyb --> Pack
    DeepMH --> Pack
    Pack --> Router["Bộ định tuyến LLM đa nhà cung cấp<br/>(Groq -> Kaggle Proxy -> Gemini, temp=0)"]
    Router --> Verify["Bộ hậu kiểm Trích dẫn & Schema<br/>(Chỉ gắn source_url đã xác minh)"]
    Verify --> Report["Báo cáo Tuân thủ Pháp lý 7 phần chuẩn hóa"]
```

---

## 2. Đường ống Truy xuất & Đồ thị Dẫn chiếu Pháp lý

```mermaid
flowchart LR
    Q["Truy vấn chuẩn hóa NFC"] --> Syn["Mở rộng từ đồng nghĩa pháp lý VN"]
    Syn --> BM25["Chấm điểm từ khóa BM25Okapi"]
    Syn --> Dense["Mã hóa vector dày<br/>(MiniLM-L12-v2 hoặc NumPy TF-IDF+SVD-192)"]
    BM25 --> Fuse["Tổng hợp Min-Max có trọng số (0.55 BM25 + 0.45 Dense)"]
    Dense --> Fuse
    Fuse --> Loc["Tăng trọng số định vị Điều/Nghị định<br/>(Điều N / Nghị định 145)"]
    Loc --> Seeds["Top-2 Điều khoản hạt giống"]
    Seeds --> Graph["Đồ thị Dẫn chiếu chéo (NetworkX)<br/>BLLĐ:24-27, 105-108, 113-114 <-> NĐ145:55-67"]
    Graph --> Dedup["Gói bằng chứng Top-K đã khử trùng lặp"]
```

---

## 3. Luồng quyết định của Adaptive Complexity Planner

```mermaid
flowchart TD
    In["Truy vấn đầu vào"] --> CheckScope{"Kiểm tra Phạm vi ưu tiên Ý định<br/>(Ý định phi pháp lý hoặc ngoài miền MVP?)"}
    CheckScope -->|"Có"| R1["Hành động 1: early_abstain<br/>(~0.01-0.04 ms, 0 token LLM)"]
    CheckScope -->|"Không"| CheckMH{"Có tín hiệu đa bước / tổng hợp / nhiều Điều?"}
    CheckMH -->|"Có"| R4["Hành động 4: deep_multi_hop<br/>(Phân rã + Đa bằng chứng + Đồ thị)"]
    CheckMH -->|"Không"| CheckLoc{"Có định vị Điều/Khoản tường minh?"}
    CheckLoc -->|"Có"| R2["Hành động 2: fast_single_hop_locator<br/>(Nhánh nhanh BM25+Locator, ~2.5 ms cold)"]
    CheckLoc -->|"Không"| R3["Hành động 3: balanced_hybrid<br/>(Hybrid có trọng số + Đồ thị điều khoản)"]
```

---

## 4. Luồng Dữ liệu & Cổng Quản trị Fail-Closed

```mermaid
flowchart LR
    PDF["PDF pháp luật chính thức<br/>(Nguồn gốc bất biến)"] --> Extract["Trích xuất Text / OCR<br/>(PyMuPDF / RapidOCR / Docling)"]
    Extract --> Cand["data/review/*_candidates.jsonl<br/>(Khu cách ly bản nháp)"]
    Cand --> Audit["Kiểm toán toàn vẹn, Mojibake & Đối chiếu trang"]
    Audit --> Human{"Có duyệt pháp lý bởi con người<br/>& source_page đã xác minh?"}
    Human -->|"Chưa (Hiện tại: DATA-005)"| Blocked["Index Sản xuất BỊ TẮT<br/>(Cổng Fail-Closed tại src/integrity.py)"]
    Human -->|"Có"| Prod["data/legal_corpus.jsonl<br/>(Bằng chứng đã duyệt & còn hiệu lực)"]
    Prod --> Idx["Snapshot có phiên bản & Manifest Index"]
```

---

## 5. Quy trình Đánh giá Kiểm toán & Giám khảo Ẩn danh

```mermaid
flowchart LR
    Split["Tập dữ liệu cố định<br/>(Dev-30 tinh chỉnh / Test-90 độc lập / 3 tập SOTA EN)"] --> RetBench["Đo Truy xuất Cold-Cache & Warm-Cache tách biệt<br/>(Xóa _q_cache giữa các phương pháp)"]
    RetBench --> RetMet["Chỉ số Truy xuất<br/>(R@1/3/5/10, Hit@K, MRR, FullCov, Cold/Warm P50/P95)"]
    RetBench --> Parity["Prompt Strict-Parity<br/>(Ngân sách ngữ cảnh đồng đều, temp=0, 1 backbone cố định)"]
    Parity --> Gen["Sinh câu trả lời trên 1 LLM cố định<br/>(Không fallback âm thầm, lỗi API != abstention)"]
    Gen --> Judge["Giám khảo chéo họ ẩn danh<br/>(Nhãn A..J xáo trộn, 100% JSON hợp lệ)"]
    Judge --> Metrics["Engine Metric đã Unit-Test<br/>(Accuracy, CI95, False Refusal, True Faithfulness, Hallucination)"]
```

---

## 6. Phân biệt Đóng góp Nghiên cứu Gốc vs. Kỹ thuật Chuẩn Bên ngoài

| Tầng | Đóng góp gốc của ReguLens VN | Kỹ thuật chuẩn bên ngoài được tái sử dụng |
|---|---|---|
| **Quản trị dữ liệu** | Cổng `src/integrity.py` fail-closed (`source_url`, SHA-256 PDF, `source_page`, tách trạng thái duyệt & hiệu lực) | Băm SHA-256, JSONL manifest, PyPDF |
| **Phạm vi & Định tuyến** | Cổng phạm vi ưu tiên ý định (`classify_legal_scope`) + Bộ lập kế hoạch độ phức tạp 4 hành động (`early_abstain`, `fast_single_hop_locator`, `balanced_hybrid`, `deep_multi_hop`) | Phân loại theo quy tắc/định vị, phân rã truy vấn lấy cảm hứng từ Adaptive RAG |
| **Truy xuất & Đồ thị** | Đồ thị điều khoản & dẫn chiếu chéo pháp luật VN (`BLLĐ <-> NĐ 145`) + đồng nghĩa/định vị pháp lý + fallback `TF-IDF+SVD-192` thuần NumPy cho máy RAM thấp | `BM25Okapi`, `paraphrase-multilingual-MiniLM-L12-v2`, `NetworkX`, RRF |
| **Xác thực & Đánh giá** | Prompt kiểm toán đóng (Closed-World Clause Audit) + bộ hậu kiểm trích dẫn + gắn `source_url` đã xác minh + engine metric chặt chẽ có unit-test | Groq API tương thích OpenAI, Google GenAI SDK, Kaggle Model Proxy, Streamlit |
