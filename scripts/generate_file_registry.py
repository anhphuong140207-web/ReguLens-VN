"""Generate comprehensive bilingual file registries (English & Vietnamese).

EN: Inspects all non-ignored meaningful files in the repository and produces
`docs/file_registry/FILE_REGISTRY.md` and `docs/file_registry/FILE_REGISTRY.vi.md`
covering all 9 required metadata dimensions per entry.
VI: Quét toàn bộ tệp ý nghĩa trong kho mã nguồn và xuất bảng đăng ký tệp song ngữ
với đầy đủ 9 trường thông tin bắt buộc.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "file_registry"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Detailed curated registry entries for key files & directories (EN + VI)
CURATED: dict[str, dict[str, tuple[str, str]]] = {
    "app.py": {
        "purpose": (
            "Streamlit interactive UI and request orchestrator for ReguLens VN",
            "Giao diện Streamlit tương tác và điều phối truy vấn cho ReguLens VN",
        ),
        "resp": (
            "Renders sidebar controls (adaptive/hybrid/bm25/dense, research corpus toggle), document upload, 7-part adaptive compliance output, and review workflow",
            "Hiển thị cấu hình sidebar (adaptive/hybrid/bm25/dense, chuyển đổi corpus nghiên cứu), tải tài liệu, báo cáo tuân thủ 7 phần và quy trình rà soát",
        ),
        "inputs": (
            "User legal queries or uploaded TXT/PDF/DOCX files; `.env`; corpus JSONL",
            "Câu hỏi pháp lý hoặc tệp TXT/PDF/DOCX tải lên; `.env`; corpus JSONL",
        ),
        "outputs": (
            "Interactive compliance verdicts, grounded citations, routing/latency telemetry",
            "Kết luận tuân thủ trực quan, trích dẫn có kiểm chứng, thông số định tuyến và độ trễ",
        ),
        "deps": ("streamlit, dotenv, src.*", "streamlit, dotenv, src.*"),
        "pos": ("Presentation / UI Entrypoint", "Tầng giao diện / Điểm vào ứng dụng"),
        "usage": ("`uv run streamlit run app.py`", "`uv run streamlit run app.py`"),
        "limits": (
            "Production corpus remains fail-closed (`DATA-005`); toggle Research Benchmark Corpus for testing",
            "Corpus sản xuất đang khóa fail-closed (`DATA-005`); bật Research Benchmark Corpus khi kiểm thử",
        ),
    },
    "src/adaptive_rag.py": {
        "purpose": (
            "Adaptive Legal RAG engine implementing FAST/BALANCED/DEEP routing, decomposition, hybrid+graph retrieval, and strict citation verification",
            "Động cơ Adaptive Legal RAG triển khai định tuyến FAST/BALANCED/DEEP, phân rã truy vấn, truy xuất hybrid+đồ thị và hậu kiểm trích dẫn",
        ),
        "resp": (
            "Query decomposition, BM25 + dense (MiniLM or low-RAM pure-NumPy TF-IDF+SVD-192) fusion, statutory chapter graph expansion (`BLLD:24-27`, `105-108`, `113-114`), Closed-World Clause Audit prompt, citation verification, verified `source_url` enrichment",
            "Phân rã truy vấn, kết hợp BM25 + Dense (MiniLM hoặc NumPy TF-IDF+SVD-192 RAM thấp), mở rộng đồ thị điều khoản (`BLLĐ:24-27`, `105-108`, `113-114`), prompt kiểm toán đóng, hậu kiểm trích dẫn và gắn `source_url` đã xác minh",
        ),
        "inputs": (
            "Document/query text, `MultiProviderLLMRouter`, research corpus JSONL",
            "Văn bản/câu hỏi, `MultiProviderLLMRouter`, corpus nghiên cứu JSONL",
        ),
        "outputs": (
            "Structured 7-part compliance dict (`actual_route`, `compliance_label`, `clause_analyses`, `citations`, `hallucinated_citations`, `sub_results`, latencies)",
            "Đối tượng kết quả 7 phần (`actual_route`, `compliance_label`, `clause_analyses`, `citations`, `hallucinated_citations`, `sub_results`, độ trễ)",
        ),
        "deps": (
            "numpy, networkx, rank_bm25, psutil, sentence_transformers (optional), src.legal_corpus, src.providers.llm_router",
            "numpy, networkx, rank_bm25, psutil, sentence_transformers (tùy chọn), src.legal_corpus, src.providers.llm_router",
        ),
        "pos": (
            "Core Adaptive Retrieval, Routing & Grounded Generation Engine",
            "Lõi Truy xuất Thích ứng, Định tuyến & Sinh câu trả lời có kiểm chứng",
        ),
        "usage": (
            "`AdaptiveLegalEngine(use_dense=True).evaluate_document(text, llm_router=router)`",
            "`AdaptiveLegalEngine(use_dense=True).evaluate_document(text, llm_router=router)`",
        ),
        "limits": (
            "Auto-switches to `numpy-tfidf-svd-192` when free RAM < 700 MB; operates on non-production research corpus",
            "Tự chuyển sang `numpy-tfidf-svd-192` khi RAM trống < 700 MB; chạy trên corpus nghiên cứu phi sản xuất",
        ),
    },
    "src/providers/llm_router.py": {
        "purpose": (
            "Unified multi-provider LLM router (Groq, Kaggle Model Proxy, Gemini) with retry, backoff, TPD tracking, and transparent fallback logging",
            "Bộ định tuyến LLM đa nhà cung cấp (Groq, Kaggle Model Proxy, Gemini) hỗ trợ retry, backoff, theo dõi TPD và ghi log fallback minh bạch",
        ),
        "resp": (
            "Executes deterministic `temperature=0` chat completions, tracks prompt/completion tokens & latency, caches daily-exhausted targets, and logs every fallback event",
            "Gọi inference xác định ở `temperature=0`, thống kê token & độ trễ, ghi nhớ model cạn TPD và ghi nhận mọi sự kiện fallback",
        ),
        "inputs": (
            "System/user prompts, `max_tokens`, environment credentials (`.env`, `.env.kaggle`)",
            "Prompt hệ thống/người dùng, `max_tokens`, biến môi trường (`.env`, `.env.kaggle`)",
        ),
        "outputs": (
            "`LLMCallResult` dataclass with text, provider, model, latency, tokens, fallback events",
            "`LLMCallResult` gồm nội dung, provider, model, độ trễ, token và danh sách fallback",
        ),
        "deps": ("httpx, standard library", "httpx, thư viện chuẩn"),
        "pos": ("LLM Provider Abstraction & Resilience Layer", "Tầng trừu tượng hóa & dự phòng nhà cung cấp LLM"),
        "usage": (
            "`MultiProviderLLMRouter().generate(system_prompt=..., user_prompt=...)`",
            "`MultiProviderLLMRouter().generate(system_prompt=..., user_prompt=...)`",
        ),
        "limits": (
            "Requires at least one valid free/configured API key; never fabricates mock responses",
            "Cần tối thiểu một API key hợp lệ; tuyệt đối không trả phản hồi giả lập",
        ),
    },
    "src/legal_corpus.py": {
        "purpose": (
            "Vietnamese legal corpus loader, intent-first Scope Gate (`classify_legal_scope`), and query-specific result filter",
            "Bộ nạp corpus pháp luật VN, Cổng phạm vi ưu tiên ý định (`classify_legal_scope`) và bộ lọc kết quả theo truy vấn",
        ),
        "resp": (
            "Loads verified JSONL records, rejects explicit non-legal intents (coding, math, physics, translation, IT) before labor keywords, and filters low-relevance retrieval hits",
            "Nạp bản ghi JSONL đã kiểm định, từ chối ý định phi pháp lý (lập trình, toán/lý, dịch thuật, CNTT) trước từ khóa lao động và lọc kết quả nhiễu",
        ),
        "inputs": (
            "JSONL corpus path, user query text, retrieval result lists",
            "Đường dẫn corpus JSONL, văn bản truy vấn, danh sách kết quả truy xuất",
        ),
        "outputs": (
            "`list[Chunk]`, `(in_scope: bool, reason: str)`, filtered result list",
            "`list[Chunk]`, `(in_scope: bool, reason: str)`, danh sách kết quả đã lọc",
        ),
        "deps": ("src.integrity, src.prepare", "src.integrity, src.prepare"),
        "pos": ("Corpus Ingestion & Stage-0 Scope Gate", "Nạp Corpus & Cổng Phạm vi Tầng 0"),
        "usage": (
            "`in_scope, reason = classify_legal_scope(query)`",
            "`in_scope, reason = classify_legal_scope(query)`",
        ),
        "limits": (
            "Production loader fails closed when `src.integrity` gates fail",
            "Bộ nạp sản xuất tự khóa fail-closed khi cổng `src.integrity` không đạt",
        ),
    },
    "src/integrity.py": {
        "purpose": (
            "Mandatory fail-closed corpus, provenance, SHA-256, UTF-8/mojibake, and active index manifest integrity gates",
            "Cổng kiểm định toàn vẹn fail-closed bắt buộc cho corpus, truy vết nguồn gốc, SHA-256, UTF-8/mojibake và manifest index",
        ),
        "resp": (
            "Validates `review_state=approved`, eligible `validity_status`, `https://` `source_url`, PDF hash, integer `source_page` bounds, mojibake markers, and snapshot alignment",
            "Kiểm tra `review_state=approved`, `validity_status` hợp lệ, `source_url` HTTPS, mã băm PDF, giới hạn số trang `source_page`, dấu hiệu mojibake và khớp snapshot",
        ),
        "inputs": (
            "Corpus JSONL records, PDF files, index manifests",
            "Bản ghi JSONL corpus, tệp PDF gốc, manifest chỉ mục",
        ),
        "outputs": (
            "`CorpusAudit` / validation error lists; raises on fail-closed violations",
            "`CorpusAudit` / danh sách lỗi; chặn fail-closed khi có vi phạm",
        ),
        "deps": ("pypdf, hashlib, pathlib", "pypdf, hashlib, pathlib"),
        "pos": ("Security & Data Governance Gate", "Cổng Quản trị Dữ liệu & An toàn Pháp lý"),
        "usage": (
            "`validate_production_record(record, root)` / `validate_active_index(...)`",
            "`validate_production_record(record, root)` / `validate_active_index(...)`",
        ),
        "limits": (
            "Never bypassed in production; currently blocks `data/legal_corpus.jsonl` under `DATA-005`",
            "Không bao giờ được bỏ qua trong sản xuất; hiện chặn `data/legal_corpus.jsonl` theo `DATA-005`",
        ),
    },
    "src/retrieval.py": {
        "purpose": (
            "Core BM25, dense MiniLM, and hybrid RRF `Retriever` engine with provision deduplication",
            "Bộ truy xuất lõi `Retriever` hỗ trợ BM25, dense MiniLM và hybrid RRF có khử trùng lặp điều khoản",
        ),
        "resp": (
            "Builds lexical/dense indices over `Chunk` objects, computes top-K ranked lists, and tracks latency in ms",
            "Xây chỉ mục từ khóa/vector trên `Chunk`, tính danh sách Top-K và đo độ trễ theo ms",
        ),
        "inputs": ("`list[Chunk]`, query string, `k`", "`list[Chunk]`, chuỗi truy vấn, `k`"),
        "outputs": ("`RetrievalResult(method, results, latency_ms)`", "`RetrievalResult(method, results, latency_ms)`"),
        "deps": (
            "numpy, rank_bm25, torch/sentence_transformers (optional), src.prepare",
            "numpy, rank_bm25, torch/sentence_transformers (tùy chọn), src.prepare",
        ),
        "pos": ("Core Retrieval Layer", "Tầng Truy xuất Lõi"),
        "usage": ("`Retriever(chunks).hybrid(query, k=5)`", "`Retriever(chunks).hybrid(query, k=5)`"),
        "limits": (
            "Dense mode disabled by default on low-RAM production unless explicitly enabled",
            "Chế độ dense mặc định tắt trên sản xuất RAM thấp nếu không bật tường minh",
        ),
    },
    "src/analysis.py": {
        "purpose": (
            "Multi-provider legal review generator, context expander, and strict 5-section report validator",
            "Bộ sinh báo cáo rà soát pháp lý đa provider, mở rộng ngữ cảnh và kiểm định cấu trúc 5 phần",
        ),
        "resp": (
            "Expands parent/related clauses, routes to Groq/Gemini/Kaggle, repairs formatting drift, validates citations & report contract",
            "Mở rộng điều khoản cha/liên quan, gọi Groq/Gemini/Kaggle, chuẩn hóa định dạng và xác thực trích dẫn/hợp đồng báo cáo",
        ),
        "inputs": (
            "Selected policy text, known facts, retrieved evidence bundle",
            "Nội dung chính sách chọn lọc, dữ kiện đã biết, gói bằng chứng truy xuất",
        ),
        "outputs": (
            "Validated analysis payload with `assessment`, `claims`, `citations`, `analysis_status`",
            "Payload phân tích đã xác thực gồm `assessment`, `claims`, `citations`, `analysis_status`",
        ),
        "deps": (
            "google-genai, openai, src.review_contract, src.analysis_schema, src.providers.*",
            "google-genai, openai, src.review_contract, src.analysis_schema, src.providers.*",
        ),
        "pos": ("Grounded Generation & Post-Validation Layer", "Tầng Sinh câu trả lời & Hậu kiểm"),
        "usage": (
            "`generate_review(selected_text, known_facts, evidence)`",
            "`generate_review(selected_text, known_facts, evidence)`",
        ),
        "limits": (
            "Requires configured LLM credentials unless `LLM_PROVIDER=disabled` (retrieval-only)",
            "Yêu cầu API key hợp lệ trừ khi đặt `LLM_PROVIDER=disabled` (chỉ truy xuất)",
        ),
    },
    "experiments/audited_v2/metrics.py": {
        "purpose": (
            "Unit-tested strict evaluation metrics engine for retrieval, generation, faithfulness, hallucination, and routing",
            "Engine tính metric chặt chẽ có unit-test cho truy xuất, sinh câu trả lời, faithfulness, hallucination và định tuyến",
        ),
        "resp": (
            "Computes Recall@1/3/5/10, Hit@K, MRR, FullCov, Cold/Warm P50/P95, Wilson 95% CI, False Refusal Rate, Citation P/R, True Faithfulness, Hallucination, and 4x4 Routing Confusion Matrix",
            "Tính Recall@1/3/5/10, Hit@K, MRR, FullCov, độ trễ Cold/Warm P50/P95, khoảng tin cậy Wilson 95%, False Refusal, Citation P/R, True Faithfulness, Hallucination và ma trận nhầm lẫn 4x4",
        ),
        "inputs": ("Raw retrieval/generation/routing record lists", "Danh sách bản ghi thô truy xuất/sinh/định tuyến"),
        "outputs": (
            "Verified aggregated metric dictionaries with exact `correct/total` counts",
            "Từ điển chỉ số tổng hợp kèm tỷ số `đúng/tổng` chính xác",
        ),
        "deps": ("numpy, standard library", "numpy, thư viện chuẩn"),
        "pos": ("Evaluation & Scientific Verification Core", "Lõi Đánh giá & Xác minh Khoa học"),
        "usage": (
            "Verified via `uv run pytest tests/test_audited_metrics.py -v`",
            "Xác minh qua `uv run pytest tests/test_audited_metrics.py -v`",
        ),
        "limits": (
            "Strict rules intentionally mark false refusals & API errors as non-faithful (`0`)",
            "Quy tắc nghiêm ngặt cố tình chấm `0` faithfulness cho từ chối sai và lỗi API",
        ),
    },
    "experiments/audited_v2/engine.py": {
        "purpose": (
            "Standardized 10-method + 8-ablation/oracle retrieval & adaptive planning engine with cold/warm cache separation",
            "Engine chuẩn hóa 10 phương pháp + 8 biến thể ablation/oracle tách biệt cold/warm cache",
        ),
        "resp": (
            "Implements NaiveRAG, BM25, Dense, Hybrid RRF, Hybrid+Rerank, LightRAG/MiniRAG/RAP-RAG (Inspired), My_RAG (Original & w/o VN Scope Gate), and 4-action Adaptive Planner with query decomposition",
            "Triển khai NaiveRAG, BM25, Dense, Hybrid RRF, Hybrid+Rerank, LightRAG/MiniRAG/RAP-RAG (Inspired), My_RAG (gốc & không cổng VN) và Adaptive Planner 4 hành động có phân rã câu hỏi",
        ),
        "inputs": (
            "Dataset chunks, offline MiniLM-L12-v2 encoder, query strings",
            "Danh sách chunk dữ liệu, encoder MiniLM-L12-v2 offline, chuỗi truy vấn",
        ),
        "outputs": ("Top-K retrieved evidence & route label", "Bằng chứng Top-K và nhãn route"),
        "deps": (
            "numpy, networkx, rank_bm25, sentence_transformers, src.legal_corpus",
            "numpy, networkx, rank_bm25, sentence_transformers, src.legal_corpus",
        ),
        "pos": ("Controlled Experimental Benchmark Engine", "Engine Thực nghiệm Đối chứng Chuẩn hóa"),
        "usage": (
            "Invoked by `experiments/audited_v2/run_full_audited_benchmark.py`",
            "Được gọi bởi `experiments/audited_v2/run_full_audited_benchmark.py`",
        ),
        "limits": (
            "Graph baselines are local NetworkX `(Inspired)` reproductions, not official GraphRAG/LightRAG packages",
            "Các baseline đồ thị là bản tái hiện `(Inspired)` cục bộ bằng NetworkX",
        ),
    },
    "experiments/audited_v2/run_full_audited_benchmark.py": {
        "purpose": (
            "Master Audited v2 runner for 10-method ReguLens-VN, 8-variant Ablation, and 4-dataset Cross-Domain benchmarks",
            "Script thực nghiệm tổng Audited v2 cho 10 phương pháp ReguLens-VN, 8 biến thể Ablation và 4 tập Cross-Domain",
        ),
        "resp": (
            "Measures cold/warm latency without cache pollution, runs single-backbone strict-parity E2E & cross-family blind judging, saves verified JSON logs",
            "Đo độ trễ cold/warm không nhiễm cache, chạy E2E một backbone cố định & giám khảo ẩn danh chéo họ, xuất raw JSON",
        ),
        "inputs": (
            "`Datasat_in_my_RAG/golden_qa.json`, research corpus, optional external datasets, `GROQ_API_KEY`",
            "`Datasat_in_my_RAG/golden_qa.json`, corpus nghiên cứu, tập SOTA ngoài (tùy chọn), `GROQ_API_KEY`",
        ),
        "outputs": (
            "`domain_regulens_results.json`, `routing_audit_test90.json`, `cross_domain_4datasets.json`",
            "`domain_regulens_results.json`, `routing_audit_test90.json`, `cross_domain_4datasets.json`",
        ),
        "deps": ("httpx, psutil, dotenv, experiments.audited_v2.*", "httpx, psutil, dotenv, experiments.audited_v2.*"),
        "pos": ("End-to-End Experiment Orchestration", "Điều phối Thực nghiệm Toàn trình"),
        "usage": (
            "`uv run python experiments/audited_v2/run_full_audited_benchmark.py`",
            "`uv run python experiments/audited_v2/run_full_audited_benchmark.py`",
        ),
        "limits": (
            "Free Groq quota (100 RPD/model) bounds live E2E sample size; full retrieval runs locally on all 479 queries",
            "Hạn mức Groq miễn phí (100 RPD/model) giới hạn cỡ mẫu E2E; toàn bộ 479 câu truy xuất chạy cục bộ",
        ),
    },
}


def _classify_generic(rel: str) -> dict[str, tuple[str, str]]:
    p = Path(rel)
    parts = p.parts
    top = parts[0] if parts else ""
    if top == ".github":
        return {
            "purpose": (
                "GitHub automation / community governance template",
                "Tự động hóa CI GitHub / mẫu quản trị mã nguồn mở",
            ),
            "resp": (
                "Enforces CI checks or standardizes bug/research issue & PR submissions",
                "Chạy kiểm định CI tự động hoặc chuẩn hóa mẫu issue/PR",
            ),
            "inputs": ("Repository commits, PR metadata", "Commit mã nguồn, thông tin PR"),
            "outputs": ("CI pass/fail checks or structured GitHub issues", "Kết quả CI hoặc issue/PR chuẩn hóa"),
            "deps": ("GitHub Actions / uv", "GitHub Actions / uv"),
            "pos": ("CI/CD & Open-Source Governance", "Tầng CI/CD & Quản trị Cộng đồng"),
            "usage": ("Triggered automatically on GitHub push/PR", "Tự động kích hoạt khi push/PR lên GitHub"),
            "limits": (
                "CI runs offline pytest (`REGULENS_LIVE_LLM=0`)",
                "CI chạy pytest offline (`REGULENS_LIVE_LLM=0`)",
            ),
        }
    if top == "src":
        return {
            "purpose": (
                f"Core library module `{p.stem}` in ReguLens VN",
                f"Module lõi `{p.stem}` thuộc thư viện ReguLens VN",
            ),
            "resp": (
                "Implements reusable ingestion, schema, provider, observability, or SFT pipeline logic",
                "Triển khai logic tái sử dụng cho thu thập, schema, provider, quan sát hoặc SFT",
            ),
            "inputs": (
                "Structured Python dicts, records, or configuration env vars",
                "Từ điển Python, bản ghi hoặc biến môi trường cấu hình",
            ),
            "outputs": (
                "Validated Python objects, parsed clauses, or provider responses",
                "Đối tượng Python đã kiểm định, điều khoản trích xuất hoặc phản hồi provider",
            ),
            "deps": (
                "Python 3.11 stdlib & `pyproject.toml` runtime deps",
                "Python 3.11 stdlib & phụ thuộc trong `pyproject.toml`",
            ),
            "pos": ("Core Application Library (`src/`)", "Thư viện Ứng dụng Lõi (`src/`)"),
            "usage": (
                f"Imported via `from {'.'.join(p.with_suffix('').parts)} import ...`",
                f"Import qua `from {'.'.join(p.with_suffix('').parts)} import ...`",
            ),
            "limits": (
                "CPU-only safe; optional SFT/provider paths require corresponding extras/keys",
                "An toàn CPU-only; nhánh SFT/provider cần extras/API key tương ứng",
            ),
        }
    if top == "tests":
        if p.suffix == ".txt":
            return {
                "purpose": (
                    f"Vietnamese labour-law compliance test fixture `{p.name}`",
                    f"Tệp kiểm thử tuân thủ pháp luật lao động `{p.name}`",
                ),
                "resp": (
                    "Provides UTF-8 NFC scenario input for FAST/BALANCED/DEEP/Holdout evaluation",
                    "Cung cấp kịch bản đầu vào UTF-8 NFC cho đánh giá FAST/BALANCED/DEEP/Holdout",
                ),
                "inputs": ("None (static test fixture)", "Không có (dữ liệu kiểm thử tĩnh)"),
                "outputs": (
                    "Read by `tests/test_15_suite_adaptive.py` and benchmark runner",
                    "Được đọc bởi `tests/test_15_suite_adaptive.py` và script benchmark",
                ),
                "deps": ("`ground_truth.json`", "`ground_truth.json`"),
                "pos": ("Compliance Test Fixture", "Dữ liệu mẫu Kiểm thử Tuân thủ"),
                "usage": (
                    "`REGULENS_LIVE_LLM=0 uv run pytest tests/test_15_suite_adaptive.py`",
                    "`REGULENS_LIVE_LLM=0 uv run pytest tests/test_15_suite_adaptive.py`",
                ),
                "limits": (
                    "Immutable benchmark input; never hardcode filenames in `src/`",
                    "Đầu vào kiểm thử bất biến; không nhận diện tên tệp trong `src/`",
                ),
            }
        return {
            "purpose": (
                f"Automated pytest verification module `{p.name}`",
                f"Module kiểm thử tự động pytest `{p.name}`",
            ),
            "resp": (
                "Verifies unit, integration, integrity gate, metrics, dataset, or end-to-end invariants",
                "Kiểm định bất biến unit, tích hợp, cổng toàn vẹn, metric, dữ liệu hoặc end-to-end",
            ),
            "inputs": (
                "Synthetic fixtures, local datasets, or mocked providers",
                "Dữ liệu mẫu, tập kiểm thử cục bộ hoặc provider giả lập",
            ),
            "outputs": ("Pytest pass/fail/skip assertions", "Kết quả pass/fail/skip của pytest"),
            "deps": ("pytest, src.*", "pytest, src.*"),
            "pos": ("Quality Assurance & Regression Suite", "Bộ Đảm bảo Chất lượng & Hồi quy"),
            "usage": (f"`REGULENS_LIVE_LLM=0 uv run pytest {rel}`", f"`REGULENS_LIVE_LLM=0 uv run pytest {rel}`"),
            "limits": (
                "Strict production-corpus tests skip while `DATA-005` blocks production index",
                "Các test production corpus tự bỏ qua khi `DATA-005` còn khóa",
            ),
        }
    if top == "scripts":
        return {
            "purpose": (f"CLI utility / pipeline script `{p.name}`", f"Script CLI / tiện ích đường ống `{p.name}`"),
            "resp": (
                "Automates corpus auditing, OCR/extraction, manifest sync, benchmarking, or memory verification",
                "Tự động hóa kiểm toán corpus, OCR/trích xuất, đồng bộ manifest, benchmark hoặc kiểm tra bộ nhớ",
            ),
            "inputs": ("CLI arguments, `data/`, `results/`, `.env`", "Tham số CLI, `data/`, `results/`, `.env`"),
            "outputs": (
                "Audit JSON/MD reports, benchmark artifacts, or verification exit codes",
                "Báo cáo kiểm toán JSON/MD, artifact benchmark hoặc mã thoát xác minh",
            ),
            "deps": (
                "`pyproject.toml` runtime (or `--extra ocr` for OCR scripts)",
                "Phụ thuộc trong `pyproject.toml` (hoặc `--extra ocr` cho script OCR)",
            ),
            "pos": ("Operational & Research CLI (`scripts/`)", "Tầng CLI Vận hành & Nghiên cứu (`scripts/`)"),
            "usage": (f"`uv run python {rel}`", f"`uv run python {rel}`"),
            "limits": (
                "Never mutates immutable source PDFs or auto-promotes unreviewed candidates",
                "Không sửa PDF gốc bất biến và không tự động duyệt candidate",
            ),
        }
    if top in {"experiments", "eval"}:
        return {
            "purpose": (
                f"Experimental / evaluation artifact `{p.name}`",
                f"Artifact thực nghiệm / đánh giá `{p.name}`",
            ),
            "resp": (
                "Runs reproducible benchmarks or stores verified raw logs, CSV tables, LaTeX tables, and figures",
                "Chạy benchmark tái lập hoặc lưu raw log, bảng CSV, bảng LaTeX và biểu đồ đã kiểm chứng",
            ),
            "inputs": (
                "Frozen datasets, cached embeddings, fixed LLM configs",
                "Tập dữ liệu cố định, embedding cache, cấu hình LLM cố định",
            ),
            "outputs": (
                "JSON raw logs, CSV summaries, `.tex` tables, `.png` figures, `.md` reports",
                "Raw JSON, CSV tổng hợp, bảng `.tex`, biểu đồ `.png`, báo cáo `.md`",
            ),
            "deps": (
                "`experiments.audited_v2.*`, `src.*`, `matplotlib`",
                "`experiments.audited_v2.*`, `src.*`, `matplotlib`",
            ),
            "pos": ("Evaluation & Scientific Reporting Layer", "Tầng Đánh giá & Báo cáo Khoa học"),
            "usage": (
                f"Inspect or execute via `uv run python {rel}`"
                if p.suffix == ".py"
                else f"Inspect verified artifact `{rel}`",
                f"Chạy qua `uv run python {rel}`" if p.suffix == ".py" else f"Đọc artifact đã xác minh `{rel}`",
            ),
            "limits": (
                "Historical logs are preserved read-only; never edit measured numbers manually",
                "Giữ nguyên raw log lịch sử; không chỉnh sửa số liệu thủ công",
            ),
        }
    if top in {"data", "Datasat_in_my_RAG", "results", "evidence"}:
        return {
            "purpose": (f"Dataset / benchmark artifact `{p.name}`", f"Tệp dữ liệu / minh chứng benchmark `{p.name}`"),
            "resp": (
                "Stores legal corpus records, QA ground truth, evaluation evidence, or benchmark summaries",
                "Lưu bản ghi pháp luật, ground truth QA, minh chứng đánh giá hoặc bảng tổng hợp",
            ),
            "inputs": (
                "Upstream official statutes or verified evaluation pipeline runs",
                "Văn bản pháp luật chính thức hoặc lượt chạy đánh giá xác minh",
            ),
            "outputs": (
                "Consumed by retrieval, tests, and reporting scripts",
                "Đầu vào cho truy xuất, kiểm thử và tổng hợp báo cáo",
            ),
            "deps": ("UTF-8 NFC JSON/JSONL/CSV/Markdown format", "Định dạng UTF-8 NFC JSON/JSONL/CSV/Markdown"),
            "pos": ("Data & Verified Evidence Store", "Kho Dữ liệu & Bằng chứng Xác minh"),
            "usage": (
                "Read-only artifact; validate via `tests/test_dataset_and_resource_validation.py`",
                "Artifact chỉ đọc; kiểm định qua `tests/test_dataset_and_resource_validation.py`",
            ),
            "limits": (
                "Research artifacts are isolated from fail-closed production corpus (`DATA-005`)",
                "Artifact nghiên cứu tách biệt hoàn toàn với corpus sản xuất (`DATA-005`)",
            ),
        }
    if top in {"docs", "report"}:
        return {
            "purpose": (f"Project / research documentation `{p.name}`", f"Tài liệu dự án / nghiên cứu `{p.name}`"),
            "resp": (
                "Documents system architecture, methodology, dataset cards, persistent memory, or academic reports",
                "Mô tả kiến trúc, phương pháp luận, thẻ dữ liệu, bộ nhớ dự án hoặc báo cáo khoa học",
            ),
            "inputs": (
                "Verified code, dataset audits, and benchmark outputs",
                "Mã nguồn, kiểm toán dữ liệu và kết quả thực nghiệm đã xác minh",
            ),
            "outputs": (
                "Human- and AI-readable documentation / LaTeX",
                "Tài liệu cho người đọc, nhà nghiên cứu và AI agent",
            ),
            "deps": ("Markdown / Mermaid / LaTeX", "Markdown / Mermaid / LaTeX"),
            "pos": ("Documentation & Institutional Memory Layer", "Tầng Tài liệu & Bộ nhớ Dự án"),
            "usage": (
                f"Read `{rel}`; validate memory via `uv run python scripts/memory_check.py`",
                f"Đọc `{rel}`; kiểm tra bộ nhớ qua `uv run python scripts/memory_check.py`",
            ),
            "limits": (
                "Must stay synchronized with actual verified code and command outputs",
                "Phải luôn đồng bộ với mã nguồn thực tế và kết quả lệnh xác minh",
            ),
        }
    return {
        "purpose": (
            f"Repository root configuration / report `{p.name}`",
            f"Tệp cấu hình / báo cáo gốc của kho `{p.name}`",
        ),
        "resp": (
            "Defines dependency locks, open-source governance, licensing, citations, or executive benchmark reports",
            "Định nghĩa khóa phụ thuộc, quản trị mã nguồn mở, bản quyền, trích dẫn hoặc báo cáo tổng hợp",
        ),
        "inputs": (
            "Project metadata and verified experimental results",
            "Siêu dữ liệu dự án và kết quả thực nghiệm đã kiểm chứng",
        ),
        "outputs": (
            "Reproducible environment setup and public GitHub documentation",
            "Môi trường tái lập và tài liệu công khai trên GitHub",
        ),
        "deps": ("uv / git / Markdown / TOML / YAML", "uv / git / Markdown / TOML / YAML"),
        "pos": ("Repository Root & Governance", "Gốc Kho mã nguồn & Quản trị"),
        "usage": (f"Inspect `{rel}` at repository root", f"Đọc `{rel}` tại thư mục gốc"),
        "limits": (
            "Never store secrets or unverified metrics in root configuration/reports",
            "Không lưu khóa bí mật hoặc số liệu chưa kiểm chứng",
        ),
    }


def main() -> int:
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"], text=True, cwd=ROOT
    ).splitlines()
    # Keep all meaningful files; summarize repetitive per-test evidence/PDF files cleanly by directory + list core entries
    en_lines = [
        "# ReguLens VN — Complete File Registry (English)\n",
        "> Auto-synchronized from the non-ignored repository tree via `scripts/generate_file_registry.py`. Covers every core source module, configuration, test, script, experiment, dataset, and documentation file.\n",
        "## 1. Core Architectural & Research Files (Detailed 9-Field Registry)\n",
        "| File Path | Purpose | Responsibilities | Inputs | Outputs | Dependencies | Pipeline Position | Usage | Limitations |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    vi_lines = [
        "# ReguLens VN — Danh Mục Đăng Ký Tệp Đầy Đủ (Tiếng Việt)\n",
        "> Đồng bộ tự động từ cây thư mục hợp lệ qua `scripts/generate_file_registry.py`. Bao phủ đầy đủ mã nguồn lõi, cấu hình, kiểm thử, script, thực nghiệm, tập dữ liệu và tài liệu.\n",
        "## 1. Các tệp Kiến trúc & Nghiên cứu Lõi (Đầy đủ 9 trường bắt buộc)\n",
        "| Đường dẫn | Mục đích | Chức năng | Đầu vào | Đầu ra | Phụ thuộc | Vị trí Pipeline | Hướng dẫn sử dụng | Hạn chế quan trọng |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for rel in sorted(CURATED):
        if not (ROOT / rel).exists():
            continue
        meta = CURATED[rel]
        en_lines.append(
            f"| `{rel}` | {meta['purpose'][0]} | {meta['resp'][0]} | {meta['inputs'][0]} | {meta['outputs'][0]} | {meta['deps'][0]} | {meta['pos'][0]} | {meta['usage'][0]} | {meta['limits'][0]} |"
        )
        vi_lines.append(
            f"| `{rel}` | {meta['purpose'][1]} | {meta['resp'][1]} | {meta['inputs'][1]} | {meta['outputs'][1]} | {meta['deps'][1]} | {meta['pos'][1]} | {meta['usage'][1]} | {meta['limits'][1]} |"
        )

    en_lines.append("\n## 2. Complete Repository File Index (All Pushable Meaningful Files)\n")
    en_lines.append(
        "| File Path | Purpose | Responsibilities | Inputs | Outputs | Dependencies | Pipeline Position | Usage | Limitations |"
    )
    en_lines.append("|---|---|---|---|---|---|---|---|---|")

    vi_lines.append("\n## 2. Chỉ mục Toàn bộ Tệp trong Kho (Mọi tệp hợp lệ)\n")
    vi_lines.append(
        "| Đường dẫn | Mục đích | Chức năng | Đầu vào | Đầu ra | Phụ thuộc | Vị trí Pipeline | Hướng dẫn sử dụng | Hạn chế quan trọng |"
    )
    vi_lines.append("|---|---|---|---|---|---|---|---|---|")

    count = 0
    for rel in sorted(files):
        if rel in CURATED:
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        meta = _classify_generic(rel)
        en_lines.append(
            f"| `{rel}` | {meta['purpose'][0]} | {meta['resp'][0]} | {meta['inputs'][0]} | {meta['outputs'][0]} | {meta['deps'][0]} | {meta['pos'][0]} | {meta['usage'][0]} | {meta['limits'][0]} |"
        )
        vi_lines.append(
            f"| `{rel}` | {meta['purpose'][1]} | {meta['resp'][1]} | {meta['inputs'][1]} | {meta['outputs'][1]} | {meta['deps'][1]} | {meta['pos'][1]} | {meta['usage'][1]} | {meta['limits'][1]} |"
        )
        count += 1

    (OUT_DIR / "FILE_REGISTRY.md").write_text("\n".join(en_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "FILE_REGISTRY.vi.md").write_text("\n".join(vi_lines) + "\n", encoding="utf-8")
    print(
        f"Generated bilingual FILE_REGISTRY for {len(CURATED)} curated + {count} indexed = {len(CURATED) + count} total files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
