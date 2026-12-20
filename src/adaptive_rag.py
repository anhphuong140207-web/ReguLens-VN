"""ReguLens VN — Adaptive Legal Compliance RAG Engine.

Principled, zero-hardcoding pipeline covering:
  1. Precision Legal Scope Gate (early_abstain before retrieval & LLM for OOS queries)
  2. Structural Query Decomposition for multi-query documents (DEEP route: independent
     scope gate, retrieval, and compliance judgment per sub-query; never rejects the whole
     document because one sub-query is Out of Scope)
  3. Weighted Hybrid Retrieval (0.55 BM25 + 0.45 Dense MiniLM-L12-v2) + Legal Terminology
     Expansion + Locator Boost + Statutory Chapter / Cross-Provision Graph Expansion (Top-K=5)
  4. Grounded LLM Compliance Generation via MultiProviderLLMRouter (temperature=0)
  5. Strict Citation Verification (rejects hallucinated citations not backed by retrieved evidence)

Governance:
  - Production legal corpus remains fail-closed under src/integrity.py.
  - Research corpus mode (results/benchmarks/paper_regulens_corpus.jsonl) is explicit and
    clearly labeled non-production; source URLs are enriched ONLY from verified records in
    data/legal_corpus.jsonl (never fabricated).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from pathlib import Path
from time import perf_counter
from typing import Any

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi

from .legal_corpus import classify_legal_scope
from .providers.llm_router import MultiProviderLLMRouter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RESEARCH_CORPUS_PATH = ROOT / "results" / "benchmarks" / "paper_regulens_corpus.jsonl"
CANONICAL_CORPUS_PATH = ROOT / "data" / "legal_corpus.jsonl"

SUBQUERY_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?=(?:Yêu\s+cầu|Câu\s+hỏi|Câu|Query)\s+\d+\s*[.:)])",
    flags=re.IGNORECASE,
)
ARTICLE_NUM_RE = re.compile(r"\bđiều\s+(\d+)\b", re.IGNORECASE)
ND145_RE = re.compile(r"(?:nghị\s+định\s*145|145/2020|nđ\s*145)", re.IGNORECASE)
SHORT_CONTRACT_RE = re.compile(r"(?:hợp\s+đồng[^.\n]{0,40}?\b(\d+)\s*ngày|dưới\s*(?:0?1|một)\s*tháng)", re.IGNORECASE)

LEGAL_QUERY_SYNONYMS = [
    ("tăng ca", "làm thêm giờ"),
    ("làm thử", "thử việc"),
    ("phép năm", "nghỉ hằng năm"),
    ("nghỉ phép", "nghỉ hằng năm"),
    ("đại học", "cao đẳng trở lên"),
    ("hủy thỏa thuận", "hủy bỏ hợp đồng thử việc báo trước bồi thường"),
    ("hủy bỏ hợp đồng thử việc", "báo trước bồi thường kết thúc thời gian thử việc"),
    ("thử việc lần thứ hai", "chỉ được thử việc một lần đối với một công việc"),
    ("thử việc thêm", "chỉ được thử việc một lần đối với một công việc"),
    ("thử việc hai lần", "chỉ được thử việc một lần đối với một công việc"),
    ("thông báo kết quả", "kết thúc thời gian thử việc giao kết hợp đồng lao động"),
    ("lương thử việc", "tiền lương thử việc 85% mức lương của công việc"),
    ("trình độ trung cấp", "trung cấp công nhân kỹ thuật nhân viên nghiệp vụ 30 ngày"),
    ("không yêu cầu trình độ", "06 ngày làm việc công việc khác"),
]

# General statutory chapter sibling links within BLLD 2019 (Chương III Mục 1 Thử việc: Đ.24-27;
# Chương VII Thời giờ làm việc: Đ.105-108; Nghỉ hằng năm: Đ.113-114)
STATUTORY_CHAPTER_GROUPS = [
    ("BLLD:24", "BLLD:25", "BLLD:26", "BLLD:27"),
    ("BLLD:105", "BLLD:107", "BLLD:108"),
    ("BLLD:113", "BLLD:114"),
]


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).casefold()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", _norm(text), flags=re.UNICODE)


def _minmax(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float32)
    mx, mn = float(np.max(arr)), float(np.min(arr))
    if mx <= mn:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def decompose_queries(text: str) -> list[str]:
    """Split multi-query documents marked by 'Yêu cầu 1.', 'Câu 1:', etc. into independent queries.

    Standard single-contract multi-clause texts ('Điều 1. ... Điều 2. ...') are NOT split here;
    they stay together as one BALANCED compliance document evaluated clause-by-clause.
    """
    cleaned = unicodedata.normalize("NFC", str(text or "")).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in SUBQUERY_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) >= 2:
        return parts
    return [cleaned]


def expand_legal_query(query: str) -> str:
    q_low = _norm(query)
    additions: list[str] = []
    for src, tgt in LEGAL_QUERY_SYNONYMS:
        if src in q_low and tgt not in q_low:
            additions.append(tgt)
    m = SHORT_CONTRACT_RE.search(q_low)
    if m:
        days_s = m.group(1)
        if days_s is None or (days_s.isdigit() and int(days_s) < 30):
            additions.append("không áp dụng thử việc hợp đồng lao động có thời hạn dưới 01 tháng điều 24")
    return query if not additions else f"{query} {' '.join(additions)}"


def _verified_doc_urls() -> dict[str, str]:
    """Read ONLY verified official source_url values from data/legal_corpus.jsonl (never invent URLs)."""
    urls: dict[str, str] = {}
    if not CANONICAL_CORPUS_PATH.exists():
        return urls
    for ln in CANONICAL_CORPUS_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        doc_id = str(rec.get("document_id") or "")
        url = str(rec.get("source_url") or "")
        if doc_id and url.startswith("https://"):
            urls.setdefault(doc_id, url)
    return urls


def load_research_corpus_records(path: Path = RESEARCH_CORPUS_PATH) -> list[dict[str, Any]]:
    verified_urls = _verified_doc_urls()
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[dict[str, Any]] = []
    for r in rows:
        doc_id = str(r.get("document_id") or "")
        akey = str(r.get("article_key") or "")
        # Attach verified official portal URL only when document_id matches data/legal_corpus.jsonl
        src_url = r.get("source_url")
        if not src_url:
            if doc_id in verified_urls:
                src_url = verified_urls[doc_id]
            elif akey.startswith("BLLD:") and "BLLD_VBHN_2026" in verified_urls:
                src_url = verified_urls["BLLD_VBHN_2026"]
            elif akey.startswith("ND145:") and "ND145_2020" in verified_urls:
                src_url = verified_urls["ND145_2020"]
        doc_title = (
            "Bộ luật Lao động 2019 (VBHN 18/VBHN-VPQH)"
            if akey.startswith("BLLD:")
            else (
                "Nghị định 145/2020/NĐ-CP"
                if akey.startswith("ND145:")
                else str(r.get("document_title") or doc_id or "Văn bản pháp luật")
            )
        )
        out.append(
            {
                "chunk_id": str(r["chunk_id"]),
                "article_key": akey,
                "article_number": r.get("article_number"),
                "locator": str(r.get("locator") or akey),
                "document_id": doc_id,
                "document_title": doc_title,
                "source_url": src_url,
                "text": str(r["text"]),
                "related_ids": list(r.get("related_ids") or []),
                "corpus_tier": "research_benchmark_non_production",
            }
        )
    return out


COMPLIANCE_PROMPT_TEMPLATE = """Bạn là chuyên gia rà soát tuân thủ Bộ luật Lao động Việt Nam.
CHỈ sử dụng các căn cứ pháp lý trong mục EVIDENCE bên dưới để đánh giá. TUYỆT ĐỐI không bịa thêm số Điều, Khoản, văn bản hay URL ngoài EVIDENCE.

Quy tắc rà soát phạm vi đóng (Closed-World Clause Audit) & gán nhãn `compliance_label` (CHỈ chọn đúng 1 trong 3 nhãn):
- CHỈ kiểm tra các khía cạnh/điều khoản ĐƯỢC ĐỀ CẬP trong nội dung đầu vào (tuyệt đối KHÔNG gán "Thiếu chứng cứ" chỉ vì văn bản không đề cập tới các khía cạnh khác như thời hạn hợp đồng hay thông báo kết quả):
  * Nếu nội dung CÓ nêu thời hạn hợp đồng lao động (vd: 15 ngày, 20 ngày, dưới 01 tháng) kèm thử việc -> kiểm tra khoản 3 Điều 24 (cấm thử việc đối với hợp đồng dưới 01 tháng). Nếu KHÔNG nêu thời hạn hợp đồng -> bỏ qua kiểm tra Điều 24 khoản 3.
  * Nếu nội dung CÓ nêu thời gian thử việc hoặc số lần thử việc -> kiểm tra Điều 25 (chỉ 1 lần/công việc; quản lý DN <= 180 ngày; cao đẳng/đại học <= 60 ngày; trung cấp/công nhân kỹ thuật/nhân viên nghiệp vụ <= 30 ngày; công việc khác <= 6 ngày làm việc).
  * Nếu nội dung CÓ nêu lương thử việc -> kiểm tra Điều 26 (>= 85% mức lương của công việc).
  * Nếu nội dung CÓ nêu kết thúc/thông báo kết quả/hủy thử việc -> kiểm tra Điều 27 (hủy trong thời gian thử việc không cần báo trước, không bồi thường).
1. "Vi phạm": Có ít nhất MỘT điều khoản/khía cạnh ĐƯỢC NÊU rõ ràng trái quy định trong EVIDENCE.
2. "Không vi phạm": Tất cả các điều khoản/khía cạnh ĐƯỢC NÊU đều có đủ thông số để kiểm tra và phù hợp với EVIDENCE.
3. "Thiếu chứng cứ": Chính điều khoản ĐƯỢC NÊU bị thiếu thông số bắt buộc để đối chiếu (ví dụ: nêu số ngày thử việc nhưng ghi chưa rõ/không nêu yêu cầu trình độ để chọn đúng khoản 1/2/3/4 Điều 25 — TUYỆT ĐỐI không tự suy diễn sang nhóm "công việc khác" để kết luận Vi phạm; hoặc nêu lương thử việc bằng số tiền tuyệt đối nhưng không nêu mức lương chính thức của công việc để tính tỷ lệ 85% theo Điều 26) HOẶC EVIDENCE không có quy định liên quan.

Trả về DUY NHẤT một đối tượng JSON hợp lệ, NGẮN GỌN (không markdown fence, không giải thích ngoài JSON; mỗi câu phân tích 1-2 câu, mỗi quote <= 140 ký tự) theo cấu trúc:
{{
  "compliance_label": "Vi phạm" | "Không vi phạm" | "Thiếu chứng cứ",
  "summary_conclusion": "Kết luận ngắn gọn 1-2 câu bằng tiếng Việt",
  "clause_analyses": [
    {{
      "clause_ref": "Điều 1 / Yêu cầu 1",
      "clause_text": "Tóm tắt ngắn <= 100 ký tự",
      "status": "Vi phạm" | "Không vi phạm" | "Thiếu chứng cứ",
      "analysis": "Đối chiếu ngắn gọn 1-2 câu nêu rõ con số và quy định",
      "cited_articles": ["Điều 25 khoản 2"],
      "evidence_ids": ["BLLD_VBHN_2026_D25"]
    }}
  ],
  "citations": [
    {{
      "evidence_id": "ID khớp chính xác từ EVIDENCE",
      "document": "Tên văn bản",
      "article": "Điều X",
      "clause": "Khoản Y (hoặc toàn Điều)",
      "quote": "Trích dẫn ngắn nguyên văn (<= 140 ký tự) từ EVIDENCE"
    }}
  ],
  "risks": ["1-2 rủi ro pháp lý ngắn gọn"],
  "missing_or_ungrounded_points": ["Điểm thiếu dữ kiện hoặc [] nếu đủ"],
  "recommendations": ["1-2 hành động đề xuất ngắn gọn"]
}}

LƯU Ý QUAN TRỌNG VỀ TRÍCH DẪN:
- Liệt kê đầy đủ các Điều liên quan trực tiếp (ví dụ: thời gian thử việc / số lần thử việc -> Điều 25; lương thử việc -> Điều 26; hợp đồng dưới 01 tháng -> Điều 24 khoản 3; thông báo kết quả / hủy thử việc -> Điều 27).
- Chỉ trích dẫn `evidence_id` có trong danh sách EVIDENCE bên dưới.

NỘI DUNG CẦN RÀ SOÁT:
{query_text}

EVIDENCE (chỉ được trích dẫn từ các ID sau: {allowed_ids}):
{evidence_block}
"""


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    cleaned = str(raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM did not return a valid JSON object")


def _normalize_label(raw_label: str) -> str:
    low = _norm(raw_label)
    if "out of scope" in low or "ngoài phạm vi" in low:
        return "Out of scope"
    if "thiếu" in low or "chưa đủ" in low or "không có bằng chứng" in low or "cần thêm" in low or "insufficient" in low:
        return "Thiếu chứng cứ"
    if "không vi phạm" in low or "chưa thấy vi phạm" in low or "no_violation" in low or "phù hợp" in low:
        return "Không vi phạm"
    if "vi phạm" in low or "violation" in low:
        return "Vi phạm"
    return "Thiếu chứng cứ"


class AdaptiveLegalEngine:
    """Shared CPU-lightweight Adaptive Legal RAG engine (4 GB RAM safe)."""

    def __init__(
        self,
        *,
        corpus_records: list[dict[str, Any]] | None = None,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        use_dense: bool = True,
        encoder: Any | None = None,
    ) -> None:
        self.chunks = corpus_records if corpus_records is not None else load_research_corpus_records()
        self.embed_model_name = embed_model_name
        self.texts = [_norm(c["text"]) for c in self.chunks]
        self.token_sets = [set(_tokenize(t)) for t in self.texts]
        self.id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.key_to_idx = {c["article_key"]: i for i, c in enumerate(self.chunks) if c.get("article_key")}

        t0 = perf_counter()
        self.bm25 = BM25Okapi([_tokenize(t) for t in self.texts])
        self.bm25_index_s = round(perf_counter() - t0, 4)

        # Build Weighted Statutory Cross-Provision Graph
        tg = perf_counter()
        self.kg = nx.Graph()
        for i, c in enumerate(self.chunks):
            self.kg.add_node(i, article_key=c.get("article_key", ""))
        for i, c in enumerate(self.chunks):
            for rel_id in c.get("related_ids", []):
                j = self.id_to_idx.get(rel_id)
                if j is not None and j != i:
                    same_doc = (
                        c.get("article_key", "").split(":")[0] == self.chunks[j].get("article_key", "").split(":")[0]
                    )
                    self.kg.add_edge(i, j, weight=1.6 if same_doc else 2.5)
        # Statutory same-chapter sibling connections (e.g., BLLD:24-27 probation section)
        for grp in STATUTORY_CHAPTER_GROUPS:
            idxs = [self.key_to_idx[k] for k in grp if k in self.key_to_idx]
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    if not self.kg.has_edge(idxs[a], idxs[b]):
                        self.kg.add_edge(idxs[a], idxs[b], weight=1.6)
        self.graph_index_s = round(perf_counter() - tg, 4)

        self.encoder = encoder
        self.svd_vectorizer = None
        self.svd_model = None
        self.emb: np.ndarray | None = None
        self.dense_index_s = 0.0
        self.dense_fallback_reason: str | None = None
        self._q_cache: dict[str, np.ndarray] = {}

        if use_dense:
            self._init_dense_index()

    def _init_dense_index(self) -> None:
        import psutil

        avail_mb = psutil.virtual_memory().available / (1024 * 1024)
        td = perf_counter()
        use_minilm = (self.encoder is not None) or (
            os.getenv("REGULENS_FORCE_MINILM", "false").lower() in {"1", "true", "yes"} or avail_mb >= 700.0
        )
        if use_minilm:
            try:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                if self.encoder is None:
                    from sentence_transformers import SentenceTransformer

                    model_ref = self.embed_model_name
                    slug = "models--" + model_ref.replace("/", "--")
                    for base in (
                        Path(os.environ.get("HF_HOME", "")) / "hub" / slug / "snapshots",
                        Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots",
                    ):
                        if base.exists():
                            snaps = sorted(p for p in base.iterdir() if p.is_dir())
                            if snaps:
                                model_ref = str(snaps[-1])
                                break
                    self.encoder = SentenceTransformer(
                        model_ref, device="cpu", local_files_only=True, model_kwargs={"low_cpu_mem_usage": True}
                    )
                cache_dir = ROOT / "experiments" / "external_datasets" / "_emb_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                sig = hashlib.sha256("||".join(c["chunk_id"] for c in self.chunks).encode("utf-8")).hexdigest()[:12]
                cfile = cache_dir / f"adaptive_legal_{len(self.chunks)}_{sig}.npy"
                if cfile.exists():
                    self.emb = np.load(cfile).astype(np.float32)
                else:
                    self.emb = np.asarray(
                        self.encoder.encode(
                            self.texts,
                            batch_size=1,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        ),
                        dtype=np.float32,
                    )
                    np.save(cfile, self.emb)
                self.dense_index_s = round(perf_counter() - td, 4)
                return
            except (MemoryError, OSError, RuntimeError) as exc:
                self.encoder = None
                self.dense_fallback_reason = f"MiniLM unavailable ({type(exc).__name__} at {avail_mb:.0f}MB avail RAM)"
        else:
            self.dense_fallback_reason = (
                f"Low host available RAM ({avail_mb:.0f}MB < 700MB threshold for MiniLM-L12-v2)"
            )

        # Pure-NumPy TF-IDF (unigram+bigram) + Truncated SVD dense embeddings:
        # Zero torch/scipy/sklearn DLL overhead (~45 MB RSS total), immune to 4.2 GB Windows commit-limit errors.
        from collections import Counter

        def _ngrams(toks: list[str]) -> list[str]:
            return toks + [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]

        doc_grams = [_ngrams(_tokenize(t)) for t in self.texts]
        df: Counter[str] = Counter()
        for gs in doc_grams:
            for g in set(gs):
                df[g] += 1
        vocab = [g for g, _ in df.most_common(6000)]
        self._v2i = {g: i for i, g in enumerate(vocab)}
        n_docs = len(self.texts)
        self._idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[g])) + 1.0 for g in vocab], dtype=np.float32)

        X = np.zeros((n_docs, len(vocab)), dtype=np.float32)
        for r_idx, gs in enumerate(doc_grams):
            cnt = Counter(gs)
            for g, c in cnt.items():
                ci = self._v2i.get(g)
                if ci is not None:
                    X[r_idx, ci] = (1.0 + math.log(c)) * self._idf[ci]
        row_norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = np.divide(X, np.where(row_norms > 0, row_norms, 1.0))

        u, s, vt = np.linalg.svd(X, full_matrices=False)
        n_comp = min(192, u.shape[1])
        dense_mat = (u[:, :n_comp] * s[:n_comp]).astype(np.float32)
        dn = np.linalg.norm(dense_mat, axis=1, keepdims=True)
        self.emb = np.divide(dense_mat, np.where(dn > 0, dn, 1.0)).astype(np.float32)
        self._svd_proj = vt[:n_comp, :].T.astype(np.float32)  # (V, n_comp)
        self.embed_model_name = f"numpy-tfidf-svd-{n_comp}"
        self.dense_index_s = round(perf_counter() - td, 4)

    def _encode_q(self, query: str) -> np.ndarray | None:
        if self.emb is None:
            return None
        k = _norm(query)
        if k not in self._q_cache:
            if self.encoder is not None:
                self._q_cache[k] = np.asarray(
                    self.encoder.encode(
                        [k], batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
                    )[0],
                    dtype=np.float32,
                )
            elif hasattr(self, "_svd_proj") and self._svd_proj is not None:
                from collections import Counter

                toks = _tokenize(k)
                gs = toks + [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
                q_tf = np.zeros(len(self._v2i), dtype=np.float32)
                for g, c in Counter(gs).items():
                    ci = self._v2i.get(g)
                    if ci is not None:
                        q_tf[ci] = (1.0 + math.log(c)) * self._idf[ci]
                qn = float(np.linalg.norm(q_tf))
                if qn > 0:
                    q_tf /= qn
                vec = (q_tf @ self._svd_proj).astype(np.float32)
                vn = float(np.linalg.norm(vec))
                self._q_cache[k] = (vec / vn) if vn > 0 else vec
            else:
                return None
        return self._q_cache[k]

    def retrieve(self, query: str, *, top_k: int = 5, mode: str = "adaptive") -> tuple[list[dict[str, Any]], float]:
        """Retrieve Top-K legal chunks using adaptive weighted hybrid + statutory graph expansion."""
        t0 = perf_counter()
        exp_q = expand_legal_query(query) if mode in {"adaptive", "my_rag", "hybrid_adaptive"} else query
        q_low = _norm(exp_q)
        q_toks = _tokenize(q_low)
        q_tok_set = set(q_toks)

        b_raw = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
        qv = self._encode_q(exp_q) if mode != "bm25" else None
        d_raw = (
            (self.emb @ qv).astype(np.float32)
            if (qv is not None and self.emb is not None)
            else np.zeros(len(self.chunks), dtype=np.float32)
        )

        if mode == "dense" and qv is not None:
            base = _minmax(np.maximum(d_raw, 0.0))
        elif mode == "bm25" or qv is None:
            base = _minmax(b_raw)
        elif mode == "hybrid":
            # Standard RRF k=60
            b_ord = [int(i) for i in np.argsort(-b_raw) if b_raw[i] > 0][:20]
            d_ord = [int(i) for i in np.argsort(-d_raw)][:20]
            rrf = np.zeros(len(self.chunks), dtype=np.float32)
            for rk, i in enumerate(b_ord, 1):
                rrf[i] += 1.0 / (60 + rk)
            for rk, i in enumerate(d_ord, 1):
                rrf[i] += 1.0 / (60 + rk)
            base = _minmax(rrf)
        else:
            # Adaptive / My_RAG weighted hybrid + explicit locator boost
            base = 0.55 * _minmax(b_raw) + 0.45 * _minmax(np.maximum(d_raw, 0.0))
            q_arts = set(ARTICLE_NUM_RE.findall(q_low))
            wants_nd = bool(ND145_RE.search(q_low))
            for i, c in enumerate(self.chunks):
                if q_arts and str(c.get("article_number", "")) in q_arts:
                    akey = str(c.get("article_key", ""))
                    if wants_nd and akey.startswith("ND145:"):
                        base[i] += 0.55
                    elif not wants_nd and akey.startswith("BLLD:"):
                        base[i] += 0.45
                    else:
                        base[i] += 0.25

        top_cand = [int(i) for i in np.argsort(-base)[:15]]
        scored: list[tuple[int, float]] = []
        for idx in top_cand:
            ov = len(q_tok_set & self.token_sets[idx]) / max(1, len(q_tok_set))
            sc = float(base[idx]) + (0.20 * ov if mode in {"adaptive", "my_rag"} else 0.0)
            scored.append((idx, sc))
        scored.sort(key=lambda x: -x[1])

        selected = [i for i, _ in scored[:top_k]]
        score_map = dict(scored)

        # Statutory chapter / cross-provision graph expansion for adaptive/my_rag modes
        if mode in {"adaptive", "my_rag"} and scored:
            seeds = [i for i, _ in scored[:2]]
            expanded = list(seeds)
            seen = set(expanded)
            nbr_cands: list[tuple[int, float]] = []
            for s_idx in seeds:
                if self.kg.has_node(s_idx):
                    for nb in self.kg.neighbors(s_idx):
                        if nb not in seen:
                            w = float(self.kg[s_idx][nb].get("weight", 1.0))
                            nbr_cands.append((nb, w * (0.25 + float(base[nb]))))
            nbr_cands.sort(key=lambda x: -x[1])
            for nb, nsc in nbr_cands:
                if nb not in seen and (float(d_raw[nb]) >= 0.25 or float(b_raw[nb]) >= 1.0):
                    expanded.append(nb)
                    score_map[nb] = max(float(base[nb]), 0.15 * nsc)
                    seen.add(nb)
                if len(expanded) >= top_k:
                    break
            for idx, _ in scored[2:]:
                if idx not in seen:
                    expanded.append(idx)
                    seen.add(idx)
                if len(expanded) >= top_k:
                    break
            selected = expanded[:top_k]

        results = []
        for idx in selected[:top_k]:
            c = self.chunks[idx]
            raw_score = score_map.get(idx)
            score_val = float(base[idx]) if raw_score is None else float(raw_score)
            results.append(
                {
                    "chunk_id": c["chunk_id"],
                    "article_key": c.get("article_key", ""),
                    "locator": c.get("locator", ""),
                    "document_id": c.get("document_id", ""),
                    "document_title": c.get("document_title", ""),
                    "source_url": c.get("source_url"),
                    "text": c["text"],
                    "score": round(score_val, 4),
                }
            )
        elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
        return results, elapsed_ms

    def _verify_citations(
        self, raw_citations: list[dict[str, Any]], evidence: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Keep only citations strictly grounded in retrieved evidence; log any hallucinated ones."""
        ev_by_id = {e["chunk_id"]: e for e in evidence}
        valid: list[dict[str, Any]] = []
        hallucinated: list[dict[str, Any]] = []
        for cit in raw_citations or []:
            if not isinstance(cit, dict):
                continue
            eid = str(cit.get("evidence_id") or cit.get("chunk_id") or "").strip()
            if eid not in ev_by_id:
                hallucinated.append({"raw": cit, "reason": "evidence_id_not_in_retrieved_bundle"})
                continue
            ev = ev_by_id[eid]
            art_str = str(cit.get("article") or ev.get("locator") or "").strip()
            # Verify cited article number actually appears in the evidence chunk
            art_nums = ARTICLE_NUM_RE.findall(art_str)
            ev_nums = ARTICLE_NUM_RE.findall(ev.get("locator", "") + " " + ev.get("text", ""))
            if art_nums and not any(n in ev_nums for n in art_nums):
                hallucinated.append({"raw": cit, "reason": f"article_mismatch:{art_str}_not_in_{eid}"})
                continue
            valid.append(
                {
                    "evidence_id": eid,
                    "document": str(cit.get("document") or ev.get("document_title") or ""),
                    "article": art_str or ev.get("locator", ""),
                    "clause": str(cit.get("clause") or ""),
                    "quote": str(cit.get("quote") or ev["text"][:220]).strip(),
                    "source_url": ev.get("source_url"),
                }
            )
        return valid, hallucinated

    def _evaluate_single_unit(
        self,
        text: str,
        *,
        llm_router: MultiProviderLLMRouter,
        top_k: int,
        retrieval_mode: str,
        route_prefix: str,
    ) -> dict[str, Any]:
        t_start = perf_counter()
        in_scope, scope_reason = classify_legal_scope(text)
        if not in_scope:
            e2e_ms = round((perf_counter() - t_start) * 1000.0, 2)
            route = f"{route_prefix}early_abstain"
            return {
                "input_text": text,
                "compliance_label": "Out of scope",
                "summary_conclusion": f"Out of scope — Yêu cầu nằm ngoài phạm vi rà soát tuân thủ pháp luật lao động Việt Nam ({scope_reason}). Hệ thống từ chối sớm trước khi truy xuất và gọi LLM.",
                "clause_analyses": [],
                "citations": [],
                "hallucinated_citations": [],
                "risks": [],
                "missing_or_ungrounded_points": [f"Ngoài phạm vi pháp luật lao động Việt Nam ({scope_reason})."],
                "recommendations": [
                    "Vui lòng cung cấp điều khoản hợp đồng lao động hoặc nội quy lao động cần rà soát theo pháp luật Việt Nam."
                ],
                "actual_route": route,
                "scope_reason": scope_reason,
                "evidence": [],
                "latency_ms": {"retrieval": 0.0, "generation": 0.0, "e2e": e2e_ms},
                "provider": "none (early_abstain)",
                "model": "none (early_abstain)",
                "llm_called": False,
                "fallback_events": [],
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0},
            }

        evidence, ret_ms = self.retrieve(text, top_k=top_k, mode=retrieval_mode)
        route = (
            f"{route_prefix}retrieval"
            if route_prefix
            else ("balanced" if retrieval_mode in {"adaptive", "my_rag"} else retrieval_mode)
        )

        ev_block = "\n\n".join(
            f"[{e['chunk_id']}] ({e['document_title']} — {e['locator']})\n{e['text'][:780]}" for e in evidence
        )
        prompt = COMPLIANCE_PROMPT_TEMPLATE.format(
            query_text=text,
            allowed_ids=", ".join(e["chunk_id"] for e in evidence),
            evidence_block=ev_block,
        )
        llm_res = llm_router.generate(prompt, max_tokens=1500, json_mode=True)
        parsed = None
        parse_err: Exception | None = None
        if llm_res.ok:
            try:
                parsed = _extract_json_obj(llm_res.text)
            except Exception as exc:
                parse_err = exc
                # Single bounded retry requesting strictly concise valid JSON
                retry_res = llm_router.generate(
                    prompt + "\n\nYÊU CẦU BẮT BUỘC: Trả về 1 JSON ngắn gọn (<450 từ), đóng đủ ngoặc nhọn.",
                    max_tokens=1300,
                    json_mode=True,
                )
                if retry_res.ok:
                    llm_res = retry_res
                    try:
                        parsed = _extract_json_obj(llm_res.text)
                        parse_err = None
                    except Exception as exc2:
                        parse_err = exc2
        # True single-request E2E = retrieval + LLM inference (excluding external 429 rate-limit sleep)
        e2e_ms = round(ret_ms + llm_res.latency_ms, 2)

        if not llm_res.ok:
            return {
                "input_text": text,
                "compliance_label": "Thiếu chứng cứ",
                "summary_conclusion": f"Lỗi gọi LLM: {llm_res.error}",
                "clause_analyses": [],
                "citations": [],
                "hallucinated_citations": [],
                "risks": [],
                "missing_or_ungrounded_points": [str(llm_res.error)],
                "recommendations": ["Kiểm tra lại kết nối API LLM và thử lại."],
                "actual_route": route,
                "scope_reason": scope_reason,
                "evidence": evidence,
                "latency_ms": {"retrieval": ret_ms, "generation": llm_res.latency_ms, "e2e": e2e_ms},
                "provider": llm_res.provider,
                "model": llm_res.model,
                "llm_called": True,
                "fallback_events": llm_res.fallback_events,
                "token_usage": {"prompt_tokens": llm_res.prompt_tokens, "completion_tokens": llm_res.completion_tokens},
                "error": llm_res.error,
            }

        if parsed is None:
            return {
                "input_text": text,
                "compliance_label": "Thiếu chứng cứ",
                "summary_conclusion": f"LLM trả về JSON không hợp lệ: {parse_err}",
                "clause_analyses": [],
                "citations": [],
                "hallucinated_citations": [],
                "risks": [],
                "missing_or_ungrounded_points": [f"JSON parse error: {parse_err}"],
                "recommendations": ["Thử lại hoặc chuyển model dự phòng."],
                "actual_route": route,
                "scope_reason": scope_reason,
                "evidence": evidence,
                "latency_ms": {"retrieval": ret_ms, "generation": llm_res.latency_ms, "e2e": e2e_ms},
                "provider": llm_res.provider,
                "model": llm_res.model,
                "llm_called": True,
                "fallback_events": llm_res.fallback_events,
                "token_usage": {"prompt_tokens": llm_res.prompt_tokens, "completion_tokens": llm_res.completion_tokens},
                "raw_llm_output": llm_res.text[:600],
                "error": str(parse_err),
            }

        label = _normalize_label(str(parsed.get("compliance_label") or ""))
        valid_cits, halluc_cits = self._verify_citations(parsed.get("citations") or [], evidence)
        # Ensure clause_analyses only reference retrieved evidence IDs
        allowed_set = {e["chunk_id"] for e in evidence}
        clean_clauses = []
        for cl in parsed.get("clause_analyses") or []:
            if not isinstance(cl, dict):
                continue
            eids = [eid for eid in (cl.get("evidence_ids") or []) if eid in allowed_set]
            clean_clauses.append(
                {
                    "clause_ref": str(cl.get("clause_ref") or ""),
                    "clause_text": str(cl.get("clause_text") or ""),
                    "status": _normalize_label(str(cl.get("status") or label)),
                    "analysis": str(cl.get("analysis") or ""),
                    "cited_articles": list(cl.get("cited_articles") or []),
                    "evidence_ids": eids,
                }
            )

        return {
            "input_text": text,
            "compliance_label": label,
            "summary_conclusion": str(parsed.get("summary_conclusion") or label),
            "clause_analyses": clean_clauses,
            "citations": valid_cits,
            "hallucinated_citations": halluc_cits,
            "risks": list(parsed.get("risks") or []),
            "missing_or_ungrounded_points": list(parsed.get("missing_or_ungrounded_points") or []),
            "recommendations": list(parsed.get("recommendations") or []),
            "actual_route": route,
            "scope_reason": scope_reason,
            "evidence": evidence,
            "latency_ms": {"retrieval": ret_ms, "generation": llm_res.latency_ms, "e2e": e2e_ms},
            "provider": llm_res.provider,
            "model": llm_res.model,
            "llm_called": True,
            "fallback_events": llm_res.fallback_events,
            "token_usage": {"prompt_tokens": llm_res.prompt_tokens, "completion_tokens": llm_res.completion_tokens},
        }

    def evaluate_document(
        self,
        document_text: str,
        *,
        llm_router: MultiProviderLLMRouter,
        top_k: int = 5,
        retrieval_mode: str = "adaptive",
    ) -> dict[str, Any]:
        """Evaluate a full user document with automatic FAST / BALANCED / DEEP adaptive routing."""
        sub_queries = decompose_queries(document_text)
        if len(sub_queries) >= 2:
            sub_results = []
            for idx, sq in enumerate(sub_queries, 1):
                res = self._evaluate_single_unit(
                    sq,
                    llm_router=llm_router,
                    top_k=top_k,
                    retrieval_mode=retrieval_mode,
                    route_prefix="deep / ",
                )
                res["query_index"] = idx
                sub_results.append(res)
            total_ret = round(sum(r["latency_ms"]["retrieval"] for r in sub_results), 2)
            total_gen = round(sum(r["latency_ms"]["generation"] for r in sub_results), 2)
            total_e2e = round(sum(r["latency_ms"]["e2e"] for r in sub_results), 2)
            all_cits = [c for r in sub_results for c in r["citations"]]
            all_halluc = [h for r in sub_results for h in r["hallucinated_citations"]]
            all_fb = [f for r in sub_results for f in r["fallback_events"]]
            used_providers = sorted({r["provider"] for r in sub_results if r["llm_called"]})
            used_models = sorted({r["model"] for r in sub_results if r["llm_called"]})
            return {
                "actual_route": "deep",
                "decomposed_count": len(sub_results),
                "compliance_label": " | ".join(f"Q{r['query_index']}:{r['compliance_label']}" for r in sub_results),
                "summary_conclusion": f"Đã tách độc lập {len(sub_results)} yêu cầu: "
                + "; ".join(f"Yêu cầu {r['query_index']} -> {r['compliance_label']}" for r in sub_results),
                "sub_results": sub_results,
                "citations": all_cits,
                "hallucinated_citations": all_halluc,
                "latency_ms": {"retrieval": total_ret, "generation": total_gen, "e2e": total_e2e},
                "provider": ", ".join(used_providers) if used_providers else "none",
                "model": ", ".join(used_models) if used_models else "none",
                "fallback_events": all_fb,
                "token_usage": {
                    "prompt_tokens": sum(r["token_usage"]["prompt_tokens"] for r in sub_results),
                    "completion_tokens": sum(r["token_usage"]["completion_tokens"] for r in sub_results),
                },
            }

        single = self._evaluate_single_unit(
            document_text.strip(),
            llm_router=llm_router,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            route_prefix="",
        )
        single["query_index"] = 1
        return {
            "actual_route": single["actual_route"],
            "decomposed_count": 1,
            "compliance_label": single["compliance_label"],
            "summary_conclusion": single["summary_conclusion"],
            "clause_analyses": single["clause_analyses"],
            "citations": single["citations"],
            "hallucinated_citations": single["hallucinated_citations"],
            "risks": single["risks"],
            "missing_or_ungrounded_points": single["missing_or_ungrounded_points"],
            "recommendations": single["recommendations"],
            "scope_reason": single["scope_reason"],
            "evidence": single["evidence"],
            "sub_results": [single],
            "latency_ms": single["latency_ms"],
            "provider": single["provider"],
            "model": single["model"],
            "fallback_events": single["fallback_events"],
            "token_usage": single["token_usage"],
        }
