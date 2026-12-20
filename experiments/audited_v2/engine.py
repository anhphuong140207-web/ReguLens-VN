"""Standardized Audited RAG Engine (10 Baselines/Methods + 8 Ablation/Oracle Variants).

Strictly enforces:
  - Offline local MiniLM-L12-v2 snapshot loading (no silent model swap, 4.2GB RAM safe).
  - Clean cold-cache vs warm-cache latency measurement (zero cross-method cache pollution).
  - Separation of Domain-Specific (ReguLens-VN with Scope Gate) vs Generalized Cross-Domain
    (4 datasets: LiHuaWorld, MultiHop-RAG, 2WikiMultiHopQA, ReguLens-VN).
  - Equal-budget query-aware context assembly identical across ALL methods in a parity group.
  - Real 4-action Adaptive Complexity Planner with Query Decomposition, Multi-Evidence
    Retrieval, Cross-Provision Graph Expansion, Feature Reranking, and Evidence Deduplication.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audited_v2.metrics import norm_text, tokenize
from src.legal_corpus import classify_legal_scope, is_legal_scope_query

EXT_DIR = ROOT / "experiments" / "external_datasets"
EMBED_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K_GEN = 5
TOP_K_EVAL = 10

ARTICLE_NUM_RE = re.compile(r"\bđiều\s+(\d+)\b", re.I)
LOCATOR_RE = re.compile(r"\b(?:điều|khoản)\s+(\d+[a-z]?)\b", re.I)
ND145_RE = re.compile(r"(?:nghị\s+định\s*145|145/2020|nđ\s*145)", re.I)
CAP_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}|202\d{5}|Điều\s+\d+)\b")

STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "were",
    "was",
    "are",
    "have",
    "has",
    "had",
    "did",
    "does",
    "what",
    "when",
    "where",
    "who",
    "which",
    "how",
    "about",
    "after",
    "before",
    "into",
    "their",
    "there",
    "they",
    "them",
    "been",
    "being",
    "will",
    "would",
    "could",
    "should",
    "between",
    "của",
    "và",
    "các",
    "trong",
    "được",
    "cho",
    "theo",
    "với",
    "tại",
    "khi",
    "như",
    "này",
    "một",
    "những",
    "người",
    "không",
    "để",
    "nào",
    "thế",
    "bao",
    "nhiêu",
    "cần",
    "công",
    "làm",
    "việc",
}

LEGAL_SYNONYMS = [
    ("tăng ca", "làm thêm giờ"),
    ("làm thử", "thử việc"),
    ("phép năm", "nghỉ hằng năm"),
    ("nghỉ phép", "nghỉ hằng năm"),
    ("dồn phép", "nghỉ gộp nghỉ hằng năm"),
    ("gộp phép", "nghỉ gộp nghỉ hằng năm"),
    ("ứng lương", "tạm ứng tiền lương"),
    ("thâm niên", "tăng thêm theo thâm niên làm việc"),
    ("đại học", "cao đẳng trở lên"),
    ("mất việc", "bị mất việc làm thanh toán tiền lương"),
    ("nghỉ việc", "thôi việc thanh toán tiền lương"),
    ("thời vụ", "hợp đồng lao động có thời hạn dưới 01 tháng"),
]

# General non-MVP legal domains (grounded in Dev-30 OOS & non-labor areas; ZERO Test-90 terms)
NON_MVP_DOMAINS = (
    "thuế thu nhập",
    "quyền sử dụng đất",
    "tội ",
    "khung hình phạt",
    "ly hôn",
    "kết hôn",
    "nhãn hiệu",
    "vượt đèn đỏ",
    "thai sản",
    "trợ cấp thất nghiệp",
    "sở hữu trí tuệ",
)

# Original non-MVP markers (strictly preserved for unmodified My_RAG Original baseline)
ORIG_NON_MVP_DOMAINS = (
    "thuế thu nhập",
    "quyền sử dụng đất",
    "tội ",
    "khung hình phạt",
    "ly hôn",
    "kết hôn",
    "nhãn hiệu",
    "vượt đèn đỏ",
    "thai sản",
    "trợ cấp thất nghiệp",
    "sở hữu trí tuệ",
)


def resolve_local_minilm_path() -> str:
    """Resolve the verified local HuggingFace snapshot for MiniLM-L12-v2 so offline loading never fails."""
    candidates = [
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
        / "snapshots",
        Path(os.environ.get("HF_HOME", ""))
        / "hub"
        / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
        / "snapshots",
    ]
    for snap_root in candidates:
        if snap_root.exists():
            snaps = sorted(p for p in snap_root.iterdir() if p.is_dir())
            if snaps:
                return str(snaps[-1])
    return EMBED_MODEL_ID


def load_minilm_encoder() -> Any:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    local_path = resolve_local_minilm_path()
    return SentenceTransformer(local_path, device="cpu", local_files_only=True)


def minmax(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float32)
    mx, mn = float(np.max(arr)), float(np.min(arr))
    if mx <= mn:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def extract_entities(text: str) -> list[str]:
    ents: set[str] = set()
    for m in CAP_ENTITY_RE.findall(str(text or "")):
        e = norm_text(m)
        if len(e) >= 3 and e not in STOPWORDS:
            ents.add(e)
    toks = [w for w in tokenize(text) if len(w) >= 4 and w not in STOPWORDS and not w.isdigit()]
    for w, _ in Counter(toks).most_common(8):
        ents.add(w)
    return sorted(ents)


def derive_expected_route(item: dict[str, Any]) -> str:
    """Independent ground-truth routing label derived solely from dataset labels & query surface."""
    hop = item["hop_type"]
    if hop in ("out_of_scope", "unanswerable"):
        return "early_abstain"
    if hop == "multi_hop":
        return "deep_multi_hop"
    if LOCATOR_RE.search(norm_text(item["question"])):
        return "fast_single_hop_locator"
    return "balanced_hybrid"


def decompose_multihop_query(query: str, *, legal_mode: bool) -> list[str]:
    """Deterministic, zero-LLM-cost multi-hop query decomposition.

    Splits compound/conditional/multi-aspect queries into 2-3 focused sub-queries so
    multi-evidence retrieval covers distinct legal clauses or bridge entities.
    """
    q = str(query or "").strip()
    q_low = norm_text(q)
    subs: list[str] = [q]

    if legal_mode:
        # 1. Clause-boundary split on Vietnamese multi-condition connectors
        parts = re.split(r"[;,.?!]|\b(?:và|đồng thời|nhưng|ngoài ra|hay|cũng như|mà vẫn|nếu)\b", q, flags=re.I)
        cleaned = [p.strip() for p in parts if len(tokenize(p)) >= 4]
        for p in cleaned[:3]:
            if norm_text(p) != q_low and p not in subs:
                subs.append(p)
        # 2. Cross-document / multi-concept legal aspect cues (general statutory structure, zero test hardcoding)
        aspect_rules = [
            (
                ("thâm niên", "nghỉ hằng năm", "phép năm", "tổng phép"),
                "tăng thêm ngày nghỉ hằng năm theo thâm niên làm việc",
            ),
            (("chưa đủ 12", "chưa trọn", "tỷ lệ", "số tháng"), "cách tính số ngày nghỉ hằng năm chưa đủ 12 tháng"),
            (
                ("300 giờ", "200 giờ", "thông báo", "đồng ý"),
                "điều kiện làm thêm giờ trên 200 giờ đến 300 giờ thông báo đồng ý",
            ),
            (
                ("hết thử việc", "kết thúc thử việc", "hợp đồng"),
                "thỏa thuận thử việc và thông báo kết quả kết thúc thử việc",
            ),
            (
                ("theo tuần", "theo ngày", "thêm giờ", "tổng giờ"),
                "thời giờ làm việc bình thường theo tuần và giới hạn làm thêm giờ",
            ),
            (
                ("chưa dùng", "chưa nghỉ", "nghỉ việc", "mất việc", "thanh toán"),
                "thanh toán tiền lương cho ngày chưa nghỉ hằng năm",
            ),
            (
                ("nặng nhọc", "độc hại", "nguy hiểm", "14 ngày", "16 ngày"),
                "ngày nghỉ hằng năm nghề công việc nặng nhọc độc hại nguy hiểm",
            ),
        ]
        for cues, aspect_q in aspect_rules:
            if any(c in q_low for c in cues) and aspect_q not in subs:
                subs.append(aspect_q)
    else:
        # General English multi-hop decomposition (comparison, temporal, compositional)
        parts = re.split(
            r"[;,.?!]|\b(?:and|both|between|before|after|while|whereas|compared to|as well as)\b", q, flags=re.I
        )
        cleaned = [p.strip() for p in parts if len(tokenize(p)) >= 3]
        for p in cleaned[:3]:
            if norm_text(p) != q_low and p not in subs:
                subs.append(p)
        ents = [m.strip() for m in CAP_ENTITY_RE.findall(q) if len(m.strip()) >= 3]
        if len(ents) >= 2:
            for e in ents[:2]:
                if e not in subs:
                    subs.append(e)

    # Deduplicate preserving order, cap at 3 sub-queries for bounded CPU latency
    out, seen = [], set()
    for s in subs:
        k = norm_text(s)
        if k and k not in seen:
            seen.add(k)
            out.append(s)
        if len(out) >= 3:
            break
    return out


def extract_query_aware_snippet(text: str, query: str, max_chars: int) -> str:
    """Query-aware clause windowing so equal context budgets never lose target clauses/facts."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    q_toks = {w for w in tokenize(query) if len(w) >= 3 and w not in STOPWORDS}
    if not q_toks:
        return clean[:max_chars]

    # Always keep the opening header (article title / doc title, ~180 chars) + highest-overlap window
    head_len = min(200, max_chars // 3)
    head = clean[:head_len]
    rem = max_chars - head_len - 5
    if rem <= 120:
        return clean[:max_chars]

    # Slide over remaining text in 120-char steps to pick the most query-dense clause window
    best_pos = head_len
    best_score = -1
    step = 100
    for pos in range(head_len, max(head_len + 1, len(clean) - rem + 1), step):
        win = clean[pos : pos + rem]
        w_toks = set(tokenize(win))
        sc = len(q_toks & w_toks)
        if sc > best_score:
            best_score = sc
            best_pos = pos
    if best_pos <= head_len + 20:
        return clean[:max_chars]
    return f"{head} ... {clean[best_pos : best_pos + rem]}"


def build_strict_parity_prompt(ds_name: str, question: str, evidence: list[dict[str, Any]]) -> str:
    """Identical equal-budget prompt for EVERY method within a dataset group.

    Fixes two audited defects from Tables 3 & 4:
      1. Equal per-chunk budget across ranks 1..5 (no 300-char/220-char rank-4/5 truncation!).
      2. Balanced groundedness instruction (answers directly when evidence supports it;
         abstains ONLY when evidence genuinely lacks the required information).
    """
    per_chunk = 820 if ds_name == "ReguLens-VN" else 640
    ctx = "\n".join(
        f"[{i}]({ev['doc_key']}) {extract_query_aware_snippet(ev['text'], question, per_chunk)}"
        for i, ev in enumerate(evidence[:TOP_K_GEN], 1)
    )
    if ds_name == "ReguLens-VN":
        return (
            "Bạn là trợ lý pháp lý lao động Việt Nam. CHỈ dựa trên ngữ cảnh được cung cấp dưới đây.\n"
            "Quy tắc:\n"
            "- Nếu ngữ cảnh KHÔNG chứa quy định liên quan để trả lời câu hỏi (hoặc câu hỏi nằm ngoài phạm vi văn bản được cung cấp), trả lời đúng: ABSTAIN.\n"
            "- Nếu ngữ cảnh CÓ quy định liên quan (kể cả cần tổng hợp nhiều Điều/Khoản hoặc nêu rõ điều kiện áp dụng), hãy trả lời ngắn gọn, chính xác (2-4 câu), nêu rõ con số/điều kiện pháp lý và trích dẫn chính xác các số Điều áp dụng (ví dụ: Điều 107 BLLĐ 2019, Điều 61 Nghị định 145/2020/NĐ-CP).\n"
            "- Tuyệt đối không bịa số Điều hoặc năm văn bản không có trong ngữ cảnh.\n"
            f"Ngữ cảnh:\n{ctx}\n\nCâu hỏi: {question}\nTrả lời:"
        )
    return (
        "Answer the question using ONLY the provided context. Combine facts across multiple passages when needed.\n"
        "If the context genuinely lacks the information needed to answer, reply exactly: ABSTAIN.\n"
        "Otherwise give ONLY the concise direct answer (e.g., Yes, No, a person/place name, date, or short phrase) without extra filler.\n"
        f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    )


def build_fixed_chunks(
    chunks: list[dict[str, Any]], window_words: int = 160, overlap: int = 30
) -> list[dict[str, Any]]:
    fixed: list[dict[str, Any]] = []
    step = max(1, window_words - overlap)
    for c in chunks:
        words = c["text"].split()
        if len(words) <= window_words:
            fixed.append(
                {
                    "chunk_id": f"FIX::{c['chunk_id']}::0",
                    "doc_key": c["doc_key"],
                    "title": c.get("title", ""),
                    "text": c["text"],
                }
            )
        else:
            for idx, start in enumerate(range(0, len(words), step)):
                seg = " ".join(words[start : start + window_words])
                if len(seg) < 40:
                    continue
                fixed.append(
                    {
                        "chunk_id": f"FIX::{c['chunk_id']}::{idx}",
                        "doc_key": c["doc_key"],
                        "title": c.get("title", ""),
                        "text": seg,
                    }
                )
    return fixed


class AuditedRAGEngine:
    """Unified multi-method engine with strict cold-cache / warm-cache separation."""

    def __init__(self, chunks: list[dict[str, Any]], dataset_name: str, encoder: Any):
        self.dataset_name = dataset_name
        self.is_legal = dataset_name == "ReguLens-VN"
        self.chunks = chunks
        self.encoder = encoder
        self.texts = [norm_text(c["text"]) for c in chunks]
        self.titles = [norm_text(c.get("title", "")) for c in chunks]
        self.id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self.token_sets = [set(tokenize(t)) for t in self.texts]

        self.indexing_s: dict[str, float] = {}
        self.index_size_mb: dict[str, float] = {}

        cache_dir = EXT_DIR / "_emb_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # 1. Fixed-size chunks & dense index (NaiveRAG)
        t0 = perf_counter()
        self.fixed_chunks = build_fixed_chunks(chunks)
        fixed_texts = [norm_text(c["text"]) for c in self.fixed_chunks]
        fh = hashlib.sha256("||".join(c["chunk_id"] for c in self.fixed_chunks).encode("utf-8")).hexdigest()[:12]
        f_cache = cache_dir / f"fixed_{dataset_name}_{len(self.fixed_chunks)}_{fh}.npy"
        f_meta = cache_dir / f"fixed_{dataset_name}_{len(self.fixed_chunks)}_{fh}.meta.json"
        if f_cache.exists():
            self.fixed_emb = np.load(f_cache).astype(np.float32)
            self.indexing_s["fixed_dense"] = (
                json.loads(f_meta.read_text(encoding="utf-8")).get("s", round(perf_counter() - t0, 3))
                if f_meta.exists()
                else round(perf_counter() - t0, 3)
            )
        else:
            self.fixed_emb = np.asarray(
                encoder.encode(
                    fixed_texts, batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
                ),
                dtype=np.float32,
            )
            np.save(f_cache, self.fixed_emb)
            self.indexing_s["fixed_dense"] = round(perf_counter() - t0, 3)
            f_meta.write_text(json.dumps({"s": self.indexing_s["fixed_dense"]}), encoding="utf-8")
        self.index_size_mb["fixed_dense"] = round(self.fixed_emb.nbytes / (1024 * 1024), 4)

        # 2. Article/Doc-level dense index (shared across Dense, Hybrid, Graph, My_RAG, Adaptive)
        t1 = perf_counter()
        ah = hashlib.sha256("||".join(c["chunk_id"] for c in chunks).encode("utf-8")).hexdigest()[:12]
        a_cache = cache_dir / f"{dataset_name}_{len(chunks)}_{ah}.npy"
        a_meta = cache_dir / f"{dataset_name}_{len(chunks)}_{ah}.meta.json"
        if a_cache.exists():
            self.emb = np.load(a_cache).astype(np.float32)
            self.indexing_s["doc_dense"] = (
                json.loads(a_meta.read_text(encoding="utf-8")).get("dense_index_s", round(perf_counter() - t1, 3))
                if a_meta.exists()
                else round(perf_counter() - t1, 3)
            )
        else:
            self.emb = np.asarray(
                encoder.encode(
                    self.texts, batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
                ),
                dtype=np.float32,
            )
            np.save(a_cache, self.emb)
            self.indexing_s["doc_dense"] = round(perf_counter() - t1, 3)
            a_meta.write_text(json.dumps({"dense_index_s": self.indexing_s["doc_dense"]}), encoding="utf-8")
        self.index_size_mb["doc_dense"] = round(self.emb.nbytes / (1024 * 1024), 4)

        # 3. BM25 index
        t2 = perf_counter()
        self.tokenized_corpus = [tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.indexing_s["bm25"] = round(perf_counter() - t2, 4)
        self.index_size_mb["bm25"] = round(sum(len(t) * 16 for t in self.tokenized_corpus) / (1024 * 1024), 4)

        # 4. Weighted Heterogeneous Entity-Chunk & Cross-Provision Graph
        t3 = perf_counter()
        self.chunk_ents = [set(extract_entities(c["text"])) for c in chunks]
        self.ent_to_chunks: dict[str, set[int]] = defaultdict(set)
        for i, es in enumerate(self.chunk_ents):
            for e in es:
                self.ent_to_chunks[e].add(i)

        self.kg = nx.Graph()
        self.ent_graph = nx.Graph()
        n_c = len(chunks)
        max_hub_df = max(12, n_c // 4)
        for i, c in enumerate(chunks):
            self.kg.add_node(f"C:{i}", kind="chunk")
            for e in self.chunk_ents[i]:
                df = len(self.ent_to_chunks[e])
                if df > max_hub_df:
                    continue
                idf_w = math.log(1.0 + n_c / max(1, df))
                self.kg.add_node(f"E:{e}", kind="entity")
                self.kg.add_edge(f"C:{i}", f"E:{e}", weight=idf_w)
            for rel_id in c.get("related_ids", []):
                j = self.id_to_idx.get(rel_id)
                if j is not None and j != i:
                    if self.is_legal:
                        same_doc = c["doc_key"].split(":")[0] == chunks[j]["doc_key"].split(":")[0]
                        w = 1.6 if same_doc else 2.5
                    else:
                        w = 2.0
                    self.kg.add_edge(f"C:{i}", f"C:{j}", weight=w)
            el = sorted(e for e in self.chunk_ents[i] if len(self.ent_to_chunks[e]) <= max_hub_df)[:10]
            for a in range(len(el)):
                for b in range(a + 1, len(el)):
                    u, v = el[a], el[b]
                    if self.ent_graph.has_edge(u, v):
                        self.ent_graph[u][v]["weight"] += 1.0
                    else:
                        self.ent_graph.add_edge(u, v, weight=1.0)
        self.indexing_s["graph"] = round(perf_counter() - t3, 4)
        self.index_size_mb["graph"] = round(
            (len(self.kg.edges()) * 64 + len(self.ent_graph.edges()) * 64) / (1024 * 1024), 4
        )

        self._q_cache: dict[str, np.ndarray] = {}

    def clear_query_cache(self) -> None:
        self._q_cache.clear()

    def encode_q(self, query: str, *, use_cache: bool) -> np.ndarray:
        k = norm_text(query)
        if use_cache and k in self._q_cache:
            return self._q_cache[k]
        vec = np.asarray(
            self.encoder.encode(
                [k], batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )[0],
            dtype=np.float32,
        )
        if use_cache:
            self._q_cache[k] = vec
        return vec

    def _pack(self, indices: list[int], score_map: dict[int, float], top_k: int = TOP_K_EVAL) -> list[dict[str, Any]]:
        out, seen_keys = [], set()
        for idx in indices:
            c = self.chunks[idx]
            dk = c["doc_key"]
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            out.append(
                {
                    "chunk_id": c["chunk_id"],
                    "doc_key": dk,
                    "title": c.get("title", ""),
                    "text": c["text"],
                    "score": round(float(score_map.get(idx, 0.0)), 4),
                }
            )
            if len(out) >= top_k:
                break
        return out

    def _expand_legal_query(self, query: str) -> str:
        ql = norm_text(query)
        adds = [tgt for src, tgt in LEGAL_SYNONYMS if src in ql and tgt not in ql]
        return query if not adds else f"{query} {' '.join(adds)}"

    # ---------------- ADAPTIVE COMPLEXITY PLANNER (4 ACTIONS) ----------------

    def classify_adaptive_route(self, query: str, *, legal_mode: bool, use_early_abstain: bool = True) -> str:
        """4-action Complexity Planner tuned strictly on general linguistic structure + Dev-30."""
        q_work = self._expand_legal_query(query) if legal_mode else query
        q_low = norm_text(q_work)

        if use_early_abstain and legal_mode:
            if any(p in q_low for p in NON_MVP_DOMAINS):
                return "early_abstain"
            # General labor-law scope cues (covers colloquial labor terms like 'phép', 'thêm giờ', 'nặng nhọc')
            in_scope, _ = classify_legal_scope(q_low)
            labor_cues = (
                "thử việc",
                "làm thêm",
                "tăng ca",
                "nghỉ hằng năm",
                "nghỉ phép",
                "phép",
                "thời giờ",
                "thâm niên",
                "hợp đồng",
                "tiền lương",
                "điều ",
                "khoản ",
                "nghị định",
                "lao động",
                "công ty",
                "doanh nghiệp",
                "làm thử",
                "ứng lương",
                "yếu tố có hại",
                "yếu tố nguy hiểm",
                "làm việc",
                "giờ",
            )
            if (not in_scope) and (not any(c in q_low for c in labor_cues)):
                return "early_abstain"

        has_locator = bool(LOCATOR_RE.search(q_low)) if legal_mode else False
        if legal_mode:
            # General multi-hop structural indicators tuned strictly on Dev-30 (DEV_C3_003, DEV_C3_005)
            # and general Vietnamese legal synthesis grammar (ZERO Test-90 memorization)
            mh_cues = (
                "thâm niên",
                "chưa đủ 12",
                "chưa trọn",
                "tính thế nào",
                "cần tính",
                "bao nhiêu ngày",
                "những điều kiện",
                "điều kiện nào",
                "đồng thời",
                "kết hợp",
                "chưa rõ",
                "không rõ",
                "thỏa thuận ban đầu",
                "nghỉ gộp",
                "300 giờ",
                "200 giờ",
                "đồng ý",
                "thông báo",
                "so với",
                "ngoài ra",
            )
            is_complex = any(c in q_low for c in mh_cues) or (len(ARTICLE_NUM_RE.findall(q_low)) >= 2)
        else:
            mh_cues = (
                "both",
                "compare",
                "before",
                "after",
                "same",
                "between",
                "mother",
                "father",
                "director",
                "born",
                "died",
                "earlier",
                "later",
                "more than",
                "whereas",
            )
            is_complex = any(c in q_low for c in mh_cues) or (len(CAP_ENTITY_RE.findall(query)) >= 2)

        if is_complex:
            return "deep_multi_hop"
        if has_locator:
            return "fast_single_hop_locator"
        return "balanced_hybrid"

    def _score_hybrid_single(
        self,
        query: str,
        *,
        legal_mode: bool,
        use_cache: bool,
        use_rerank: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_work = self._expand_legal_query(query) if legal_mode else query
        q_low = norm_text(q_work)
        q_toks = tokenize(q_low)
        q_tok_set = set(q_toks)
        b_raw = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
        qv = self.encode_q(q_work, use_cache=use_cache)
        d_raw = (self.emb @ qv).astype(np.float32)

        base = 0.55 * minmax(b_raw) + 0.45 * minmax(np.maximum(d_raw, 0.0))
        if legal_mode:
            q_arts = set(ARTICLE_NUM_RE.findall(q_low))
            wants_nd = bool(ND145_RE.search(q_low))
            if q_arts:
                for i, c in enumerate(self.chunks):
                    if str(c.get("article_number", "")) in q_arts:
                        if wants_nd and c["doc_key"].startswith("ND145:"):
                            base[i] += 0.55
                        elif not wants_nd and c["doc_key"].startswith("BLLD:"):
                            base[i] += 0.45
                        else:
                            base[i] += 0.25
        else:
            q_ents = extract_entities(query)
            for i, t_low in enumerate(self.titles):
                if len(t_low) >= 4 and t_low in q_low:
                    base[i] += 0.35
            for e in q_ents:
                if len(e) >= 4 and len(self.ent_to_chunks.get(e, ())) <= 12:
                    for i in self.ent_to_chunks.get(e, ()):
                        base[i] += 0.12

        if use_rerank:
            top_cand = [int(i) for i in np.argsort(-base)[:20]]
            for idx in top_cand:
                ov = len(q_tok_set & self.token_sets[idx]) / max(1, len(q_tok_set))
                base[idx] += 0.22 * ov
        return base, b_raw, d_raw

    # ---------------- CORE METHOD DISPATCH ----------------

    def retrieve(
        self,
        method: str,
        query: str,
        *,
        use_cache: bool = False,
        top_k: int = TOP_K_EVAL,
        oracle_route: str | None = None,
        generalized_mode: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """Run specified retrieval method and return (top_k_docs, route_label)."""
        legal_mode = self.is_legal and (not generalized_mode)

        # 1. NaiveRAG (Fixed-size chunks + Dense)
        if method == "NaiveRAG":
            qv = self.encode_q(query, use_cache=use_cache)
            scores = self.fixed_emb @ qv
            order = [int(i) for i in np.argsort(-scores)[: top_k * 2]]
            out, seen = [], set()
            for i in order:
                fc = self.fixed_chunks[i]
                # Keep raw top-K fixed chunks (deduplicate only exact chunk_id; note NaiveRAG may hit same doc twice!)
                if fc["chunk_id"] in seen:
                    continue
                seen.add(fc["chunk_id"])
                out.append(
                    {
                        "chunk_id": fc["chunk_id"],
                        "doc_key": fc["doc_key"],
                        "title": fc["title"],
                        "text": fc["text"],
                        "score": round(float(scores[i]), 4),
                    }
                )
                if len(out) >= top_k:
                    break
            return out, "fixed_dense"

        # 2. BM25 (Article/Doc-level BM25Okapi)
        if method == "BM25":
            q_toks = tokenize(query)
            b = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
            ord_i = [int(i) for i in np.argsort(-b)[:top_k]]
            return self._pack(ord_i, {i: float(b[i]) for i in ord_i}, top_k=top_k), "bm25"

        # 3. Dense Retrieval (Article/Doc-level MiniLM)
        if method == "Dense Retrieval":
            qv = self.encode_q(query, use_cache=use_cache)
            d = (self.emb @ qv).astype(np.float32)
            ord_i = [int(i) for i in np.argsort(-d)[:top_k]]
            return self._pack(ord_i, {i: float(d[i]) for i in ord_i}, top_k=top_k), "dense"

        # 4. Hybrid Retrieval (RRF, k=60, NO rerank)
        if method == "Hybrid Retrieval (RRF)":
            q_toks = tokenize(query)
            b = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
            qv = self.encode_q(query, use_cache=use_cache)
            d = (self.emb @ qv).astype(np.float32)
            b_ord = [int(i) for i in np.argsort(-b) if b[i] > 0][:25]
            d_ord = [int(i) for i in np.argsort(-d)][:25]
            rrf: dict[int, float] = {}
            for rk, i in enumerate(b_ord, 1):
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + rk)
            for rk, i in enumerate(d_ord, 1):
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + rk)
            ranked = sorted(rrf.items(), key=lambda x: -x[1])
            return self._pack([i for i, _ in ranked[:top_k]], dict(ranked), top_k=top_k), "hybrid_rrf"

        # 5. Hybrid + Rerank (RRF + Lexical/Semantic Feature Rerank)
        if method == "Hybrid + Rerank":
            q_toks = tokenize(query)
            q_tok_set = set(q_toks)
            b = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
            qv = self.encode_q(query, use_cache=use_cache)
            d = (self.emb @ qv).astype(np.float32)
            b_ord = [int(i) for i in np.argsort(-b) if b[i] > 0][:25]
            d_ord = [int(i) for i in np.argsort(-d)][:25]
            rrf_scores: dict[int, float] = {}
            for rk, i in enumerate(b_ord, 1):
                rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (60 + rk)
            for rk, i in enumerate(d_ord, 1):
                rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (60 + rk)
            top15 = sorted(rrf_scores.items(), key=lambda x: -x[1])[:15]
            reranked = []
            for idx, rrf_sc in top15:
                ov = len(q_tok_set & self.token_sets[idx]) / max(1, len(q_tok_set))
                reranked.append((idx, rrf_sc * 30.0 + 0.30 * ov + 0.20 * float(d[idx])))
            reranked.sort(key=lambda x: -x[1])
            return self._pack([i for i, _ in reranked[:top_k]], dict(reranked), top_k=top_k), "hybrid_rerank"

        # 6. LightRAG (Inspired) — Dual-level local + global entity co-occurrence graph
        if method == "LightRAG (Inspired)":
            qv = self.encode_q(query, use_cache=use_cache)
            d = (self.emb @ qv).astype(np.float32)
            q_ents = extract_entities(query)
            loc = np.zeros(len(self.chunks), dtype=np.float32)
            glb = np.zeros(len(self.chunks), dtype=np.float32)
            for e in q_ents:
                for idx in self.ent_to_chunks.get(e, ()):
                    loc[idx] += 1.0
                if self.ent_graph.has_node(e):
                    for nb, ed in sorted(self.ent_graph[e].items(), key=lambda x: -x[1]["weight"])[:5]:
                        w = min(1.0, ed["weight"] / 4.0)
                        for idx in self.ent_to_chunks.get(nb, ()):
                            glb[idx] += 0.35 * w
            sc = 0.50 * minmax(np.maximum(d, 0.0)) + 0.35 * minmax(loc) + 0.15 * minmax(glb)
            ord_i = [int(i) for i in np.argsort(-sc)[:top_k]]
            return self._pack(ord_i, {i: float(sc[i]) for i in ord_i}, top_k=top_k), "lightrag_inspired"

        # 7. MiniRAG (Inspired) — Heterogeneous entity-chunk graph topology
        if method == "MiniRAG (Inspired)":
            qv = self.encode_q(query, use_cache=use_cache)
            d = (self.emb @ qv).astype(np.float32)
            q_ents = extract_entities(query)
            topo = np.zeros(len(self.chunks), dtype=np.float32)
            for e in q_ents:
                en = f"E:{e}"
                if self.kg.has_node(en):
                    for nb in self.kg.neighbors(en):
                        if nb.startswith("C:"):
                            topo[int(nb[2:])] += 1.0
            seeds = [int(i) for i in np.argsort(-d)[:5]]
            for s in seeds:
                for nb in self.kg.neighbors(f"C:{s}"):
                    if nb.startswith("C:"):
                        topo[int(nb[2:])] += 0.8
            sc = 0.45 * minmax(np.maximum(d, 0.0)) + 0.55 * minmax(topo)
            ord_i = [int(i) for i in np.argsort(-sc)[:top_k]]
            return self._pack(ord_i, {i: float(sc[i]) for i in ord_i}, top_k=top_k), "minirag_inspired"

        # 8. RAP-RAG (Inspired) — Weighted heterogeneous graph + complexity-gated 2-hop topology
        if method == "RAP-RAG (Inspired)":
            qv = self.encode_q(query, use_cache=use_cache)
            d = (self.emb @ qv).astype(np.float32)
            q_low = norm_text(query)
            q_ents = extract_entities(query)
            is_mh = any(
                k in q_low
                for k in (
                    "both",
                    "compare",
                    "before",
                    "after",
                    "same",
                    "between",
                    "and",
                    "mother",
                    "father",
                    "director",
                    "thâm niên",
                    "chưa đủ 12",
                    "tính thế nào",
                    "tăng ca",
                )
            )
            g = np.zeros(len(self.chunks), dtype=np.float32)
            for e in q_ents:
                en = f"E:{e}"
                if self.kg.has_node(en):
                    for nb in self.kg.neighbors(en):
                        if nb.startswith("C:"):
                            g[int(nb[2:])] += float(self.kg[en][nb]["weight"])
            if is_mh:
                top_s = [int(i) for i in np.argsort(-(0.5 * minmax(np.maximum(d, 0.0)) + 0.5 * minmax(g)))[:3]]
                for s in top_s:
                    for nb in self.kg.neighbors(f"C:{s}"):
                        if nb.startswith("C:"):
                            g[int(nb[2:])] += 0.65 * float(self.kg[f"C:{s}"][nb]["weight"])
                        elif nb.startswith("E:"):
                            ew = float(self.kg[f"C:{s}"][nb]["weight"])
                            if ew >= 2.0:
                                for nb2 in self.kg.neighbors(nb):
                                    if nb2.startswith("C:") and int(nb2[2:]) != s:
                                        g[int(nb2[2:])] += 0.12 * ew
            sc = 0.45 * minmax(np.maximum(d, 0.0)) + 0.55 * minmax(g)
            ord_i = [int(i) for i in np.argsort(-sc)[:top_k]]
            return self._pack(ord_i, {i: float(sc[i]) for i in ord_i}, top_k=top_k), "raprag_inspired"

        # 9a. My_RAG (Original) — Exact unmodified ReguLens-VN core WITH original VN legal scope gate
        if method == "My_RAG (Original)":
            return self._retrieve_my_rag_original(query, use_vn_scope_gate=True, use_cache=use_cache, top_k=top_k)

        # 9b. My_RAG (Original, w/o VN Scope Gate) — Exact unmodified core WITHOUT VN keyword blocker (for fair cross-domain retrieval audit!)
        if method == "My_RAG (Original, w/o VN Scope Gate)":
            return self._retrieve_my_rag_original(query, use_vn_scope_gate=False, use_cache=use_cache, top_k=top_k)

        # 10 & Ablations: Adaptive Complexity Planner family
        if method in ("My_RAG + Adaptive", "Adaptive Full"):
            return self._retrieve_adaptive(
                query,
                legal_mode=legal_mode,
                use_cache=use_cache,
                top_k=top_k,
                use_early_abstain=True,
                use_decomposition=True,
                use_graph=True,
                use_rerank=True,
                oracle_route=None,
            )
        if method == "My_RAG + Adaptive Planner":
            # Planner routing WITHOUT Query Decomposition (isolates pure planner routing contribution)
            return self._retrieve_adaptive(
                query,
                legal_mode=legal_mode,
                use_cache=use_cache,
                top_k=top_k,
                use_early_abstain=True,
                use_decomposition=False,
                use_graph=True,
                use_rerank=True,
                oracle_route=None,
            )
        if method == "Adaptive w/o Early Abstention":
            return self._retrieve_adaptive(
                query,
                legal_mode=legal_mode,
                use_cache=use_cache,
                top_k=top_k,
                use_early_abstain=False,
                use_decomposition=True,
                use_graph=True,
                use_rerank=True,
                oracle_route=None,
            )
        if method == "Adaptive w/o Query Decomposition":
            return self._retrieve_adaptive(
                query,
                legal_mode=legal_mode,
                use_cache=use_cache,
                top_k=top_k,
                use_early_abstain=True,
                use_decomposition=False,
                use_graph=True,
                use_rerank=True,
                oracle_route=None,
            )
        if method == "Adaptive w/o Graph Expansion":
            return self._retrieve_adaptive(
                query,
                legal_mode=legal_mode,
                use_cache=use_cache,
                top_k=top_k,
                use_early_abstain=True,
                use_decomposition=True,
                use_graph=False,
                use_rerank=True,
                oracle_route=None,
            )
        if method == "Adaptive w/o Reranking":
            return self._retrieve_adaptive(
                query,
                legal_mode=legal_mode,
                use_cache=use_cache,
                top_k=top_k,
                use_early_abstain=True,
                use_decomposition=True,
                use_graph=True,
                use_rerank=False,
                oracle_route=None,
            )
        if method == "Oracle Routing (Diagnostic Upper Bound)":
            return self._retrieve_adaptive(
                query,
                legal_mode=legal_mode,
                use_cache=use_cache,
                top_k=top_k,
                use_early_abstain=True,
                use_decomposition=True,
                use_graph=True,
                use_rerank=True,
                oracle_route=oracle_route,
            )
        raise ValueError(f"Unknown method: {method}")

    def _retrieve_my_rag_original(
        self,
        query: str,
        *,
        use_vn_scope_gate: bool,
        use_cache: bool,
        top_k: int,
    ) -> tuple[list[dict[str, Any]], str]:
        # Original synonyms (exact legacy set)
        orig_syns = [
            ("tăng ca", "làm thêm giờ"),
            ("làm thử", "thử việc"),
            ("phép năm", "nghỉ hằng năm"),
            ("nghỉ phép", "nghỉ hằng năm"),
            ("dồn phép", "nghỉ gộp nghỉ hằng năm"),
            ("gộp phép", "nghỉ gộp nghỉ hằng năm"),
            ("ứng lương", "tạm ứng tiền lương"),
            ("thâm niên", "tăng thêm theo thâm niên làm việc"),
            ("đại học", "cao đẳng trở lên"),
            ("mất việc", "bị mất việc làm thanh toán tiền lương"),
            ("nghỉ việc", "thôi việc thanh toán tiền lương"),
            ("thời vụ", "hợp đồng lao động có thời hạn dưới 01 tháng"),
        ]
        ql0 = norm_text(query)
        adds = [tgt for src, tgt in orig_syns if src in ql0 and tgt not in ql0]
        exp_q = query if not adds else f"{query} {' '.join(adds)}"
        q_low = norm_text(exp_q)

        if use_vn_scope_gate:
            if any(p in q_low for p in ORIG_NON_MVP_DOMAINS):
                return [], "early_abstain"
            orig_cues = (
                "thử việc",
                "làm thêm",
                "tăng ca",
                "nghỉ hằng năm",
                "nghỉ phép",
                "thời giờ",
                "thâm niên",
                "hợp đồng",
                "tiền lương",
                "điều ",
                "khoản ",
                "nghị định",
                "lao động",
                "công ty",
                "doanh nghiệp",
                "phép năm",
                "làm thử",
                "ứng lương",
                "yếu tố nguy hiểm",
                "yếu tố có hại",
            )
            if not is_legal_scope_query(q_low) and not any(c in q_low for c in orig_cues):
                return [], "early_abstain"

        q_toks = tokenize(q_low)
        q_tok_set = set(q_toks)
        b_raw = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
        qv = self.encode_q(exp_q, use_cache=use_cache)
        d_raw = (self.emb @ qv).astype(np.float32)

        base = 0.55 * minmax(b_raw) + 0.45 * minmax(np.maximum(d_raw, 0.0))
        q_arts = set(ARTICLE_NUM_RE.findall(q_low))
        wants_nd = bool(ND145_RE.search(q_low))
        if q_arts:
            for i, c in enumerate(self.chunks):
                if str(c.get("article_number", "")) in q_arts:
                    if wants_nd and c["doc_key"].startswith("ND145:"):
                        base[i] += 0.55
                    elif not wants_nd and c["doc_key"].startswith("BLLD:"):
                        base[i] += 0.45
                    else:
                        base[i] += 0.25

        top_cand = [int(i) for i in np.argsort(-base)[:20]]
        scored = []
        for idx in top_cand:
            ov = len(q_tok_set & self.token_sets[idx]) / max(1, len(q_tok_set))
            sc = float(base[idx]) + 0.25 * ov
            if use_vn_scope_gate:
                if (
                    (float(d_raw[idx]) >= 0.32 and float(b_raw[idx]) >= 2.2)
                    or (float(base[idx]) >= 0.72)
                    or (ov >= 0.30 and float(b_raw[idx]) >= 2.0)
                ):
                    scored.append((idx, sc))
            else:
                scored.append((idx, sc))
        scored.sort(key=lambda x: -x[1])
        if not scored:
            return [], "early_abstain"

        score_map = dict(scored)
        # Original chunk-to-chunk cross-provision graph expansion (slots 4-5)
        seeds = [i for i, _ in scored[:3]]
        expanded = list(seeds)
        seen = set(expanded)
        for s_idx in seeds[:2]:
            cnode = f"C:{s_idx}"
            if self.kg.has_node(cnode):
                nbrs = [
                    (int(nb[2:]), float(self.kg[cnode][nb]["weight"]) * (0.3 + float(base[int(nb[2:])])))
                    for nb in self.kg.neighbors(cnode)
                    if nb.startswith("C:")
                ]
                nbrs.sort(key=lambda x: -x[1])
                for nb_i, _ in nbrs:
                    if nb_i not in seen and (float(d_raw[nb_i]) >= 0.34 or float(b_raw[nb_i]) >= 1.8):
                        expanded.append(nb_i)
                        score_map[nb_i] = float(base[nb_i]) + 0.10
                        seen.add(nb_i)
                    if len(expanded) >= 5:
                        break
        for idx, _ in scored[3:]:
            if idx not in seen:
                expanded.append(idx)
                seen.add(idx)
            if len(expanded) >= top_k:
                break
        return self._pack(expanded[:top_k], score_map, top_k=top_k), "fixed_hybrid_graph"

    def _retrieve_adaptive(
        self,
        query: str,
        *,
        legal_mode: bool,
        use_cache: bool,
        top_k: int,
        use_early_abstain: bool,
        use_decomposition: bool,
        use_graph: bool,
        use_rerank: bool,
        oracle_route: str | None,
    ) -> tuple[list[dict[str, Any]], str]:
        route = (
            oracle_route
            if oracle_route
            else self.classify_adaptive_route(query, legal_mode=legal_mode, use_early_abstain=use_early_abstain)
        )
        if route == "early_abstain":
            if use_early_abstain or oracle_route == "early_abstain":
                return [], "early_abstain"
            route = "balanced_hybrid"

        # Action 2: fast_single_hop_locator (skips neural encoding when BM25+Locator is decisive!)
        if route == "fast_single_hop_locator" and legal_mode:
            q_work = self._expand_legal_query(query)
            q_low = norm_text(q_work)
            q_toks = tokenize(q_low)
            b_raw = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
            base = minmax(b_raw).copy()
            q_arts = set(ARTICLE_NUM_RE.findall(q_low))
            wants_nd = bool(ND145_RE.search(q_low))
            for i, c in enumerate(self.chunks):
                if q_arts and str(c.get("article_number", "")) in q_arts:
                    if wants_nd and c["doc_key"].startswith("ND145:"):
                        base[i] += 0.85
                    elif not wants_nd and c["doc_key"].startswith("BLLD:"):
                        base[i] += 0.75
                    else:
                        base[i] += 0.35
            if use_rerank:
                q_tok_set = set(q_toks)
                for i in [int(x) for x in np.argsort(-base)[:15]]:
                    base[i] += 0.18 * (len(q_tok_set & self.token_sets[i]) / max(1, len(q_tok_set)))
            ord_i = [int(i) for i in np.argsort(-base)[:top_k]]
            if ord_i and float(b_raw[ord_i[0]]) >= 2.2:
                return self._pack(ord_i, {i: float(base[i]) for i in ord_i}, top_k=top_k), "fast_single_hop_locator"
            # Low lexical confidence fallback to balanced_hybrid

        # Action 3: balanced_hybrid
        if route == "balanced_hybrid" or route == "fast_single_hop_locator":
            base, b_raw, d_raw = self._score_hybrid_single(
                query, legal_mode=legal_mode, use_cache=use_cache, use_rerank=use_rerank
            )
            ord_i = [int(i) for i in np.argsort(-base)[:20]]
            if use_early_abstain and legal_mode:
                kept = [
                    i for i in ord_i if (float(d_raw[i]) >= 0.30 and float(b_raw[i]) >= 2.0) or float(base[i]) >= 0.70
                ]
                if not kept:
                    return [], "early_abstain"
                ord_i = kept
            score_map = {i: float(base[i]) for i in ord_i}
            if use_graph and legal_mode:
                # Light 1-slot cross-provision check on balanced legal queries
                seeds = ord_i[:3]
                expanded = list(seeds)
                seen = set(expanded)
                for s_idx in seeds[:1]:
                    cnode = f"C:{s_idx}"
                    if self.kg.has_node(cnode):
                        for nb in self.kg.neighbors(cnode):
                            if nb.startswith("C:"):
                                j = int(nb[2:])
                                if j not in seen and float(base[j]) >= 0.45:
                                    expanded.append(j)
                                    score_map[j] = float(base[j]) + 0.08
                                    seen.add(j)
                                    break
                for i in ord_i:
                    if i not in seen:
                        expanded.append(i)
                        seen.add(i)
                    if len(expanded) >= top_k:
                        break
                return self._pack(expanded[:top_k], score_map, top_k=top_k), route
            return self._pack(ord_i[:top_k], score_map, top_k=top_k), route

        # Action 4: deep_multi_hop (Query Decomposition + Multi-Evidence Retrieval + Cross-Doc Graph + Rerank + Dedup)
        sub_qs = decompose_multihop_query(query, legal_mode=legal_mode) if use_decomposition else [query]
        pooled_scores = np.zeros(len(self.chunks), dtype=np.float32)
        sub_hit_count = np.zeros(len(self.chunks), dtype=np.float32)
        sub_top_picks: list[int] = []

        b_main = np.zeros(len(self.chunks), dtype=np.float32)
        d_main = np.zeros(len(self.chunks), dtype=np.float32)
        for s_idx, sq in enumerate(sub_qs):
            sc, b_raw, d_raw = self._score_hybrid_single(
                sq, legal_mode=legal_mode, use_cache=use_cache, use_rerank=use_rerank
            )
            w = 1.0 if s_idx == 0 else 0.70
            pooled_scores = np.maximum(pooled_scores, w * sc)
            top_sub = [int(i) for i in np.argsort(-sc)[:4]]
            for rank_pos, idx in enumerate(top_sub):
                sub_hit_count[idx] += 1.0
                if rank_pos < 2 and idx not in sub_top_picks:
                    sub_top_picks.append(idx)
            if s_idx == 0:
                b_main, d_main = b_raw, d_raw

        # Coverage bonus for passages matching main query or distinct sub-queries
        if use_rerank and len(sub_qs) > 1:
            pooled_scores += 0.08 * np.minimum(sub_hit_count, 2.0)

        ranked_pool = [int(i) for i in np.argsort(-pooled_scores)[:25]]
        score_map = {i: float(pooled_scores[i]) for i in ranked_pool}

        # Multi-evidence seed assembly: take top-2 overall + best distinct sub-query anchor
        expanded: list[int] = []
        seen: set[int] = set()
        for idx in ranked_pool[:2]:
            expanded.append(idx)
            seen.add(idx)
        if use_decomposition and len(sub_qs) > 1:
            for idx in sub_top_picks:
                if idx not in seen:
                    expanded.append(idx)
                    score_map[idx] = float(pooled_scores[idx]) + 0.05
                    seen.add(idx)
                if len(expanded) >= 3:
                    break

        # Cross-provision / cross-document graph expansion
        if use_graph:
            nbr_candidates: list[tuple[int, float]] = []
            for s_idx in expanded[:2]:
                cnode = f"C:{s_idx}"
                if not self.kg.has_node(cnode):
                    continue
                for nb in self.kg.neighbors(cnode):
                    if nb.startswith("C:"):
                        j = int(nb[2:])
                        if j not in seen:
                            w = float(self.kg[cnode][nb]["weight"])
                            nbr_candidates.append((j, w * (0.30 + float(pooled_scores[j]))))
                    elif (not legal_mode) and nb.startswith("E:"):
                        # Dataset-agnostic high-IDF selective entity bridge (low-degree hubs only, avoids noisy chat/news dilution)
                        ew = float(self.kg[cnode][nb]["weight"])
                        if ew >= 3.2 and self.kg.degree(nb) <= 5:
                            for nb2 in self.kg.neighbors(nb):
                                if nb2.startswith("C:"):
                                    j = int(nb2[2:])
                                    if j not in seen:
                                        nbr_candidates.append((j, 0.25 * ew * (0.20 + float(pooled_scores[j]))))
            nbr_candidates.sort(key=lambda x: -x[1])
            graph_slot_cap = 4 if legal_mode else 4
            for j, nsc in nbr_candidates:
                if j not in seen and (
                    float(d_main[j]) >= 0.26 or float(b_main[j]) >= 1.5 or float(pooled_scores[j]) >= 0.35
                ):
                    expanded.append(j)
                    score_map[j] = float(pooled_scores[j]) + 0.12 * nsc
                    seen.add(j)
                if len(expanded) >= graph_slot_cap:
                    break

        for idx in ranked_pool:
            if idx not in seen:
                expanded.append(idx)
                seen.add(idx)
            if len(expanded) >= top_k:
                break

        return self._pack(expanded[:top_k], score_map, top_k=top_k), "deep_multi_hop"
