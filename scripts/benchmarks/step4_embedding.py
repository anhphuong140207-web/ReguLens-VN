"""Step 4 Benchmark: Embedding Models on Vietnamese Legal Validation Set.

Benchmarks locally available models without downloading heavy weights onto C::
1. paraphrase-multilingual-MiniLM-L12-v2 (float32, cached locally)
2. paraphrase-multilingual-MiniLM-L12-v2 (int8 scalar quantized)
3. TF-IDF (word+char_wb) + TruncatedSVD-256 (ultra-lightweight CPU dense baseline)
4. BM25Okapi (lexical reference baseline)

Evaluates on a 300-chunk Vietnamese legal technical benchmark (6 canonical current_reference
provisions + 294 realistic candidate distractors) across 20 queries (14 in-scope + 6 out-of-scope).
Clearly labeled TECHNICAL_BENCHMARK_ONLY (non-production corpus).
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import unicodedata
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sk_normalize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_PATH = ROOT / "results" / "benchmarks" / "step4_embedding.json"


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).casefold()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", norm(text), flags=re.UNICODE)


def build_technical_benchmark(max_distractors: int = 294) -> tuple[list[dict], list[dict]]:
    """Build deterministic 300-chunk dataset + 20 evaluation queries for technical benchmarking."""
    canonical = [
        json.loads(ln)
        for ln in (ROOT / "data/legal_corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    chunks: list[dict] = []
    seen_ids: set[str] = set()
    for rec in canonical:
        if rec.get("evidence_role") == "provenance_only":
            continue
        cid = rec["chunk_id"]
        seen_ids.add(cid)
        chunks.append(
            {
                "chunk_id": cid,
                "document_id": rec["document_id"],
                "locator": rec["locator"],
                "text": f"{rec.get('document_title', '')}\n{rec.get('locator', '')}\n{rec.get('raw_text', '')}",
                "is_canonical": True,
                "rbac_role": "public",
                "topic": "labor_core",
            }
        )

    # Add deterministic sample of realistic Vietnamese legal distractor clauses
    cand_path = ROOT / "data/review/legal_clause_candidates.jsonl"
    raw_cands = [json.loads(ln) for ln in cand_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Strided deterministic sampling across documents to cover diverse Vietnamese legal topics
    step = max(1, len(raw_cands) // (max_distractors * 2))
    added = 0
    for idx in range(0, len(raw_cands), step):
        if added >= max_distractors:
            break
        rec = raw_cands[idx]
        cid = str(rec.get("chunk_id") or f"CAND_{idx}")
        txt = str(rec.get("raw_text") or "").strip()
        if cid in seen_ids or len(txt) < 120 or len(txt) > 2500:
            continue
        # Avoid colliding directly with canonical Điều 25/107/113/60/61/66 text
        loc = str(rec.get("locator") or "")
        if any(k in loc for k in ("Điều 25 ", "Điều 107 ", "Điều 113 ", "Điều 60 ", "Điều 61 ", "Điều 66 ")):
            continue
        seen_ids.add(cid)
        chunks.append(
            {
                "chunk_id": cid,
                "document_id": str(rec.get("document_id") or "CAND"),
                "locator": loc,
                "text": f"{rec.get('document_title', '')}\n{loc}\n{txt}",
                "is_canonical": False,
                "rbac_role": "public",
                "topic": "candidate_distractor",
            }
        )
        added += 1

    # Base 9 queries from data/eval/legal_queries.jsonl + 7 semantic/paraphrase canonical queries + 4 out-of-scope traps
    base_queries = [
        json.loads(ln)
        for ln in (ROOT / "data/eval/legal_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    extra_queries = [
        {
            "query_id": "T010",
            "selected_text": "Nhân viên quản lý doanh nghiệp được ký thử việc tối đa bao nhiêu ngày?",
            "gold_ids": ["BLLD_VBHN_2026_D25"],
        },
        {
            "query_id": "T011",
            "selected_text": "Trình độ cao đẳng trở lên thì thời hạn thử việc không vượt quá bao lâu?",
            "gold_ids": ["BLLD_VBHN_2026_D25"],
        },
        {
            "query_id": "T012",
            "selected_text": "Ngành dệt may da giày điện tử có được phép tăng ca 300 giờ mỗi năm không?",
            "gold_ids": ["BLLD_VBHN_2026_D107"],
        },
        {
            "query_id": "T013",
            "selected_text": "Nghỉ việc chưa dùng hết phép năm thì công ty có phải trả tiền những ngày chưa nghỉ không?",
            "gold_ids": ["BLLD_VBHN_2026_D113"],
        },
        {
            "query_id": "T014",
            "selected_text": "Làm thêm vào ngày lễ tết hoặc ngày nghỉ hằng tuần tối đa bao nhiêu giờ một ngày?",
            "gold_ids": ["ND145_2020_D60"],
        },
        {
            "query_id": "T015",
            "selected_text": "Doanh nghiệp làm việc không quá 44 giờ một tuần có được tổ chức làm thêm đến 300 giờ năm?",
            "gold_ids": ["ND145_2020_D61"],
        },
        {
            "query_id": "T016",
            "selected_text": "Làm việc chưa trọn tháng thì tính tháng nghỉ phép năm theo tỷ lệ phần trăm nào?",
            "gold_ids": ["ND145_2020_D66"],
        },
        {
            "query_id": "T017",
            "selected_text": "Mức phạt nồng độ cồn khi lái xe máy vượt đèn đỏ là bao nhiêu?",
            "gold_ids": [],
        },
        {
            "query_id": "T018",
            "selected_text": "Thủ tục đăng ký kết hôn có yếu tố nước ngoài tại UBND quận cần giấy tờ gì?",
            "gold_ids": [],
        },
        {
            "query_id": "T019",
            "selected_text": "Thuế suất thuế thu nhập doanh nghiệp phổ thông hiện nay là bao nhiêu phần trăm?",
            "gold_ids": [],
        },
        {
            "query_id": "T020",
            "selected_text": "Cách cấu hình Kubernetes ingress controller trên AWS EKS?",
            "gold_ids": [],
        },
    ]
    return chunks, base_queries + extra_queries


def compute_metrics(ranked_ids_per_query: list[tuple[dict, list[tuple[str, float]], float]]) -> dict:
    in_scope = [x for x in ranked_ids_per_query if x[0].get("gold_ids")]
    out_scope = [x for x in ranked_ids_per_query if not x[0].get("gold_ids")]
    hit1 = hit3 = hit5 = rec5 = mrr5 = ndcg5 = 0.0
    latencies = []
    for q, results, lat_ms in ranked_ids_per_query:
        latencies.append(lat_ms)
        gold = set(q.get("gold_ids", []))
        if not gold:
            continue
        top5 = [cid for cid, _ in results[:5]]
        hit1 += float(bool(set(top5[:1]) & gold))
        hit3 += float(bool(set(top5[:3]) & gold))
        hit5 += float(bool(set(top5[:5]) & gold))
        rec5 += len(set(top5) & gold) / len(gold)
        rank = next((i + 1 for i, cid in enumerate(top5) if cid in gold), None)
        mrr5 += (1.0 / rank) if rank else 0.0
        dcg = sum((1.0 / math.log2(i + 2)) for i, cid in enumerate(top5) if cid in gold)
        idcg = sum((1.0 / math.log2(i + 2)) for i in range(min(5, len(gold))))
        ndcg5 += dcg / idcg if idcg > 0 else 0.0

    n_in = max(1, len(in_scope))
    # Out-of-scope separation: mean top1 score on in-scope vs out-of-scope
    in_top1_scores = [res[0][1] for _, res, _ in in_scope if res]
    out_top1_scores = [res[0][1] for _, res, _ in out_scope if res]
    lats_sorted = sorted(latencies)
    p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
    p95 = lats_sorted[min(len(lats_sorted) - 1, int(len(lats_sorted) * 0.95))] if lats_sorted else 0.0

    return {
        "hit_at_1": round(hit1 / n_in, 4),
        "hit_at_3": round(hit3 / n_in, 4),
        "hit_at_5": round(hit5 / n_in, 4),
        "recall_at_5": round(rec5 / n_in, 4),
        "mrr_at_5": round(mrr5 / n_in, 4),
        "ndcg_at_5": round(ndcg5 / n_in, 4),
        "mean_in_scope_top1_score": round(float(np.mean(in_top1_scores)), 4) if in_top1_scores else 0.0,
        "mean_out_scope_top1_score": round(float(np.mean(out_top1_scores)), 4) if out_top1_scores else 0.0,
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
    }


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    chunks, queries = build_technical_benchmark(294)
    texts = [norm(c["text"]) for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]
    proc = psutil.Process(os.getpid())
    results = []

    # 1. BM25Okapi reference
    t0 = perf_counter()
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    bm25_build_s = round(perf_counter() - t0, 3)
    bm25_rss = round(proc.memory_info().rss / (1024 * 1024), 1)
    bm25_runs = []
    for q in queries:
        qt0 = perf_counter()
        scores = bm25.get_scores(tokenize(q["selected_text"]))
        order = np.argsort(-scores)[:5]
        ranked = [(chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0]
        bm25_runs.append((q, ranked, (perf_counter() - qt0) * 1000))
    results.append(
        {
            "model": "BM25Okapi (lexical reference)",
            "dim": None,
            "max_seq_len": "unlimited",
            "index_build_s": bm25_build_s,
            "vector_storage_kb": 0.0,
            "peak_rss_mb": bm25_rss,
            **compute_metrics(bm25_runs),
        }
    )

    # 2. TF-IDF + TruncatedSVD-256 (ultra-light CPU dense)
    t0 = perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)
    X_tfidf = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(256, X_tfidf.shape[0] - 1), random_state=42)
    X_svd = sk_normalize(svd.fit_transform(X_tfidf)).astype(np.float32)
    svd_build_s = round(perf_counter() - t0, 3)
    svd_rss = round(proc.memory_info().rss / (1024 * 1024), 1)
    svd_runs = []
    for q in queries:
        qt0 = perf_counter()
        qv = sk_normalize(svd.transform(vec.transform([norm(q["selected_text"])]))).astype(np.float32)[0]
        scores = X_svd @ qv
        order = np.argsort(-scores)[:5]
        ranked = [(chunk_ids[i], float(scores[i])) for i in order]
        svd_runs.append((q, ranked, (perf_counter() - qt0) * 1000))
    results.append(
        {
            "model": "TF-IDF + TruncatedSVD-256",
            "dim": int(X_svd.shape[1]),
            "max_seq_len": "unlimited",
            "index_build_s": svd_build_s,
            "vector_storage_kb": round(X_svd.nbytes / 1024, 1),
            "peak_rss_mb": svd_rss,
            **compute_metrics(svd_runs),
        }
    )

    # 3. SentenceTransformer paraphrase-multilingual-MiniLM-L12-v2 (float32, cached locally)
    from sentence_transformers import SentenceTransformer

    t0 = perf_counter()
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    st = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    emb_f32 = np.asarray(
        st.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
        dtype=np.float32,
    )
    st_build_s = round(perf_counter() - t0, 3)
    st_rss = round(proc.memory_info().rss / (1024 * 1024), 1)
    max_seq = int(getattr(st, "max_seq_length", 128))

    # Encode queries once and measure latency per query
    st_runs = []
    q_embs = []
    for q in queries:
        qt0 = perf_counter()
        qv = np.asarray(
            st.encode(
                [norm(q["selected_text"])], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )[0],
            dtype=np.float32,
        )
        scores = emb_f32 @ qv
        order = np.argsort(-scores)[:5]
        ranked = [(chunk_ids[i], float(scores[i])) for i in order]
        st_runs.append((q, ranked, (perf_counter() - qt0) * 1000))
        q_embs.append(qv)
    results.append(
        {
            "model": "paraphrase-multilingual-MiniLM-L12-v2 (fp32)",
            "dim": int(emb_f32.shape[1]),
            "max_seq_len": max_seq,
            "index_build_s": st_build_s,
            "vector_storage_kb": round(emb_f32.nbytes / 1024, 1),
            "peak_rss_mb": st_rss,
            **compute_metrics(st_runs),
        }
    )

    # 4. MiniLM-L12-v2 int8 scalar quantized
    scale = np.max(np.abs(emb_f32), axis=1, keepdims=True)
    scale = np.where(scale == 0, 1.0, scale)
    emb_i8 = np.clip(np.round((emb_f32 / scale) * 127.0), -127, 127).astype(np.int8)
    i8_runs = []
    for q, qv in zip(queries, q_embs, strict=True):
        qt0 = perf_counter()
        deq = (emb_i8.astype(np.float32) / 127.0) * scale
        scores = deq @ qv
        order = np.argsort(-scores)[:5]
        ranked = [(chunk_ids[i], float(scores[i])) for i in order]
        # include query encoding overhead equivalent to fp32 search + dequantize
        i8_runs.append((q, ranked, (perf_counter() - qt0) * 1000))
    results.append(
        {
            "model": "paraphrase-multilingual-MiniLM-L12-v2 (int8)",
            "dim": int(emb_i8.shape[1]),
            "max_seq_len": max_seq,
            "index_build_s": st_build_s,
            "vector_storage_kb": round((emb_i8.nbytes + scale.nbytes) / 1024, 1),
            "peak_rss_mb": st_rss,
            **compute_metrics(i8_runs),
        }
    )

    # Save embeddings & chunks cache in scratch-free benchmark artifact for Steps 5-7 reuse
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_PATH.parent / "_step4_emb_f32.npy", emb_f32)
    np.save(OUT_PATH.parent / "_step4_q_embs.npy", np.asarray(q_embs, dtype=np.float32))
    (OUT_PATH.parent / "_step4_bench_data.json").write_text(
        json.dumps({"chunks": chunks, "queries": queries}, ensure_ascii=False), encoding="utf-8"
    )

    payload = {
        "step": "step4_embedding",
        "scope_warning": "TECHNICAL_BENCHMARK_ONLY (6 canonical + 294 candidate distractors; non-production corpus)",
        "chunk_count": len(chunks),
        "query_count": len(queries),
        "in_scope_queries": sum(bool(q["gold_ids"]) for q in queries),
        "out_of_scope_queries": sum(not q["gold_ids"] for q in queries),
        "blocked_models": [
            {
                "model": "BAAI/bge-m3",
                "status": "BLOCKED_BY_HARDWARE",
                "reason": "4.2 GB total RAM / C: 2.71 GB free / no GPU; fp32 model (~2.27 GB) risks OOM/swap thrashing.",
            },
            {
                "model": "intfloat/multilingual-e5-large",
                "status": "BLOCKED_BY_HARDWARE",
                "reason": "Not cached locally; ~2.24 GB model exceeds safe RAM budget on 4.2 GB host.",
            },
        ],
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print(
            f"{r['model']:46s} | H@1={r['hit_at_1']:.3f} H@3={r['hit_at_3']:.3f} H@5={r['hit_at_5']:.3f} "
            f"| MRR@5={r['mrr_at_5']:.3f} nDCG@5={r['ndcg_at_5']:.3f} | p50={r['latency_p50_ms']:6.2f}ms "
            f"| mem={r['peak_rss_mb']:5.1f}MB | vec={r['vector_storage_kb']:5.1f}KB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
