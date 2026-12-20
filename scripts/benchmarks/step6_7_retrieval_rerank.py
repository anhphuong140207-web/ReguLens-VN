"""Step 6 & Step 7 Benchmark: Retrieval Strategies + Reranking & Threshold Filtering.

Uses the cached 300-chunk Vietnamese legal technical benchmark and 20 queries from Step 4.
Step 6 compares:
  1. BM25Okapi
  2. Dense (MiniLM-L12-v2 fp32)
  3. Hybrid RRF (k=60, BM25 + Dense)
  4. Weighted Hybrid (min-max normalized BM25 + Dense) + Legal Locator Boost
Step 7 compares rerankers + noise cutoff thresholds on top of Step 6 candidates (Top-15 -> Top-5):
  1. No Reranker (Step 6 baseline)
  2. Legal Anchor + Lexical Coverage Feature Reranker (with abstention threshold)
  3. Sentence-Window MaxSim Bi-Encoder Reranker (reusing cached MiniLM, zero extra model RAM)
  4. Combined Legal Feature + MaxSim Reranker + Score-Floor Abstention Gate
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "results" / "benchmarks"
OUT_PATH = BENCH_DIR / "step6_7_retrieval_rerank.json"

LOCATOR_NUM_RE = re.compile(r"\b(?:điều|khoản)\s+(\d+[a-z]?)\b", re.I)
KEY_LEGAL_PHRASES = (
    "thử việc",
    "làm thêm",
    "tăng ca",
    "nghỉ hằng năm",
    "nghỉ phép",
    "hợp đồng lao động",
    "300 giờ",
    "200 giờ",
    "180 ngày",
    "60 ngày",
    "12 tháng",
    "chưa đủ 12 tháng",
    "chưa trọn tháng",
    "44 giờ",
    "ngày lễ",
)


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).casefold()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", norm(text), flags=re.UNICODE)


def eval_ranked(runs: list[tuple[dict, list[tuple[str, float]], float]]) -> dict:
    in_scope = [x for x in runs if x[0].get("gold_ids")]
    out_scope = [x for x in runs if not x[0].get("gold_ids")]
    hit1 = hit3 = hit5 = rec5 = mrr5 = ndcg5 = 0.0
    abstain_correct = 0
    false_abstain = 0
    lats = []
    for q, res, lat_ms in runs:
        lats.append(lat_ms)
        gold = set(q.get("gold_ids", []))
        top5 = [cid for cid, _ in res[:5]]
        if not gold:
            if not top5:
                abstain_correct += 1
            continue
        if not top5:
            false_abstain += 1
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
    n_out = max(1, len(out_scope))
    lats_s = sorted(lats)
    return {
        "hit_at_1": round(hit1 / n_in, 4),
        "hit_at_3": round(hit3 / n_in, 4),
        "hit_at_5": round(hit5 / n_in, 4),
        "recall_at_5": round(rec5 / n_in, 4),
        "mrr_at_5": round(mrr5 / n_in, 4),
        "ndcg_at_5": round(ndcg5 / n_in, 4),
        "out_of_scope_abstain_rate": round(abstain_correct / n_out, 4),
        "in_scope_false_abstain_rate": round(false_abstain / n_in, 4),
        "p50_ms": round(lats_s[len(lats_s) // 2], 3),
        "p95_ms": round(lats_s[min(len(lats_s) - 1, int(len(lats_s) * 0.95))], 3),
    }


def minmax(arr: np.ndarray) -> np.ndarray:
    mx = float(np.max(arr)) if arr.size else 0.0
    mn = float(np.min(arr)) if arr.size else 0.0
    if mx <= mn:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    data = json.loads((BENCH_DIR / "_step4_bench_data.json").read_text(encoding="utf-8"))
    chunks = data["chunks"]
    queries = data["queries"]
    emb_f32 = np.load(BENCH_DIR / "_step4_emb_f32.npy")
    q_embs = np.load(BENCH_DIR / "_step4_q_embs.npy")
    proc = psutil.Process(os.getpid())

    texts = [norm(c["text"]) for c in chunks]
    locs = [norm(c["locator"]) for c in chunks]
    cids = [c["chunk_id"] for c in chunks]
    token_sets = [set(tokenize(t)) for t in texts]
    bm25 = BM25Okapi([tokenize(t) for t in texts])

    # ================= STEP 6: RETRIEVAL =================
    runs_bm25, runs_dense, runs_rrf, runs_hybrid_boost = [], [], [], []
    top15_for_step7: list[tuple[dict, list[tuple[int, float, float, float]], np.ndarray]] = []

    for q, qv in zip(queries, q_embs, strict=True):
        qtext = norm(q["selected_text"])
        qtoks = tokenize(qtext)
        q_loc_nums = set(LOCATOR_NUM_RE.findall(qtext))

        # BM25
        t0 = perf_counter()
        b_scores = np.asarray(bm25.get_scores(qtoks), dtype=np.float32)
        b_order = [int(i) for i in np.argsort(-b_scores) if b_scores[i] > 0]
        runs_bm25.append((q, [(cids[i], float(b_scores[i])) for i in b_order[:5]], (perf_counter() - t0) * 1000))

        # Dense
        t0 = perf_counter()
        d_scores = (emb_f32 @ qv).astype(np.float32)
        d_order = [int(i) for i in np.argsort(-d_scores)]
        runs_dense.append((q, [(cids[i], float(d_scores[i])) for i in d_order[:5]], (perf_counter() - t0) * 1000))

        # Hybrid RRF (k=60)
        t0 = perf_counter()
        rrf: dict[int, float] = {}
        for rank, i in enumerate(b_order[:25], 1):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + rank)
        for rank, i in enumerate(d_order[:25], 1):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + rank)
        rrf_sorted = sorted(rrf.items(), key=lambda x: -x[1])
        runs_rrf.append((q, [(cids[i], float(s)) for i, s in rrf_sorted[:5]], (perf_counter() - t0) * 1000))

        # Weighted Hybrid + Locator Anchor Boost (using raw scores + min-max norm)
        t0 = perf_counter()
        bn = minmax(b_scores)
        dn = minmax(np.maximum(d_scores, 0.0))
        comb = 0.55 * bn + 0.45 * dn
        for i in range(len(chunks)):
            if q_loc_nums and any(num in locs[i] for num in q_loc_nums):
                comb[i] += 0.25
        c_order = [int(i) for i in np.argsort(-comb)[:15]]
        runs_hybrid_boost.append((q, [(cids[i], float(comb[i])) for i in c_order[:5]], (perf_counter() - t0) * 1000))
        top15_for_step7.append((q, [(i, float(comb[i]), float(b_scores[i]), float(d_scores[i])) for i in c_order], qv))

    step6_results = [
        {"method": "R1_BM25_only", **eval_ranked(runs_bm25)},
        {"method": "R2_Dense_MiniLM_only", **eval_ranked(runs_dense)},
        {"method": "R3_Hybrid_RRF_k60", **eval_ranked(runs_rrf)},
        {"method": "R4_Weighted_Hybrid_Plus_LocatorBoost", **eval_ranked(runs_hybrid_boost)},
    ]

    # ================= STEP 7: RERANKING & THRESHOLD FILTERING =================
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu", local_files_only=True
    )

    # Pre-split chunk sentences for Windowed MaxSim (ColBERT-style lightweight reranking)
    chunk_sents: dict[int, list[str]] = {}
    for i, t in enumerate(texts):
        sents = [s.strip() for s in re.split(r"(?:\n+|(?<=[.;])\s+)", t) if len(s.strip()) >= 15]
        chunk_sents[i] = sents[:12] if sents else [t[:300]]

    runs_rr_none = runs_hybrid_boost
    runs_rr_feature, runs_rr_maxsim, runs_rr_combined = [], [], []

    for q, cand15, qv in top15_for_step7:
        qtext = norm(q["selected_text"])
        qtoks = set(tokenize(qtext))
        q_phrases = [ph for ph in KEY_LEGAL_PHRASES if ph in qtext]
        q_loc_nums = set(LOCATOR_NUM_RE.findall(qtext))

        # Reranker 2: Legal Anchor + Phrase Coverage + Abstention Gate
        t0 = perf_counter()
        scored_feat = []
        for idx, base_sc, b_raw, d_raw in cand15:
            # Gate out-of-scope: require sufficient dense cosine AND lexical overlap
            overlap = len(qtoks & token_sets[idx]) / max(1, len(qtoks))
            phrase_hit = sum(1 for ph in q_phrases if ph in texts[idx]) / max(1, len(q_phrases)) if q_phrases else 0.0
            loc_hit = 1.0 if (q_loc_nums and any(n in locs[idx] for n in q_loc_nums)) else 0.0
            score = 0.45 * base_sc + 0.30 * overlap + 0.25 * phrase_hit + 0.35 * loc_hit
            # Abstention threshold: out-of-scope queries typically have low dense sim (<0.52) OR near-zero lexical match (<0.20)
            if d_raw >= 0.48 and (overlap >= 0.28 or phrase_hit > 0 or loc_hit > 0) and b_raw >= 4.0:
                scored_feat.append((idx, score))
        scored_feat.sort(key=lambda x: -x[1])
        runs_rr_feature.append((q, [(cids[i], float(s)) for i, s in scored_feat[:5]], (perf_counter() - t0) * 1000))

        # Reranker 3: Sentence-Window MaxSim using cached MiniLM (zero extra model RAM)
        t0 = perf_counter()
        scored_ms = []
        all_sents = []
        slices = []
        for idx, _, _, _ in cand15:
            s_list = chunk_sents[idx]
            slices.append((idx, len(all_sents), len(all_sents) + len(s_list)))
            all_sents.extend(s_list)
        s_embs = np.asarray(
            st.encode(
                all_sents, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )
        s_sims = s_embs @ qv
        maxsim_map: dict[int, float] = {}
        for idx, start, end in slices:
            ms = float(np.max(s_sims[start:end])) if end > start else 0.0
            maxsim_map[idx] = ms
            scored_ms.append((idx, ms))
        scored_ms.sort(key=lambda x: -x[1])
        runs_rr_maxsim.append((q, [(cids[i], float(s)) for i, s in scored_ms[:5]], (perf_counter() - t0) * 1000))

        # Reranker 4: Combined Legal Feature + MaxSim + Threshold Abstention Gate
        t0 = perf_counter()
        scored_comb = []
        for idx, base_sc, b_raw, _d_raw in cand15:
            overlap = len(qtoks & token_sets[idx]) / max(1, len(qtoks))
            phrase_hit = sum(1 for ph in q_phrases if ph in texts[idx]) / max(1, len(q_phrases)) if q_phrases else 0.0
            loc_hit = 1.0 if (q_loc_nums and any(n in locs[idx] for n in q_loc_nums)) else 0.0
            ms = maxsim_map[idx]
            score = 0.35 * base_sc + 0.35 * ms + 0.20 * overlap + 0.25 * phrase_hit + 0.35 * loc_hit
            if ms >= 0.54 and b_raw >= 4.0 and (overlap >= 0.28 or phrase_hit > 0 or loc_hit > 0):
                scored_comb.append((idx, score))
        scored_comb.sort(key=lambda x: -x[1])
        # Total latency includes MaxSim encoding + feature fusion
        runs_rr_combined.append(
            (q, [(cids[i], float(s)) for i, s in scored_comb[:5]], runs_rr_maxsim[-1][2] + (perf_counter() - t0) * 1000)
        )

    step7_results = [
        {"reranker": "RR0_No_Reranker_Baseline", **eval_ranked(runs_rr_none)},
        {"reranker": "RR1_LegalFeature_Plus_AbstainGate", **eval_ranked(runs_rr_feature)},
        {"reranker": "RR2_MiniLM_SentenceMaxSim", **eval_ranked(runs_rr_maxsim)},
        {"reranker": "RR3_Hybrid_LegalFeature_MaxSim_Gate", **eval_ranked(runs_rr_combined)},
    ]

    payload = {
        "step": "step6_7_retrieval_rerank",
        "scope_warning": "TECHNICAL_BENCHMARK_ONLY (300 chunks, 20 queries; non-production corpus)",
        "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "blocked_cross_encoders": [
            {
                "model": "BAAI/bge-reranker-v2-m3",
                "status": "BLOCKED_BY_HARDWARE",
                "reason": "Not cached locally; ~2.27 GB download unsafe on C: (2.71 GB) and 4.2 GB RAM CPU host.",
            },
            {
                "model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                "status": "NOT_CACHED_LOCAL",
                "reason": "Offline benchmark avoids C: downloads; candidate for future GPU/16GB RAM server.",
            },
        ],
        "step6_retrieval": step6_results,
        "step7_reranking": step7_results,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== STEP 6: RETRIEVAL ===")
    for r in step6_results:
        print(
            f"{r['method']:38s} | H@1={r['hit_at_1']:.3f} H@3={r['hit_at_3']:.3f} H@5={r['hit_at_5']:.3f} | MRR@5={r['mrr_at_5']:.3f} nDCG@5={r['ndcg_at_5']:.3f} | abst={r['out_of_scope_abstain_rate']:.2f} | p50={r['p50_ms']:.2f}ms"
        )
    print("=== STEP 7: RERANKING ===")
    for r in step7_results:
        print(
            f"{r['reranker']:38s} | H@1={r['hit_at_1']:.3f} H@3={r['hit_at_3']:.3f} H@5={r['hit_at_5']:.3f} | MRR@5={r['mrr_at_5']:.3f} nDCG@5={r['ndcg_at_5']:.3f} | abst={r['out_of_scope_abstain_rate']:.2f} false_abst={r['in_scope_false_abstain_rate']:.2f} | p50={r['p50_ms']:.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
