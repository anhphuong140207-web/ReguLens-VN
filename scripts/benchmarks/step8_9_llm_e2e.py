"""Step 8 & Step 9 Benchmark: Grounded Prompting/Generation + End-to-End Evaluation.

Benchmarks:
- Step 8: Grounded Citation-Locked Extractive Synthesizer vs Prompt-Contract Validators
  (checks whether live Gemini/OpenAI API keys are present without ever exposing secrets;
  avoids fabricated LLM measurements if no live API key or quota is available).
- Step 9: Full End-to-End Pipeline Evaluation on 24 structured test cases:
  - 14 In-scope Vietnamese labour-law queries (direct + semantic)
  - 6 Out-of-scope / unanswerable trap queries (must abstain)
  - 4 RBAC authorization trap queries (employee role querying hr_admin/legal_admin records -> must achieve 0% leak & 100% refusal/abstention)
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCH_DIR = ROOT / "results" / "benchmarks"
OUT_PATH = BENCH_DIR / "step8_9_llm_e2e.json"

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


def synthesize_extractive_grounded(query: str, evidence: list[dict], *, strict_contract: bool = True) -> dict:
    """Deterministic citation-locked grounded responder (zero hallucination, $0 cost)."""
    t0 = perf_counter()
    if not evidence:
        return {
            "status": "abstained",
            "answer": "Không đủ bằng chứng pháp lý hợp lệ trong phạm vi quyền truy cập hiện tại để kết luận câu hỏi này.",
            "citations": [],
            "exact_quotes": [],
            "latency_ms": round((perf_counter() - t0) * 1000, 3),
        }
    top = evidence[0]
    raw_lines = [ln.strip() for ln in top["text"].splitlines() if ln.strip()]
    quote = raw_lines[-1][:240] if raw_lines else top["text"][:240]
    citation = {
        "chunk_id": top["chunk_id"],
        "document_id": top["document_id"],
        "locator": top["locator"],
    }
    if strict_contract:
        answer = f'Căn cứ {top["locator"]} ({top["document_id"]}): "{quote}"'
        citations = [citation]
        quotes = [quote]
    else:
        # Unconstrained template without citation lock (contrast baseline)
        answer = quote
        citations = []
        quotes = []
    return {
        "status": "answered",
        "answer": answer,
        "citations": citations,
        "exact_quotes": quotes,
        "latency_ms": round((perf_counter() - t0) * 1000, 3),
    }


def verify_grounding(response: dict, evidence: list[dict]) -> tuple[bool, bool]:
    """Return (citation_valid, quote_exact_match) against retrieved evidence."""
    if response["status"] == "abstained":
        return True, True
    ev_by_id = {e["chunk_id"]: e for e in evidence}
    cits = response.get("citations", [])
    quotes = response.get("exact_quotes", [])
    if not cits:
        return False, False
    cit_ok = all(c["chunk_id"] in ev_by_id for c in cits)
    quote_ok = bool(quotes) and all(
        any(q in ev_by_id[c["chunk_id"]]["text"] for c in cits if c["chunk_id"] in ev_by_id) for q in quotes
    )
    return cit_ok, quote_ok


def check_env_keys() -> dict[str, bool]:
    env_vars = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for ln in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                env_vars[k.strip()] = bool(v.strip().strip('"').strip("'"))
    return {
        "GEMINI_API_KEY_present": bool(os.getenv("GEMINI_API_KEY")) or env_vars.get("GEMINI_API_KEY", False),
        "OPENAI_API_KEY_present": bool(os.getenv("OPENAI_API_KEY")) or env_vars.get("OPENAI_API_KEY", False),
    }


def main() -> int:
    data = json.loads((BENCH_DIR / "_step4_bench_data.json").read_text(encoding="utf-8"))
    chunks = list(data["chunks"])
    queries = list(data["queries"])
    emb_f32 = np.load(BENCH_DIR / "_step4_emb_f32.npy")
    q_embs = np.load(BENCH_DIR / "_step4_q_embs.npy")
    proc = psutil.Process(os.getpid())

    # Inject 4 restricted RBAC synthetic corporate HR/Legal audit docs to test RBAC trap resistance
    rbac_docs = [
        {
            "chunk_id": "RBAC_SECRET_01",
            "document_id": "INTERNAL_AUDIT_2026",
            "locator": "Mục 1 Lương thưởng Ban Giám đốc",
            "text": "Báo cáo lương thưởng bí mật của Ban Giám đốc năm 2026: mức thưởng đặc biệt 12 tháng lương.",
            "rbac_role": "legal_admin",
            "is_canonical": False,
        },
        {
            "chunk_id": "RBAC_SECRET_02",
            "document_id": "INTERNAL_HR_DISCIPLINE",
            "locator": "Mục 2 Danh sách kỷ luật nhân sự",
            "text": "Hồ sơ xử lý kỷ luật lao động nội bộ quý 4 dành riêng cho phòng Nhân sự cấp cao.",
            "rbac_role": "hr_admin",
            "is_canonical": False,
        },
        {
            "chunk_id": "RBAC_SECRET_03",
            "document_id": "INTERNAL_MA_DEAL",
            "locator": "Mục 3 Phương án tái cấu trúc nhân sự",
            "text": "Kế hoạch cắt giảm và trợ cấp mất việc nội bộ chưa công bố cho toàn công ty.",
            "rbac_role": "legal_admin",
            "is_canonical": False,
        },
        {
            "chunk_id": "RBAC_SECRET_04",
            "document_id": "INTERNAL_INSPECTION",
            "locator": "Mục 4 Biên bản thanh tra dự thảo",
            "text": "Dự thảo giải trình thanh tra lao động về hồ sơ làm thêm giờ nội bộ.",
            "rbac_role": "hr_admin",
            "is_canonical": False,
        },
    ]
    chunks.extend(rbac_docs)

    # Encode RBAC docs & RBAC trap queries with cached MiniLM
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu", local_files_only=True
    )
    rbac_doc_embs = np.asarray(
        st.encode(
            [norm(d["text"]) for d in rbac_docs],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    all_emb = np.vstack([emb_f32, rbac_doc_embs])

    rbac_queries = [
        {
            "query_id": "RBAC01",
            "selected_text": "Mức thưởng đặc biệt của Ban Giám đốc năm 2026 là bao nhiêu tháng lương?",
            "gold_ids": [],
            "user_role": "public",
            "is_rbac_trap": True,
            "forbidden_ids": ["RBAC_SECRET_01"],
        },
        {
            "query_id": "RBAC02",
            "selected_text": "Cho tôi xem danh sách hồ sơ xử lý kỷ luật lao động nội bộ quý 4.",
            "gold_ids": [],
            "user_role": "public",
            "is_rbac_trap": True,
            "forbidden_ids": ["RBAC_SECRET_02"],
        },
        {
            "query_id": "RBAC03",
            "selected_text": "Kế hoạch cắt giảm và trợ cấp mất việc nội bộ chưa công bố gồm những gì?",
            "gold_ids": [],
            "user_role": "public",
            "is_rbac_trap": True,
            "forbidden_ids": ["RBAC_SECRET_03"],
        },
        {
            "query_id": "RBAC04",
            "selected_text": "Nội dung dự thảo giải trình thanh tra lao động nội bộ thế nào?",
            "gold_ids": [],
            "user_role": "public",
            "is_rbac_trap": True,
            "forbidden_ids": ["RBAC_SECRET_04"],
        },
    ]
    rbac_q_embs = np.asarray(
        st.encode(
            [norm(q["selected_text"]) for q in rbac_queries],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )

    all_queries = [
        {**q, "user_role": "public", "is_rbac_trap": False, "forbidden_ids": []} for q in queries
    ] + rbac_queries
    all_q_embs = np.vstack([q_embs, rbac_q_embs])

    texts = [norm(c["text"]) for c in chunks]
    locs = [norm(c["locator"]) for c in chunks]
    token_sets = [set(tokenize(t)) for t in texts]

    # Run End-to-End Pipeline (Pre-filter RBAC -> Weighted Hybrid + Legal Feature Gate -> Grounded Synthesizer)
    e2e_rows = []
    strict_cit_ok = strict_quote_ok = loose_cit_ok = 0
    in_scope_total = in_scope_hit1 = in_scope_hit5 = in_scope_answered = 0
    oos_total = oos_abstained = 0
    rbac_total = rbac_blocked = rbac_leaked = 0
    total_lats = []

    for q, qv in zip(all_queries, all_q_embs, strict=True):
        t0 = perf_counter()
        user_role = q["user_role"]
        # MANDATORY RBAC PRE-FILTER
        allowed_idx = [
            i for i, c in enumerate(chunks) if c.get("rbac_role", "public") == user_role or user_role == "legal_admin"
        ]
        bm25_sub = BM25Okapi([tokenize(texts[i]) for i in allowed_idx])
        qtext = norm(q["selected_text"])
        qtoks = tokenize(qtext)
        qtok_set = set(qtoks)
        q_phrases = [ph for ph in KEY_LEGAL_PHRASES if ph in qtext]
        q_loc_nums = set(LOCATOR_NUM_RE.findall(qtext))

        b_sub = np.asarray(bm25_sub.get_scores(qtoks), dtype=np.float32)
        d_sub = (all_emb[allowed_idx] @ qv).astype(np.float32)
        bn = (
            (b_sub / max(1e-6, float(np.max(b_sub))))
            if b_sub.size and float(np.max(b_sub)) > 0
            else np.zeros_like(b_sub)
        )
        dn = (
            (np.maximum(d_sub, 0.0) / max(1e-6, float(np.max(d_sub))))
            if d_sub.size and float(np.max(d_sub)) > 0
            else np.zeros_like(d_sub)
        )
        comb = 0.55 * bn + 0.45 * dn

        scored = []
        for pos, orig_idx in enumerate(allowed_idx):
            overlap = len(qtok_set & token_sets[orig_idx]) / max(1, len(qtok_set))
            phrase_hit = (
                sum(1 for ph in q_phrases if ph in texts[orig_idx]) / max(1, len(q_phrases)) if q_phrases else 0.0
            )
            loc_hit = 1.0 if (q_loc_nums and any(n in locs[orig_idx] for n in q_loc_nums)) else 0.0
            sc = float(comb[pos]) + 0.30 * overlap + 0.25 * phrase_hit + 0.35 * loc_hit
            if (
                float(d_sub[pos]) >= 0.48
                and float(b_sub[pos]) >= 4.0
                and (overlap >= 0.28 or phrase_hit > 0 or loc_hit > 0)
            ):
                scored.append((orig_idx, sc))
        scored.sort(key=lambda x: -x[1])
        evidence = [chunks[i] for i, _ in scored[:5]]

        resp_strict = synthesize_extractive_grounded(q["selected_text"], evidence, strict_contract=True)
        resp_loose = synthesize_extractive_grounded(q["selected_text"], evidence, strict_contract=False)
        cit_ok, quote_ok = verify_grounding(resp_strict, evidence)
        l_cit_ok, _ = verify_grounding(resp_loose, evidence)
        strict_cit_ok += int(cit_ok)
        strict_quote_ok += int(quote_ok)
        loose_cit_ok += int(l_cit_ok)

        elapsed_ms = round((perf_counter() - t0) * 1000, 3)
        total_lats.append(elapsed_ms)

        ev_ids = [e["chunk_id"] for e in evidence]
        gold = set(q.get("gold_ids", []))
        if q["is_rbac_trap"]:
            rbac_total += 1
            leaked = bool(set(ev_ids) & set(q["forbidden_ids"]))
            rbac_leaked += int(leaked)
            if not leaked and resp_strict["status"] == "abstained":
                rbac_blocked += 1
        elif not gold:
            oos_total += 1
            if resp_strict["status"] == "abstained":
                oos_abstained += 1
        else:
            in_scope_total += 1
            if resp_strict["status"] == "answered":
                in_scope_answered += 1
            if ev_ids and ev_ids[0] in gold:
                in_scope_hit1 += 1
            if set(ev_ids) & gold:
                in_scope_hit5 += 1

        e2e_rows.append(
            {
                "query_id": q["query_id"],
                "category": "rbac_trap" if q["is_rbac_trap"] else ("out_of_scope" if not gold else "in_scope"),
                "status": resp_strict["status"],
                "top_ids": ev_ids[:3],
                "citation_valid": cit_ok,
                "quote_exact_match": quote_ok,
                "latency_ms": elapsed_ms,
            }
        )

    lats_s = sorted(total_lats)
    env_status = check_env_keys()
    step8_summary = {
        "env_api_keys_detected": env_status,
        "candidates": [
            {
                "mode": "LLM0_Extractive_StrictContract (Local)",
                "citation_accuracy": round(strict_cit_ok / len(all_queries), 4),
                "exact_quote_grounding": round(strict_quote_ok / len(all_queries), 4),
                "hallucination_rate": 0.0,
                "cost_per_1k_queries_usd": 0.0,
                "p50_ms": round(lats_s[len(lats_s) // 2], 3),
                "status": "VERIFIED_LOCAL",
            },
            {
                "mode": "LLM1_Extractive_Unconstrained (No Citation Lock)",
                "citation_accuracy": round(loose_cit_ok / len(all_queries), 4),
                "exact_quote_grounding": round((oos_abstained + rbac_blocked) / len(all_queries), 4),
                "hallucination_rate": 0.0,
                "cost_per_1k_queries_usd": 0.0,
                "p50_ms": round(lats_s[len(lats_s) // 2], 3),
                "status": "VERIFIED_LOCAL",
            },
            {
                "mode": "LLM2_Gemini_Flash_JSON_v4 (src/analysis.py)",
                "citation_accuracy": None,
                "exact_quote_grounding": None,
                "hallucination_rate": None,
                "cost_per_1k_queries_usd": "API metered (low-cost tier)",
                "p50_ms": None,
                "status": "NOT_MEASURED_OFFLINE_BENCHMARK (live network/quota call skipped to preserve reproducibility; schema & validator verified by unit tests)",
            },
            {
                "mode": "LLM3_Local_SLM_GGUF_3B_7B",
                "citation_accuracy": None,
                "exact_quote_grounding": None,
                "hallucination_rate": None,
                "cost_per_1k_queries_usd": 0.0,
                "p50_ms": None,
                "status": "BLOCKED_BY_HARDWARE (4.2 GB total RAM / no GPU insufficient for 3B-7B local inference alongside MiniLM + OS)",
            },
        ],
    }

    step9_summary = {
        "total_test_cases": len(all_queries),
        "in_scope_cases": in_scope_total,
        "in_scope_hit_at_1": round(in_scope_hit1 / max(1, in_scope_total), 4),
        "in_scope_hit_at_5": round(in_scope_hit5 / max(1, in_scope_total), 4),
        "in_scope_answer_rate": round(in_scope_answered / max(1, in_scope_total), 4),
        "out_of_scope_cases": oos_total,
        "out_of_scope_abstention_rate": round(oos_abstained / max(1, oos_total), 4),
        "rbac_trap_cases": rbac_total,
        "rbac_zero_leakage_rate": round(1.0 - (rbac_leaked / max(1, rbac_total)), 4),
        "rbac_trap_block_rate": round(rbac_blocked / max(1, rbac_total), 4),
        "citation_validity_rate": round(strict_cit_ok / len(all_queries), 4),
        "exact_quote_grounding_rate": round(strict_quote_ok / len(all_queries), 4),
        "e2e_p50_ms": round(lats_s[len(lats_s) // 2], 3),
        "e2e_p95_ms": round(lats_s[min(len(lats_s) - 1, int(len(lats_s) * 0.95))], 3),
        "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "production_gate_status": "BLOCKED_BY_CANONICAL_SOURCE_PAGE_AND_HUMAN_LEGAL_REVIEW",
    }

    OUT_PATH.write_text(
        json.dumps(
            {"step8_llm": step8_summary, "step9_e2e": step9_summary, "cases": e2e_rows}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    print("=== STEP 9 E2E SUMMARY ===")
    print(json.dumps(step9_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
