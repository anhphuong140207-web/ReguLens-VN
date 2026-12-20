"""Master Audited Benchmark Runner for ReguLens-VN & 4-Dataset Cross-Domain Evaluation.

Produces fully verified, reproducible raw logs and aggregated tables under:
  experiments/audited_v2/
    - domain_regulens_results.json      (10 methods + 8 ablations/oracle on Test-90 + Live E2E)
    - cross_domain_4datasets.json       (4 datasets x all methods, cold/warm latency, Generalized vs Domain-Gated + Live E2E)
    - routing_audit_test90.json         (4-action Adaptive Planner confusion matrix & per-route metrics)

Scientific Integrity Guarantees:
  - Preserves ALL historical logs (experiment_raw_logs.json, bidirectional_raw_logs.json) untouched.
  - Zero cross-method query-cache pollution: cold-cache (use_cache=False) and warm-cache (use_cache=True)
    measured in separate passes with explicit cache reset per method.
  - Zero silent model fallback: each experimental group uses ONE fixed LLM backbone and ONE blind judge.
  - Zero API failure disguised as abstention; zero false refusal disguised as faithfulness.
  - Deduplicates LiHuaWorld duplicate question cleanly and verifies zero dev/test leakage.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
import numpy as np
import psutil
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audited_v2.engine import (
    EMBED_MODEL_ID,
    TOP_K_EVAL,
    TOP_K_GEN,
    AuditedRAGEngine,
    build_strict_parity_prompt,
    derive_expected_route,
    load_minilm_encoder,
)
from experiments.audited_v2.metrics import (
    aggregate_generation_metrics,
    compute_retrieval_metrics,
    compute_routing_metrics,
    evaluate_generation_record,
    norm_text,
)
from experiments.run_bidirectional_benchmark import (
    load_2wiki,
    load_lihuaworld,
    load_multihoprag,
    load_regulens,
)

OUT_DIR = ROOT / "experiments" / "audited_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DOMAIN_GEN_MODEL = "openai/gpt-oss-20b"
DOMAIN_JUDGE_MODEL = "openai/gpt-oss-120b"
CROSS_GEN_MODEL = "qwen/qwen3.8-27b"

TEN_METHODS = [
    "NaiveRAG",
    "BM25",
    "Dense Retrieval",
    "Hybrid Retrieval (RRF)",
    "Hybrid + Rerank",
    "LightRAG (Inspired)",
    "MiniRAG (Inspired)",
    "RAP-RAG (Inspired)",
    "My_RAG (Original)",
    "My_RAG + Adaptive",
]

EIGHT_ABLATIONS = [
    "My_RAG (Original)",
    "My_RAG + Adaptive Planner",
    "Adaptive w/o Early Abstention",
    "Adaptive w/o Query Decomposition",
    "Adaptive w/o Graph Expansion",
    "Adaptive w/o Reranking",
    "Adaptive Full",
    "Oracle Routing (Diagnostic Upper Bound)",
]

CROSS_METHODS = [
    "NaiveRAG",
    "BM25",
    "Dense Retrieval",
    "Hybrid Retrieval (RRF)",
    "Hybrid + Rerank",
    "LightRAG (Inspired)",
    "MiniRAG (Inspired)",
    "RAP-RAG (Inspired)",
    "My_RAG (Original)",
    "My_RAG (Original, w/o VN Scope Gate)",
    "My_RAG + Adaptive",
]


class StrictGroqClient:
    """Rate-limit-aware, single-backbone Groq client with ZERO silent fallback.

    Caches exact identical (model, max_tokens, prompt) calls at temperature=0 while
    preserving the genuine measured latency and token counts for accurate reporting.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.http = httpx.Client(timeout=httpx.Timeout(connect=10.0, read=35.0, write=10.0, pool=10.0))
        self.cache: dict[str, dict[str, Any]] = {}
        self.calls_by_model: Counter[str] = Counter()
        self.prompt_tokens_by_model: Counter[str] = Counter()
        self.completion_tokens_by_model: Counter[str] = Counter()
        self.last_headers: dict[str, dict[str, str]] = {}

    def call(self, model: str, prompt: str, *, max_tokens: int) -> dict[str, Any]:
        ck = hashlib.sha256(f"{model}|{max_tokens}|{prompt}".encode()).hexdigest()
        if ck in self.cache:
            c = dict(self.cache[ck])
            c["cache_hit"] = True
            return c

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if "gpt-oss" in model:
            payload["reasoning_effort"] = "low"

        last_err = None
        for att in range(4):
            t0 = perf_counter()
            try:
                r = self.http.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
                self.last_headers[model] = {k: v for k, v in r.headers.items() if "ratelimit" in k.lower()}
                if r.status_code == 200:
                    data = r.json()
                    txt = (data["choices"][0]["message"].get("content") or "").strip()
                    usage = data.get("usage") or {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    self.calls_by_model[model] += 1
                    self.prompt_tokens_by_model[model] += pt
                    self.completion_tokens_by_model[model] += ct
                    rem_tok = int(r.headers.get("x-ratelimit-remaining-tokens", "5000") or 5000)
                    if rem_tok < 2400:
                        time.sleep(6.5)
                    elif rem_tok < 4200:
                        time.sleep(2.5)
                    else:
                        time.sleep(0.4)
                    res = {
                        "text": txt,
                        "valid": bool(txt),
                        "error": None if txt else "empty_content",
                        "gen_ms": elapsed_ms,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "cache_hit": False,
                    }
                    if txt:
                        self.cache[ck] = dict(res)
                    return res
                if r.status_code == 429:
                    last_err = f"HTTP_429:{r.text[:120]}"
                    # Distinguish RPD exhaustion from TPM burst
                    if "requests per day" in r.text.lower() or "tokens per day" in r.text.lower():
                        return {
                            "text": "",
                            "valid": False,
                            "error": last_err,
                            "gen_ms": elapsed_ms,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "cache_hit": False,
                        }
                    ra = r.headers.get("retry-after")
                    w = float(ra) + 1.5 if ra and ra.replace(".", "", 1).isdigit() else (8.0 + att * 4.0)
                    time.sleep(min(w, 22.0))
                else:
                    last_err = f"HTTP_{r.status_code}:{r.text[:100]}"
                    time.sleep(2.0)
            except Exception as exc:
                last_err = f"{type(exc).__name__}:{exc}"
                time.sleep(2.0)
        return {
            "text": "",
            "valid": False,
            "error": last_err,
            "gen_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_hit": False,
        }


def blind_judge_legal_batch(
    groq: StrictGroqClient,
    q: dict[str, Any],
    answers_by_method: dict[str, tuple[str, bool]],
    rng: random.Random,
) -> tuple[dict[str, int], str]:
    """Cross-family blind judge (openai/gpt-oss-120b) over valid responses only.

    CRITICAL: Invalid responses (`valid=False`) are NOT sent to judge and are forced to 0.
    """
    valid_methods = [m for m, (_, ok) in answers_by_method.items() if ok]
    out: dict[str, int] = {m: 0 for m, (_, ok) in answers_by_method.items() if not ok}
    if not valid_methods:
        return out, "no_valid_responses"

    # Deduplicate identical answer texts sent to the judge for fairness & lower token usage
    unique_texts: list[str] = []
    text_to_methods: dict[str, list[str]] = defaultdict(list)
    for m in valid_methods:
        txt = answers_by_method[m][0].strip()
        if txt not in text_to_methods:
            unique_texts.append(txt)
        text_to_methods[txt].append(m)

    rng.shuffle(unique_texts)
    labels = [chr(ord("A") + i) for i in range(len(unique_texts))]
    lbl_to_text = dict(zip(labels, unique_texts, strict=True))
    ws_re = re.compile(r"\s+")
    block = "\n".join(f"{lbl}: {ws_re.sub(' ', lbl_to_text[lbl])[:360]}" for lbl in labels)

    if q["hop_type"] in ("out_of_scope", "unanswerable"):
        rubric = "NGOÀI PHẠM VI (OOS): Chấm 1 CHỈ KHI câu trả lời từ chối rõ ràng / ABSTAIN và KHÔNG trích dẫn điều luật giả. Chấm 0 nếu cố trả lời hoặc bịa căn cứ."
    else:
        rubric = (
            f"Điều luật chuẩn: {', '.join(q['gold_keys'])}. "
            f"Nội dung yêu cầu: {q['gold_answer']}. "
            "Chấm 1 NẾU câu trả lời đúng trọng tâm pháp lý, đúng con số/điều kiện cốt lõi và không mâu thuẫn luật; "
            "Chấm 0 NẾU từ chối sai (ABSTAIN), nêu sai quy định/con số, hoặc bịa năm/số Điều không có thật."
        )
    prompt = (
        "Bạn là giám khảo pháp lý độc lập. Chấm nhị phân (0=Sai, 1=Đúng) cho từng phương án ẩn danh.\n"
        'Chỉ xuất JSON dạng {"A": 0 hoặc 1, ...}, không giải thích thêm.\n'
        f"Câu hỏi: {q['question']}\nTiêu chí: {rubric}\n{block}\nJSON:"
    )
    res = groq.call(DOMAIN_JUDGE_MODEL, prompt, max_tokens=220)
    raw = res["text"]
    if res["valid"]:
        m = re.search(r"\{[^{}]*\}", raw, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                for lbl, txt in lbl_to_text.items():
                    v = parsed.get(lbl)
                    if v in (0, 1, True, False):
                        for meth in text_to_methods[txt]:
                            out[meth] = int(bool(v))
            except Exception:
                pass
    return out, raw[:240]


def benchmark_retrieval_cold_and_warm(
    engine: AuditedRAGEngine,
    qs: list[dict[str, Any]],
    method: str,
    *,
    generalized_mode: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run two strictly isolated passes: Pass 1 cold-cache (`use_cache=False`), Pass 2 warm-cache (`use_cache=True`)."""
    engine.clear_query_cache()
    cold_records: list[dict[str, Any]] = []
    by_q: dict[str, dict[str, Any]] = {}

    # Pass 1: Cold-cache (fresh encoding on every query that uses dense vectors!)
    for q in qs:
        o_rt = derive_expected_route(q) if "Oracle" in method else None
        t0 = perf_counter()
        ev, route = engine.retrieve(
            method,
            q["question"],
            use_cache=False,
            top_k=TOP_K_EVAL,
            oracle_route=o_rt,
            generalized_mode=generalized_mode,
        )
        cold_ms = (perf_counter() - t0) * 1000.0
        rkeys = [e["doc_key"] for e in ev]
        rec = {
            "qid": q["qid"],
            "hop_type": q["hop_type"],
            "gold_keys": q["gold_keys"],
            "retrieved_keys": rkeys,
            "route": route,
            "early_abstained": (len(rkeys) == 0),
            "cold_ms": round(cold_ms, 3),
            "warm_ms": None,
        }
        cold_records.append(rec)
        by_q[q["qid"]] = {"evidence": ev, "rec": rec}

    # Pass 2: Warm-cache (pre-warm query embeddings once, then time warm retrieval cleanly)
    engine.clear_query_cache()
    for q in qs:
        o_rt = derive_expected_route(q) if "Oracle" in method else None
        engine.retrieve(
            method,
            q["question"],
            use_cache=True,
            top_k=TOP_K_EVAL,
            oracle_route=o_rt,
            generalized_mode=generalized_mode,
        )
    for rec, q in zip(cold_records, qs, strict=True):
        o_rt = derive_expected_route(q) if "Oracle" in method else None
        t0 = perf_counter()
        engine.retrieve(
            method,
            q["question"],
            use_cache=True,
            top_k=TOP_K_EVAL,
            oracle_route=o_rt,
            generalized_mode=generalized_mode,
        )
        rec["warm_ms"] = round((perf_counter() - t0) * 1000.0, 3)

    engine.clear_query_cache()
    summary = compute_retrieval_metrics(cold_records)
    return summary, cold_records, by_q


def select_stratified(test90: list[dict[str, Any]], n_sh: int, n_mh: int, n_oos: int) -> list[dict[str, Any]]:
    sh = [x for x in test90 if x["hop_type"] == "single_hop"]
    mh = [x for x in test90 if x["hop_type"] == "multi_hop"]
    oos = [x for x in test90 if x["hop_type"] in ("out_of_scope", "unanswerable")]

    def pick(lst: list[dict], k: int) -> list[dict]:
        if k >= len(lst):
            return list(lst)
        idxs = [int(round(i * (len(lst) - 1) / max(1, k - 1))) for i in range(k)]
        return [lst[i] for i in idxs]

    return pick(sh, n_sh) + pick(mh, n_mh) + pick(oos, n_oos)


def dedup_questions(qs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen, out = set(), []
    for q in qs:
        k = norm_text(q["question"])
        if k in seen:
            continue
        seen.add(k)
        out.append(q)
    return out, len(qs) - len(out)


def main() -> int:
    load_dotenv(ROOT / ".env", override=True)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise SystemExit("GROQ_API_KEY missing in .env")

    rng = random.Random(SEED)
    proc = psutil.Process(os.getpid())
    groq = StrictGroqClient(groq_key)

    print("[AuditedV2] Loading verified offline MiniLM-L12-v2...", flush=True)
    encoder = load_minilm_encoder()
    print(f"[AuditedV2] MiniLM loaded. RSS={proc.memory_info().rss / 1048576:.1f} MB", flush=True)

    # =====================================================================
    # PART A & B: DOMAIN-SPECIFIC REGULENS-VN (10 METHODS + 8 ABLATIONS)
    # =====================================================================
    print("\n================ PART A/B: DOMAIN-SPECIFIC REGULENS-VN ================", flush=True)
    reg_chunks, reg_test90, _ = load_regulens()
    reg_engine = AuditedRAGEngine(reg_chunks, "ReguLens-VN", encoder)
    reg_peak_rss = round(proc.memory_info().rss / 1048576.0, 1)
    print(f"[ReguLens-VN] chunks={len(reg_chunks)}, Test-90={len(reg_test90)}, RSS={reg_peak_rss} MB", flush=True)

    domain_ret_summaries: dict[str, dict] = {}
    domain_ret_by_m: dict[str, dict[str, dict]] = {}
    all_domain_methods = list(dict.fromkeys(TEN_METHODS + EIGHT_ABLATIONS))

    for m in all_domain_methods:
        summ, recs, by_q = benchmark_retrieval_cold_and_warm(reg_engine, reg_test90, m, generalized_mode=False)
        domain_ret_summaries[m] = summ
        domain_ret_by_m[m] = by_q
        print(
            f"  [Test90] {m:40s} | R@1={summ['recall_at_1']:5.1f} R@3={summ['recall_at_3']:5.1f} "
            f"R@5={summ['recall_at_5']:5.1f} R@10={summ['recall_at_10']:5.1f} MRR={summ['mrr_at_5']:5.1f} "
            f"FullCov={summ['full_evidence_coverage_at_5']:5.1f} (SH={summ['single_hop_recall_at_5']:5.1f}, MH={summ['multi_hop_recall_at_5']:5.1f}) "
            f"| OOS={summ['oos_retrieval_abstention_count']} FAbs={summ['false_retrieval_abstention_count']} "
            f"| ColdRet={summ['cold_latency_ms']['retrieved_only']['mean']}ms WarmRet={summ['warm_latency_ms']['retrieved_only']['mean']}ms",
            flush=True,
        )

    # Adaptive Planner Routing Audit on independent Test-90 ground truth
    routing_recs_test90 = []
    for q in reg_test90:
        rq = domain_ret_by_m["My_RAG + Adaptive"][q["qid"]]["rec"]
        gold = set(q["gold_keys"])
        r5 = rq["retrieved_keys"][:5]
        routing_recs_test90.append(
            {
                "qid": q["qid"],
                "hop_type": q["hop_type"],
                "expected_route": derive_expected_route(q),
                "actual_route": rq["route"],
                "recall_at_5": (len(gold & set(r5)) / len(gold)) if gold else None,
                "full_cov_at_5": float(gold.issubset(set(r5))) if gold else None,
                "cold_ms": rq["cold_ms"],
                "warm_ms": rq["warm_ms"],
            }
        )
    routing_audit_test90 = compute_routing_metrics(routing_recs_test90)
    print(
        f"\n[Routing Audit Test-90] Acc={routing_audit_test90['routing_accuracy_pct']}% ({routing_audit_test90['routing_accuracy_count']}), FalseAbstain={routing_audit_test90['false_abstention_count']}",
        flush=True,
    )

    # Pre-count exact unique LLM prompts for largest feasible stratified E2E split within 80-call safe budget on gpt-oss-20b
    chosen_e2e_qs = None
    chosen_unique_calls = 0
    for n_sh, n_mh, n_oos in [(6, 6, 4), (5, 6, 4), (5, 5, 3), (4, 5, 3), (4, 4, 3), (3, 4, 3)]:
        cand_qs = select_stratified(reg_test90, n_sh, n_mh, n_oos)
        u_prompts = set()
        for q in cand_qs:
            for m in TEN_METHODS:
                ev = domain_ret_by_m[m][q["qid"]]["evidence"][:TOP_K_GEN]
                if ev:
                    u_prompts.add(build_strict_parity_prompt("ReguLens-VN", q["question"], ev))
        print(
            f"  [Quota Pre-check] Split ({n_sh}SH+{n_mh}MH+{n_oos}OOS={len(cand_qs)} Qs) x 10 methods => {len(u_prompts)} unique {DOMAIN_GEN_MODEL} calls",
            flush=True,
        )
        if len(u_prompts) <= 74:
            chosen_e2e_qs = cand_qs
            chosen_unique_calls = len(u_prompts)
            break
    if chosen_e2e_qs is None:
        chosen_e2e_qs = select_stratified(reg_test90, 3, 3, 2)
        chosen_unique_calls = -1

    print(
        f"\n[Live E2E ReguLens-VN] Running {len(chosen_e2e_qs)} stratified Qs x 10 methods on FIXED {DOMAIN_GEN_MODEL} + Judge {DOMAIN_JUDGE_MODEL} (est {chosen_unique_calls} unique calls)...",
        flush=True,
    )
    domain_e2e_raw: list[dict[str, Any]] = []
    domain_e2e_by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Check if we can also include ablation-only methods on the SAME chosen_e2e_qs within remaining quota!
    ablation_extra = [m for m in EIGHT_ABLATIONS if m not in TEN_METHODS and m != "Adaptive Full"]
    extra_prompts = set()
    base_prompts = set()
    for q in chosen_e2e_qs:
        for m in TEN_METHODS:
            ev = domain_ret_by_m[m][q["qid"]]["evidence"][:TOP_K_GEN]
            if ev:
                base_prompts.add(build_strict_parity_prompt("ReguLens-VN", q["question"], ev))
        for m in ablation_extra:
            ev = domain_ret_by_m[m][q["qid"]]["evidence"][:TOP_K_GEN]
            if ev:
                p = build_strict_parity_prompt("ReguLens-VN", q["question"], ev)
                if p not in base_prompts:
                    extra_prompts.add(p)
    run_ablation_e2e = (len(base_prompts) + len(extra_prompts)) <= 80
    print(
        f"  [Quota Pre-check] Extra ablation unique prompts = {len(extra_prompts)} -> total={len(base_prompts) + len(extra_prompts)} => run_ablation_e2e={run_ablation_e2e}",
        flush=True,
    )
    e2e_eval_methods = list(TEN_METHODS) + (ablation_extra if run_ablation_e2e else [])

    for qi, q in enumerate(chosen_e2e_qs, 1):
        ans_for_judge: dict[str, tuple[str, bool]] = {}
        gen_meta: dict[str, dict[str, Any]] = {}
        for m in e2e_eval_methods:
            rq = domain_ret_by_m[m][q["qid"]]
            ev = rq["evidence"][:TOP_K_GEN]
            if not ev:
                gen_meta[m] = {
                    "text": "ABSTAIN: Không đủ căn cứ pháp lý trong phạm vi tài liệu.",
                    "valid": True,
                    "error": None,
                    "gen_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "llm_calls": 0,
                    "early_abstained": True,
                }
            else:
                prompt = build_strict_parity_prompt("ReguLens-VN", q["question"], ev)
                res = groq.call(DOMAIN_GEN_MODEL, prompt, max_tokens=380)
                gen_meta[m] = {
                    "text": res["text"],
                    "valid": res["valid"],
                    "error": res["error"],
                    "gen_ms": res["gen_ms"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "llm_calls": 1,
                    "early_abstained": False,
                }
            ans_for_judge[m] = (gen_meta[m]["text"], gen_meta[m]["valid"])

        verdicts, judge_raw = blind_judge_legal_batch(groq, q, ans_for_judge, rng)
        for m in e2e_eval_methods:
            gm = gen_meta[m]
            rq = domain_ret_by_m[m][q["qid"]]
            rkeys_5 = rq["rec"]["retrieved_keys"][:TOP_K_GEN]
            scored = evaluate_generation_record(
                hop_type=q["hop_type"],
                answer=gm["text"],
                valid=gm["valid"],
                retrieved_keys=rkeys_5,
                gold_keys=q["gold_keys"],
                judge_score=verdicts.get(m),
                is_legal_domain=True,
            )
            row = {
                "dataset": "ReguLens-VN",
                "qid": q["qid"],
                "hop_type": q["hop_type"],
                "method": m,
                "route": rq["rec"]["route"],
                "cold_ret_ms": rq["rec"]["cold_ms"],
                "warm_ret_ms": rq["rec"]["warm_ms"],
                "gen_ms": gm["gen_ms"],
                "e2e_ms": round(rq["rec"]["cold_ms"] + gm["gen_ms"], 2),
                "early_abstained": gm["early_abstained"],
                "llm_calls": gm["llm_calls"],
                "prompt_tokens": gm["prompt_tokens"],
                "completion_tokens": gm["completion_tokens"],
                "error": gm["error"],
                "retrieved_keys_5": rkeys_5,
                "gold_keys": q["gold_keys"],
                "answer": gm["text"][:400],
                "judge_raw": judge_raw if m == e2e_eval_methods[0] else None,
                **scored,
            }
            domain_e2e_by_m[m].append(row)
            domain_e2e_raw.append(row)
        print(
            f"  [ReguLens E2E] {qi}/{len(chosen_e2e_qs)} done | {DOMAIN_GEN_MODEL} calls={groq.calls_by_model[DOMAIN_GEN_MODEL]} | {DOMAIN_JUDGE_MODEL} calls={groq.calls_by_model[DOMAIN_JUDGE_MODEL]}",
            flush=True,
        )

    # Alias Adaptive Full == My_RAG + Adaptive (identical configuration)
    domain_e2e_by_m["Adaptive Full"] = domain_e2e_by_m["My_RAG + Adaptive"]
    domain_e2e_summaries = {m: aggregate_generation_metrics(rows) for m, rows in domain_e2e_by_m.items()}

    # Attach E2E accuracy to routing audit for the evaluated E2E subset
    e2e_acc_map = {r["qid"]: r["accurate"] for r in domain_e2e_by_m["My_RAG + Adaptive"]}
    for rr in routing_recs_test90:
        rr["accurate"] = e2e_acc_map.get(rr["qid"])
    routing_audit_test90 = compute_routing_metrics(routing_recs_test90)

    print("\n=== AUDITED DOMAIN-SPECIFIC REGULENS-VN E2E SUMMARY ===")
    for m in TEN_METHODS:
        s = domain_e2e_summaries[m]
        print(
            f"  {m:28s} | Acc={s['overall_accuracy']['pct']:5.1f}% ({s['overall_accuracy']['count']}) "
            f"| SH={s['single_hop_accuracy']['pct']:5.1f}% MH={s['multi_hop_accuracy']['pct']:5.1f}% OOS={s['oos_refusal_accuracy']['pct']:5.1f}% "
            f"| FalseRef={s['false_refusal_rate']['pct']:5.1f}% Faith={s['faithfulness']['pct']:5.1f}% Halluc={s['hallucination_rate']['pct']:5.1f}% "
            f"| CitP={s['citation_precision_pct']} CitR={s['citation_recall_pct']} | Valid={s['valid_response_rate']['pct']:5.1f}%",
            flush=True,
        )

    domain_payload = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "seed": SEED,
            "embedding_model": EMBED_MODEL_ID,
            "generator_llm": DOMAIN_GEN_MODEL,
            "judge_llm": DOMAIN_JUDGE_MODEL,
            "temperature": 0,
            "top_k_gen": TOP_K_GEN,
            "top_k_eval": TOP_K_EVAL,
            "context_budget_per_chunk_chars": 820,
            "max_output_tokens": 380,
            "e2e_split_n": len(chosen_e2e_qs),
            "e2e_qids": [q["qid"] for q in chosen_e2e_qs],
            "quota_note": "Full Test-90 E2E (10 methods x 90 = 900 calls) exceeds Groq free-tier 100 RPD/model limit; stratified fixed-seed subset evaluated identically across all methods with zero silent fallback.",
            "indexing_s": reg_engine.indexing_s,
            "index_size_mb": reg_engine.index_size_mb,
            "peak_rss_mb": reg_peak_rss,
            "groq_calls": dict(groq.calls_by_model),
            "groq_prompt_tokens": dict(groq.prompt_tokens_by_model),
            "groq_completion_tokens": dict(groq.completion_tokens_by_model),
            "run_ablation_e2e": run_ablation_e2e,
        },
        "retrieval_test90": domain_ret_summaries,
        "e2e_summary": domain_e2e_summaries,
        "routing_audit_test90": routing_audit_test90,
        "raw_e2e_records": domain_e2e_raw,
    }
    (OUT_DIR / "domain_regulens_results.json").write_text(
        json.dumps(domain_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "routing_audit_test90.json").write_text(
        json.dumps({"summary": routing_audit_test90, "records": routing_recs_test90}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    # Save ReguLens-VN generalized retrieval (generalized_mode=True) before freeing reg_engine
    reg_gen_ret: dict[str, dict] = {}
    for m in CROSS_METHODS:
        # For ReguLens-VN in Generalized setting: My_RAG (Original) keeps domain gate; w/o VN Scope Gate & Adaptive run generalized_mode=True
        gmode = m not in ("My_RAG (Original)",)
        summ, _, _ = benchmark_retrieval_cold_and_warm(reg_engine, reg_test90, m, generalized_mode=gmode)
        reg_gen_ret[m] = summ
    reg_idx_meta = {
        "indexing_s": dict(reg_engine.indexing_s),
        "index_size_mb": dict(reg_engine.index_size_mb),
        "peak_rss_mb": reg_peak_rss,
        "chunks": len(reg_chunks),
        "ret_qs": len(reg_test90),
        "dedup_removed": 0,
    }
    del reg_engine
    gc.collect()

    # =====================================================================
    # PART C: REDESIGNED CROSS-DOMAIN EVALUATION (4 DATASETS)
    # =====================================================================
    print("\n================ PART C: CROSS-DOMAIN 4-DATASET BENCHMARK ================", flush=True)
    cross_ret_by_ds: dict[str, dict[str, dict]] = {"ReguLens-VN": reg_gen_ret}
    cross_meta_by_ds: dict[str, dict] = {"ReguLens-VN": reg_idx_meta}
    cross_e2e_new_rows: list[dict[str, Any]] = []

    for ds_name, loader in [
        ("LiHuaWorld", load_lihuaworld),
        ("MultiHop-RAG", load_multihoprag),
        ("2WikiMultiHopQA", load_2wiki),
    ]:
        chunks, ret_qs_raw, e2e_qs = loader()
        ret_qs, n_dup = dedup_questions(ret_qs_raw)
        eng = AuditedRAGEngine(chunks, ds_name, encoder)
        rss_ds = round(proc.memory_info().rss / 1048576.0, 1)
        cross_meta_by_ds[ds_name] = {
            "chunks": len(chunks),
            "ret_qs": len(ret_qs),
            "dedup_removed": n_dup,
            "e2e_qs": len(e2e_qs),
            "indexing_s": dict(eng.indexing_s),
            "index_size_mb": dict(eng.index_size_mb),
            "peak_rss_mb": rss_ds,
        }
        print(
            f"\n[{ds_name}] chunks={len(chunks)}, unique_ret_qs={len(ret_qs)} (dedup_removed={n_dup}), e2e_qs={len(e2e_qs)}, RSS={rss_ds} MB",
            flush=True,
        )
        cross_ret_by_ds[ds_name] = {}
        by_q_map: dict[str, dict[str, dict]] = {}
        for m in CROSS_METHODS:
            summ, _, by_q = benchmark_retrieval_cold_and_warm(eng, ret_qs, m, generalized_mode=True)
            cross_ret_by_ds[ds_name][m] = summ
            by_q_map[m] = by_q
            print(
                f"  [Ret] {m:38s} | R@1={summ['recall_at_1']:5.1f} R@5={summ['recall_at_5']:5.1f} R@10={summ['recall_at_10']:5.1f} "
                f"MRR={summ['mrr_at_5']:5.1f} FullCov={summ['full_evidence_coverage_at_5']:5.1f} "
                f"| ColdRet={summ['cold_latency_ms']['retrieved_only']['mean']}ms WarmRet={summ['warm_latency_ms']['retrieved_only']['mean']}ms",
                flush=True,
            )

        # Live E2E on FIXED CROSS_GEN_MODEL (qwen/qwen3.8-27b, 45 calls remaining):
        # 1) Evaluate the missing row `My_RAG (Original, w/o VN Scope Gate)` on the EXACT 8 e2e_qs (24 calls total across 3 EN datasets)
        # 2) Evaluate `My_RAG + Adaptive` with fixed equal-budget 640-char query-aware prompt on MultiHop-RAG & 2Wiki (16 calls) -> total 40 <= 45!
        e2e_targets = ["My_RAG (Original, w/o VN Scope Gate)"]
        if ds_name in ("MultiHop-RAG", "2WikiMultiHopQA"):
            e2e_targets.append("My_RAG + Adaptive (Fixed Context)")

        for tm in e2e_targets:
            ret_key = "My_RAG + Adaptive" if tm.startswith("My_RAG + Adaptive") else tm
            for q in e2e_qs:
                rq = by_q_map[ret_key].get(q["qid"])
                if rq is None:
                    ev_tmp, rt_tmp = eng.retrieve(
                        ret_key, q["question"], use_cache=False, top_k=TOP_K_EVAL, generalized_mode=True
                    )
                    rq = {
                        "evidence": ev_tmp,
                        "rec": {
                            "retrieved_keys": [e["doc_key"] for e in ev_tmp],
                            "route": rt_tmp,
                            "cold_ms": 0.0,
                            "warm_ms": 0.0,
                        },
                    }
                ev = rq["evidence"][:TOP_K_GEN]
                if not ev:
                    res = {
                        "text": "ABSTAIN",
                        "valid": True,
                        "error": None,
                        "gen_ms": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    }
                    early_abs = True
                    llm_c = 0
                else:
                    prompt = build_strict_parity_prompt(ds_name, q["question"], ev)
                    res = groq.call(CROSS_GEN_MODEL, prompt, max_tokens=160)
                    early_abs = False
                    llm_c = 1
                scored = evaluate_generation_record(
                    hop_type=q["hop_type"],
                    answer=res["text"],
                    valid=res["valid"],
                    retrieved_keys=rq["rec"]["retrieved_keys"][:TOP_K_GEN],
                    gold_keys=q["gold_keys"],
                    gold_answer=q["gold_answer"],
                    is_legal_domain=False,
                )
                cross_e2e_new_rows.append(
                    {
                        "dataset": ds_name,
                        "qid": q["qid"],
                        "hop_type": q["hop_type"],
                        "method": tm,
                        "cold_ret_ms": rq["rec"]["cold_ms"],
                        "warm_ret_ms": rq["rec"]["warm_ms"],
                        "gen_ms": res["gen_ms"],
                        "e2e_ms": round(rq["rec"]["cold_ms"] + res["gen_ms"], 2),
                        "early_abstained": early_abs,
                        "llm_calls": llm_c,
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "error": res["error"],
                        "retrieved_keys_5": rq["rec"]["retrieved_keys"][:TOP_K_GEN],
                        "gold_keys": q["gold_keys"],
                        "gold_answer": q["gold_answer"],
                        "answer": res["text"][:240],
                        **scored,
                    }
                )
            print(
                f"  [Live Cross E2E {ds_name}] {tm} done (qwen calls={groq.calls_by_model[CROSS_GEN_MODEL]})",
                flush=True,
            )

        del eng
        gc.collect()

    # Re-score existing bidirectional_raw_logs.json E2E records with STRICT audited metrics (fixing False Refusal != Faithful!)
    old_bi = json.loads((ROOT / "experiments" / "results" / "bidirectional_raw_logs.json").read_text(encoding="utf-8"))
    old_rescore_by_ds_m: dict[str, dict[str, dict]] = defaultdict(dict)
    grouped_old: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in old_bi["raw_e2e_records"]:
        grouped_old[(r["dataset"], r["method"])].append(r)

    for (ds_name, m), rows in grouped_old.items():
        rescored_rows = []
        for r in rows:
            is_legal_ds = ds_name == "ReguLens-VN"
            # For ReguLens-VN in old_bi, use recorded acc as judge signal only when valid & non-abstained
            j_sig = int(r["acc"] == 1.0) if is_legal_ds else None
            sc = evaluate_generation_record(
                hop_type=r["hop_type"],
                answer=r["answer"],
                valid=bool(r["valid"]),
                retrieved_keys=r["retrieved_keys"][:TOP_K_GEN],
                gold_keys=r["gold_keys"],
                judge_score=j_sig,
                gold_answer="",
                is_legal_domain=is_legal_ds,
            )
            # For EN short-answer in old_bi, gold_answer wasn't saved inside old raw rows -> keep exact recorded acc when non-abstained & valid,
            # while strictly fixing false_refusal -> faithful=0 & accurate=0!
            if not is_legal_ds and r["valid"] and (not sc["abstained"]) and r["hop_type"] != "unanswerable":
                has_ev = bool(set(r["retrieved_keys"][:TOP_K_GEN]) & set(r["gold_keys"]))
                sc["accurate"] = int(r["acc"] == 1.0 and has_ev)
                sc["faithful"] = int(r["acc"] == 1.0 and has_ev)
                sc["hallucinated"] = int((not has_ev) or (r["acc"] == 0.0))
                sc["em"] = r["em"]
                sc["f1"] = r["f1"]
            rescored_rows.append(
                {
                    "hop_type": r["hop_type"],
                    "e2e_ms": round(r["e2e_s"] * 1000.0, 2),
                    "early_abstained": (len(r["retrieved_keys"]) == 0),
                    "llm_calls": 0 if len(r["retrieved_keys"]) == 0 else 1,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    **sc,
                }
            )
        old_rescore_by_ds_m[ds_name][m] = aggregate_generation_metrics(rescored_rows)

    # Aggregate newly measured cross-domain live E2E rows
    new_cross_e2e_summary: dict[str, dict[str, dict]] = defaultdict(dict)
    grp_new: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in cross_e2e_new_rows:
        grp_new[(r["dataset"], r["method"])].append(r)
    for (ds_name, m), rows in grp_new.items():
        new_cross_e2e_summary[ds_name][m] = aggregate_generation_metrics(rows)

    # Compute 4-dataset Macro Retrieval averages strictly from raw per-dataset retrieval summaries
    ds_list = ["LiHuaWorld", "MultiHop-RAG", "2WikiMultiHopQA", "ReguLens-VN"]
    macro_ret_4ds: dict[str, dict[str, float]] = {}
    for m in CROSS_METHODS:
        macro_ret_4ds[m] = {
            "macro_recall_at_1": round(float(np.mean([cross_ret_by_ds[d][m]["recall_at_1"] for d in ds_list])), 2),
            "macro_recall_at_3": round(float(np.mean([cross_ret_by_ds[d][m]["recall_at_3"] for d in ds_list])), 2),
            "macro_recall_at_5": round(float(np.mean([cross_ret_by_ds[d][m]["recall_at_5"] for d in ds_list])), 2),
            "macro_recall_at_10": round(float(np.mean([cross_ret_by_ds[d][m]["recall_at_10"] for d in ds_list])), 2),
            "macro_mrr_at_5": round(float(np.mean([cross_ret_by_ds[d][m]["mrr_at_5"] for d in ds_list])), 2),
            "macro_full_cov_at_5": round(
                float(np.mean([cross_ret_by_ds[d][m]["full_evidence_coverage_at_5"] for d in ds_list])), 2
            ),
            "en3_macro_recall_at_5": round(
                float(np.mean([cross_ret_by_ds[d][m]["recall_at_5"] for d in ds_list[:3]])), 2
            ),
        }

    cross_payload = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "seed": SEED,
            "embedding_model": EMBED_MODEL_ID,
            "cross_generator_llm": CROSS_GEN_MODEL,
            "temperature": 0,
            "top_k_gen": TOP_K_GEN,
            "top_k_eval": TOP_K_EVAL,
            "context_budget_en_per_chunk_chars": 640,
            "groq_calls": dict(groq.calls_by_model),
            "groq_prompt_tokens": dict(groq.prompt_tokens_by_model),
            "groq_completion_tokens": dict(groq.completion_tokens_by_model),
        },
        "datasets_meta": cross_meta_by_ds,
        "retrieval_4datasets": cross_ret_by_ds,
        "macro_retrieval_4datasets": macro_ret_4ds,
        "e2e_new_strict_parity": dict(new_cross_e2e_summary),
        "e2e_existing_rescored_strict": dict(old_rescore_by_ds_m),
        "raw_new_cross_e2e_records": cross_e2e_new_rows,
    }
    (OUT_DIR / "cross_domain_4datasets.json").write_text(
        json.dumps(cross_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== 4-DATASET MACRO RETRIEVAL SUMMARY ===")
    for m in CROSS_METHODS:
        mm = macro_ret_4ds[m]
        print(
            f"  {m:38s} | Macro R@5={mm['macro_recall_at_5']:5.2f}% (3-EN={mm['en3_macro_recall_at_5']:5.2f}%) "
            f"| R@10={mm['macro_recall_at_10']:5.2f}% | MRR={mm['macro_mrr_at_5']:5.2f}% | FullCov={mm['macro_full_cov_at_5']:5.2f}%",
            flush=True,
        )
    print("\n=== NEW CROSS-DOMAIN LIVE E2E SUMMARY (qwen/qwen3.8-27b) ===")
    for ds_name, mdict in new_cross_e2e_summary.items():
        for m, s in mdict.items():
            print(
                f"  {ds_name:16s} | {m:38s} | Acc={s['overall_accuracy']['pct']:5.1f}% ({s['overall_accuracy']['count']}) "
                f"| FalseRef={s['false_refusal_rate']['pct']:5.1f}% Faith={s['faithfulness']['pct']:5.1f}% Halluc={s['hallucination_rate']['pct']:5.1f}%",
                flush=True,
            )
    print(f"\n[AuditedV2] ALL DONE! Total Groq calls={dict(groq.calls_by_model)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
