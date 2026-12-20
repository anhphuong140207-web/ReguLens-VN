"""Independent Forensic Audit of Existing ReguLens-VN / My_RAG Experiments (Tables 3 & 4).

Checks:
  1. Raw prediction logs (experiment_raw_logs.json & bidirectional_raw_logs.json) for:
     - Shared query-encoding cache bias (cold-cache vs warm-cache latency distortion)
     - API failures / invalid predictions treated as abstentions
     - Faithfulness & Hallucination definition flaws (false refusal marked faithful; ungrounded answers without article numbers marked non-hallucinated)
     - False abstentions in Scope Gate on in-scope Test-90 questions
     - Multi-hop E2E failure breakdown (why Adaptive 33.33% < Hybrid+Rerank 50.00%, and why General+Adaptive ties NaiveRAG in Macro E2E)
     - Ground-truth & dataset integrity across ReguLens-VN (Dev-30/Test-90), LiHuaWorld, MultiHop-RAG, 2WikiMultiHopQA
  2. Consistency checks across raw JSON logs, Markdown reports, and LaTeX tables.
  3. Live API audit for Groq, Kaggle Model Proxy, and Gemini (zero paid calls, zero silent fallback).
"""

from __future__ import annotations

import json
import os
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "experiments" / "audited_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", str(s or "")).casefold().strip()


def audit_datasets() -> dict:
    report: dict = {}

    # 1. ReguLens-VN golden_qa.json & research corpus
    qa_path = ROOT / "Datasat_in_my_RAG" / "golden_qa.json"
    corp_path = ROOT / "results" / "benchmarks" / "paper_regulens_corpus.jsonl"
    qa_items = json.loads(qa_path.read_text(encoding="utf-8"))["items"]
    corpus = [json.loads(ln) for ln in corp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    corp_articles = {c["article_key"] for c in corpus}
    corp_cids = [c["chunk_id"] for c in corpus]
    dev_items = [x for x in qa_items if x["split"] == "dev"]
    test_items = [x for x in qa_items if x["split"] == "test"]
    dev_qs = {norm(x["question"]) for x in dev_items}
    test_qs = {norm(x["question"]) for x in test_items}
    exact_leak = dev_qs & test_qs
    dup_qids = [k for k, v in Counter(x["qid"] for x in qa_items).items() if v > 1]
    dup_qtexts = [k for k, v in Counter(norm(x["question"]) for x in qa_items).items() if v > 1]

    missing_gold_articles = []
    empty_gold_in_scope = []
    nonempty_gold_oos = []
    for x in qa_items:
        if x["hop_type"] == "out_of_scope":
            if x["gold_articles"]:
                nonempty_gold_oos.append(x["qid"])
        else:
            if not x["gold_articles"]:
                empty_gold_in_scope.append(x["qid"])
            for g in x["gold_articles"]:
                if g not in corp_articles:
                    missing_gold_articles.append((x["qid"], g))

    report["ReguLens-VN"] = {
        "total_qa": len(qa_items),
        "splits": dict(Counter((f"{x['split']}:{x['hop_type']}") for x in qa_items)),
        "corpus_chunks": len(corpus),
        "unique_chunk_ids": len(set(corp_cids)),
        "unique_article_keys": len(corp_articles),
        "dev_test_exact_leakage": len(exact_leak),
        "duplicate_qids": len(dup_qids),
        "duplicate_question_texts": len(dup_qtexts),
        "missing_gold_articles_in_corpus": len(missing_gold_articles),
        "empty_gold_in_scope": len(empty_gold_in_scope),
        "nonempty_gold_oos": len(nonempty_gold_oos),
        "categories": dict(Counter(x["category"] for x in qa_items)),
    }

    # 2. External datasets
    from experiments.run_bidirectional_benchmark import load_2wiki, load_lihuaworld, load_multihoprag

    for name, loader in [
        ("LiHuaWorld", load_lihuaworld),
        ("MultiHop-RAG", load_multihoprag),
        ("2WikiMultiHopQA", load_2wiki),
    ]:
        chunks, ret_qs, e2e_qs = loader()
        keys = {c["doc_key"] for c in chunks}
        missing_ev = 0
        for q in ret_qs:
            if q["hop_type"] != "unanswerable":
                for gk in q["gold_keys"]:
                    if gk not in keys:
                        missing_ev += 1
        dup_q = len(ret_qs) - len({norm(q["question"]) for q in ret_qs})
        report[name] = {
            "chunks": len(chunks),
            "unique_doc_keys": len(keys),
            "ret_qs": len(ret_qs),
            "e2e_qs": len(e2e_qs),
            "hop_counts_ret": dict(Counter(q["hop_type"] for q in ret_qs)),
            "hop_counts_e2e": dict(Counter(q["hop_type"] for q in e2e_qs)),
            "duplicate_questions_ret": dup_q,
            "missing_gold_keys_in_pool": missing_ev,
        }
    return report


def audit_table3_raw() -> dict:
    raw = json.loads((ROOT / "experiment_raw_logs.json").read_text(encoding="utf-8"))
    recs = raw["raw_records"]
    ret_sum = raw["retrieval_test90_summary"]
    e2e_sum = raw["e2e_sub24_summary"]

    failures_by_method: dict[str, list] = defaultdict(list)
    mh_breakdown: dict[str, list] = defaultdict(list)
    false_refusals: dict[str, list] = defaultdict(list)
    invalid_marked_abstain: list[dict] = []
    ungrounded_not_halluc: list[dict] = []

    for r in recs:
        m = r["method"]
        if not r["valid_response"]:
            failures_by_method[m].append(
                {
                    "qid": r["qid"],
                    "hop": r["hop_type"],
                    "error": r["error"],
                    "abstained": r["abstained"],
                    "hallucinated": r["hallucinated"],
                }
            )
            if r["abstained"]:
                invalid_marked_abstain.append({"method": m, "qid": r["qid"], "hop": r["hop_type"], "error": r["error"]})
        if r["hop_type"] != "out_of_scope" and r["abstained"] and r["valid_response"]:
            false_refusals[m].append(
                {
                    "qid": r["qid"],
                    "hop": r["hop_type"],
                    "ret": r["retrieved_articles"][:3],
                    "gold": r["gold_articles"],
                    "ans": r["answer"][:100],
                }
            )
        if (
            r["hop_type"] != "out_of_scope"
            and r["valid_response"]
            and (not r["abstained"])
            and r["legal_correctness"] == 0
            and r["hallucinated"] == 0
        ):
            ungrounded_not_halluc.append(
                {
                    "method": m,
                    "qid": r["qid"],
                    "ret": r["retrieved_articles"][:3],
                    "gold": r["gold_articles"],
                    "ans": r["answer"][:120],
                }
            )
        if r["hop_type"] == "multi_hop" and m in (
            "NaiveRAG",
            "Hybrid + Rerank Baseline",
            "My_RAG_Method",
            "My_RAG + Adaptive Planner (RAP-RAG Inspired)",
        ):
            mh_breakdown[m].append(
                {
                    "qid": r["qid"],
                    "plan": r["plan"],
                    "valid": r["valid_response"],
                    "error": r["error"],
                    "abstained": r["abstained"],
                    "ok": r["legal_correctness"],
                    "judge": r["judge_accuracy"],
                    "ret": r["retrieved_articles"][:5],
                    "gold": r["gold_articles"],
                    "ans": r["answer"][:140],
                }
            )

    # Inspect which in-scope Test-90 questions were falsely abstained by Scope Gate in run_experiments.py
    qa_items = json.loads((ROOT / "Datasat_in_my_RAG" / "golden_qa.json").read_text(encoding="utf-8"))["items"]
    test90 = [x for x in qa_items if x["split"] == "test"]
    from run_experiments import NON_MVP_DOMAINS, expand_vi_legal_query
    from src.legal_corpus import is_legal_scope_query

    legal_cues = (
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
    scope_gate_false_oos = []
    scope_gate_missed_oos = []
    for it in test90:
        ql = norm(expand_vi_legal_query(it["question"]))
        blocked = any(p in ql for p in NON_MVP_DOMAINS) or (
            not is_legal_scope_query(ql) and not any(c in ql for c in legal_cues)
        )
        if it["hop_type"] != "out_of_scope" and blocked:
            scope_gate_false_oos.append({"qid": it["qid"], "hop": it["hop_type"], "q": it["question"]})
        if it["hop_type"] == "out_of_scope" and not blocked:
            scope_gate_missed_oos.append({"qid": it["qid"], "q": it["question"]})

    return {
        "latency_cache_bug_evidence": {
            m: {
                "test90_avg_ret_ms": round(ret_sum[m]["avg_retrieval_s"] * 1000, 2),
                "sub16_avg_ret_ms": round(e2e_sum[m]["avg_retrieval_s"] * 1000, 2),
            }
            for m in ret_sum
        },
        "api_failures_by_method": dict(failures_by_method),
        "invalid_api_calls_marked_as_abstained_count": len(invalid_marked_abstain),
        "invalid_api_calls_marked_as_abstained": invalid_marked_abstain,
        "false_refusals_on_answerable_sub16": dict(false_refusals),
        "wrong_in_scope_answers_scored_0_hallucination_count": len(ungrounded_not_halluc),
        "wrong_in_scope_answers_scored_0_hallucination_sample": ungrounded_not_halluc[:8],
        "multi_hop_sub16_breakdown": dict(mh_breakdown),
        "scope_gate_false_oos_on_test90": scope_gate_false_oos,
        "scope_gate_missed_oos_on_test90": scope_gate_missed_oos,
        "note_sub16_vs_sub24_key_mismatch": "JSON key is named 'e2e_sub24_summary' but actually evaluates Test-Sub16 (6 SH + 6 MH + 4 OOS = 16 queries)",
    }


def audit_table4_raw() -> dict:
    bi = json.loads((ROOT / "experiments" / "results" / "bidirectional_raw_logs.json").read_text(encoding="utf-8"))
    recs = bi["raw_e2e_records"]

    # Check false refusals marked faithful, retrieval latency bias, and exact E2E breakdown
    by_ds_m = defaultdict(list)
    for r in recs:
        by_ds_m[(r["dataset"], r["method"])].append(r)

    summary = {}
    for (ds, m), rows in sorted(by_ds_m.items()):
        false_ref = sum(1 for r in rows if r["hop_type"] != "unanswerable" and r["abstained"])
        false_ref_marked_faithful = sum(
            1 for r in rows if r["hop_type"] != "unanswerable" and r["abstained"] and r["faithful"] == 1
        )
        correct = sum(1 for r in rows if r["acc"] == 1.0)
        summary[f"{ds} | {m}"] = {
            "n": len(rows),
            "correct": correct,
            "acc_pct": round(100 * correct / len(rows), 2),
            "false_refusals": false_ref,
            "false_refusals_marked_faithful": false_ref_marked_faithful,
            "reported_faith_pct": round(100 * sum(r["faithful"] for r in rows) / len(rows), 2),
            "avg_ret_ms": round(1000 * sum(r["retrieval_s"] for r in rows) / len(rows), 2),
        }
    return summary


def audit_apis() -> dict:
    load_dotenv(ROOT / ".env", override=True)
    res: dict = {}

    # 1. Groq
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            r = httpx.get(
                "https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {groq_key}"}, timeout=15
            )
            if r.status_code == 200:
                models = sorted(m["id"] for m in r.json().get("data", []))
                # Probe target models with 1 minimal call to check rate-limit headers
                probes = {}
                for mid in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b", "llama-3.1-8b-instant"):
                    if mid in models:
                        pr = httpx.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {groq_key}"},
                            json={
                                "model": mid,
                                "messages": [{"role": "user", "content": "1+1="}],
                                "temperature": 0,
                                "max_tokens": 5,
                            },
                            timeout=15,
                        )
                        probes[mid] = {
                            "status": pr.status_code,
                            "limit_req": pr.headers.get("x-ratelimit-limit-requests"),
                            "rem_req": pr.headers.get("x-ratelimit-remaining-requests"),
                            "limit_tok": pr.headers.get("x-ratelimit-limit-tokens"),
                            "rem_tok": pr.headers.get("x-ratelimit-remaining-tokens"),
                        }
                res["groq"] = {
                    "status": "VERIFIED_WORKING",
                    "model_count": len(models),
                    "models": models,
                    "probes": probes,
                }
            else:
                res["groq"] = {"status": f"HTTP_{r.status_code}", "detail": r.text[:200]}
        except Exception as exc:
            res["groq"] = {"status": "ERROR", "detail": str(exc)}
    else:
        res["groq"] = {"status": "NOT_CONFIGURED"}

    # 2. Kaggle Model Proxy
    k_url = os.getenv("MODEL_PROXY_URL", "").strip()
    k_key = os.getenv("MODEL_PROXY_API_KEY", "").strip()
    k_exp = os.getenv("MODEL_PROXY_EXPIRY_TIME", "").strip()
    if k_url and k_key:
        try:
            r = httpx.get(f"{k_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {k_key}"}, timeout=10)
            res["kaggle_proxy"] = {"status": f"HTTP_{r.status_code}", "expiry_env": k_exp, "detail": r.text[:160]}
        except Exception as exc:
            res["kaggle_proxy"] = {"status": "ERROR", "expiry_env": k_exp, "detail": str(exc)}
    else:
        res["kaggle_proxy"] = {"status": "NOT_CONFIGURED"}

    # 3. Gemini
    g_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    res["gemini"] = {"status": "CONFIGURED" if g_key else "NOT_CONFIGURED"}

    # 4. Official SOTA package availability
    pkgs = {}
    for mod in (
        "graphrag",
        "lightrag",
        "minirag",
        "raprag",
        "sentence_transformers",
        "rank_bm25",
        "faiss",
        "qdrant_client",
        "networkx",
    ):
        try:
            __import__(mod)
            pkgs[mod] = "INSTALLED"
        except Exception:
            pkgs[mod] = "NOT_INSTALLED"
    res["packages"] = pkgs

    # 5. Local HF MiniLM snapshot check
    c_snap_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
        / "snapshots"
    )
    snaps = [str(p) for p in c_snap_root.iterdir() if p.is_dir()] if c_snap_root.exists() else []
    res["minilm_local_snapshots"] = snaps
    res["hf_home_env"] = os.environ.get("HF_HOME")
    return res


def main() -> int:
    audit = {
        "datasets": audit_datasets(),
        "table3_audit": audit_table3_raw(),
        "table4_audit": audit_table4_raw(),
        "apis_and_env": audit_apis(),
    }
    out_file = OUT_DIR / "forensic_audit_report.json"
    out_file.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["datasets"], indent=2, ensure_ascii=False))
    print("\n=== APIs & ENV ===")
    print(json.dumps(audit["apis_and_env"], indent=2, ensure_ascii=False))
    print("\n=== TABLE 3 KEY FINDINGS ===")
    t3 = audit["table3_audit"]
    print("Latency cache bias (ms):", json.dumps(t3["latency_cache_bug_evidence"], indent=2))
    print("API failures:", json.dumps(t3["api_failures_by_method"], indent=2))
    print("Invalid API marked abstained:", t3["invalid_api_calls_marked_as_abstained_count"])
    print("Wrong in-scope scored 0 halluc:", t3["wrong_in_scope_answers_scored_0_hallucination_count"])
    print(
        "Scope gate false OOS on Test-90:",
        len(t3["scope_gate_false_oos_on_test90"]),
        t3["scope_gate_false_oos_on_test90"],
    )
    print("Scope gate missed OOS on Test-90:", len(t3["scope_gate_missed_oos_on_test90"]))
    print("\nMulti-hop breakdown (Sub16):")
    for m, rows in t3["multi_hop_sub16_breakdown"].items():
        print(f"  {m}:")
        for r in rows:
            print(
                f"    {r['qid']} | plan={r['plan']} | ok={r['ok']} j={r['judge']} valid={r['valid']} err={r['error']} abst={r['abstained']} | ret={r['ret'][:3]} gold={r['gold']}"
            )
    print("\n=== TABLE 4 FALSE REFUSALS MARKED FAITHFUL ===")
    for k, v in audit["table4_audit"].items():
        if v["false_refusals_marked_faithful"] > 0 or "My_RAG" in k or "NaiveRAG" in k:
            print(
                f"  {k:45s} | acc={v['acc_pct']:5.1f}% ({v['correct']}/{v['n']}) | false_ref={v['false_refusals']} (marked_faith={v['false_refusals_marked_faithful']}) | ret={v['avg_ret_ms']:6.2f}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
