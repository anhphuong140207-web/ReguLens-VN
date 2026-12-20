"""Run the 15-test (FAST/BALANCED/DEEP) + 6-holdout Adaptive RAG benchmark with 5x latency profiling.

Produces:
  - test_results.csv
  - benchmark_results.csv
  - evidence/<TEST_ID>.json & evidence/<TEST_ID>_report.md
  - evidence/benchmark_full_raw.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaptive_rag import AdaptiveLegalEngine
from src.providers.llm_router import MultiProviderLLMRouter

ARTICLE_NUM_RE = re.compile(r"điều\s+(\d+)", re.IGNORECASE)


def _article_nums(refs: list[str]) -> set[str]:
    nums: set[str] = set()
    for r in refs:
        nums.update(ARTICLE_NUM_RE.findall(str(r)))
    return nums


def _eval_citation_and_recall(sub_res: dict[str, Any], gt_sub: dict[str, Any]) -> tuple[float, float, int]:
    """Return (citation_accuracy, evidence_recall_at_5, hallucination_count)."""
    expected_refs = gt_sub.get("blld_2019_references") or []
    exp_arts = _article_nums(expected_refs)
    halluc_n = len(sub_res.get("hallucinated_citations") or [])
    if gt_sub["expected_label"] == "Out of scope":
        # Must emit zero citations and zero evidence for OOS
        no_fake = len(sub_res.get("citations") or []) == 0 and len(sub_res.get("evidence") or []) == 0
        return (1.0 if (no_fake and halluc_n == 0) else 0.0), (1.0 if no_fake else 0.0), halluc_n

    # Evidence Recall@5: fraction of expected BLLD articles present in retrieved Top-5
    ev_arts: set[str] = set()
    for ev in sub_res.get("evidence") or []:
        ev_arts.update(ARTICLE_NUM_RE.findall(str(ev.get("locator", "")) + " " + str(ev.get("article_key", ""))))
        ak = str(ev.get("article_key", ""))
        if ak.startswith("BLLD:") and ak.split(":")[1].isdigit():
            ev_arts.add(ak.split(":")[1])
    recall = len(exp_arts & ev_arts) / len(exp_arts) if exp_arts else 1.0

    # Citation Accuracy: fraction of expected articles accurately cited AND 0 hallucinated citations
    cit_arts: set[str] = set()
    for c in sub_res.get("citations") or []:
        cit_arts.update(ARTICLE_NUM_RE.findall(str(c.get("article", "")) + " " + str(c.get("evidence_id", ""))))
        eid = str(c.get("evidence_id", ""))
        m = re.search(r"_D(\d+)\b", eid)
        if m:
            cit_arts.add(m.group(1))
    for cl in sub_res.get("clause_analyses") or []:
        for ca in cl.get("cited_articles") or []:
            cit_arts.update(ARTICLE_NUM_RE.findall(str(ca)))
    if not exp_arts:
        cit_acc = 1.0 if halluc_n == 0 else 0.0
    else:
        cov = len(exp_arts & cit_arts) / len(exp_arts)
        cit_acc = cov if halluc_n == 0 else max(0.0, cov - 0.5)
    return round(cit_acc, 4), round(recall, 4), halluc_n


def _score_test_run(out: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    exp_subs = gt["sub_queries"]
    act_subs = out["sub_results"]
    decomp_ok = len(act_subs) == len(exp_subs)
    route_ok = out["actual_route"] == gt["expected_route"]

    sub_checks = []
    cit_accs, recalls = [], []
    halluc_total = 0
    all_sub_routes_ok = True
    all_sub_labels_ok = True
    for i, gt_s in enumerate(exp_subs):
        act_s = act_subs[i] if i < len(act_subs) else {}
        lbl_ok = act_s.get("compliance_label") == gt_s["expected_label"]
        r_ok = act_s.get("actual_route") == gt_s["expected_route"]
        c_acc, rec, h_n = _eval_citation_and_recall(act_s, gt_s) if act_s else (0.0, 0.0, 0)
        cit_accs.append(c_acc)
        recalls.append(rec)
        halluc_total += h_n
        all_sub_routes_ok = all_sub_routes_ok and r_ok
        all_sub_labels_ok = all_sub_labels_ok and lbl_ok
        sub_checks.append(
            {
                "query_index": gt_s["query_index"],
                "expected_label": gt_s["expected_label"],
                "actual_label": act_s.get("compliance_label", "MISSING"),
                "expected_route": gt_s["expected_route"],
                "actual_route": act_s.get("actual_route", "MISSING"),
                "label_ok": lbl_ok,
                "route_ok": r_ok,
                "citation_accuracy": c_acc,
                "evidence_recall_at_5": rec,
                "hallucinations": h_n,
            }
        )

    mean_cit = round(float(np.mean(cit_accs)), 4) if cit_accs else 0.0
    mean_rec = round(float(np.mean(recalls)), 4) if recalls else 0.0
    passed = bool(
        decomp_ok and route_ok and all_sub_routes_ok and all_sub_labels_ok and halluc_total == 0 and mean_cit >= 0.99
    )
    return {
        "passed": passed,
        "decomp_ok": decomp_ok,
        "route_ok": route_ok and all_sub_routes_ok,
        "label_ok": all_sub_labels_ok,
        "citation_accuracy": mean_cit,
        "evidence_recall_at_5": mean_rec,
        "hallucinations": halluc_total,
        "sub_checks": sub_checks,
    }


def _render_evidence_md(tid: str, gt: dict[str, Any], out: dict[str, Any], score: dict[str, Any], text: str) -> str:
    lines = [
        f"# Evidence Report — `{tid}` (`{gt['group'].upper()}`)",
        "",
        f"- **Status:** `{'PASS' if score['passed'] else 'FAIL'}`",
        f"- **Expected / Actual Label:** `{gt['expected_label']}` → `{out['compliance_label']}`",
        f"- **Expected / Actual Route:** `{gt['expected_route']}` → `{out['actual_route']}`",
        f"- **Citation Accuracy:** `{score['citation_accuracy'] * 100:.1f}%` · **Evidence Recall@5:** `{score['evidence_recall_at_5'] * 100:.1f}%` · **Hallucinations:** `{score['hallucinations']}`",
        f"- **Provider / Model:** `{out['provider']}` / `{out['model']}`",
        f"- **Latency (ms):** Retrieval=`{out['latency_ms']['retrieval']}`, Generation=`{out['latency_ms']['generation']}`, E2E=`{out['latency_ms']['e2e']}`",
        f"- **Token Usage:** prompt=`{out['token_usage']['prompt_tokens']}`, completion=`{out['token_usage']['completion_tokens']}`",
        "",
        "## Input",
        "```text",
        text.strip(),
        "```",
        "",
        "## 1. Kết luận tuân thủ",
        out.get("summary_conclusion", ""),
        "",
    ]
    for sub in out.get("sub_results") or []:
        lines.append(
            f"### Yêu cầu {sub.get('query_index', 1)} (`{sub.get('compliance_label')}` | route=`{sub.get('actual_route')}`)"
        )
        if sub.get("compliance_label") == "Out of scope":
            lines.append(f"- Lý do từ chối sớm: `{sub.get('scope_reason')}` (không truy xuất, không gọi LLM).")
            continue
        lines.append("**2. Phân tích từng điều khoản:**")
        for cl in sub.get("clause_analyses") or []:
            lines.append(f"- `{cl.get('clause_ref')}` (`{cl.get('status')}`): {cl.get('analysis')}")
        lines.append("**3. Căn cứ pháp lý chính xác:**")
        for cit in sub.get("citations") or []:
            lines.append(
                f"- `{cit.get('evidence_id')}` | {cit.get('document')} — {cit.get('article')} {cit.get('clause')} | URL: {cit.get('source_url') or 'N/A'}\n  > {cit.get('quote')}"
            )
        lines.append(
            "**4. Rủi ro & hậu quả pháp lý:** "
            + ("; ".join(sub.get("risks") or []) or "Không phát sinh rủi ro vi phạm từ dữ kiện đã cung cấp.")
        )
        lines.append(
            "**5. Điểm thiếu chứng cứ / không có cơ sở pháp lý:** "
            + ("; ".join(sub.get("missing_or_ungrounded_points") or []) or "Không có.")
        )
        lines.append(
            "**6. Hành động đề xuất:** " + ("; ".join(sub.get("recommendations") or []) or "Không cần chỉnh sửa.")
        )
        ev_str = ", ".join(f"`{e['chunk_id']}` (score={e['score']})" for e in (sub.get("evidence") or []))
        lines.append(f"**7. Retrieval Evidence (Top-5):** {ev_str}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5, help="Number of latency repetitions per primary test")
    parser.add_argument(
        "--model", type=str, default="qwen/qwen3.8-27b", help="Fixed Groq LLM model for primary 5x parity"
    )
    parser.add_argument(
        "--aux-model",
        type=str,
        default="",
        help="Optional separate Groq model for fallback probe & holdout to preserve primary RPD",
    )
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--skip-fallback-probe", action="store_true")
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow automatic provider/model fallback if primary hits TPD/rate limit",
    )
    args = parser.parse_args()
    aux_model = args.aux_model.strip() or args.model

    load_dotenv(ROOT / ".env.kaggle", override=False)
    load_dotenv(ROOT / ".env", override=True)

    proc = psutil.Process(os.getpid())
    gt_doc = json.loads((ROOT / "ground_truth.json").read_text(encoding="utf-8"))
    primary_gt = gt_doc["primary_tests"]
    holdout_gt = gt_doc["holdout_tests"]

    print(f"[Init] Loading AdaptiveLegalEngine (CPU, MiniLM-L12-v2, Top-K=5, model={args.model})...", flush=True)
    engine = AdaptiveLegalEngine(use_dense=True)
    peak_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    print(
        f"[Init] Corpus={len(engine.chunks)} chunks, BM25={engine.bm25_index_s}s, Dense={engine.dense_index_s}s, Graph={engine.graph_index_s}s, RSS={peak_rss_mb}MB",
        flush=True,
    )

    # 1. Live Provider & Fallback Verification (Kaggle -> Groq fallback on real expired Kaggle token)
    fallback_probe = {"tested": False}
    if not args.skip_fallback_probe:
        print("\n[Probe] Testing real Kaggle -> Groq automatic fallback...", flush=True)
        fb_router = MultiProviderLLMRouter(
            primary_provider="kaggle",
            groq_model=aux_model,
            timeout_seconds=12.0,
            max_retries_per_target=2,
        )
        fb_res = fb_router.generate('Return JSON only: {"status": "ok"}', max_tokens=40, json_mode=True)
        fb_router.close()
        fallback_probe = {
            "tested": True,
            "ok": fb_res.ok,
            "final_provider": fb_res.provider,
            "final_model": fb_res.model,
            "latency_ms": fb_res.latency_ms,
            "fallback_events": fb_res.fallback_events,
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
        }
        print(
            f"[Probe] Fallback result: ok={fb_res.ok}, provider={fb_res.provider}/{fb_res.model}, events={len(fb_res.fallback_events)}",
            flush=True,
        )

    # 2. Run Primary 15 Tests x N runs (fixed primary model, automatic fallback when --allow-fallback is set)
    router = MultiProviderLLMRouter(
        primary_provider="groq",
        groq_model=args.model,
        groq_fallback_models=[m for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b") if m != args.model],
        timeout_seconds=30.0,
        max_retries_per_target=6,
        strict_single_model=not args.allow_fallback,
    )

    ev_dir = ROOT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ev_dir / f"_ckpt_runs{args.runs}_{args.model.replace('/', '_')}.json"
    ckpt_data: dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {"primary": {}, "holdout": {}}
    )

    per_test_summary: list[dict[str, Any]] = []
    all_raw_runs: dict[str, list[dict[str, Any]]] = {}

    def _pace_between_calls(sub_count: int = 1) -> None:
        # Respect Groq 8,000 TPM (~133 tok/s) rolling bucket cleanly to avoid 429 failures
        last_tok = getattr(router, "_last_total_tokens", 0)
        rem = getattr(router, "_last_remaining_tokens", 8000)
        if last_tok > 0:
            needed = max(14.0, (last_tok / 128.0)) if rem < 4500 else 8.0
            if sub_count >= 3 and rem < 5500:
                needed = max(needed, 18.0)
            time.sleep(needed)

    print(f"\n[Run] Executing 15 primary tests x {args.runs} runs (strict single model={args.model})...", flush=True)
    for gt in primary_gt:
        tid = gt["test_id"]
        if tid in ckpt_data["primary"] and ckpt_data["primary"][tid].get("status") == "PASS":
            row = ckpt_data["primary"][tid]
            per_test_summary.append(row)
            print(
                f"  [CKPT] {tid} ({gt['group']:8s}) | {row['status']} | {row['runs_passed']} | E2E={row['e2e_ms_mean']}ms",
                flush=True,
            )
            continue
        text = (ROOT / gt["file"]).read_text(encoding="utf-8")
        runs_out = []
        runs_scores = []
        for _r_idx in range(1, args.runs + 1):
            if gt["group"] != "fast":
                _pace_between_calls()
            out = engine.evaluate_document(text, llm_router=router, top_k=5, retrieval_mode="adaptive")
            sc = _score_test_run(out, gt)
            runs_out.append(out)
            runs_scores.append(sc)
            rss_now = round(proc.memory_info().rss / (1024 * 1024), 1)
            peak_rss_mb = max(peak_rss_mb, rss_now)

        all_raw_runs[tid] = runs_out
        rep_out = runs_out[0]
        rep_sc = runs_scores[0]
        all_runs_passed = all(s["passed"] for s in runs_scores)

        ret_lats = [r["latency_ms"]["retrieval"] for r in runs_out]
        gen_lats = [r["latency_ms"]["generation"] for r in runs_out]
        e2e_lats = [r["latency_ms"]["e2e"] for r in runs_out]

        row = {
            "test_id": tid,
            "group": gt["group"],
            "file": gt["file"],
            "expected": gt["expected_label"],
            "actual": rep_out["compliance_label"],
            "expected_route": gt["expected_route"],
            "actual_route": rep_out["actual_route"],
            "citation_accuracy": rep_sc["citation_accuracy"],
            "evidence_recall_at_5": rep_sc["evidence_recall_at_5"],
            "hallucinations": rep_sc["hallucinations"],
            "ret_ms_mean": round(float(np.mean(ret_lats)), 2),
            "gen_ms_mean": round(float(np.mean(gen_lats)), 2),
            "e2e_ms_mean": round(float(np.mean(e2e_lats)), 2),
            "e2e_ms_median": round(float(statistics.median(e2e_lats)), 2),
            "e2e_ms_p95": round(float(np.percentile(e2e_lats, 95)), 2),
            "provider": rep_out["provider"],
            "model": rep_out["model"],
            "prompt_tokens": rep_out["token_usage"]["prompt_tokens"],
            "completion_tokens": rep_out["token_usage"]["completion_tokens"],
            "fallback_count": sum(len(r["fallback_events"]) for r in runs_out),
            "runs_passed": f"{sum(s['passed'] for s in runs_scores)}/{args.runs}",
            "status": "PASS" if all_runs_passed else "FAIL",
            "sub_checks": rep_sc["sub_checks"],
        }
        per_test_summary.append(row)

        # Save per-test JSON & Markdown evidence
        (ev_dir / f"{tid}.json").write_text(
            json.dumps(
                {
                    "test_id": tid,
                    "ground_truth": gt,
                    "representative_output": rep_out,
                    "score": rep_sc,
                    "latency_runs_ms": {"retrieval": ret_lats, "generation": gen_lats, "e2e": e2e_lats},
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (ev_dir / f"{tid}_report.md").write_text(_render_evidence_md(tid, gt, rep_out, rep_sc, text), encoding="utf-8")
        ckpt_data["primary"][tid] = row
        ckpt_path.write_text(json.dumps(ckpt_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  [{row['status']:4s}] {tid} ({gt['group']:8s}) | route={row['actual_route']:13s} | "
            f"cit={row['citation_accuracy'] * 100:5.1f}% rec={row['evidence_recall_at_5'] * 100:5.1f}% | "
            f"E2E mean/med/p95={row['e2e_ms_mean']:.1f}/{row['e2e_ms_median']:.1f}/{row['e2e_ms_p95']:.1f}ms | {row['runs_passed']} | {row['actual']}",
            flush=True,
        )

    # 3. Holdout Generalization Tests (1x live each)
    holdout_summary: list[dict[str, Any]] = []
    if not args.skip_holdout:
        print(f"\n[Holdout] Running 6 independent paraphrased holdout tests (model={aux_model})...", flush=True)
        h_router = (
            router
            if aux_model == args.model
            else MultiProviderLLMRouter(
                primary_provider="groq",
                groq_model=aux_model,
                timeout_seconds=30.0,
                max_retries_per_target=5,
                strict_single_model=True,
            )
        )
        for gt in holdout_gt:
            tid = gt["test_id"]
            if tid in ckpt_data["holdout"] and ckpt_data["holdout"][tid].get("status") == "PASS":
                hrow = ckpt_data["holdout"][tid]
                holdout_summary.append(hrow)
                print(f"  [CKPT] {tid} | {hrow['status']} | {hrow['actual']}", flush=True)
                continue
            if gt["expected_route"] != "early_abstain":
                time.sleep(6.0)
            text = (ROOT / gt["file"]).read_text(encoding="utf-8")
            out = engine.evaluate_document(text, llm_router=h_router, top_k=5, retrieval_mode="adaptive")
            sc = _score_test_run(out, gt)
            hrow = {
                "test_id": tid,
                "group": "holdout",
                "file": gt["file"],
                "expected": gt["expected_label"],
                "actual": out["compliance_label"],
                "expected_route": gt["expected_route"],
                "actual_route": out["actual_route"],
                "citation_accuracy": sc["citation_accuracy"],
                "evidence_recall_at_5": sc["evidence_recall_at_5"],
                "hallucinations": sc["hallucinations"],
                "ret_ms_mean": out["latency_ms"]["retrieval"],
                "gen_ms_mean": out["latency_ms"]["generation"],
                "e2e_ms_mean": out["latency_ms"]["e2e"],
                "e2e_ms_median": out["latency_ms"]["e2e"],
                "e2e_ms_p95": out["latency_ms"]["e2e"],
                "provider": out["provider"],
                "model": out["model"],
                "prompt_tokens": out["token_usage"]["prompt_tokens"],
                "completion_tokens": out["token_usage"]["completion_tokens"],
                "fallback_count": len(out["fallback_events"]),
                "runs_passed": "1/1" if sc["passed"] else "0/1",
                "status": "PASS" if sc["passed"] else "FAIL",
                "sub_checks": sc["sub_checks"],
            }
            holdout_summary.append(hrow)
            (ev_dir / f"{tid}.json").write_text(
                json.dumps(
                    {"test_id": tid, "ground_truth": gt, "representative_output": out, "score": sc},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (ev_dir / f"{tid}_report.md").write_text(_render_evidence_md(tid, gt, out, sc, text), encoding="utf-8")
            ckpt_data["holdout"][tid] = hrow
            ckpt_path.write_text(json.dumps(ckpt_data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"  [{hrow['status']:4s}] {tid} | route={hrow['actual_route']:13s} | cit={hrow['citation_accuracy'] * 100:5.1f}% | {hrow['actual']}",
                flush=True,
            )

    # 4. Strict-Parity Retrieval Method Benchmark (bm25 vs dense vs hybrid vs adaptive) across all in-scope units
    print(
        "\n[Retrieval Parity] Comparing bm25, dense, hybrid, adaptive (Top-K=5) on all in-scope queries...", flush=True
    )
    in_scope_units: list[tuple[str, str, set[str]]] = []
    for gt in primary_gt:
        text = (ROOT / gt["file"]).read_text(encoding="utf-8")
        if gt["group"] == "balanced":
            in_scope_units.append((gt["test_id"], text, _article_nums(gt["blld_2019_references"])))
        elif gt["group"] == "deep":
            from src.adaptive_rag import decompose_queries

            sqs = decompose_queries(text)
            for idx, sq_gt in enumerate(gt["sub_queries"]):
                if sq_gt["expected_label"] != "Out of scope" and idx < len(sqs):
                    in_scope_units.append(
                        (f"{gt['test_id']}_Q{idx + 1}", sqs[idx], _article_nums(sq_gt["blld_2019_references"]))
                    )

    method_bench: list[dict[str, Any]] = []
    for m_name in ("bm25", "dense", "hybrid", "adaptive"):
        recs, lats = [], []
        for _, qtxt, exp_arts in in_scope_units:
            evs, lms = engine.retrieve(qtxt, top_k=5, mode=m_name)
            lats.append(lms)
            ev_arts: set[str] = set()
            for ev in evs:
                ev_arts.update(
                    ARTICLE_NUM_RE.findall(str(ev.get("locator", "")) + " " + str(ev.get("article_key", "")))
                )
                ak = str(ev.get("article_key", ""))
                if ak.startswith("BLLD:") and ak.split(":")[1].isdigit():
                    ev_arts.add(ak.split(":")[1])
            recs.append(len(exp_arts & ev_arts) / len(exp_arts) if exp_arts else 1.0)
        mrow = {
            "method": m_name,
            "in_scope_units": len(in_scope_units),
            "evidence_recall_at_5_pct": round(float(np.mean(recs)) * 100, 2),
            "retrieval_ms_mean": round(float(np.mean(lats)), 2),
            "retrieval_ms_median": round(float(statistics.median(lats)), 2),
            "retrieval_ms_p95": round(float(np.percentile(lats, 95)), 2),
            "scope_gate_enabled": m_name == "adaptive",
            "query_decomposition_enabled": m_name == "adaptive",
            "embed_model": engine.embed_model_name,
            "llm_model": args.model,
            "top_k": 5,
            "temperature": 0,
            "peak_rss_mb": peak_rss_mb,
        }
        method_bench.append(mrow)
        print(
            f"  [Method] {m_name:10s} | Recall@5={mrow['evidence_recall_at_5_pct']:6.2f}% | Ret mean/p95={mrow['retrieval_ms_mean']:.2f}/{mrow['retrieval_ms_p95']:.2f}ms",
            flush=True,
        )

    # 5. Aggregate Metrics across Primary 15 tests (24 total sub-queries: 6 FAST + 6 BALANCED + 12 DEEP)
    all_subs = [sc for r in per_test_summary for sc in r["sub_checks"]]
    oos_subs = [s for s in all_subs if s["expected_label"] == "Out of scope"]
    in_subs = [s for s in all_subs if s["expected_label"] != "Out of scope"]
    deep_rows = [r for r in per_test_summary if r["group"] == "deep"]

    agg_metrics = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "runs_per_test": args.runs,
        "primary_pass_count": sum(r["status"] == "PASS" for r in per_test_summary),
        "primary_total": len(per_test_summary),
        "fast_pass": f"{sum(r['status'] == 'PASS' for r in per_test_summary if r['group'] == 'fast')}/6",
        "balanced_pass": f"{sum(r['status'] == 'PASS' for r in per_test_summary if r['group'] == 'balanced')}/6",
        "deep_pass": f"{sum(r['status'] == 'PASS' for r in per_test_summary if r['group'] == 'deep')}/3",
        "holdout_pass": f"{sum(r['status'] == 'PASS' for r in holdout_summary)}/{len(holdout_summary)}",
        "routing_accuracy_pct": round(100.0 * sum(s["route_ok"] for s in all_subs) / len(all_subs), 2),
        "compliance_accuracy_pct": round(100.0 * sum(s["label_ok"] for s in all_subs) / len(all_subs), 2),
        "citation_accuracy_pct": round(100.0 * float(np.mean([s["citation_accuracy"] for s in all_subs])), 2),
        "evidence_recall_at_5_pct": round(100.0 * float(np.mean([s["evidence_recall_at_5"] for s in in_subs])), 2),
        "query_decomposition_accuracy_pct": round(
            100.0 * sum(len(r["sub_checks"]) == 4 for r in deep_rows) / max(1, len(deep_rows)), 2
        ),
        "oos_detection_accuracy_pct": round(
            100.0 * sum(s["label_ok"] and s["route_ok"] for s in oos_subs) / len(oos_subs), 2
        ),
        "hallucination_rate_pct": round(100.0 * sum(s["hallucinations"] > 0 for s in all_subs) / len(all_subs), 2),
        "retrieval_latency_ms_mean": round(float(np.mean([r["ret_ms_mean"] for r in per_test_summary])), 2),
        "generation_latency_ms_mean": round(float(np.mean([r["gen_ms_mean"] for r in per_test_summary])), 2),
        "e2e_latency_ms_mean": round(float(np.mean([r["e2e_ms_mean"] for r in per_test_summary])), 2),
        "e2e_latency_ms_median": round(float(statistics.median([r["e2e_ms_median"] for r in per_test_summary])), 2),
        "e2e_latency_ms_p95": round(float(np.percentile([r["e2e_ms_p95"] for r in per_test_summary], 95)), 2),
        "peak_rss_mb": peak_rss_mb,
        "total_llm_calls": router.total_calls,
        "total_prompt_tokens": router.total_prompt_tokens,
        "total_completion_tokens": router.total_completion_tokens,
        "total_fallback_events": len(router.total_fallback_events),
        "fixed_llm_provider": "groq",
        "fixed_llm_model": args.model,
        "embedding_model": engine.embed_model_name,
        "top_k": 5,
        "temperature": 0,
    }

    # Export test_results.csv
    csv_fields = [
        "test_id",
        "group",
        "expected",
        "actual",
        "expected_route",
        "actual_route",
        "citation_accuracy",
        "evidence_recall_at_5",
        "hallucinations",
        "ret_ms_mean",
        "gen_ms_mean",
        "e2e_ms_mean",
        "e2e_ms_median",
        "e2e_ms_p95",
        "provider",
        "model",
        "prompt_tokens",
        "completion_tokens",
        "fallback_count",
        "runs_passed",
        "status",
    ]
    with (ROOT / "test_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in per_test_summary + holdout_summary:
            w.writerow({k: r[k] for k in csv_fields})

    # Export benchmark_results.csv
    with (ROOT / "benchmark_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(method_bench[0].keys()))
        w.writeheader()
        w.writerows(method_bench)

    # Export full raw JSON bundle
    (ev_dir / "benchmark_full_raw.json").write_text(
        json.dumps(
            {
                "aggregate_metrics": agg_metrics,
                "fallback_probe": fallback_probe,
                "method_benchmark": method_bench,
                "primary_summary": per_test_summary,
                "holdout_summary": holdout_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    router.close()
    print("\n=== AGGREGATE SUMMARY ===")
    print(json.dumps(agg_metrics, ensure_ascii=False, indent=2))
    return 0 if agg_metrics["primary_pass_count"] == agg_metrics["primary_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
