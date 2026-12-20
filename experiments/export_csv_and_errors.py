"""Export CSV tables and deterministic Error Analysis directly from experiment_raw_logs.json."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "experiment_raw_logs.json"
OUT_DIR = ROOT / "experiments" / "results"


def main() -> int:
    data = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    meta = data["metadata"]
    e2e = data["e2e_sub24_summary"]
    records = data["raw_records"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_methods = [
        "NaiveRAG",
        "Hybrid + Rerank Baseline",
        "My_RAG_Method",
        "My_RAG + Adaptive Planner (RAP-RAG Inspired)",
    ]
    ablation_methods = [
        "My_RAG_Method",
        "My_RAG w/o Hybrid & Locator",
        "My_RAG w/o Cross-Provision Graph",
        "My_RAG w/o Scope & Abstention Gate",
    ]

    fields = [
        "method",
        "single_hop_acc_pct",
        "multi_hop_acc_pct",
        "oos_refusal_acc_pct",
        "overall_acc_pct",
        "raw_judge_acc_pct",
        "token_f1_pct",
        "citation_acc_pct",
        "hallucination_rate_pct",
        "avg_retrieval_s",
        "avg_generation_s",
        "avg_latency_s",
        "valid_rate_pct",
        "test90_recall_at_5",
        "test90_mrr_at_5",
        "test90_full_cov_pct",
        "test90_mh_cov_pct",
    ]
    with (OUT_DIR / "benchmark_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in main_methods:
            w.writerow({k: e2e[m][k] for k in fields})

    with (OUT_DIR / "ablation_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in ablation_methods:
            w.writerow({k: e2e[m][k] for k in fields})

    with (OUT_DIR / "resource_usage.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "indexing_time_s",
                "storage_mb",
                "peak_rss_mb",
                "avg_retrieval_s",
                "avg_generation_s",
            ],
        )
        w.writeheader()
        for m in main_methods:
            w.writerow(
                {
                    "method": m,
                    "indexing_time_s": meta["indexing_times_s"].get(m, ""),
                    "storage_mb": meta["storage_mb"].get(m, ""),
                    "peak_rss_mb": meta["peak_rss_mb"],
                    "avg_retrieval_s": e2e[m]["avg_retrieval_s"],
                    "avg_generation_s": e2e[m]["avg_generation_s"],
                }
            )

    # Error analysis CSV + console diagnostic for My_RAG_Method & Adaptive on failed cases
    err_rows = []
    for r in records:
        if r["legal_correctness"] == 0:
            if not r["valid_response"]:
                etype = f"INVALID_RESPONSE:{r.get('error')}"
            elif r["hop_type"] == "out_of_scope" and not r["abstained"]:
                etype = "OOS_FALSE_ANSWER_HALLUCINATION"
            elif r["abstained"]:
                etype = "IN_SCOPE_FALSE_ABSTENTION"
            elif not (set(r["retrieved_articles"]) & set(r["gold_articles"])):
                etype = "RETRIEVAL_MISS"
            elif not set(r["gold_articles"]).issubset(set(r["retrieved_articles"])):
                etype = "PARTIAL_MULTIHOP_EVIDENCE"
            else:
                etype = "GENERATION_OR_JUDGE_DISAGREEMENT"
            err_rows.append(
                {
                    "qid": r["qid"],
                    "hop_type": r["hop_type"],
                    "method": r["method"],
                    "error_type": etype,
                    "gold_articles": ";".join(r["gold_articles"]),
                    "retrieved_articles": ";".join(r["retrieved_articles"][:5]),
                    "judge_accuracy": r["judge_accuracy"],
                    "abstained": r["abstained"],
                    "answer_preview": r["answer"][:140].replace("\n", " "),
                }
            )
    with (OUT_DIR / "error_analysis.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "qid",
                "hop_type",
                "method",
                "error_type",
                "gold_articles",
                "retrieved_articles",
                "judge_accuracy",
                "abstained",
                "answer_preview",
            ],
        )
        w.writeheader()
        w.writerows(err_rows)

    print(
        "METADATA:",
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "peak_rss_mb",
                    "indexing_times_s",
                    "storage_mb",
                    "groq_api_calls",
                    "groq_prompt_tokens",
                    "groq_completion_tokens",
                    "dataset_sha256",
                    "corpus_sha256",
                )
            },
            ensure_ascii=False,
        ),
    )
    print("\n=== ERROR BREAKDOWN (My_RAG_Method & Adaptive) ===")
    for r in err_rows:
        if r["method"] in ("My_RAG_Method", "My_RAG + Adaptive Planner (RAP-RAG Inspired)"):
            print(
                f"  {r['qid']:12s} | {r['hop_type']:12s} | {r['method'][:24]:24s} | {r['error_type']:32s} | gold={r['gold_articles']} ret={r['retrieved_articles']} | {r['answer_preview'][:80]}"
            )
    print("\n=== FULL E2E METRICS ===")
    for m, s in e2e.items():
        print(
            f"  {m:44s} | F1={s['token_f1_pct']:5.2f}% | Halluc={s['hallucination_rate_pct']:5.2f}% | Valid={s['valid_rate_pct']:5.2f}% | Judge={s['raw_judge_acc_pct']:5.2f}% | Legal={s['overall_acc_pct']:5.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
