"""Strict-Parity Re-Evaluation of My_RAG (Original) with the Vietnamese-only Scope Gate Disabled.

Preserves all original bidirectional_raw_logs.json untouched.
Uses the exact same datasets, cached MiniLM-L12-v2 embeddings, BM25/Graph engine,
qwen/qwen3.8-27b generator (T=0, Top-K=5), prompts, and evaluation metrics as
experiments/run_bidirectional_benchmark.py.

Specifically isolates:
  - My_RAG (Original, w/o VN Scope Gate):
      Exact unmodified _my_rag_core(use_hybrid=True, use_graph=True, use_abstain=True,
      adaptive=False, legal_mode=True) — NO English Entity/Title Anchor Boost,
      NO 2-hop Entity Graph, NO Adaptive Planner; ONLY removes the hard Vietnamese
      keyword blocker (`is_legal_scope_query`) that returned [] on 100% of English queries.
  - Also logs retrieval-only diagnostic `w/o VN Scope Gate & Floor` to quantify any
    residual over-abstention caused by the original legal numeric floor (min_d=0.32, min_b=2.2).
"""

from __future__ import annotations

import gc
import json
import os
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_bidirectional_benchmark import (
    EMBED_MODEL,
    GEN_MODEL,
    JUDGE_MODEL,
    LEGAL_SYNONYMS,
    RES_DIR,
    SEED,
    TOP_K,
    BidirectionalEngine,
    GroqRunner,
    blind_judge_regulens,
    build_qa_prompt,
    compute_em_f1,
    eval_retrieval_set,
    is_abstention,
    load_2wiki,
    load_lihuaworld,
    load_multihoprag,
    load_regulens,
    norm,
)

OUT_JSON = RES_DIR / "original_nogate_eval.json"


class ExtendedEngine(BidirectionalEngine):
    def retrieve(self, method: str, query: str) -> list[dict]:
        if method == "My_RAG (Original, w/o VN Scope Gate)":
            q_low = norm(query)
            additions = [tgt for src, tgt in LEGAL_SYNONYMS if src in q_low and tgt not in q_low]
            exp_q = query if not additions else f"{query} {' '.join(additions)}"
            # Exact unmodified original core: hybrid (0.55 BM25 + 0.45 Dense), Điều boost only,
            # token overlap, original chunk-to-chunk graph, original abstention floor.
            # NO Vietnamese keyword gate, NO English entity/title anchor, NO 2-hop entity graph, NO adaptive planner.
            return self._my_rag_core(
                exp_q,
                use_hybrid=True,
                use_graph=True,
                use_abstain=True,
                adaptive=False,
                legal_mode=True,
            )
        if method == "My_RAG (Original, w/o Gate & Floor)":
            q_low = norm(query)
            additions = [tgt for src, tgt in LEGAL_SYNONYMS if src in q_low and tgt not in q_low]
            exp_q = query if not additions else f"{query} {' '.join(additions)}"
            return self._my_rag_core(
                exp_q,
                use_hybrid=True,
                use_graph=True,
                use_abstain=False,
                adaptive=False,
                legal_mode=True,
            )
        return super().retrieve(method, query)


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    load_dotenv(ROOT / ".env", override=True)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise SystemExit("GROQ_API_KEY missing")

    rng = random.Random(SEED)
    proc = psutil.Process(os.getpid())
    from sentence_transformers import SentenceTransformer

    print("[EvalNoGate] Loading shared MiniLM-L12-v2 (offline, CPU, batch_size=1)...", flush=True)
    encoder = SentenceTransformer(EMBED_MODEL, device="cpu", local_files_only=True)
    groq = GroqRunner(groq_key)

    datasets_spec = [
        ("LiHuaWorld", load_lihuaworld),
        ("MultiHop-RAG", load_multihoprag),
        ("2WikiMultiHopQA", load_2wiki),
        ("ReguLens-VN", load_regulens),
    ]
    primary_method = "My_RAG (Original, w/o VN Scope Gate)"
    diag_method = "My_RAG (Original, w/o Gate & Floor)"

    results_by_ds: dict[str, dict] = {}
    all_raw_e2e: list[dict] = []

    for ds_name, loader in datasets_spec:
        print(f"\n================ {ds_name} ================", flush=True)
        chunks, ret_qs, e2e_qs = loader()
        engine = ExtendedEngine(chunks, ds_name, encoder)
        peak_rss_ds = round(proc.memory_info().rss / (1024 * 1024), 1)

        ret_primary, by_q_primary = eval_retrieval_set(engine, ret_qs, primary_method)
        ret_diag, _ = eval_retrieval_set(engine, ret_qs, diag_method)
        abstain_ret_count = sum(1 for v in by_q_primary.values() if len(v["evidence"]) == 0)

        print(
            f"  [Ret] {primary_method:38s} | R@5={ret_primary['recall_at_5']:5.2f}% MRR={ret_primary['mrr_at_5']:5.2f}% "
            f"nDCG={ret_primary['ndcg_at_5']:5.2f}% | MH={str(ret_primary['mh_cov_pct']):>5s}% | empty_ret={abstain_ret_count}/{len(ret_qs)} | {ret_primary['avg_retrieval_s']:.4f}s",
            flush=True,
        )
        print(
            f"  [Ret] {diag_method:38s} | R@5={ret_diag['recall_at_5']:5.2f}% MRR={ret_diag['mrr_at_5']:5.2f}% "
            f"nDCG={ret_diag['ndcg_at_5']:5.2f}% | MH={str(ret_diag['mh_cov_pct']):>5s}% | {ret_diag['avg_retrieval_s']:.4f}s",
            flush=True,
        )

        # Live E2E on exact same e2e_qs & GEN_MODEL
        e2e_rows: list[dict] = []
        for _qi, q in enumerate(e2e_qs, 1):
            rq = by_q_primary[q["qid"]]
            ev = rq["evidence"]
            if not ev:
                ans, gen_s, valid, err = "ABSTAIN", 0.0, True, None
            else:
                prompt = build_qa_prompt(ds_name, q["question"], ev)
                ans, gen_s, valid, err = groq.call(
                    GEN_MODEL,
                    prompt,
                    max_tokens=(160 if ds_name == "ReguLens-VN" else 96),
                )
            is_null = q["hop_type"] == "unanswerable"
            em, f1, acc = compute_em_f1(ans, q["gold_answer"], is_null)
            has_gold_ev = bool(set(rq["rkeys"]) & set(q["gold_keys"])) if not is_null else True
            abstained = is_abstention(ans)
            halluc = int(
                (is_null and not abstained) or ((not is_null) and (not abstained) and (not has_gold_ev) and acc == 0)
            )
            faith = int(valid and not halluc)
            row = {
                "dataset": ds_name,
                "qid": q["qid"],
                "hop_type": q["hop_type"],
                "method": primary_method,
                "retrieval_s": rq["retrieval_s"],
                "generation_s": round(gen_s, 4),
                "e2e_s": round(rq["retrieval_s"] + gen_s, 4),
                "valid": valid,
                "error": err,
                "em": em,
                "f1": f1,
                "acc": acc,
                "faithful": faith,
                "hallucinated": halluc,
                "abstained": abstained,
                "retrieved_keys": rq["rkeys"][:5],
                "gold_keys": q["gold_keys"],
                "answer": ans[:240],
            }
            if ds_name == "ReguLens-VN":
                if is_null:
                    row["acc"] = float(row["valid"] and row["abstained"])
                else:
                    j_map = blind_judge_regulens(groq, q, {primary_method: ans if valid else "[INVALID]"}, rng)
                    jv = j_map.get(primary_method, int(row["valid"] and has_gold_ev and not row["abstained"]))
                    row["acc"] = float(row["valid"] and jv == 1 and has_gold_ev and not row["abstained"])
                    row["judge"] = jv
            e2e_rows.append(row)
            all_raw_e2e.append(row)

        mh_r = [r for r in e2e_rows if r["hop_type"] == "multi_hop"]
        e2e_summary = {
            "accuracy_pct": round(float(np.mean([r["acc"] for r in e2e_rows])) * 100, 2),
            "em_pct": round(float(np.mean([r["em"] for r in e2e_rows])) * 100, 2) if ds_name != "ReguLens-VN" else None,
            "f1_pct": round(float(np.mean([r["f1"] for r in e2e_rows])) * 100, 2),
            "mh_acc_pct": round(float(np.mean([r["acc"] for r in mh_r])) * 100, 2) if mh_r else None,
            "faithfulness_pct": round(float(np.mean([r["faithful"] for r in e2e_rows])) * 100, 2),
            "hallucination_pct": round(float(np.mean([r["hallucinated"] for r in e2e_rows])) * 100, 2),
            "avg_ret_s": round(float(np.mean([r["retrieval_s"] for r in e2e_rows])), 4),
            "avg_gen_s": round(float(np.mean([r["generation_s"] for r in e2e_rows])), 4),
            "avg_e2e_s": round(float(np.mean([r["e2e_s"] for r in e2e_rows])), 4),
            "valid_pct": round(float(np.mean([r["valid"] for r in e2e_rows])) * 100, 2),
        }
        print(
            f"  [E2E] {primary_method:38s} | Acc={e2e_summary['accuracy_pct']:5.2f}% EM={str(e2e_summary['em_pct']):>5s}% "
            f"F1={e2e_summary['f1_pct']:5.2f}% | MH={str(e2e_summary['mh_acc_pct']):>5s}% | Halluc={e2e_summary['hallucination_pct']:4.1f}% "
            f"| Lat={e2e_summary['avg_e2e_s']:.2f}s | Valid={e2e_summary['valid_pct']:5.1f}%",
            flush=True,
        )

        results_by_ds[ds_name] = {
            "peak_rss_mb": peak_rss_ds,
            "empty_ret_count": abstain_ret_count,
            "total_ret_qs": len(ret_qs),
            "retrieval_primary": ret_primary,
            "retrieval_diag_no_floor": ret_diag,
            "e2e_primary": e2e_summary,
        }
        del engine
        gc.collect()

    # Compute 4-dataset Macro averages
    ds_names = ["LiHuaWorld", "MultiHop-RAG", "2WikiMultiHopQA", "ReguLens-VN"]
    macro = {
        "recall_at_5": round(
            float(np.mean([results_by_ds[d]["retrieval_primary"]["recall_at_5"] for d in ds_names])), 2
        ),
        "mrr_at_5": round(float(np.mean([results_by_ds[d]["retrieval_primary"]["mrr_at_5"] for d in ds_names])), 2),
        "ndcg_at_5": round(float(np.mean([results_by_ds[d]["retrieval_primary"]["ndcg_at_5"] for d in ds_names])), 2),
        "e2e_acc_pct": round(float(np.mean([results_by_ds[d]["e2e_primary"]["accuracy_pct"] for d in ds_names])), 2),
        "faithfulness_pct": round(
            float(np.mean([results_by_ds[d]["e2e_primary"]["faithfulness_pct"] for d in ds_names])), 2
        ),
        "hallucination_pct": round(
            float(np.mean([results_by_ds[d]["e2e_primary"]["hallucination_pct"] for d in ds_names])), 2
        ),
        "avg_e2e_s": round(float(np.mean([results_by_ds[d]["e2e_primary"]["avg_e2e_s"] for d in ds_names])), 3),
        "diag_no_floor_recall_at_5": round(
            float(np.mean([results_by_ds[d]["retrieval_diag_no_floor"]["recall_at_5"] for d in ds_names])), 2
        ),
    }

    payload = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "embedding_model": EMBED_MODEL,
            "generator_llm": GEN_MODEL,
            "judge_llm": JUDGE_MODEL,
            "temperature": 0,
            "top_k": TOP_K,
            "seed": SEED,
            "total_groq_calls": groq.calls,
            "total_prompt_tokens": groq.prompt_tokens,
            "total_completion_tokens": groq.completion_tokens,
            "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        },
        "datasets": results_by_ds,
        "macro_4datasets": macro,
        "raw_e2e_records": all_raw_e2e,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Done] Macro R@5={macro['recall_at_5']}% (no-floor={macro['diag_no_floor_recall_at_5']}%), Macro E2E Acc={macro['e2e_acc_pct']}% | Saved {OUT_JSON}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
