"""Create a truthful, versioned evaluation audit when production benchmarks are blocked."""

from __future__ import annotations

import csv
import importlib.util
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import dense_model_name
from src.integrity import require_eligible_corpus, validate_active_index


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    now = datetime.now(UTC).isoformat()
    result_root = ROOT / "results"
    legal_queries = [
        json.loads(line)
        for line in (ROOT / "data/eval/legal_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus_status = "PASS"
    corpus_reason = ""
    try:
        require_eligible_corpus(ROOT / "data/legal_corpus.jsonl", ROOT)
    except Exception as exc:
        corpus_status = "BLOCKED"
        corpus_reason = f"{type(exc).__name__}: {exc}"
    index_status = "PASS"
    index_reason = ""
    try:
        validate_active_index(ROOT)
    except Exception as exc:
        index_status = "BLOCKED"
        index_reason = f"{type(exc).__name__}: {exc}"
    dense_available = bool(importlib.util.find_spec("sentence_transformers"))
    lightrag_available = bool(importlib.util.find_spec("lightrag"))
    run_id = "eval-audit-2026-12-06-v1"
    manifest = {
        "run_id": run_id,
        "created_at": now,
        "status": "BLOCKED_PRODUCTION_CORPUS",
        "corpus": {
            "path": "data/legal_corpus.jsonl",
            "snapshot_id": None,
            "gate": corpus_status,
            "reason": corpus_reason,
        },
        "dataset": {
            "path": "data/eval/legal_queries.jsonl",
            "query_count": len(legal_queries),
            "dev_test_split": "NOT_DEFINED",
            "required_split": "30 development / 90 test not available",
        },
        "methods": {
            "bm25": "BLOCKED_CORPUS",
            "dense": "BLOCKED_CORPUS_AND_MODEL" if not dense_available else "BLOCKED_CORPUS",
            "hybrid_rrf": "BLOCKED_CORPUS",
            "lightrag": "NOT_RUN_DEPENDENCY_NOT_VERIFIED" if not lightrag_available else "BLOCKED_CORPUS",
        },
        "embedding_models": {
            "configured": dense_model_name(),
            "sentence_transformers_available": dense_available,
            "bge_m3": "NOT_TESTED",
            "reason": "No model benchmark is valid until the corpus gate passes; no model download performed.",
        },
        "index": {"active_gate": index_status, "reason": index_reason, "dense": "DISABLED"},
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu": platform.processor(),
            "gpu": "NOT_MEASURED",
            "ram": "NOT_MEASURED",
            "disk": "C critical; D preferred",
        },
        "metrics_policy": "No metric is reported as measured unless produced on the validated legal corpus with frozen qrels and split.",
    }
    write_json(result_root / "run_manifest.json", manifest)

    metrics_path = result_root / "retrieval" / "metrics.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_id",
                "method",
                "model_id",
                "dataset",
                "status",
                "hit_rate_at_1",
                "hit_rate_at_3",
                "hit_rate_at_5",
                "mrr_at_5",
                "mrr_at_10",
                "recall_at_1",
                "recall_at_3",
                "recall_at_5",
                "recall_at_10",
                "evidence_set_coverage",
                "abstention_precision",
                "abstention_recall",
                "reason",
            ],
        )
        writer.writeheader()
        for method, model in [
            ("bm25", "none"),
            ("dense", dense_model_name() or "none"),
            ("hybrid_rrf", dense_model_name() or "none"),
            ("lightrag", "external-baseline"),
        ]:
            reason = (
                corpus_reason
                if method != "lightrag"
                else ("LightRAG dependency not verified" if not lightrag_available else corpus_reason)
            )
            writer.writerow(
                {
                    "run_id": run_id,
                    "method": method,
                    "model_id": model,
                    "dataset": "data/eval/legal_queries.jsonl",
                    "status": "BLOCKED" if method != "lightrag" or not lightrag_available else "BLOCKED",
                    "reason": reason,
                }
            )

    embedding_path = result_root / "embedding" / "metrics.csv"
    embedding_path.parent.mkdir(parents=True, exist_ok=True)
    with embedding_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_id",
                "model_id",
                "status",
                "indexing_time_s",
                "dimension",
                "peak_ram_mb",
                "peak_vram_mb",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "run_id": run_id,
                "model_id": dense_model_name() or "none",
                "status": "NOT_RUN",
                "reason": "sentence-transformers unavailable and legal corpus gate blocked",
            }
        )
        writer.writerow(
            {
                "run_id": run_id,
                "model_id": "BAAI/bge-m3",
                "status": "NOT_RUN",
                "reason": "model download not performed; legal corpus gate blocked and disk constraints",
            }
        )

    pred_path = result_root / "retrieval" / "predictions.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with pred_path.open("w", encoding="utf-8") as handle:
        for query in legal_queries:
            for method in ("bm25", "dense", "hybrid_rrf", "lightrag"):
                handle.write(
                    json.dumps(
                        {
                            "run_id": run_id,
                            "query_id": query["query_id"],
                            "method": method,
                            "gold_ids": query.get("gold_ids", []),
                            "status": "BLOCKED",
                            "top_k": [],
                            "scores": [],
                            "reason": corpus_reason
                            if method != "lightrag" or not lightrag_available
                            else "LightRAG dependency not verified",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    latency_path = result_root / "performance" / "latency.csv"
    latency_path.parent.mkdir(parents=True, exist_ok=True)
    with latency_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_id",
                "query_id",
                "method",
                "retrieval_latency_p50_ms",
                "retrieval_latency_p95_ms",
                "generation_latency_ms",
                "indexing_time_s",
                "context_tokens",
                "status",
                "reason",
            ],
        )
        writer.writeheader()
        for query in legal_queries:
            for method in ("bm25", "dense", "hybrid_rrf", "lightrag"):
                writer.writerow(
                    {
                        "run_id": run_id,
                        "query_id": query["query_id"],
                        "method": method,
                        "status": "NOT_MEASURED",
                        "reason": corpus_reason
                        if method != "lightrag" or not lightrag_available
                        else "LightRAG dependency not verified",
                    }
                )

    cases = [
        (
            "case_01",
            "Theo khoản 2 Điều 25 Bộ luật Lao động 2019, thời gian thử việc tối đa là bao lâu?",
            ["BLLD2019_C3_D25_K2", "BLLD_VBHN_2026_D25"],
        ),
        (
            "case_02",
            "Tôi làm việc liên tục 6 năm tại cùng một công ty trong điều kiện bình thường. Mỗi năm tôi được nghỉ phép bao nhiêu ngày?",
            ["BLLD_VBHN_2026_D113", "BLLD_VBHN_2026_D114"],
        ),
        (
            "case_03",
            "Công ty quy định tất cả nhân viên có chức danh quản lý phải thử việc 90 ngày. Quy định này có phù hợp không?",
            ["BLLD_VBHN_2026_D25"],
        ),
        ("case_04", "Thuế suất thuế thu nhập doanh nghiệp hiện nay là bao nhiêu?", []),
    ]
    for case_id, query, gold in cases:
        write_json(
            result_root / "case_studies" / f"{case_id}.json",
            {
                "run_id": run_id,
                "case_id": case_id,
                "input_query": query,
                "ground_truth_provision_ids": gold,
                "status": "BLOCKED" if gold else "NOT_RUN",
                "bm25_top_k": [],
                "dense_top_k": [],
                "hybrid_top_k": [],
                "lightrag_evidence": [],
                "actual_llm_output": None,
                "citations": [],
                "metrics": {},
                "error_analysis": "No actual legal retrieval output is permitted while the production corpus gate is blocked."
                if gold
                else "No actual generation run; out-of-scope abstention cannot be measured on the invalid corpus.",
                "reason": corpus_reason,
            },
        )

    (result_root / "figures").mkdir(parents=True, exist_ok=True)
    (result_root / "figures" / "README.md").write_text(
        "No accuracy/latency figure generated: validated legal benchmark is blocked and no measured metric exists.\n",
        encoding="utf-8",
    )
    diagram = """```mermaid\nflowchart LR\n  A[Legal Documents] --> B[Legal Chunking]\n  B --> C[BM25 Index]\n  B --> D[Dense Index - optional/disabled]\n  C --> E[BM25 Retrieval]\n  D --> F[Dense Retrieval]\n  E --> G[RRF Hybrid Search]\n  F --> G\n  G --> H[Top-K Chunks]\n  H --> I[Related Context Expansion]\n  I --> J[Evidence Checking]\n  J --> K[Fixed LLM]\n  K --> L[Citation Validation]\n  L --> M[Answer or Abstention]\n\n  N[Case 1: Direct legal identifier] -.-> E\n  O[Case 2: Semantic multi-source] -.-> G\n  P[Case 3: Ambiguity/conditions] -.-> J\n  Q[Case 4: Out-of-scope/insufficient evidence] -.-> M\n```\n\nCurrent code does not implement a query router. Dense is optional and currently disabled.\n"""
    (result_root / "pipeline_diagram.md").write_text(diagram, encoding="utf-8")
    report = f"""# ReguLens VN Retrieval Evaluation Report\n\nRun: `{run_id}`\n\n## Status\n\nThe legal benchmark is **BLOCKED**. `data/legal_corpus.jsonl` fails the mandatory production gate: `{corpus_reason}`. The active index is also blocked: `{index_reason}`. No BM25, dense, hybrid, or LightRAG legal metric is reported.\n\n## Dataset\n\n`data/eval/legal_queries.jsonl` contains `{len(legal_queries)}` queries. The requested 30 development / 90 test split is not present. No split, qrels, or case-study ground truth may be invented.\n\n## Methods\n\n- BM25: implemented in `src/retrieval.py`; legal benchmark NOT_RUN because corpus gate fails.\n- Dense: implemented as optional Sentence-Transformers path; currently disabled/model availability not verified.\n- Hybrid RRF: implemented in `src/retrieval.py`; legal benchmark NOT_RUN.\n- LightRAG: external baseline NOT_RUN; dependency is not verified and no valid corpus is available.\n\n## Smoke test boundary\n\n`eval/run.py` can run on `data/corpus`, but that is a synthetic/demo corpus and is not a legal benchmark. Its output must not be used as ReguLens legal evidence or academic comparison.\n\n## Case studies\n\nThe four case files preserve the requested queries and expected provision IDs. Actual Top-K, LLM output and citations are empty because running them against an invalid corpus would produce an unsupported result.\n\n## Reproduction\n\n```powershell\npython scripts/validate_data.py --production\npython scripts/run_evaluation_audit.py\npython eval/benchmark_retrieval.py\npython eval/run_legal.py\npython -m pytest -q\n```\n\nSee `results/run_manifest.json`, `results/retrieval/`, `results/performance/`, `results/case_studies/`, and `results/pipeline_diagram.md`.\n"""
    (result_root / "evaluation_report.md").write_text(report, encoding="utf-8")
    (result_root / "README.md").write_text(
        "# Evaluation results\n\nRun `python scripts/run_evaluation_audit.py`. Current legal benchmark results are blocked until the production corpus and page provenance gates pass. Generated files are versioned by `run_id`; no metric placeholder is presented as measured.\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "status": manifest["status"],
                "legal_queries": len(legal_queries),
                "corpus_gate": corpus_status,
                "index_gate": index_status,
                "dense_available": dense_available,
                "lightrag_available": lightrag_available,
                "output": "results/",
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
