"""Prepare a deterministic review queue for a source-grounded text benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import read_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--report", type=Path, default=ROOT / "data/reports/text_quality_benchmark.json")
    parser.add_argument("--queue", type=Path, default=ROOT / "data/review/text_quality_benchmark_review_queue.jsonl")
    args = parser.parse_args()
    rows = []
    for path in (
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
    ):
        for row in read_jsonl(path):
            rows.append(
                {
                    "record_id": row.get("chunk_id"),
                    "document_id": row.get("document_id"),
                    "source_pdf": row.get("source_pdf"),
                    "raw_text": row.get("raw_text", ""),
                    "text_hash": row.get("text_hash"),
                    "reference_status": "NEEDS_SOURCE_VERIFICATION",
                    "ground_truth_status": "NOT_AVAILABLE",
                }
            )
    rows.sort(key=lambda row: hashlib.sha256(str(row["record_id"]).encode()).hexdigest())
    sample = rows[: max(0, min(args.size, len(rows)))]
    queue = [
        {
            **row,
            "task_type": "text_quality_reference_verification",
            "review_status": "PENDING_SOURCE_REVIEW",
            "required_evidence": ["source_pdf_hash", "source_page", "source_span", "verified_reference_text"],
        }
        for row in sample
    ]
    report = {
        "benchmark_id": "TEXT-QUALITY-REVIEW-001",
        "status": "BLOCKED_REFERENCE_CONSTRUCTION",
        "sample_size": len(sample),
        "available_verified_references": 0,
        "ground_truth": "not available until source/page verification",
        "metrics": {
            "CER": "NOT_MEASURED",
            "WER": "NOT_MEASURED",
            "detection_precision": "NOT_MEASURED",
            "detection_recall": "NOT_MEASURED",
            "correction_accuracy": "NOT_MEASURED",
            "overcorrection_rate": "NOT_MEASURED",
            "protected_token_preservation": "NOT_MEASURED",
        },
        "policy": "Candidate/OCR output is not benchmark ground truth; no model output is used as reference.",
    }
    report_path = args.report if args.report.is_absolute() else ROOT / args.report
    queue_path = args.queue if args.queue.is_absolute() else ROOT / args.queue
    report_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    queue_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in queue), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
