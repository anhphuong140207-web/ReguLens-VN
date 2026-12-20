"""Analyze structural conflicts and duplicate extraction lineage without merging records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import read_jsonl

PAGE_MARKER = re.compile(r"=+\s*PAGE\s+\d+\s*=+", re.I)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", PAGE_MARKER.sub(" ", unicodedata.normalize("NFC", text or ""))).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/reports/structural_conflicts_report.json")
    parser.add_argument("--queue", type=Path, default=ROOT / "data/review/structural_conflict_queue.jsonl")
    args = parser.parse_args()
    paths = [ROOT / "data/review/legal_clause_candidates.jsonl", ROOT / "data/review/legal_clause_candidates_32.jsonl"]
    rows = []
    for path in paths:
        for row in read_jsonl(path):
            row = dict(row)
            row["_source"] = str(path.relative_to(ROOT))
            rows.append(row)
    id_groups: defaultdict[str, list[dict]] = defaultdict(list)
    passage_groups: defaultdict[tuple, list[dict]] = defaultdict(list)
    structure_groups: defaultdict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        rid = str(row.get("chunk_id", ""))
        text_hash = hashlib.sha256(normalize(str(row.get("raw_text", ""))).encode("utf-8")).hexdigest()
        row["_normalized_text_hash"] = text_hash
        id_groups[rid].append(row)
        passage_groups[(row.get("document_id"), row.get("source_pdf"), text_hash)].append(row)
        structure_groups[(row.get("document_id"), row.get("snapshot_id"), row.get("locator"))].append(row)
    duplicate_ids = {k: v for k, v in id_groups.items() if k and len(v) > 1}
    duplicate_passages = {"|".join(str(x) for x in k): v for k, v in passage_groups.items() if len(v) > 1}
    conflicts = {}
    queue = []
    classifications = Counter()
    for key, group in structure_groups.items():
        hashes = {item["_normalized_text_hash"] for item in group}
        if len(hashes) <= 1:
            continue
        has_page_marker = any(PAGE_MARKER.search(str(item.get("raw_text", ""))) for item in group)
        classification = (
            "PAGE_OVERLAP_OR_OCR_VARIATION" if has_page_marker else "STRUCTURAL_OR_TEXT_CONFLICT_REVIEW_REQUIRED"
        )
        classifications[classification] += 1
        key_text = "|".join(str(x) for x in key)
        examples = [
            {
                "chunk_id": item.get("chunk_id"),
                "source": item.get("_source"),
                "text_hash": item["_normalized_text_hash"],
                "raw_preview": str(item.get("raw_text", ""))[:180],
            }
            for item in group[:5]
        ]
        conflicts[key_text] = {
            "group_key": list(key),
            "record_count": len(group),
            "distinct_text_hashes": len(hashes),
            "classification": classification,
            "examples": examples,
        }
        queue.append(
            {
                "task_type": "structural_conflict_review",
                "status": "REVIEW_REQUIRED",
                "group_key": list(key),
                "classification": classification,
                "records": [item.get("chunk_id") for item in group],
                "reason": "different normalized text under same document/snapshot/locator; no automatic merge",
            }
        )
    output = args.output if args.output.is_absolute() else ROOT / args.output
    queue_path = args.queue if args.queue.is_absolute() else ROOT / args.queue
    output.parent.mkdir(parents=True, exist_ok=True)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "report_type": "structural_conflicts",
        "candidate_files": [str(p.relative_to(ROOT)) for p in paths],
        "candidate_records": len(rows),
        "unique_record_ids": len({r.get("chunk_id") for r in rows}),
        "duplicate_id_groups": len(duplicate_ids),
        "duplicate_extraction_groups": len(duplicate_passages),
        "structural_conflict_groups": len(conflicts),
        "classification_counts": dict(classifications),
        "resolved_groups": 0,
        "review_required_groups": len(conflicts),
        "policy": "Distinct legal versions and unresolved OCR outputs are preserved; no automatic merge or deletion.",
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    queue_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in queue), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
