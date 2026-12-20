"""Generate machine-readable and human-readable data quality reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import contains_mojibake, validate_active_index


def rows(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def audit_file(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path.relative_to(ROOT)), "exists": False, "count": 0}
    total = empty = whitespace = 0
    lengths: list[int] = []
    duplicate_ids: Counter[str] = Counter()
    raw_hashes: Counter[str] = Counter()
    conflicts: defaultdict[tuple, set[str]] = defaultdict(set)
    missing_page = missing_source = missing_source_url = mojibake = 0
    for row in rows(path):
        total += 1
        chunk_id = str(row.get("chunk_id", ""))
        duplicate_ids[chunk_id] += 1
        raw = row.get("raw_text", "")
        if not isinstance(raw, str) or not raw.strip():
            empty += 1
        if isinstance(raw, str):
            if not raw.strip():
                whitespace += 1
            lengths.append(len(raw))
            raw_hashes[hashlib.sha256(raw.encode("utf-8")).hexdigest()] += 1
            if contains_mojibake(raw):
                mojibake += 1
        if not row.get("source_page"):
            missing_page += 1
        if not row.get("source_url"):
            missing_source_url += 1
        if not row.get("source_url") and not row.get("source_pdf"):
            missing_source += 1
        key = (row.get("document_id"), row.get("snapshot_id"), row.get("article_number"), row.get("locator"))
        conflicts[key].add(hashlib.sha256(str(raw).encode("utf-8")).hexdigest())
    duplicate_groups = {key: count for key, count in duplicate_ids.items() if count > 1}
    conflicting_groups = {
        "|".join(str(part) for part in key): len(values)
        for key, values in conflicts.items()
        if len(values) > 1 and key[0]
    }
    bins = Counter(
        "0"
        if length == 0
        else "1-40"
        if length <= 40
        else "41-240"
        if length <= 240
        else "241-1000"
        if length <= 1000
        else ">1000"
        for length in lengths
    )
    return {
        "path": str(path.relative_to(ROOT)),
        "exists": True,
        "count": total,
        "empty_chunks": empty,
        "whitespace_only": whitespace,
        "length_bins": dict(bins),
        "duplicate_id_groups": len(duplicate_groups),
        "duplicate_id_examples": dict(list(duplicate_groups.items())[:10]),
        "conflicting_structural_groups": len(conflicting_groups),
        "conflict_examples": dict(list(conflicting_groups.items())[:10]),
        "missing_page": missing_page,
        "missing_source_reference": missing_source,
        "missing_source_url": missing_source_url,
        "mojibake_records": mojibake,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
    }


def markdown_report(payload: dict) -> str:
    s = payload["summary"]
    lines = [
        "# ReguLens VN data quality report",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in s.items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Candidate artifacts", ""]
    for item in payload["candidate_artifacts"]:
        lines += [
            f"### `{item['path']}`",
            "",
            f"- Records: {item['count']}",
            f"- Duplicate ID groups: {item['duplicate_id_groups']}",
            f"- Conflicting structural groups: {item['conflicting_structural_groups']}",
            f"- Empty/whitespace: {item['empty_chunks']}/{item['whitespace_only']}",
            f"- Missing page: {item['missing_page']}",
            f"- Mojibake records: {item['mojibake_records']}",
            "",
        ]
    lines += [
        "## Readiness",
        "",
        f"- Active index: `{payload['retrieval']['active_index_status']}`",
        f"- Dense: `{payload['retrieval']['dense_status']}`",
        f"- Candidate leakage in corpus: `{payload['retrieval']['candidate_leakage']}`",
        f"- Quarantine leakage in corpus: `{payload['retrieval']['quarantine_leakage']}`",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-output", type=Path, default=ROOT / "data/reports/data_quality_report.json")
    parser.add_argument("--markdown-output", type=Path, default=ROOT / "docs/reports/DATA_RECOVERY_REPORT.md")
    args = parser.parse_args()
    candidate_paths = [
        ROOT / "data/legal_corpus.jsonl",
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
        ROOT / "data/review/quarantined_legal_records.jsonl",
    ]
    audited = [audit_file(path) for path in candidate_paths]
    candidate_artifacts = audited[1:3]
    candidate_count = sum(item["count"] for item in candidate_artifacts)
    corpus = audited[0]
    try:
        active = validate_active_index(ROOT)
        active_status = f"active:{active['manifest']['snapshot_id']}"
        dense_status = active["manifest"].get("dense_status")
    except Exception as exc:
        active_status = f"disabled_or_invalid:{type(exc).__name__}"
        dense_status = "unavailable"
    corpus_rows = list(rows(ROOT / "data/legal_corpus.jsonl"))
    candidate_leakage = sum(
        1
        for row in corpus_rows
        if str(row.get("snapshot_id", "")).startswith("candidate")
        or str(row.get("source_type", "")).endswith("pending_review")
    )
    quarantine_ids = {row.get("chunk_id") for row in rows(ROOT / "data/review/quarantined_legal_records.jsonl")}
    quarantine_leakage = sum(1 for row in corpus_rows if row.get("chunk_id") in quarantine_ids)
    source_inventory = ROOT / "data/manifests/source_inventory.json"
    ocr_inventory = ROOT / "data/manifests/ocr_inventory.json"
    source = (
        json.loads(source_inventory.read_text(encoding="utf-8"))
        if source_inventory.exists()
        else {"file_count": 0, "pdf_count": 0, "items": []}
    )
    ocr = (
        json.loads(ocr_inventory.read_text(encoding="utf-8"))
        if ocr_inventory.exists()
        else {"artifact_count": 0, "items": []}
    )
    disk = shutil.disk_usage(ROOT)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_coverage": {
            "source_artifacts": source.get("file_count", 0),
            "source_pdfs": source.get("pdf_count", 0),
            "verified_hashes": sum(1 for item in source.get("items", []) if item.get("sha256")),
            "unreadable": sum(1 for item in source.get("items", []) if not item.get("readable")),
        },
        "extraction_quality": {
            "ocr_drafts": ocr.get("artifact_count", 0),
            "mapped_ocr_pdfs": sum(1 for item in ocr.get("items", []) if item.get("source_pdf")),
            "fallback_structure": sum(
                1 for item in ocr.get("items", []) if item.get("structure_status") == "PAGE_FALLBACK_NO_ARTICLE_MARKERS"
            ),
        },
        "candidate_artifacts": candidate_artifacts,
        "corpus": corpus,
        "retrieval": {
            "active_index_status": active_status,
            "dense_status": dense_status,
            "candidate_leakage": candidate_leakage,
            "quarantine_leakage": quarantine_leakage,
            "production_chunks": 0 if active_status.startswith("disabled") else active.get("chunk_count", 0),
        },
        "disk": {"root": str(ROOT), "free_bytes": disk.free, "total_bytes": disk.total},
        "summary": {
            "source_pdfs": source.get("pdf_count", 0),
            "ocr_drafts": ocr.get("artifact_count", 0),
            "candidate_records": candidate_count,
            "approved_field_records": corpus.get("count", 0) - corpus.get("duplicate_id_groups", 0),
            "quarantined_records": audited[3].get("count", 0),
            "duplicate_groups_candidates": sum(item["duplicate_id_groups"] for item in candidate_artifacts),
            "missing_page_candidate_records": sum(item["missing_page"] for item in candidate_artifacts),
            "missing_source_url_candidate_records": sum(
                item.get("missing_source_url", 0) for item in candidate_artifacts
            ),
            "production_chunks": 0 if active_status.startswith("disabled") else active.get("chunk_count", 0),
            "active_index": active_status,
            "dense": dense_status,
            "disk_free_gb": round(disk.free / (1024**3), 2),
        },
    }
    json_output = args.json_output if args.json_output.is_absolute() else ROOT / args.json_output
    md_output = args.markdown_output if args.markdown_output.is_absolute() else ROOT / args.markdown_output
    json_output.parent.mkdir(parents=True, exist_ok=True)
    md_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_output.write_text(markdown_report(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
