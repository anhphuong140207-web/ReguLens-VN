"""Report fail-closed readiness classifications for the current repository."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import read_jsonl, require_eligible_corpus, validate_active_index


def check_manifest() -> tuple[str, str]:
    path = ROOT / "data/survey/extracted/extraction_manifest.json"
    queue = ROOT / "data/survey/ocr_queue_manifest.json"
    if not path.exists() or not queue.exists():
        return "FAIL", "required extraction/queue manifests missing"
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries", [])
    sources = list((ROOT / "data/survey/sources").glob("*.pdf"))
    if len(entries) != len(sources):
        return "FAIL", f"manifest entries={len(entries)} source_pdfs={len(sources)}"
    if any(not item.get("file") or not item.get("status") for item in entries):
        return "FAIL", "manifest contains incomplete mappings"
    missing = []
    for item in entries:
        for artifact in item.get("candidate_artifacts", []):
            if not (ROOT / artifact).exists():
                missing.append(artifact)
    if missing:
        return "FAIL", f"manifest references missing artifacts: {missing[:3]}"
    queue_payload = json.loads(queue.read_text(encoding="utf-8"))
    queue_entries = queue_payload.get("entries", [])
    review_entries = queue_payload.get("review_entries", [])
    expected_review = sum(1 for item in entries if item.get("candidate_artifacts"))
    if len(review_entries) != expected_review:
        return "FAIL", f"review queue entries={len(review_entries)} expected={expected_review}"
    return (
        "PASS",
        f"{len(entries)} source PDFs mapped; OCR tasks={len(queue_entries)}; review tasks={len(review_entries)}; artifact references resolve",
    )


def main() -> int:
    statuses: dict[str, dict[str, str]] = {}
    manifest_status, manifest_detail = check_manifest()
    statuses["DATA_PIPELINE_READY"] = {"status": manifest_status, "detail": manifest_detail}
    try:
        records, audit = require_eligible_corpus(ROOT / "data/legal_corpus.jsonl", ROOT)
        retrieval_rows = sum(1 for record in records if record.get("evidence_role") != "provenance_only")
        statuses["DATA_INTEGRITY_READY"] = {
            "status": "PASS",
            "detail": f"{len(records)} canonical rows; {retrieval_rows} retrieval-eligible rows; candidates={audit.candidates}; duplicates={audit.duplicate_ids}",
        }
    except Exception as exc:
        statuses["DATA_INTEGRITY_READY"] = {"status": "FAIL", "detail": str(exc)}
    try:
        index = validate_active_index(ROOT)
        dense = index["manifest"].get("dense_status")
        statuses["RETRIEVAL_READY"] = {
            "status": "PASS",
            "detail": f"BM25 active; chunks={index['chunk_count']}; dense={dense}",
        }
    except Exception as exc:
        statuses["RETRIEVAL_READY"] = {"status": "FAIL", "detail": str(exc)}
    page_report_path = ROOT / "data/reports/page_alignment_report.json"
    if page_report_path.exists():
        page_report = json.loads(page_report_path.read_text(encoding="utf-8"))
        page_counts = page_report.get("counts", {})
        canonical_page = [item.get("alignment_status") for item in page_report.get("canonical", [])]
        statuses["PAGE_PROVENANCE_READY"] = {
            "status": "PASS"
            if canonical_page and all(item == "PAGE_VERIFIED" for item in canonical_page)
            else "BLOCKED",
            "detail": f"canonical verified={canonical_page.count('PAGE_VERIFIED')}/{len(canonical_page)}; all mappings verified={page_counts.get('PAGE_VERIFIED', 0)}; proposed={page_counts.get('PAGE_PROPOSED', 0)}; ambiguous={page_counts.get('PAGE_AMBIGUOUS', 0)}; not_found={page_counts.get('PAGE_NOT_FOUND', 0)}",
        }
    else:
        statuses["PAGE_PROVENANCE_READY"] = {"status": "NOT_RUN", "detail": "page alignment report missing"}
    quality_path = ROOT / "data/reports/text_quality_report.json"
    if quality_path.exists():
        quality = json.loads(quality_path.read_text(encoding="utf-8"))
        statuses["TEXT_QUALITY_READY"] = {
            "status": "PASS" if not quality.get("review_required_corrections") else "BLOCKED",
            "detail": f"audited={quality.get('records', 0)}; review-required={quality.get('review_required_corrections', 0)}; confirmed corrections={quality.get('confirmed_corrections', 0)}; source-verified corrections={quality.get('source_verified_corrections', 0)}",
        }
    else:
        statuses["TEXT_QUALITY_READY"] = {"status": "NOT_RUN", "detail": "text quality report missing"}
    candidate_files = [
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
    ]
    candidate_count = sum(
        sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        for path in candidate_files
        if path.exists()
    )
    recovered = ROOT / "data/review/recovered_candidates_2026-12-06.jsonl"
    recovered_count = (
        sum(1 for line in recovered.read_text(encoding="utf-8").splitlines() if line.strip())
        if recovered.exists()
        else 0
    )
    technically_prepared = 0
    fully_review_ready = 0
    for path in candidate_files:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            if (
                row.get("raw_text", "").strip()
                and row.get("locator")
                and row.get("source_pdf")
                and (ROOT / str(row["source_pdf"])).exists()
            ):
                technically_prepared += 1
                if row.get("source_url") and row.get("source_page") and row.get("source_pdf_sha256"):
                    fully_review_ready += 1
    statuses["CANDIDATE_DATASET_READY"] = {
        "status": "PASS",
        "detail": f"candidate records={candidate_count}; technically prepared={technically_prepared}; fully review-ready={fully_review_ready}; unresolved provenance is not classified as fully review-ready; no approval performed",
    }
    statuses["LEGAL_REVIEW_READY"] = {
        "status": "BLOCKED" if candidate_count else "PASS",
        "detail": f"structured candidates={candidate_count}; recovered migration copy={recovered_count}; legal scope review remains required",
    }
    statuses["PRODUCTION_READY"] = {
        "status": "NOT_READY",
        "detail": "Human legal review and coverage are insufficient for production scope; dense retrieval is disabled.",
    }
    print(json.dumps(statuses, ensure_ascii=False, indent=2))
    return 0 if all(item["status"] in {"PASS", "BLOCKED", "NOT_READY"} for item in statuses.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
