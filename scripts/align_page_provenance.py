"""Align legal records to page-aware source text without auto-approving them."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import read_jsonl, sha256_file

PAGE_MARKER = re.compile(r"=+\s*PAGE\s+\d+\s*=+", re.I)
PAGE_LINE = re.compile(r"(?:^|\n)\s*[;,._\-]*\s*\d{1,4}\s*(?:\n|$)")


def norm(value: str) -> str:
    value = PAGE_MARKER.sub(" ", value or "")
    value = PAGE_LINE.sub(" ", value)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()


def compact(value: str) -> str:
    return re.sub(r"\s+", "", norm(value)).casefold()


def load_pages(path: Path) -> dict[str, list[dict]]:
    pages: dict[str, list[dict]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row["_compact_page_text"] = compact(row.get("page_text", ""))
            pages[row["source_pdf"]].append(row)
    return pages


def align(record: dict, source_pages: list[dict]) -> dict:
    target = compact(str(record.get("raw_text", "")))
    if not target:
        return {"alignment_status": "PAGE_NOT_FOUND", "match_method": "empty_text"}
    usable = [
        (p, p.get("_compact_page_text") or compact(p.get("page_text", "")))
        for p in source_pages
        if p.get("_compact_page_text") or compact(p.get("page_text", ""))
    ]
    if not usable:
        return {"alignment_status": "PAGE_NOT_FOUND", "match_method": "source_page_text_unavailable"}
    exact = [p for p, text in usable if target in text]
    if exact:
        p = exact[0]
        verified = p.get("extraction_method") == "pdf_text_layer"
        return {
            "alignment_status": "PAGE_VERIFIED" if verified else "PAGE_PROPOSED",
            "mapping_status": "EXACT_MATCH" if verified else "NORMALIZED_EXACT_MATCH",
            "match_method": "normalized_compact_substring",
            "source_page_start": p["pdf_page_index"] + 1,
            "source_page_end": p["pdf_page_index"] + 1,
            "pdf_page_index": p["pdf_page_index"],
            "match_score": 1.0,
            "page_text_sha256": p["page_text_sha256"],
            "source_text_basis": p["extraction_method"],
        }
    prefix = target[: min(40, len(target))]
    suffix = target[-min(40, len(target)) :]
    starts = [p for p, text in usable if prefix in text]
    ends = [p for p, text in usable if suffix in text]
    ranges = []
    for start in starts:
        for end in ends:
            if start["pdf_page_index"] <= end["pdf_page_index"] <= start["pdf_page_index"] + 5:
                combined = "".join(
                    text
                    for p, text in usable
                    if start["pdf_page_index"] <= p["pdf_page_index"] <= end["pdf_page_index"]
                )
                if target[: min(len(target), 400)] in combined or (prefix in combined and suffix in combined):
                    ranges.append((start, end))
    if len(ranges) == 1:
        start, end = ranges[0]
        verified = (
            start.get("extraction_method") == "pdf_text_layer" and end.get("extraction_method") == "pdf_text_layer"
        )
        return {
            "alignment_status": "PAGE_VERIFIED" if verified else "PAGE_PROPOSED",
            "mapping_status": "SOURCE_VERIFIED_ALIGNMENT" if verified else "FUZZY_MATCH_REVIEW_REQUIRED",
            "match_method": "prefix_suffix_page_range",
            "source_page_start": start["pdf_page_index"] + 1,
            "source_page_end": end["pdf_page_index"] + 1,
            "pdf_page_index": start["pdf_page_index"],
            "match_score": 0.8,
            "source_text_basis": start.get("extraction_method"),
        }
    if len(ranges) > 1:
        return {
            "alignment_status": "PAGE_AMBIGUOUS",
            "mapping_status": "MULTIPLE_PAGE_MATCHES",
            "match_method": "prefix_suffix_page_range",
            "candidate_page_ranges": [[a["pdf_page_index"] + 1, b["pdf_page_index"] + 1] for a, b in ranges],
        }
    return {
        "alignment_status": "PAGE_NOT_FOUND",
        "mapping_status": "SOURCE_TEXT_MISMATCH",
        "match_method": "no_trustworthy_match",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-store", type=Path, default=ROOT / "data/manifests/page_text_store.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/reports/page_alignment_report.json")
    parser.add_argument("--mapping-output", type=Path, default=ROOT / "data/reports/page_alignment_candidates.jsonl")
    parser.add_argument("--queue-output", type=Path, default=ROOT / "data/review/source_verification_queue.jsonl")
    args = parser.parse_args()
    page_store = args.page_store if args.page_store.is_absolute() else ROOT / args.page_store
    pages = load_pages(page_store)
    sources = [
        ROOT / "data/legal_corpus.jsonl",
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
    ]
    counts = defaultdict(int)
    all_mappings: list[dict] = []
    queue: list[dict] = []
    canonical: list[dict] = []
    source_hashes: dict[str, str | None] = {}
    for source in sources:
        for record in read_jsonl(source):
            source_pdf = str(record.get("source_pdf", "")).replace("/", "\\")
            result = align(record, pages.get(source_pdf, []))
            if source_pdf not in source_hashes:
                source_hashes[source_pdf] = (
                    sha256_file(ROOT / source_pdf) if source_pdf and (ROOT / source_pdf).exists() else None
                )
            item = {
                "record_id": record.get("chunk_id"),
                "document_id": record.get("document_id"),
                "source_pdf": source_pdf,
                "source_pdf_sha256": source_hashes[source_pdf],
                "original_content_hash": record.get("text_hash"),
                "record_source": str(source.relative_to(ROOT)),
                **result,
            }
            all_mappings.append(item)
            counts[result.get("alignment_status", "UNKNOWN")] += 1
            if source == ROOT / "data/legal_corpus.jsonl":
                canonical.append(item)
            if result.get("alignment_status") != "PAGE_VERIFIED":
                queue.append(
                    {
                        "record_id": item["record_id"],
                        "document_id": item["document_id"],
                        "source_pdf": source_pdf,
                        "task_type": "source_page_verification",
                        "status": result.get("alignment_status"),
                        "reason": result.get("mapping_status", result.get("match_method")),
                        "candidate_mapping": result,
                    }
                )
    output = args.output if args.output.is_absolute() else ROOT / args.output
    mapping_output = args.mapping_output if args.mapping_output.is_absolute() else ROOT / args.mapping_output
    queue_output = args.queue_output if args.queue_output.is_absolute() else ROOT / args.queue_output
    output.parent.mkdir(parents=True, exist_ok=True)
    mapping_output.parent.mkdir(parents=True, exist_ok=True)
    queue_output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "report_type": "page_alignment",
                "page_index_base": 0,
                "source_page_base": 1,
                "policy": "Only PAGE_VERIFIED mappings may satisfy production provenance; PAGE_PROPOSED and PAGE_AMBIGUOUS require review.",
                "counts": dict(sorted(counts.items())),
                "canonical": canonical,
                "candidate_total": len(all_mappings) - len(canonical),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    mapping_output.write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in all_mappings),
        encoding="utf-8",
    )
    queue_output.write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in queue), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "total": len(all_mappings),
                "counts": dict(sorted(counts.items())),
                "queue": len(queue),
                "output": str(output.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
