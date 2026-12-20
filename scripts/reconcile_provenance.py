"""Read-only provenance reconciliation; never invents official URLs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import read_jsonl, sha256_file


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/reports/provenance_reconciliation.json")
    args = parser.parse_args()
    registry = load_json(ROOT / "data/source_registry.json")
    by_id = {str(item.get("document_id")): item for item in registry.get("sources", [])}
    groups: dict[str, dict] = defaultdict(
        lambda: {"records": 0, "source_urls": set(), "source_pdfs": set(), "document_numbers": set()}
    )
    source_paths = [
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
    ]
    missing_url = 0
    for path in source_paths:
        for record in read_jsonl(path):
            key = str(record.get("document_id") or "unknown")
            item = groups[key]
            item["records"] += 1
            if not record.get("source_url"):
                missing_url += 1
            if record.get("source_pdf"):
                item["source_pdfs"].add(str(record["source_pdf"]))
            if record.get("document_number"):
                item["document_numbers"].add(str(record["document_number"]))
            if record.get("source_url"):
                item["source_urls"].add(str(record["source_url"]))
    entries = []
    for document_id in sorted(groups):
        item = groups[document_id]
        registry_item = by_id.get(document_id)
        pdfs = sorted(item["source_pdfs"])
        pdf_hashes = []
        for raw in pdfs:
            p = ROOT / raw
            if p.exists():
                pdf_hashes.append({"path": raw, "sha256": sha256_file(p)})
        entries.append(
            {
                "document_id": document_id,
                "candidate_records": item["records"],
                "candidate_source_urls": sorted(item["source_urls"]),
                "candidate_source_pdfs": pdfs,
                "source_pdf_hashes": pdf_hashes,
                "registry_match": bool(registry_item),
                "registry_source_url": (registry_item or {}).get("source_page_url") if registry_item else None,
                "registry_url_status": "verified_in_registry"
                if registry_item and registry_item.get("source_page_url")
                else "missing_or_unverified",
                "registry_document_number": (registry_item or {}).get("document_number") if registry_item else None,
                "registry_number_matches_candidate": bool(
                    registry_item
                    and not item["document_numbers"].difference({str(registry_item.get("document_number"))})
                ),
                "provenance_status": "candidate_source_pdf_hashable_registry_url_requires_verification"
                if pdf_hashes
                else "missing_source_pdf",
            }
        )
    payload = {
        "report_type": "provenance_reconciliation",
        "mode": "read_only",
        "policy": "No official URL is inferred from filename; unresolved mappings remain explicit.",
        "candidate_records": sum(item["records"] for item in groups.values()),
        "candidate_records_missing_source_url": missing_url,
        "document_groups": entries,
        "registry_entries": len(by_id),
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "candidate_records": payload["candidate_records"],
                "missing_source_url": missing_url,
                "groups": len(entries),
                "registry_url_matches": sum(
                    1 for item in entries if item["registry_url_status"] == "verified_in_registry"
                ),
                "output": str(output.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
