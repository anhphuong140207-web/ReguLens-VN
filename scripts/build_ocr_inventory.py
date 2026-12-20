"""Inventory extracted_32 OCR artifacts and their candidate lineage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import sha256_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/ocr_inventory.json")
    args = parser.parse_args()
    source_dir = ROOT / "data/survey/sources"
    ocr_dir = ROOT / "data/survey/extracted_32"
    candidate_manifest = ROOT / "data/review/legal_clause_candidates_32_manifest.json"
    candidate_by_file = {}
    if candidate_manifest.exists():
        for item in json.loads(candidate_manifest.read_text(encoding="utf-8")).get("files", []):
            candidate_by_file[str(item.get("file", "")).removesuffix("_OCR_DRAFT.txt").removesuffix(".txt")] = item
    items = []
    for txt in sorted(ocr_dir.glob("*_OCR_DRAFT.txt")):
        stem = txt.stem.removesuffix("_OCR_DRAFT")
        pdf = source_dir / f"{stem}.pdf"
        text = txt.read_text(encoding="utf-8", errors="strict")
        candidate = candidate_by_file.get(stem, {})
        items.append(
            {
                "ocr_path": str(txt.relative_to(ROOT)),
                "ocr_sha256": sha256_file(txt),
                "source_pdf": str(pdf.relative_to(ROOT)) if pdf.exists() else None,
                "source_pdf_sha256": sha256_file(pdf) if pdf.exists() else None,
                "encoding_status": "utf8_valid",
                "characters": len(text),
                "nonempty_lines": sum(1 for line in text.splitlines() if line.strip()),
                "candidate_file": "data/review/legal_clause_candidates_32.jsonl" if candidate else None,
                "candidate_count": candidate.get("chunks", 0),
                "structure_status": "PAGE_FALLBACK_NO_ARTICLE_MARKERS"
                if candidate.get("status") == "PAGE_FALLBACK_NO_ARTICLE_MARKERS"
                else ("STRUCTURED_CANDIDATE" if candidate else "OCR_PRESENT_NOT_STRUCTURED"),
                "ocr_engine": "unknown",
                "ocr_model": "unknown",
                "extraction_date": "unknown",
                "provenance_status": "source_pdf_hash_verified" if pdf.exists() else "source_pdf_missing",
            }
        )
    payload = {
        "inventory_version": "1.0",
        "artifact_dir": str(ocr_dir.relative_to(ROOT)),
        "artifact_count": len(items),
        "items": items,
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "artifact_count": len(items),
                "mapped_pdf_count": sum(1 for item in items if item["source_pdf"]),
                "output": str(output.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
