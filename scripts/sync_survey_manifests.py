"""Rebuild OCR/extraction manifests from the files currently on disk."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "survey" / "sources"
EXTRACTED_DIR = ROOT / "data" / "survey" / "extracted"
CORPUS_DIR = ROOT / "data" / "survey"


def line_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> int:
    extraction: list[dict] = []
    queue: list[dict] = []
    for pdf in sorted(SOURCE_DIR.glob("*.pdf")):
        log = EXTRACTED_DIR / f"{pdf.stem}.extract.log"
        ocr_text = EXTRACTED_DIR / f"{pdf.stem}_OCR_DRAFT.txt"
        output = CORPUS_DIR / f"ocr_draft_corpus_{pdf.stem}.jsonl"
        log_text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        status = "OCR_REQUIRED" if "STATUS: OCR_REQUIRED" in log_text else "TEXT_EXTRACTED"
        if output.exists():
            status = "ALREADY_PROCESSED"
        elif ocr_text.exists():
            status = "OCR_OUTPUT_PRESENT"
        extraction.append({
            "file": pdf.name,
            "status": status,
            "pages": next((int(part.split("=")[1]) for part in log_text.split() if part.startswith("pages=") and part.split("=")[1].isdigit()), None),
            "extract_log": str(log.relative_to(ROOT)) if log.exists() else None,
            "ocr_text": str(ocr_text.relative_to(ROOT)) if ocr_text.exists() else None,
            "chunk_file": str(output.relative_to(ROOT)) if output.exists() else None,
            "chunks": line_count(output) if output.exists() else 0,
        })
        if output.exists():
            queue.append({"file": pdf.name, "status": "OCR_AND_CHUNKED", "chunks": line_count(output)})

    generated_at = datetime.now(timezone.utc).isoformat()
    (EXTRACTED_DIR / "extraction_manifest.json").write_text(
        json.dumps({"generated_at": generated_at, "entries": extraction}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (CORPUS_DIR / "ocr_queue_manifest.json").write_text(
        json.dumps({"generated_at": generated_at, "entries": queue}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"extraction_entries={len(extraction)} queue_entries={len(queue)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
