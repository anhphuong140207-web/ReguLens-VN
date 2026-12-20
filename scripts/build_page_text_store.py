"""Build a deterministic page-aware text cache without changing source PDFs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import sha256_file, sha256_text

PAGE_MARKER = re.compile(r"^\s*=+\s*PAGE\s+(\d+)\s*=+\s*$", re.I | re.M)


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFC", value or "")
    return re.sub(r"\s+", " ", value).strip()


def split_ocr(text: str) -> dict[int, str]:
    matches = list(PAGE_MARKER.finditer(text))
    if not matches:
        return {}
    pages: dict[int, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[int(match.group(1))] = text[match.end() : end].strip()
    return pages


def pdf_pages(path: Path) -> list[str]:
    try:
        from pypdf import PdfReader

        return [(page.extract_text() or "") for page in PdfReader(str(path)).pages]
    except Exception:
        return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/page_text_store.jsonl")
    parser.add_argument("--metadata-output", type=Path, default=ROOT / "data/manifests/page_text_store_manifest.json")
    args = parser.parse_args()

    paths: set[Path] = set((ROOT / "data/survey/sources").glob("*.pdf"))
    corpus = ROOT / "data/legal_corpus.jsonl"
    if corpus.exists():
        for line in corpus.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                raw = record.get("source_pdf")
                if raw and (ROOT / raw).exists():
                    paths.add(ROOT / raw)
    records: list[dict] = []
    documents: list[dict] = []
    for pdf in sorted(paths):
        pdf_hash = sha256_file(pdf)
        extracted = pdf_pages(pdf)
        ocr_candidates = [
            ROOT / "data/survey/extracted_32" / f"{pdf.stem}_OCR_DRAFT.txt",
            ROOT / "data/survey/extracted" / f"{pdf.stem}_OCR_DRAFT.txt",
            ROOT / "data/survey/extracted" / f"{pdf.stem}.txt",
        ]
        ocr_path = next((p for p in ocr_candidates if p.exists()), None)
        ocr_pages = split_ocr(ocr_path.read_text(encoding="utf-8")) if ocr_path else {}
        page_count = max(len(extracted), max(ocr_pages, default=0))
        methods = {"pdf_text_layer": sum(bool(x.strip()) for x in extracted), "ocr_existing": len(ocr_pages)}
        for index in range(page_count):
            page_index = index
            pdf_text = extracted[index] if index < len(extracted) else ""
            ocr_text = ocr_pages.get(index + 1, "")
            if ocr_text:
                text = ocr_text
                method = "ocr_existing_page_marker"
                text_quality = "OCR_DRAFT_NOT_SOURCE_VERIFIED"
            else:
                text = pdf_text
                method = "pdf_text_layer" if pdf_text.strip() else "NO_TEXT_LAYER"
                text_quality = "TEXT_LAYER_AVAILABLE" if pdf_text.strip() else "PAGE_TEXT_UNAVAILABLE"
            records.append(
                {
                    "source_pdf": str(pdf.relative_to(ROOT)),
                    "source_pdf_sha256": pdf_hash,
                    "pdf_page_index": page_index,
                    "printed_page_label": None,
                    "page_text": text,
                    "page_text_sha256": sha256_text(text),
                    "normalized_page_text_sha256": sha256_text(normalize(text)),
                    "extraction_method": method,
                    "text_layer_available": bool(pdf_text.strip()),
                    "ocr_status": "PRESENT_DRAFT"
                    if ocr_text
                    else ("NOT_REQUIRED" if pdf_text.strip() else "REQUIRED_OR_UNAVAILABLE"),
                    "structural_markers": {
                        "article": bool(re.search(r"\bĐiều\s+\d+", text)),
                        "appendix": bool(re.search(r"Phụ lục|BẢNG|BIỂU", text, re.I)),
                    },
                    "text_quality_status": text_quality,
                }
            )
        documents.append(
            {
                "source_pdf": str(pdf.relative_to(ROOT)),
                "source_pdf_sha256": pdf_hash,
                "page_count": page_count,
                "pdf_text_pages": methods["pdf_text_layer"],
                "ocr_pages": methods["ocr_existing"],
                "cache_key": hashlib.sha256(f"{pdf_hash}|pypdf|ocr-existing-markers|1".encode()).hexdigest(),
            }
        )
    output = args.output if args.output.is_absolute() else ROOT / args.output
    metadata_output = args.metadata_output if args.metadata_output.is_absolute() else ROOT / args.metadata_output
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records), encoding="utf-8"
    )
    metadata_output.write_text(
        json.dumps(
            {
                "version": "1.0",
                "page_index_base": 0,
                "printed_page_label_policy": "unknown unless extracted from source",
                "documents": documents,
                "page_count": len(records),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "documents": len(documents),
                "pages": len(records),
                "pdf_text_pages": sum(d["pdf_text_pages"] for d in documents),
                "ocr_pages": sum(d["ocr_pages"] for d in documents),
                "output": str(output.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
