"""Convert confirmed OCR drafts into page-bounded, unapproved navigation chunks."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path


def build(input_path: Path, output_path: Path, document: dict, max_chars: int = 3500) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    current_page: int | None = None
    page_lines: list[str] = []

    def emit_page(page_number: int | None, lines: list[str]) -> None:
        nonlocal count
        if page_number is None:
            return
        body = unicodedata.normalize("NFC", "\n".join(lines)).strip()
        for part_index in range(0, len(body), max_chars):
            raw_text = body[part_index : part_index + max_chars].strip()
            if not raw_text:
                continue
            suffix = f"P{page_number:03d}-{part_index // max_chars:02d}"
            record = {
                    "chunk_id": f"{document['document_id']}::OCR-{suffix}",
                    "provision_id": f"{document['document_id']}::OCR-{suffix}",
                    "document_id": document["document_id"],
                    "document_number": document["document_number"],
                    "document_title": document["document_title"],
                    "page_number": page_number,
                    "raw_text": raw_text,
                    "embedding_text": f"{document['document_title']}\nTrang {page_number}\n{raw_text}",
                    "source_url": document["source_url"],
                    "source_type": "official_pdf_user_confirmed_ocr_draft",
                    "review_state": "user_confirmed_ocr_draft",
                    "validity_status": document["validity_status"],
                    "evidence_role": "draft_navigation_only",
                    "ocr_source_file": input_path.name,
                    "locator": f"Trang {page_number}, đoạn OCR {part_index // max_chars + 1}",
                }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
        lines.clear()

    with output_path.open("w", encoding="utf-8") as output, input_path.open(encoding="utf-8") as source:
        for line in source:
            match = re.match(r"^===== PAGE (\d+) =====\s*$", line)
            if match:
                emit_page(current_page, page_lines)
                current_page = int(match.group(1))
            else:
                page_lines.append(line.rstrip("\n"))
        emit_page(current_page, page_lines)
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--document-number", required=True)
    parser.add_argument("--document-title", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--validity-status", required=True)
    args = parser.parse_args()
    count = build(
        args.input,
        args.output,
        {
            "document_id": args.document_id,
            "document_number": args.document_number,
            "document_title": args.document_title,
            "source_url": args.source_url,
            "validity_status": args.validity_status,
        },
    )
    print(f"wrote={args.output} chunks={count}")


if __name__ == "__main__":
    main()
