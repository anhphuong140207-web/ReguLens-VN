"""Extract text from an official PDF without silently accepting bad OCR.

The script is intentionally conservative: if the PDF is image-only or the
extracted text is too short, it exits with a clear instruction to provide OCR
text. It never creates legal corpus chunks by itself.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pypdf import PdfReader


def extract(pdf_path: Path) -> tuple[str, int]:
    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page), len(reader.pages)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    text, page_count = extract(args.pdf)
    print(f"pages={page_count} extracted_chars={len(text)}")
    if len(text) < max(1000, page_count * 30):
        print("STATUS: OCR_REQUIRED")
        print("The PDF appears image-only or extraction is incomplete.")
        print("Provide UTF-8 OCR/text output, then review it against the official PDF.")
        return 2

    output = args.output or args.pdf.with_suffix(".txt")
    output.write_text(text + "\n", encoding="utf-8")
    print(f"STATUS: TEXT_EXTRACTED output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
