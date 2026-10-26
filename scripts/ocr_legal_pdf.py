"""Create a page-preserving OCR draft from an image-only PDF.

This output is a navigation/transcription draft only. It must be compared with
the official PDF and human-reviewed before it is converted into legal evidence.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()

    import pymupdf
    from rapidocr_onnxruntime import RapidOCR

    document = pymupdf.open(args.pdf)
    ocr = RapidOCR()
    matrix = pymupdf.Matrix(args.dpi / 72, args.dpi / 72)
    pages: list[str] = []
    for index, page in enumerate(document, 1):
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        result, _ = ocr(pixmap.tobytes("png"))
        lines = [item[1] for item in (result or [])]
        pages.append(f"\n===== PAGE {index} =====\n" + "\n".join(lines))
        print(f"page={index}/{len(document)} lines={len(lines)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(pages) + "\n", encoding="utf-8")
    print(f"wrote={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
