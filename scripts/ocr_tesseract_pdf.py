"""Create a page-preserving OCR draft with the local Tesseract engine."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import pymupdf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tesseract", default=r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()
    doc = pymupdf.open(args.pdf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="regulens-ocr-") as tmp, args.output.open("w", encoding="utf-8") as out:
        for index, page in enumerate(doc, 1):
            image = Path(tmp) / f"page-{index:04d}.png"
            page.get_pixmap(matrix=pymupdf.Matrix(args.dpi / 72, args.dpi / 72), alpha=False).save(str(image))
            result = subprocess.run(
                [args.tesseract, str(image), "stdout", "-l", "eng", "--psm", "6"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            out.write(f"\n===== PAGE {index} =====\n{result.stdout}\n")
            out.flush()
            print(f"page={index}/{len(doc)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
