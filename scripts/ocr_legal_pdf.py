"""Convert scanned legal PDFs/images to page-preserving Markdown with Docling.

Docling owns OCR, layout analysis, reading order, and table structure
extraction.  The output deliberately keeps the historical PAGE markers so the
existing OCR-draft chunk builder and RAG ingestion code remain compatible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _converter(threads: int):
    try:
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import EasyOcrOptions, OcrMode, PdfPipelineOptions
        from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
    except ImportError as exc:
        raise RuntimeError(
            "Docling is not installed. Run: "
            r".\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt"
        ) from exc

    options = PdfPipelineOptions()
    options.do_ocr = True
    options.ocr_options = EasyOcrOptions(
        mode=OcrMode.LAYOUT_REGIONS,
        lang=["vi"],
        scale=2.0,
        use_gpu=False,
        confidence_threshold=0.2,
        model_storage_directory="D:/RAG/.tmp/easyocr-models",
        recog_network="standard",
    )
    options.do_table_structure = True
    options.table_structure_options.do_cell_matching = True
    options.use_reading_order_separators = True
    options.accelerator_options = AcceleratorOptions(
        num_threads=max(1, threads),
        device=AcceleratorDevice.CPU,
    )
    format_options = {
        InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
    }
    return DocumentConverter(format_options=format_options)


def _page_numbers(document) -> list[int]:
    pages = getattr(document, "pages", {})
    if isinstance(pages, dict) and pages:
        return sorted(int(page_no) for page_no in pages)
    return []


def _markdown_by_page(document) -> str:
    page_numbers = _page_numbers(document)
    if not page_numbers:
        markdown = document.export_to_markdown().strip()
        return f"===== PAGE 1 =====\n{markdown}\n"

    chunks: list[str] = []
    for page_no in page_numbers:
        markdown = document.export_to_markdown(
            page_no=page_no,
            page_break_placeholder=None,
            escape_html=False,
            compact_tables=False,
        ).strip()
        chunks.append(f"===== PAGE {page_no} =====\n{markdown}")
    return "\n\n".join(chunks) + "\n"


def convert(input_path: Path, output_path: Path, threads: int = 4) -> int:
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if threads <= 0:
        raise ValueError("--threads must be greater than zero")

    converter = _converter(threads)
    try:
        result = converter.convert(str(input_path))
    except Exception as exc:
        raise RuntimeError(f"Docling conversion failed for {input_path}: {exc}") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_markdown_by_page(result.document), encoding="utf-8", newline="\n")
    return len(_page_numbers(result.document)) or 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="PDF or image input")
    parser.add_argument("output", type=Path, help="UTF-8 Markdown/text output")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    try:
        pages = convert(args.input, args.output, args.threads)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"pages={pages}")
    print(f"wrote={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
