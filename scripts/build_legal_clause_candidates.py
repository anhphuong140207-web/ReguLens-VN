"""Build article/clause/point candidates from reviewed local text extractions.

This deliberately writes a review queue, not data/legal_corpus.jsonl.  Candidate
records are never legal evidence until a human compares them with the source PDF.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.document_parser import parse_document

INPUT_DIR = ROOT / "data" / "survey" / "extracted"
OUTPUT = ROOT / "data" / "review" / "legal_clause_candidates.jsonl"
MANIFEST = ROOT / "data" / "review" / "legal_clause_candidates_manifest.json"
META_DIR = ROOT / "data" / "legal_documents"

METADATA_BY_FILE = {
    "LUAT41_2024_BHXH": "LUAT_BHXH_2024.json",
    "LUAT50_2024_CONG_DOAN": "LUAT_CONG_DOAN_2024.json",
    "ND12_2022_PHU_LUC_199_200": "ND12_2022.json",
    "ND145_2020_PHU_LUC_1203_1204": "ND145_2020.json",
    "ND145_2020_PHU_LUC_1205_1206": "ND145_2020.json",
    "ND274_2025_PHU_LUC_1515_1516": "ND274_2025.json",
    "ND283_2026_PHU_LUC_448": "ND283_2026.json",
    "VBHN15_2026_TRO_CAP_HUU_TRI": "VBHN15_2026.json",
    "VBHN18_2026_PHU_LUC_131": "BLLD_VBHN_2026.json",
}

CLAUSE_OR_POINT = re.compile(r"(?im)^\s*(?:(Khoản)\s+(\d+)\s*[.:)]|(\d+)\s*[.)]|([a-zđ])\s*[.)])")


def load_metadata(stem: str) -> dict:
    path = META_DIR / METADATA_BY_FILE.get(stem, "")
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "document_id": stem,
        "document_number": stem,
        "document_title": stem.replace("_", " "),
        "document_type": "official_pdf_extraction",
        "source_url": None,
        "source_type": "official_pdf_pending_review",
    }


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def normalize_ocr_markers(text: str) -> str:
    """Restore only structural markers; do not invent legal wording."""
    text = re.sub(r"(?im)^(\s*)D[IÍI]E[UỤU]\s+", r"\1Điều ", text)
    text = re.sub(r"(?im)^(\s*)(?:Pidu|Didu|Ditu|Diéu|Dicu|Dicu|Dieu)\s+", r"\1Điều ", text)
    text = re.sub(r"(?im)^(\s*)KHO[AẢA]N\s+", r"\1Khoản ", text)
    return text


def emit_record(
    records: list[dict],
    meta: dict,
    source_file: str,
    article_no: str,
    kind: str,
    number: str,
    raw: str,
    parent_id: str | None,
    article_key: str | None = None,
) -> None:
    raw = clean_text(raw)
    if len(raw) < 8:
        return
    # Keep each extracted PDF/appendix as a distinct document.  A decree may
    # have several appendix files, so reusing the parent metadata ID would
    # create colliding chunk IDs.
    source_stem = Path(source_file).stem.removesuffix("_OCR_DRAFT")
    document_id = source_stem
    suffix = f"Article-{article_key or article_no}-{kind}-{number}"
    chunk_id = f"{document_id}::{suffix}"
    existing_ids = {row["chunk_id"] for row in records}
    duplicate_index = 2
    while chunk_id in existing_ids:
        chunk_id = f"{document_id}::{suffix}-occ{duplicate_index}"
        duplicate_index += 1
    locator = f"Điều {article_no}"
    if kind == "page":
        locator = f"Trang {number} (chưa nhận diện Điều/Khoản/Điểm)"
    elif kind == "clause":
        locator += f", Khoản {number}"
    elif kind == "point":
        if "::" in number:
            clause_number, point_number = number.split("::", 1)
            locator += f", Khoản {clause_number}, Điểm {point_number}"
        else:
            locator += f", Điểm {number}"
    title = str(meta.get("document_title") or document_id)
    records.append(
        {
            "chunk_id": chunk_id,
            "provision_id": chunk_id,
            "document_id": document_id,
            "document_number": meta.get("document_number") or document_id,
            "document_title": title,
            "document_type": meta.get("document_type") or "official_pdf_extraction",
            "article_number": int(re.match(r"\d+", article_no).group(0)),
            "locator": locator,
            "citation_text": f"{locator} {title}",
            "raw_text": raw,
            "embedding_text": f"{title}\n{locator}\n{raw}",
            "source_url": meta.get("source_url"),
            "source_pdf": f"data/survey/sources/{source_stem}.pdf",
            "source_type": "official_pdf_extraction_pending_review",
            "validity_status": "needs_human_verification",
            "review_state": "needs_human_verification",
            "evidence_role": "candidate_only",
            "snapshot_id": "candidate_from_local_pdf_2026-11-09",
            "parent_ids": [parent_id] if parent_id else [],
            "related_ids": [],
            "text_hash_algorithm": "sha256",
            "text_hash": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            "schema_version": "1.0",
            "review_note": "Compare raw_text with the official PDF before approval.",
        }
    )


def build_file(path: Path) -> tuple[list[dict], dict]:
    source_stem = path.stem.removesuffix("_OCR_DRAFT")
    meta = load_metadata(source_stem)
    text = normalize_ocr_markers(clean_text(path.read_text(encoding="utf-8")))
    parsed = parse_document(text)
    records: list[dict] = []
    if not parsed["articles"]:
        pages = re.split(r"(?m)^===== PAGE (\d+) =====\s*$", text)
        for index in range(1, len(pages), 2):
            page_no, body = pages[index], pages[index + 1]
            emit_record(records, meta, path.name, "0", "page", page_no, body, None, f"Page-{page_no}")
        return records, {"file": path.name, "status": "PAGE_FALLBACK_NO_ARTICLE_MARKERS", "chunks": len(records)}
    article_occurrences: dict[str, int] = {}
    for article in parsed["articles"]:
        article_no = str(article["article_number"])
        article_occurrences[article_no] = article_occurrences.get(article_no, 0) + 1
        article_key = (
            article_no if article_occurrences[article_no] == 1 else f"{article_no}-{article_occurrences[article_no]}"
        )
        body = article["raw_text"]
        markers = list(CLAUSE_OR_POINT.finditer(body))
        article_id = f"{path.stem}::Article-{article_key}"
        if not markers:
            emit_record(records, meta, path.name, article_no, "article", article_no, body, None, article_key)
            continue
        # Keep the article lead-in, then emit every clause/point as a reviewable unit.
        lead = body[: markers[0].start()]
        emit_record(records, meta, path.name, article_no, "article-intro", article_no, lead, article_id, article_key)
        current_clause: str | None = None
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(body)
            raw = body[marker.start() : end]
            if marker.group(1) or marker.group(3):
                current_clause = marker.group(2) or marker.group(3)
                emit_record(
                    records, meta, path.name, article_no, "clause", current_clause, raw, article_id, article_key
                )
            else:
                point = marker.group(4)
                parent = f"{article_id}::Clause-{current_clause}" if current_clause else article_id
                point_key = f"{current_clause}::{point}" if current_clause else point
                emit_record(records, meta, path.name, article_no, "point", point_key, raw, parent, article_key)
    return records, {
        "file": path.name,
        "status": "STRUCTURED",
        "articles": len(parsed["articles"]),
        "chunks": len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    manifest: list[dict] = []
    for path in sorted(args.input_dir.glob("*.txt")):
        built, status = build_file(path)
        records.extend(built)
        manifest.append(status)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in records) + "\n",
        encoding="utf-8",
    )
    args.manifest.write_text(
        json.dumps(
            {"status": "candidate_only", "records": len(records), "files": manifest}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote={args.output} records={len(records)}")
    for item in manifest:
        print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
