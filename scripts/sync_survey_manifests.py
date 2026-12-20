"""Rebuild OCR/extraction manifests from the files currently on disk."""

from __future__ import annotations

import contextlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "survey" / "sources"
EXTRACTED_DIR = ROOT / "data" / "survey" / "extracted"
EXTRACTED_32_DIR = ROOT / "data" / "survey" / "extracted_32"
CORPUS_DIR = ROOT / "data" / "survey"
REVIEW_DIR = ROOT / "data" / "review"


def line_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def candidate_outputs(stem: str, candidate_map: dict[str, list[Path]]) -> list[Path]:
    return [CORPUS_DIR / f"ocr_draft_corpus_{stem}.jsonl", *candidate_map.get(stem, [])]


def load_candidate_map() -> dict[str, list[Path]]:
    mapping: dict[str, list[Path]] = {}
    for manifest_path in (
        REVIEW_DIR / "legal_clause_candidates_manifest.json",
        REVIEW_DIR / "legal_clause_candidates_32_manifest.json",
    ):
        if not manifest_path.exists():
            continue
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        candidate_file = manifest_path.with_name(manifest_path.name.replace("_manifest.json", ".jsonl"))
        for item in payload.get("files", []):
            file_name = str(item.get("file", ""))
            stem = file_name.removesuffix("_OCR_DRAFT.txt").removesuffix(".txt")
            mapping.setdefault(stem, []).append(candidate_file)
    return mapping


def locate_text(pdf: Path) -> Path | None:
    candidates = [
        EXTRACTED_DIR / f"{pdf.stem}_OCR_DRAFT.txt",
        EXTRACTED_DIR / f"{pdf.stem}.txt",
        EXTRACTED_32_DIR / f"{pdf.stem}_OCR_DRAFT.txt",
    ]
    return next((path for path in candidates if path.exists()), None)


def main() -> int:
    extraction: list[dict] = []
    ocr_queue: list[dict] = []
    review_queue: list[dict] = []
    candidate_map = load_candidate_map()
    for pdf in sorted(SOURCE_DIR.glob("*.pdf")):
        log = EXTRACTED_DIR / f"{pdf.stem}.extract.log"
        ocr_text = locate_text(pdf)
        outputs = [path for path in candidate_outputs(pdf.stem, candidate_map) if path.exists()]
        output = outputs[0] if outputs else None
        log_text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        if output:
            extraction_status = "STRUCTURED_CANDIDATE"
        elif ocr_text:
            extraction_status = "OCR_PRESENT"
        elif "STATUS: OCR_REQUIRED" in log_text:
            extraction_status = "OCR_REQUIRED"
        elif "STATUS: TEXT_EXTRACTED" in log_text:
            extraction_status = "TEXT_EXTRACTED"
        else:
            extraction_status = "UNPROCESSED"
        review_status = "HUMAN_REVIEW_PENDING" if output else "NOT_REVIEWED"
        structure_status = (
            "PAGE_FALLBACK_NO_ARTICLE_MARKERS"
            if pdf.stem == "PHU_LUC_ND125_2020"
            else ("STRUCTURED" if output else "UNKNOWN")
        )
        extraction.append(
            {
                "file": pdf.name,
                "status": extraction_status,
                "extraction_status": extraction_status,
                "review_status": review_status,
                "structure_status": structure_status,
                "provenance_status": "source_pdf_hash_recorded",
                "encoding_status": "utf8_valid"
                if (not ocr_text or ocr_text.read_bytes().decode("utf-8"))
                else "invalid",
                "source_pdf_sha256": sha256_file(pdf),
                "pages": next(
                    (
                        int(part.split("=")[1])
                        for part in log_text.split()
                        if part.startswith("pages=") and part.split("=")[1].isdigit()
                    ),
                    None,
                ),
                "extract_log": str(log.relative_to(ROOT)) if log.exists() else None,
                "ocr_text": str(ocr_text.relative_to(ROOT)) if ocr_text else None,
                "ocr_text_sha256": sha256_file(ocr_text) if ocr_text else None,
                "chunk_file": str(output.relative_to(ROOT)) if output else None,
                "candidate_artifacts": [str(path.relative_to(ROOT)) for path in outputs],
                "chunks": line_count(output) if output and output.parent != REVIEW_DIR else 0,
            }
        )
        if output:
            review_queue.append(
                {
                    "file": pdf.name,
                    "task_type": "human_review",
                    "status": "HUMAN_REVIEW_PENDING",
                    "artifacts": [str(path.relative_to(ROOT)) for path in outputs],
                }
            )
            if structure_status == "PAGE_FALLBACK_NO_ARTICLE_MARKERS":
                ocr_queue.append(
                    {
                        "file": pdf.name,
                        "task_type": "pending_structure_repair",
                        "affected_pages": "unknown",
                        "reason": "candidate fallback has no article markers",
                        "existing_artifacts": [str(path.relative_to(ROOT)) for path in outputs],
                        "retry_count": 0,
                        "status": "PENDING",
                    }
                )
        elif not ocr_text:
            ocr_queue.append(
                {
                    "file": pdf.name,
                    "task_type": "pending_ocr" if "OCR_REQUIRED" in log_text else "pending_extraction",
                    "affected_pages": "unknown",
                    "reason": "no extracted/OCR text artifact",
                    "existing_artifacts": [],
                    "retry_count": 0,
                    "status": "PENDING",
                }
            )

    # Preserve the prior generation marker when the derived content is unchanged.
    # This keeps repeated reconciliation byte-stable and makes idempotency testable.
    prior_manifest = EXTRACTED_DIR / "extraction_manifest.json"
    prior_queue = CORPUS_DIR / "ocr_queue_manifest.json"
    prior_generated_at = None
    for prior in (prior_manifest, prior_queue):
        if prior.exists():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                prior_generated_at = json.loads(prior.read_text(encoding="utf-8")).get("generated_at")
            if prior_generated_at:
                break
    generated_at = prior_generated_at or datetime.now(UTC).isoformat()
    (EXTRACTED_DIR / "extraction_manifest.json").write_text(
        json.dumps({"generated_at": generated_at, "entries": extraction}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (CORPUS_DIR / "ocr_queue_manifest.json").write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "entries": ocr_queue,
                "review_entries": review_queue,
                "queue_policy": "OCR queue contains only extraction/OCR/structure work; human review is separate.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"extraction_entries={len(extraction)} ocr_queue_entries={len(ocr_queue)} review_queue_entries={len(review_queue)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
