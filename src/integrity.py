"""Fail-closed integrity gates for legal corpus and retrieval artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

APPROVED_REVIEW = "approved"
ELIGIBLE_VALIDITY = {"effective", "partially_effective"}
MISSING = {None, "", "unknown", "needs_human_verification", "effective_candidate", "in_force_candidate"}
MOJIBAKE_RE = re.compile(
    r"(?:\u00c3[\u0080-\u00bf]|\u00c2[\u0080-\u00bf]|"
    r"\u00c4[\u0080-\u00bf]|\u00e1[\u0080-\u00bf]{1,2}|"
    r"\u00e2[\u0080-\u00bf]{1,2}|\ufffd)"
)
MOJIBAKE_MARKERS = ("Ã", "Â", "Ä", "Æ", "áº", "â€", "ï¿½")


class IntegrityError(ValueError):
    """Raised when a mandatory production integrity gate fails."""


@dataclass(frozen=True)
class CorpusAudit:
    total: int
    eligible: int
    candidates: int
    quarantined: int
    duplicate_ids: int
    missing_source_urls: int
    missing_source_pdf_hashes: int
    mojibake_records: int
    errors: tuple[str, ...]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def corpus_checksum(records: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: str(item.get("chunk_id", ""))):
        payload = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest.update(payload.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def contains_mojibake(value: Any) -> bool:
    return isinstance(value, str) and bool(MOJIBAKE_RE.search(value))


def is_candidate_record(record: dict[str, Any]) -> bool:
    return (
        record.get("review_state") != APPROVED_REVIEW
        or record.get("validity_status") not in ELIGIBLE_VALIDITY
        or str(record.get("snapshot_id", "")).startswith("candidate")
        or "pending_review" in str(record.get("source_type", ""))
        or str(record.get("evidence_role", "")).endswith("_candidate")
    )


def validate_production_record(record: dict[str, Any], root: str | Path | None = None) -> list[str]:
    errors: list[str] = []
    for field in ("chunk_id", "provision_id", "document_id", "locator", "raw_text", "snapshot_id", "text_hash"):
        if not record.get(field):
            errors.append(f"missing {field}")
    if record.get("review_state") != APPROVED_REVIEW:
        errors.append("review_state is not approved")
    if record.get("validity_status") not in ELIGIBLE_VALIDITY:
        errors.append("validity_status is not eligible")
    source_url = record.get("source_url")
    if not isinstance(source_url, str) or not source_url.startswith("https://"):
        errors.append("missing verified https source_url")
    if not record.get("source_pdf_sha256"):
        errors.append("missing source_pdf_sha256")
    raw_page = record.get("source_page")
    if not raw_page:
        errors.append("missing source_page traceability")
    else:
        try:
            raw_start = record.get("source_page_start", raw_page)
            raw_end = record.get("source_page_end", raw_page)
            if raw_start is None or raw_end is None:
                raise ValueError("missing page bounds")
            page_start = int(raw_start)
            page_end = int(raw_end)
            if page_start < 1 or page_end < page_start:
                errors.append("invalid source page range")
        except (TypeError, ValueError):
            errors.append("source_page is not an integer page number")
    source_pdf = record.get("source_pdf")
    if root is not None and source_pdf:
        pdf_path = Path(root) / source_pdf
        if not pdf_path.exists():
            errors.append(f"missing source PDF: {source_pdf}")
        elif record.get("source_pdf_sha256") != sha256_file(pdf_path):
            errors.append(f"source PDF hash mismatch: {source_pdf}")
        elif raw_page:
            try:
                from pypdf import PdfReader

                raw_end = record.get("source_page_end", raw_page)
                if raw_end is None:
                    raise ValueError("missing page end")
                page_end = int(raw_end)
                if page_end > len(PdfReader(str(pdf_path)).pages):
                    errors.append(f"source page exceeds PDF bounds: {source_pdf} page {page_end}")
            except Exception:
                errors.append(f"source PDF page bounds could not be verified: {source_pdf}")
    if contains_mojibake(record.get("raw_text")) or contains_mojibake(record.get("document_title")):
        errors.append("possible mojibake in approved text")
    if record.get("text_hash_algorithm") == "sha256" and record.get("text_hash") != sha256_text(
        record.get("raw_text", "")
    ):
        errors.append("text_hash does not match raw_text")
    return errors


def audit_records(records: list[dict[str, Any]], root: str | Path | None = None) -> CorpusAudit:
    seen: set[str] = set()
    duplicate_ids = 0
    candidates = 0
    eligible = 0
    missing_urls = 0
    missing_pdf_hashes = 0
    mojibake = 0
    errors: list[str] = []
    for index, record in enumerate(records, 1):
        chunk_id = record.get("chunk_id")
        if isinstance(chunk_id, str):
            if chunk_id in seen:
                duplicate_ids += 1
                errors.append(f"record {index}: duplicate chunk_id {chunk_id}")
            seen.add(chunk_id)
        else:
            errors.append(f"record {index}: missing or non-string chunk_id")
        if is_candidate_record(record):
            candidates += 1
        if record.get("source_url") in MISSING:
            missing_urls += 1
        if not record.get("source_pdf_sha256"):
            missing_pdf_hashes += 1
        if contains_mojibake(record.get("raw_text")) or contains_mojibake(record.get("document_title")):
            mojibake += 1
        row_errors = validate_production_record(record, root)
        if not row_errors:
            eligible += 1
        elif record.get("review_state") == APPROVED_REVIEW:
            errors.extend(f"record {index}: {error}" for error in row_errors)
    return CorpusAudit(
        total=len(records),
        eligible=eligible,
        candidates=candidates,
        quarantined=0,
        duplicate_ids=duplicate_ids,
        missing_source_urls=missing_urls,
        missing_source_pdf_hashes=missing_pdf_hashes,
        mojibake_records=mojibake,
        errors=tuple(errors),
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise IntegrityError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise IntegrityError(f"{path}:{line_number}: record is not an object")
        records.append(record)
    return records


def require_eligible_corpus(
    path: str | Path, root: str | Path | None = None
) -> tuple[list[dict[str, Any]], CorpusAudit]:
    records = read_jsonl(path)
    audit = audit_records(records, root)
    if audit.errors or audit.eligible != audit.total or audit.candidates or audit.duplicate_ids:
        sample = "; ".join(audit.errors[:5])
        raise IntegrityError(
            f"production corpus gate failed for {path}: total={audit.total} eligible={audit.eligible} "
            f"candidates={audit.candidates} duplicates={audit.duplicate_ids}; {sample}"
        )
    return records, audit


def validate_active_index(root: str | Path) -> dict[str, Any]:
    """Validate the active versioned index and its source snapshot mapping."""
    root_path = Path(root)
    pointer_path = root_path / "data/index/active.json"
    if not pointer_path.exists():
        raise IntegrityError("active index pointer is missing")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("status") == "disabled":
        raise IntegrityError(f"active index is disabled: {pointer.get('reason', 'unspecified reason')}")
    manifest_path = root_path / str(pointer.get("manifest", ""))
    if not manifest_path.exists():
        raise IntegrityError(f"active index manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("snapshot_id") != pointer.get("snapshot_id"):
        raise IntegrityError("active pointer and index manifest snapshot mismatch")
    if manifest.get("dense_status") == "available" and not manifest.get("embedding_model"):
        raise IntegrityError("dense index claims available without an embedding model")
    if manifest.get("dense_status") == "disabled" and manifest.get("embedding_model"):
        raise IntegrityError("dense index claims disabled while naming an embedding model")
    index_dir = manifest_path.parent
    chunks_path = index_dir / "chunks.json"
    if not chunks_path.exists():
        raise IntegrityError("active index chunks.json is missing")
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or len(chunks) != manifest.get("chunk_count"):
        raise IntegrityError("active index chunk_count mismatch")
    chunk_ids = [item.get("chunk_id") for item in chunks]
    if any(not item for item in chunk_ids) or len(chunk_ids) != len(set(chunk_ids)):
        raise IntegrityError("active index has missing or duplicate chunk IDs")
    snapshot_manifest_path = root_path / "data/snapshots" / str(manifest.get("snapshot_id")) / "manifest.json"
    snapshot_corpus_path = snapshot_manifest_path.parent / "legal_corpus.jsonl"
    if not snapshot_manifest_path.exists() or not snapshot_corpus_path.exists():
        raise IntegrityError("source corpus snapshot is missing for active index")
    snapshot_records = read_jsonl(snapshot_corpus_path)
    snapshot_errors = [
        f"{record.get('chunk_id')}: {error}"
        for record in snapshot_records
        for error in validate_production_record(record, root_path)
    ]
    if snapshot_errors:
        raise IntegrityError("active index source snapshot failed record gates: " + "; ".join(snapshot_errors[:5]))
    if corpus_checksum(snapshot_records) != manifest.get("corpus_checksum"):
        raise IntegrityError("active index corpus checksum does not match source snapshot")
    snapshot_ids = {record.get("chunk_id") for record in snapshot_records}
    if set(chunk_ids) != snapshot_ids:
        raise IntegrityError("active index chunks do not map one-to-one to approved snapshot records")
    return {"pointer": pointer, "manifest": manifest, "chunk_count": len(chunks)}
