"""Load reviewed article-level legal JSONL records.

Unreviewed, unknown-status, and superseded records are excluded by default.
This keeps metadata files and candidate text from becoming evidence silently.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .prepare import Chunk


ALLOWED_REVIEW_STATES = {"approved"}
ALLOWED_VALIDITY = {"effective", "partially_effective"}
LEGAL_SCOPE_PHRASES = (
    "thử việc", "hợp đồng lao động", "làm thêm", "thời giờ", "giờ làm việc",
    "nghỉ hằng năm", "nghỉ phép", "ngày nghỉ", "tiền lương", "lao động",
)


def is_legal_scope_query(query: str) -> bool:
    normalized = " ".join(query.lower().split())
    return any(phrase in normalized for phrase in LEGAL_SCOPE_PHRASES)


def filter_results_for_query(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove cross-topic legal hits when the query has a clear subject."""
    normalized = " ".join(query.lower().split())
    topic_terms: tuple[str, ...] | None = None
    if any(term in normalized for term in ("làm thêm", "tăng ca", "giờ làm thêm")):
        topic_terms = ("làm thêm", "tăng ca", "điều 107", "điều 60", "điều 61")
    elif any(term in normalized for term in ("thử việc", "thời gian thử việc")):
        topic_terms = ("thử việc", "điều 25")
    elif any(term in normalized for term in ("nghỉ hằng năm", "nghỉ phép", "ngày nghỉ hằng năm")):
        topic_terms = ("nghỉ hằng năm", "điều 113", "điều 66")
    if topic_terms is None:
        return results
    filtered = [item for item in results if any(term in item.get("text", "").lower() for term in topic_terms)]
    return filtered or results


def load_legal_corpus(
    path: str | Path,
    *,
    include_unapproved: bool = False,
    include_unknown_status: bool = False,
    include_provenance: bool = False,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: dict[str, str] = {}
    source_path = Path(path)
    for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record: dict[str, Any] = json.loads(line)
        review_state = record.get("review_state")
        validity = record.get("validity_status") or record.get("legal_status")
        if not include_provenance and record.get("evidence_role") == "provenance_only":
            continue
        if not include_unapproved and review_state not in ALLOWED_REVIEW_STATES:
            continue
        if not include_unknown_status and validity not in ALLOWED_VALIDITY:
            continue
        # A user upload is never legal evidence until its provenance has been
        # verified and promoted to a source-backed record.
        if record.get("source_type") == "user_uploaded_pending_verification":
            continue
        text = record.get("raw_text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{source_path}:{line_number} has no raw_text")
        chunk_id = record["chunk_id"]
        text_hash = str(record.get("text_hash") or text)
        if chunk_id in seen:
            if seen[chunk_id] != text_hash:
                raise ValueError(f"{source_path}:{line_number} has conflicting duplicate chunk_id: {chunk_id}")
            continue
        seen[chunk_id] = text_hash
        original_source_type = record.get("source_type") or "law_source"
        source = {
            "provision_id": record.get("provision_id") or chunk_id,
            "document_id": record.get("document_id"),
            "document_number": record.get("document_number"),
            "document_title": record.get("document_title"),
            "source_url": record.get("source_url"),
            "validity_status": validity,
            "document_type": record.get("document_type"),
            # The retrieval layer exposes one canonical type to the evidence
            # contract. Keep the corpus provenance type separately so
            # approved official sources are not mistaken for user uploads.
            "source_type": "law_source",
            "source_origin_type": original_source_type,
            "evidence_role": record.get("evidence_role", "current_reference"),
            "validity_basis": record.get("validity_basis"),
            "review_state": review_state,
            "snapshot_id": record.get("snapshot_id"),
            "locator": record.get("locator"),
            "citation_text": record.get("citation_text"),
        }
        title = record.get("header_dieu") or record.get("locator") or record["document_id"]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                document_id=record["document_id"],
                title=title,
                text=text,
                source=source,
                parent_id=(record.get("parent_ids") or [None])[0],
                related_ids=record.get("related_ids") or [],
            )
        )
    return chunks
