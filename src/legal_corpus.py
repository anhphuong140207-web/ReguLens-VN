"""Load reviewed article-level legal JSONL records.

Unreviewed, unknown-status, and superseded records are excluded by default.
This keeps metadata files and candidate text from becoming evidence silently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .integrity import require_eligible_corpus
from .prepare import Chunk

ALLOWED_REVIEW_STATES = {"approved"}
ALLOWED_VALIDITY = {"effective", "partially_effective"}
LEGAL_SCOPE_PHRASES = (
    "thử việc",
    "hợp đồng lao động",
    "hợp đồng thử việc",
    "làm thêm",
    "tăng ca",
    "thời giờ",
    "giờ làm việc",
    "nghỉ hằng năm",
    "nghỉ phép",
    "ngày nghỉ",
    "tiền lương",
    "mức lương",
    "lao động",
    "hủy thỏa thuận",
    "hủy bỏ hợp đồng",
    "chấm dứt hợp đồng",
    "bộ luật lao động",
    "nghị định 145",
)

# Explicit non-legal task intents that must be rejected BEFORE legal keyword checks.
NON_LEGAL_INTENT_MARKERS = (
    # Explicit non-legal disclaimer / IT operations
    (
        "explicit_non_legal_request",
        ("không đánh giá pháp lý", "không tư vấn pháp lý", "quy trình kỹ thuật sao lưu", "chỉ giải thích kỹ thuật"),
    ),
    # Programming / software engineering / algorithms / database design
    (
        "programming_or_it_task",
        (
            "viết chương trình",
            "viết hàm",
            "viết code",
            "python",
            "javascript",
            "java ",
            "c++",
            "quicksort",
            "thuật toán",
            "tìm kiếm nhị phân",
            "binary search",
            "thiết kế cơ sở dữ liệu",
            "cơ sở dữ liệu",
            "khóa chính",
            "khóa ngoại",
            "checksum",
            "sha-256",
            "sao lưu mỗi đêm",
            "máy chủ lưu",
        ),
    ),
    # Translation tasks
    (
        "translation_task",
        (
            "dịch cụm từ",
            "dịch từ ",
            "dịch câu",
            "dịch đoạn",
            "phiên dịch cụm từ",
            "phiên dịch",
            "sang tiếng anh",
            "sang tiếng việt",
            "translate ",
        ),
    ),
    # Math / physics / natural science tasks
    (
        "math_or_science_task",
        (
            "đạo hàm",
            "tích phân",
            "phương trình",
            "f(x)",
            "định luật coulomb",
            "điện tích điểm",
            "diện tích hình tròn",
            "bán kính",
            "chu vi hình",
            "gia tốc trọng trường",
            "phản ứng hóa học",
        ),
    ),
    # Out-of-scope non-labor legal domains
    (
        "non_labor_legal_domain",
        (
            "thuế thu nhập cá nhân",
            "quyền sử dụng đất",
            "khung hình phạt",
            "tội phạm",
            "ly hôn",
            "kết hôn",
            "nhãn hiệu",
            "vượt đèn đỏ",
            "sở hữu trí tuệ",
        ),
    ),
)


def classify_legal_scope(query: str) -> tuple[bool, str]:
    """Classify whether a single query/clause is in Vietnamese labor-law review scope.

    Returns (in_scope, reason). Explicit non-legal intents (coding, translation,
    math/physics, IT ops, explicit non-legal disclaimers) take precedence over
    incidental labor keywords such as 'lương thử việc' in a Python coding prompt.
    """
    import unicodedata

    normalized = " ".join(unicodedata.normalize("NFC", str(query or "")).casefold().split())
    if not normalized:
        return False, "empty_query"
    for reason, markers in NON_LEGAL_INTENT_MARKERS:
        if any(marker in normalized for marker in markers):
            return False, reason
    if any(phrase in normalized for phrase in LEGAL_SCOPE_PHRASES):
        return True, "in_scope_labor_law"
    return False, "no_labor_law_signal"


def is_legal_scope_query(query: str) -> bool:
    in_scope, _ = classify_legal_scope(query)
    return in_scope


def filter_results_for_query(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove cross-topic legal hits when the query has a clear subject."""
    normalized = " ".join(query.lower().split())
    proper_topics = (
        (
            "l\u00e0m th\u00eam",
            ("l\u00e0m th\u00eam", "t\u0103ng ca", "\u0111i\u1ec1u 107", "\u0111i\u1ec1u 60", "\u0111i\u1ec1u 61"),
        ),
        ("th\u1eed vi\u1ec7c", ("th\u1eed vi\u1ec7c", "\u0111i\u1ec1u 25")),
        ("ngh\u1ec9 h\u1eb1ng n\u0103m", ("ngh\u1ec9 h\u1eb1ng n\u0103m", "\u0111i\u1ec1u 113", "\u0111i\u1ec1u 66")),
    )
    for marker, terms in proper_topics:
        if marker in normalized:
            filtered = [item for item in results if any(term in item.get("text", "").lower() for term in terms)]
            return filtered or results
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
    # Production loads fail closed. Explicit draft loading remains available
    # only when the caller opts into both unapproved and unknown-status data.
    if not include_unapproved and not include_unknown_status:
        require_eligible_corpus(
            source_path, source_path.parents[1] if source_path.name == "legal_corpus.jsonl" else None
        )
    with source_path.open(encoding="utf-8") as source_file:
        rows = enumerate(source_file, 1)
        for line_number, line in rows:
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
