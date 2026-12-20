"""Contracts and validators for evidence-grounded labor-policy reports."""

from __future__ import annotations

import re
from typing import Any

HEADINGS = [
    "### 1. Kết luận tuân thủ",
    "### 2. Phân tích chi tiết & Căn cứ pháp lý",
    "### 3. Rủi ro & Hậu quả pháp lý",
    "### 4. Điểm không có cơ sở pháp lý",
    "### 5. Hành động đề xuất",
]
STATUSES = {"Có vi phạm", "Chưa thấy vi phạm", "Cần thêm dữ kiện", "Không có bằng chứng"}
PROPOSITION_STATUSES = {"violation", "no_violation_found", "need_more_information", "no_evidence"}


def _evidence_is_valid(item: dict[str, Any]) -> bool:
    source = item.get("source") or {}
    source_type = item.get("source_type") or source.get("source_type") or source.get("document_type")
    approval_status = item.get("approval_status") or source.get("approval_status") or source.get("review_state")
    return source_type == "law_source" and approval_status == "approved"


def map_claims_to_evidence(
    claims: list[dict[str, Any]],
    evidence_bundle: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Resolve many-to-many claim/evidence links by stable IDs only."""
    evidence_by_id: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for item in evidence_bundle:
        evidence_id = str(item.get("evidence_id") or item.get("chunk_id") or "")
        if not evidence_id:
            errors.append("evidence is missing evidence_id/chunk_id")
        elif evidence_id in evidence_by_id:
            errors.append(f"duplicate evidence_id: {evidence_id}")
        elif _evidence_is_valid(item):
            evidence_by_id[evidence_id] = item
        else:
            errors.append(f"evidence is not an approved law_source: {evidence_id}")

    mapped: dict[str, list[dict[str, Any]]] = {}
    seen_claim_ids: set[str] = set()
    for claim in claims:
        claim_id = str(claim.get("claim_id") or "")
        if not claim_id:
            errors.append("claim is missing claim_id")
            continue
        if claim_id in seen_claim_ids:
            errors.append(f"duplicate claim_id: {claim_id}")
            continue
        seen_claim_ids.add(claim_id)
        resolved: list[dict[str, Any]] = []
        evidence_ids = claim.get("evidence_ids")
        if not isinstance(evidence_ids, list):
            errors.append(f"claim {claim_id} evidence_ids must be a list")
            mapped[claim_id] = resolved
            continue
        for evidence_id in evidence_ids:
            evidence_id = str(evidence_id)
            item = evidence_by_id.get(evidence_id)
            if item is None:
                errors.append(f"claim {claim_id} references unavailable evidence_id: {evidence_id}")
            elif item not in resolved:
                resolved.append(item)
        mapped[claim_id] = resolved
    return mapped, errors


def normalize_report_markdown(markdown: str) -> str:
    """Repair presentation-only Markdown issues without changing legal text."""
    if not isinstance(markdown, str):
        return markdown
    value = markdown.replace("\r\n", "\n").replace("\r", "\n").strip()
    if value.startswith("```markdown") and value.endswith("```"):
        value = value[len("```markdown") : -3].strip()
    elif value.startswith("```") and value.endswith("```"):
        value = value[3:-3].strip()
    for heading in HEADINGS:
        value = re.sub(rf"\s*{re.escape(heading)}\s*", f"\n\n{heading}\n\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    # Quote markers are presentation-only: retain the quoted legal wording and
    # add Markdown blockquote syntax only when the model clearly emitted a
    # standalone quoted line.
    normalized_lines: list[str] = []
    for line in value.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(('"', "“")) and not stripped.startswith(">"):
            line = "> " + line
        normalized_lines.append(line)
    value = "\n".join(normalized_lines)
    return value.strip() + "\n"


def build_evidence_bundle(
    items: list[dict[str, Any]], *, mode: str = "production"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize, deduplicate, and authorize evidence for an LLM call.

    Returns (allowed, excluded). Deduplication is based on evidence_id, then
    document/version/article/content identity when an ID is absent.
    """
    allowed: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        source = item.get("source") or {}
        evidence_id = item.get("evidence_id") or item.get("chunk_id")
        content = item.get("content") or item.get("text") or ""
        document_id = item.get("document_id") or source.get("document_id") or "unknown"
        version = item.get("document_version") or source.get("snapshot_id") or "unknown"
        article = item.get("article") or item.get("title") or source.get("locator") or "unknown"
        identity = str(evidence_id or f"{document_id}|{version}|{article}|{content}")
        normalized = {
            "evidence_id": identity,
            "document_id": document_id,
            "document_version": version,
            "article": article,
            "content": content,
            "source_type": item.get("source_type")
            or source.get("source_type")
            or source.get("document_type")
            or "unknown",
            "approval_status": item.get("approval_status") or source.get("review_state") or "unknown",
            "url": item.get("url") or source.get("source_url") or "",
        }
        is_fixture = normalized["source_type"] in {"test_fixture", "synthetic_demo", "fixture"}
        approved = normalized["approval_status"] == "approved"
        if identity in seen:
            normalized["exclusion_reason"] = "duplicate_evidence_id"
            excluded.append(normalized)
        elif not approved:
            normalized["exclusion_reason"] = "not_approved"
            excluded.append(normalized)
        elif mode == "production" and normalized["source_type"] != "law_source":
            normalized["exclusion_reason"] = "non_law_source_not_allowed_in_production"
            excluded.append(normalized)
        elif mode == "production" and is_fixture:
            normalized["exclusion_reason"] = "test_fixture_not_allowed_in_production"
            excluded.append(normalized)
        else:
            seen.add(identity)
            allowed.append(normalized)
    return allowed, excluded


def _sections(markdown: str) -> dict[str, str]:
    positions = [(heading, markdown.find(heading)) for heading in HEADINGS]
    return {
        heading: markdown[
            start + len(heading) : (positions[index + 1][1] if index + 1 < len(positions) else len(markdown))
        ].strip()
        for index, (heading, start) in enumerate(positions)
        if start >= 0
    }


def _status_from_markdown(markdown: str) -> str | None:
    match = re.search(r"### 1\. Kết luận tuân thủ\s+\*\*([^*]+)\*\*", markdown)
    return match.group(1).strip() if match else None


def validate_report(
    markdown: str,
    evidence_bundle: list[dict[str, Any]],
    *,
    proposition_results: list[dict[str, Any]] | None = None,
    mode: str = "production",
) -> list[str]:
    """Return actionable validation errors; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(markdown, str) or not markdown.strip():
        return ["report is empty"]
    if "..." in markdown or "…" in markdown.rstrip():
        errors.append("report contains truncation marker")
    if "```" in markdown:
        errors.append("report must be rendered Markdown, not a fenced response")
    if markdown.count("\n```") % 2:
        errors.append("report contains an unclosed code fence")
    if markdown.count("### ") != 5 or any(markdown.count(heading) != 1 for heading in HEADINGS):
        errors.append("report must contain exactly the five required headings once")
    positions = [markdown.find(heading) for heading in HEADINGS]
    if any(position < 0 for position in positions) or positions != sorted(positions):
        errors.append("required headings are missing or out of order")
    sections = _sections(markdown)
    for heading in HEADINGS:
        if not sections.get(heading, "").strip():
            errors.append(f"empty section: {heading}")
    paragraphs = [re.sub(r"\s+", " ", block).strip() for block in re.split(r"\n\s*\n", markdown) if block.strip()]
    if len(paragraphs) != len(set(paragraphs)):
        errors.append("report contains duplicate paragraphs")
    if (
        "Nội dung hiện tại" not in markdown
        or "Nội dung đề xuất" not in markdown
        or "Dữ kiện cần bổ sung" not in markdown
    ):
        errors.append("section 5 must distinguish current text, proposed text, and required facts")

    allowed, excluded = build_evidence_bundle(evidence_bundle, mode=mode)
    allowed_by_id = {item["evidence_id"]: item for item in allowed}
    all_ids = {item.get("evidence_id") or item.get("chunk_id") for item in evidence_bundle}
    cited_ids = set(re.findall(r"\[([A-Za-z0-9_.:/-]+)\]", markdown))
    for evidence_id in cited_ids:
        if evidence_id not in allowed_by_id:
            errors.append(f"citation references unavailable evidence: {evidence_id}")
        elif evidence_id not in all_ids:
            errors.append(f"citation references unknown evidence: {evidence_id}")

    for citation in re.findall(r"\((?:Căn cứ|Can cu):\s*\[([^]]+)\][^)]*\)", markdown, flags=re.IGNORECASE):
        if citation not in allowed_by_id:
            errors.append(f"legal citation is not approved/allowed: {citation}")
    for evidence_id, quote in re.findall(
        r"\[([^]]+)\][^\n]*\n?>\s*\*?\"?(.*?)\"?\*?\s*\n?\s*\(Căn cứ", markdown, flags=re.DOTALL
    ):
        if (
            evidence_id in allowed_by_id
            and quote.strip()
            and quote.strip() not in allowed_by_id[evidence_id]["content"]
        ):
            errors.append(f"quoted text does not match evidence: {evidence_id}")

    conclusion = _status_from_markdown(markdown)
    if conclusion not in STATUSES:
        errors.append("section 1 must contain one allowed conclusion status")
    if proposition_results is not None:
        if not isinstance(proposition_results, list) or not proposition_results:
            errors.append("proposition results are missing")
            proposition_results = []
        statuses = {item.get("status") for item in proposition_results if isinstance(item, dict)}
        if not statuses <= PROPOSITION_STATUSES:
            errors.append("unknown proposition status")
        expected = (
            "Có vi phạm"
            if "violation" in statuses
            else (
                "Cần thêm dữ kiện"
                if "need_more_information" in statuses
                else ("Không có bằng chứng" if statuses and statuses <= {"no_evidence"} else "Chưa thấy vi phạm")
            )
        )
        if conclusion != expected:
            errors.append(f"conclusion {conclusion!r} does not match proposition statuses; expected {expected!r}")
        claim_ids: set[str] = set()
        for index, item in enumerate(proposition_results):
            if not isinstance(item, dict):
                errors.append(f"proposition {index} is not an object")
                continue
            if not isinstance(item.get("claim"), str) or not item["claim"].strip():
                errors.append(f"proposition {index} is missing claim text")
            claim_id = item.get("claim_id")
            if not isinstance(claim_id, str) or not claim_id.strip():
                errors.append(f"proposition {index} is missing claim_id")
            elif claim_id in claim_ids:
                errors.append(f"duplicate claim_id: {claim_id}")
            else:
                claim_ids.add(claim_id)
            if not isinstance(item.get("comment"), str) or not item["comment"].strip():
                errors.append(f"proposition {index} is missing detailed comment")
            if not isinstance(item.get("evidence_ids"), list):
                errors.append(f"proposition {index} evidence_ids must be a list")
                continue
            if item.get("status") != "no_evidence" and not item.get("evidence_ids"):
                errors.append(f"proposition {index} has no supporting evidence IDs")
            if any(evidence_id not in allowed_by_id for evidence_id in item.get("evidence_ids", [])):
                errors.append(f"proposition {index} references unavailable evidence")
    if mode == "production" and any(item.get("source_type") == "test_fixture" for item in allowed):
        errors.append("test_fixture leaked into production evidence")
    if any(item.get("approval_status") != "approved" for item in allowed):
        errors.append("unapproved evidence leaked into evidence bundle")
    return errors
