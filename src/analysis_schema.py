"""Strict JSON schema validation for legal-policy LLM analysis."""

from __future__ import annotations

import hashlib
from typing import Any

CLAIM_STATUSES = {"violation", "no_violation_found", "need_more_information", "no_evidence"}
ANALYSIS_STATUSES = {"completed", "partial", "failed"}

ANALYSIS_JSON_SCHEMA = {
    "type": "object",
    "required": ["document_id", "analysis_status", "claims", "risks", "recommendations", "missing_information"],
    "properties": {
        "document_id": {"type": "string"},
        "analysis_status": {"type": "string", "enum": ["completed", "partial", "failed"]},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "claim_id",
                    "original_text",
                    "compliance_status",
                    "detailed_analysis",
                    "evidence_refs",
                    "risks",
                    "recommendations",
                ],
                "properties": {
                    "claim_id": {"type": "string"},
                    "original_text": {"type": "string"},
                    "compliance_status": {"type": "string", "enum": sorted(CLAIM_STATUSES)},
                    "detailed_analysis": {"type": "string"},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                    "risks": {"type": "array", "items": {"type": "string"}},
                    "recommendations": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "risks": {"type": "array", "items": {"type": "string"}},
        "recommendations": {"type": "array", "items": {"type": "string"}},
        "missing_information": {"type": "array", "items": {"type": "string"}},
    },
}


def _string_list(value: Any, field: str, errors: list[str]) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        errors.append(f"{field} must be an array of strings")
        return []
    return value


def normalize_analysis_payload(
    payload: dict[str, Any],
    *,
    document_id: str,
    allowed_evidence_ids: set[str],
) -> tuple[dict[str, Any], list[str]]:
    """Normalize legacy propositions into the strict schema without inventing prose."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return {}, ["analysis response must be a JSON object"]

    claims_input = payload.get("claims")
    if claims_input is None:
        claims_input = payload.get("propositions")
    if not isinstance(claims_input, list):
        errors.append("claims must be an array")
        claims_input = []

    claims: list[dict[str, Any]] = []
    claim_ids: set[str] = set()
    for index, raw_claim in enumerate(claims_input):
        if not isinstance(raw_claim, dict):
            errors.append(f"claims[{index}] must be an object")
            continue
        original_text = raw_claim.get("original_text") or raw_claim.get("claim")
        detailed_analysis = (
            raw_claim.get("detailed_analysis")
            or raw_claim.get("comment")
            or raw_claim.get("analysis")
            or raw_claim.get("reasoning")
            or raw_claim.get("explanation")
            or raw_claim.get("details")
        )
        claim_id = raw_claim.get("claim_id")
        if not isinstance(original_text, str) or not original_text.strip():
            errors.append(f"claims[{index}].original_text is required")
            original_text = ""
        if not isinstance(claim_id, str) or not claim_id.strip():
            if original_text:
                claim_id = "claim_" + hashlib.sha256(original_text.strip().encode("utf-8")).hexdigest()[:16]
            else:
                errors.append(f"claims[{index}].claim_id is required")
                claim_id = f"invalid_{index}"
        claim_id = str(claim_id)
        if claim_id in claim_ids:
            errors.append(f"duplicate claim_id: {claim_id}")
        claim_ids.add(claim_id)

        compliance_status = raw_claim.get("compliance_status") or raw_claim.get("status")
        if compliance_status not in CLAIM_STATUSES:
            errors.append(f"claims[{index}].compliance_status is invalid")
            compliance_status = "no_evidence"
        if not isinstance(detailed_analysis, str) or not detailed_analysis.strip():
            errors.append(f"claims[{index}].detailed_analysis is required")
            detailed_analysis = ""
        elif detailed_analysis.rstrip().endswith(("...", "…")):
            errors.append(f"claims[{index}].detailed_analysis is truncated")
        evidence_refs = raw_claim.get("evidence_refs")
        if evidence_refs is None:
            evidence_refs = raw_claim.get("evidence_ids")
        evidence_refs = _string_list(evidence_refs, f"claims[{index}].evidence_refs", errors)
        for evidence_id in evidence_refs:
            if evidence_id not in allowed_evidence_ids:
                errors.append(f"claims[{index}] references unavailable evidence_id: {evidence_id}")
        claims.append(
            {
                "claim_id": claim_id,
                "original_text": original_text,
                "compliance_status": compliance_status,
                "detailed_analysis": detailed_analysis,
                "evidence_refs": evidence_refs,
                "risks": _string_list(raw_claim.get("risks", []), f"claims[{index}].risks", errors),
                "recommendations": _string_list(
                    raw_claim.get("recommendations", []), f"claims[{index}].recommendations", errors
                ),
            }
        )

    risks = _string_list(payload.get("risks", []), "risks", errors)
    recommendations = _string_list(payload.get("recommendations", []), "recommendations", errors)
    missing_information = _string_list(
        payload.get("missing_information", payload.get("missing_context", [])), "missing_information", errors
    )
    status = payload.get("analysis_status") or "completed"
    if status not in ANALYSIS_STATUSES:
        errors.append("analysis_status is invalid")
        status = "partial"
    if not claims:
        errors.append("claims must contain at least one claim")
    if errors and status == "completed":
        status = "partial"
    normalized = {
        "document_id": document_id,
        "analysis_status": status,
        "claims": claims,
        "risks": risks,
        "recommendations": recommendations,
        "missing_information": missing_information,
    }
    return normalized, errors
