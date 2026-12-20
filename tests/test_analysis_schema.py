from src.analysis_schema import normalize_analysis_payload


def valid_payload():
    return {
        "document_id": "DOC-1",
        "analysis_status": "completed",
        "claims": [
            {
                "claim_id": "CLAIM-1",
                "original_text": "Điều 1. Thời gian thử việc.",
                "compliance_status": "no_violation_found",
                "detailed_analysis": "Đã đối chiếu với evidence.",
                "evidence_refs": ["LAW-1"],
                "risks": [],
                "recommendations": [],
            }
        ],
        "risks": [],
        "recommendations": [],
        "missing_information": [],
    }


def test_valid_analysis_schema_is_completed():
    normalized, errors = normalize_analysis_payload(
        valid_payload(), document_id="DOC-1", allowed_evidence_ids={"LAW-1"}
    )

    assert errors == []
    assert normalized["analysis_status"] == "completed"
    assert normalized["claims"][0]["detailed_analysis"] == "Đã đối chiếu với evidence."


def test_missing_detailed_analysis_is_not_completed():
    payload = valid_payload()
    payload["claims"][0].pop("detailed_analysis")

    normalized, errors = normalize_analysis_payload(payload, document_id="DOC-1", allowed_evidence_ids={"LAW-1"})

    assert errors
    assert normalized["analysis_status"] == "partial"


def test_wrong_types_and_unknown_evidence_are_rejected():
    payload = valid_payload()
    payload["claims"][0]["evidence_refs"] = "LAW-1"
    payload["risks"] = ["ok", 3]

    _normalized, errors = normalize_analysis_payload(payload, document_id="DOC-1", allowed_evidence_ids=set())

    assert any("evidence_refs must be an array" in error for error in errors)
    assert any("risks must be an array of strings" in error for error in errors)


def test_truncated_claim_is_partial_and_never_completed():
    payload = valid_payload()
    payload["claims"][0]["detailed_analysis"] = "Đã đối chiếu..."

    normalized, errors = normalize_analysis_payload(payload, document_id="DOC-1", allowed_evidence_ids={"LAW-1"})

    assert any("detailed_analysis is truncated" in error for error in errors)
    assert normalized["analysis_status"] == "partial"
