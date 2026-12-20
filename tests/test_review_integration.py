from src.review_contract import (
    build_evidence_bundle,
    map_claims_to_evidence,
    normalize_report_markdown,
    validate_report,
)


def item(evidence_id, content, *, source_type="law_source", approval_status="approved"):
    return {
        "evidence_id": evidence_id,
        "document_id": "DOC-1",
        "document_version": "v1",
        "article": "Điều 25",
        "content": content,
        "source_type": source_type,
        "approval_status": approval_status,
        "url": "",
    }


def valid_report(evidence_id="LAW-1", quote="Điều 25 quy định thời gian thử việc."):
    return f'''### 1. Kết luận tuân thủ\n\n**Chưa thấy vi phạm**\n\nĐã đối chiếu trong phạm vi evidence.\n\n### 2. Phân tích chi tiết & Căn cứ pháp lý\n\n**Nội dung chính sách:** Chính sách thử việc.\n\n**Đánh giá:** Chưa thấy mâu thuẫn.\n\n> "{quote}"\n\n(Căn cứ: [{evidence_id}])\n\n### 3. Rủi ro & Hậu quả pháp lý\n\nKhông có rủi ro pháp lý phát hiện từ nguồn cấp.\n\n### 4. Điểm không có cơ sở pháp lý\n\nKhông phát hiện điểm thiếu căn cứ trong phạm vi bằng chứng được cấp.\n\n### 5. Hành động đề xuất\n\n**Nội dung hiện tại:** Chính sách thử việc.\n\n**Nội dung đề xuất:** Giữ nguyên trong phạm vi evidence.\n\n**Dữ kiện cần bổ sung:** Không có.\n'''


def test_production_bundle_to_report_is_authority_safe():
    law = item("LAW-1", "Điều 25 quy định thời gian thử việc.")
    fixture = item("FIX-1", "Điều giả lập sai.", source_type="test_fixture")
    pending = item("PENDING", "Chưa duyệt.", approval_status="pending")
    allowed, excluded = build_evidence_bundle([law, fixture, pending], mode="production")
    assert [row["evidence_id"] for row in allowed] == ["LAW-1"]
    assert len(excluded) == 2
    assert validate_report(valid_report(), allowed, mode="production") == []


def test_presentation_normalization_then_validation():
    raw = "```markdown\n" + valid_report() + "```"
    normalized = normalize_report_markdown(raw)
    assert normalized.startswith("### 1.")
    assert "```" not in normalized
    assert validate_report(normalized, [item("LAW-1", "Điều 25 quy định thời gian thử việc.")]) == []


def test_invalid_model_output_is_rejected_not_presented_as_success():
    invalid = valid_report().replace("### 5. Hành động đề xuất", "### 5. Hành động đề xuất\n\n...")
    errors = validate_report(invalid, [item("LAW-1", "Điều 25 quy định thời gian thử việc.")])
    assert errors
    assert any("truncation" in error for error in errors)


def test_claim_evidence_mapping_uses_ids_not_list_order():
    first = item("E-1", "Căn cứ thứ nhất")
    second = item("E-2", "Căn cứ thứ hai")
    claims = [
        {"claim_id": "CLAIM-2", "claim": "Điều 2", "evidence_ids": ["E-2", "E-1"]},
        {"claim_id": "CLAIM-1", "claim": "Điều 1", "evidence_ids": ["E-1"]},
    ]

    mapped, errors = map_claims_to_evidence(claims, [second, first])

    assert errors == []
    assert [row["evidence_id"] for row in mapped["CLAIM-2"]] == ["E-2", "E-1"]
    assert [row["evidence_id"] for row in mapped["CLAIM-1"]] == ["E-1"]


def test_claim_evidence_mapping_rejects_duplicate_ids_and_invalid_sources():
    duplicate = item("E-1", "Bản ghi khác")
    mapped, errors = map_claims_to_evidence(
        [{"claim_id": "CLAIM-1", "claim": "Điều 1", "evidence_ids": ["E-1"]}],
        [item("E-1", "Căn cứ gốc"), duplicate, item("PENDING", "Chưa duyệt", approval_status="pending")],
    )

    assert mapped["CLAIM-1"]
    assert any("duplicate evidence_id: E-1" in error for error in errors)
    assert any("not an approved law_source: PENDING" in error for error in errors)
