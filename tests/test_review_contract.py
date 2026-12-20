from src.review_contract import build_evidence_bundle, validate_report


def evidence(
    evidence_id="EVID-25",
    *,
    source_type="law_source",
    approval_status="approved",
    content="Điều 25: Thời gian thử việc không quá 30 ngày.",
    url="https://example.test/25",
):
    return {
        "evidence_id": evidence_id,
        "document_id": "BLLD",
        "document_version": "2026-v1",
        "article": "Điều 25",
        "content": content,
        "source_type": source_type,
        "approval_status": approval_status,
        "url": url,
    }


def report(status="Chưa thấy vi phạm", evidence_id="EVID-25", quote="Điều 25: Thời gian thử việc không quá 30 ngày."):
    return f'''### 1. Kết luận tuân thủ\n\n**{status}**\n\nTóm tắt.\n\n### 2. Phân tích chi tiết & Căn cứ pháp lý\n\nPhân tích.\n\n> "{quote}"\n\n(Căn cứ: [{evidence_id}], https://example.test/25)\n\n### 3. Rủi ro & Hậu quả pháp lý\n\nKhông có rủi ro pháp lý phát hiện từ nguồn cấp.\n\n### 4. Điểm không có cơ sở pháp lý\n\nKhông phát hiện điểm thiếu căn cứ.\n\n### 5. Hành động đề xuất\n\n**Nội dung hiện tại:** Chính sách.\n\n**Nội dung đề xuất:** Giữ nguyên.\n\n**Dữ kiện cần bổ sung:** Không có.\n'''


def test_duplicate_ids_are_excluded_before_llm_bundle():
    allowed, excluded = build_evidence_bundle([evidence(), evidence()])
    assert len(allowed) == 1
    assert excluded[0]["exclusion_reason"] == "duplicate_evidence_id"


def test_unapproved_pending_rejected_and_revoked_are_excluded():
    items = [
        evidence("P", approval_status="pending"),
        evidence("R", approval_status="rejected"),
        evidence("V", approval_status="revoked"),
    ]
    allowed, excluded = build_evidence_bundle(items)
    assert allowed == []
    assert len(excluded) == 3


def test_fixture_is_excluded_in_production_but_allowed_in_testing():
    fixture = evidence("FIX", source_type="test_fixture")
    assert build_evidence_bundle([fixture], mode="production")[0] == []
    assert len(build_evidence_bundle([fixture], mode="testing")[0]) == 1


def test_valid_report_has_five_sections_and_exact_quote():
    assert validate_report(report(), [evidence()]) == []


def test_missing_heading_and_ellipsis_fail_closed():
    invalid = (
        report()
        .replace("### 5. Hành động đề xuất", "### 5. Hành động đề xuất\n\n...")
        .replace("### 4. Điểm không có cơ sở pháp lý", "### 4. Sai tiêu đề")
    )
    errors = validate_report(invalid, [evidence()])
    assert any("five required headings" in error for error in errors)
    assert any("truncation" in error for error in errors)


def test_unknown_evidence_and_mismatched_quote_fail():
    errors = validate_report(report(evidence_id="MISSING"), [evidence()])
    assert any("unavailable evidence" in error for error in errors)


def test_proposition_summary_must_match_violation():
    errors = validate_report(
        report("Chưa thấy vi phạm"),
        [evidence()],
        proposition_results=[{"status": "violation", "evidence_ids": ["EVID-25"]}],
    )
    assert any("does not match proposition" in error for error in errors)


def test_long_report_and_evidence_without_url_are_valid():
    long_quote = "Quy định " + ("lao động " * 600)
    item = evidence(content=long_quote, url="")
    assert validate_report(report(quote=long_quote), [item]) == []


def test_no_evidence_conclusion_is_supported():
    no_evidence_report = report("Không có bằng chứng", evidence_id="EVID-25").replace(
        '> "Điều 25: Thời gian thử việc không quá 30 ngày."\n\n(Căn cứ: [EVID-25], https://example.test/25)',
        "Không tìm thấy căn cứ phù hợp trong evidence_bundle được cấp.",
    )
    errors = validate_report(no_evidence_report, [evidence()], proposition_results=[{"status": "no_evidence"}])
    assert not any("does not match proposition" in error for error in errors)


def test_validator_rejects_unapproved_or_non_law_citations():
    pending = evidence("PENDING", source_type="law_source", approval_status="pending")
    errors = validate_report(report("ChÆ°a tháº¥y vi pháº¡m", "PENDING"), [pending])
    assert any("unavailable evidence" in error for error in errors)

    fixture = evidence("FIX-1", source_type="test_fixture")
    errors = validate_report(report("ChÆ°a tháº¥y vi pháº¡m", "FIX-1"), [fixture])
    assert any("unavailable evidence" in error for error in errors)


def test_validator_checks_each_proposition_and_conclusion():
    law = evidence("LAW-1")
    errors = validate_report(
        report(),
        [law],
        proposition_results=[{"claim": "Mệnh đề mâu thuẫn", "status": "violation", "evidence_ids": ["LAW-1"]}],
    )
    assert any("does not match proposition" in error for error in errors)

    errors = validate_report(report(), [law], proposition_results=[])
    assert any("proposition results are missing" in error for error in errors)

    errors = validate_report(
        report(),
        [law],
        proposition_results=[{"claim": "Mệnh đề", "status": "no_violation_found", "evidence_ids": ["LAW-1"]}],
    )
    assert any("missing detailed comment" in error for error in errors)
