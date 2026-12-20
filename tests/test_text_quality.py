from scripts.audit_text_quality import audit


def test_valid_vietnamese_legal_terms_are_not_flagged_as_ocr_legal():
    issues, _ = audit(
        "Điều 1. Khoản 2. Người lao động được bảo hiểm.", {"source_page": 1, "source_url": "https://example.test"}
    )
    assert not any(item["type"] == "OCR_LEGAL_REFERENCE" for item in issues)


def test_suspected_ocr_legal_term_requires_review():
    issues, score = audit("Điêu 1. Khoàn 2.", {"source_page": 1, "source_url": "https://example.test"})
    assert any(item["type"] == "OCR_LEGAL_REFERENCE" for item in issues)
    assert score > 0


def test_missing_provenance_is_high_risk_without_mutating_text():
    text = "Nội dung pháp luật"
    issues, score = audit(text, {})
    assert text == "Nội dung pháp luật"
    assert score >= 31
    assert {item["type"] for item in issues} >= {"MISSING_PAGE_PROVENANCE", "MISSING_SOURCE_URL"}
