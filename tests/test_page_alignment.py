from scripts.align_page_provenance import align


def page(text, index=0, method="pdf_text_layer"):
    return {"pdf_page_index": index, "page_text": text, "page_text_sha256": "fixture", "extraction_method": method}


def test_exact_text_layer_mapping_is_verified():
    result = align({"raw_text": "Điều 1. Nội dung pháp luật"}, [page("Điều 1. Nội dung pháp luật")])
    assert result["alignment_status"] == "PAGE_VERIFIED"
    assert result["source_page_start"] == 1


def test_ocr_page_marker_mapping_is_proposed_not_verified():
    result = align(
        {"raw_text": "Điều 1. Nội dung pháp luật"},
        [page("Điều 1. Nội dung pháp luật", method="ocr_existing_page_marker")],
    )
    assert result["alignment_status"] == "PAGE_PROPOSED"


def test_missing_page_text_does_not_fabricate_page():
    result = align({"raw_text": "Điều 1. Nội dung pháp luật"}, [])
    assert result["alignment_status"] == "PAGE_NOT_FOUND"


def test_page_range_is_preserved_for_cross_page_text():
    target = "Phần đầu của điều " + ("nội dung pháp lý " * 8) + "phần cuối của điều"
    result = align(
        {"raw_text": target},
        [
            page("Phần đầu của điều " + ("nội dung pháp lý " * 4), 0),
            page("nội dung giữa", 1),
            page(("nội dung pháp lý " * 4) + "phần cuối của điều", 2),
        ],
    )
    assert result["source_page_start"] == 1
    assert result["source_page_end"] == 3
