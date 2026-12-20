from src.document_parser import article_units_for_analysis, parse_document


def test_parser_excludes_title_and_preamble_and_finds_eight_articles():
    text = (
        "BẢN TRÍCH QUY ĐỊNH VỀ THỬ VIỆC\n\n"
        "Tài liệu giả lập dành cho kiểm thử, không phải văn bản pháp luật.\n\n"
        + "\n\n".join(
            f"Điều {number}. Nội dung điều {number}.\nKhoản 1. Quy định kéo dài\ntrên nhiều dòng."
            for number in range(1, 9)
        )
        + "\n\nNơi nhận: Lưu hồ sơ."
    )

    parsed = parse_document(text)

    assert parsed["title"]["raw_text"] == "BẢN TRÍCH QUY ĐỊNH VỀ THỬ VIỆC"
    assert "Tài liệu giả lập" in parsed["preamble"]["raw_text"]
    assert len(parsed["articles"]) == 8
    assert [article["article_number"] for article in parsed["articles"]] == list(range(1, 9))
    assert all(
        article["raw_text"].lstrip().startswith(f"Điều {index}.") for index, article in enumerate(parsed["articles"], 1)
    )
    assert all(article["start"] < article["end"] for article in parsed["articles"])
    assert all(article["raw_text"] == text[article["start"] : article["end"]] for article in parsed["articles"])
    assert parsed["tail"]["type"] == "footer"
    assert all("BẢN TRÍCH" not in unit for unit in article_units_for_analysis(text))


def test_parser_keeps_unstructured_document_as_one_safe_unit():
    text = "Tiêu đề\n\nMột đoạn mô tả không có Điều hoặc Khoản.\nGiữ nguyên tiếng Việt."

    parsed = parse_document(text)

    assert parsed["articles"] == []
    assert parsed["has_article_structure"] is False
    assert article_units_for_analysis(text) == [text]
    assert parsed["raw_text"] == text


def test_parser_maps_clauses_without_using_article_order():
    text = "Điều 2. B\nKhoản 2. Hai\nĐiểm b) B\nKhoản 1. Một\nĐiểm a) A\nĐiều 1. A"

    parsed = parse_document(text)

    assert [article["article_number"] for article in parsed["articles"]] == [2, 1]
    assert [clause["marker"] for clause in parsed["articles"][0]["clauses"]] == [
        "Khoản 2.",
        "Điểm b)",
        "Khoản 1.",
        "Điểm a)",
    ]


def test_parser_excludes_source_note_and_page_footer_from_last_article():
    text = "Tiêu đề\n\nĐiều 1. Nội dung.\nKhoản 1. Chi tiết.\n\nCơ sở đối chiếu: nguồn kiểm thử.\nTrang 1"
    parsed = parse_document(text)
    assert len(parsed["articles"]) == 1
    assert parsed["tail"]["type"] == "source_note"
    assert "Cơ sở đối chiếu" not in article_units_for_analysis(text)[0]
    assert "Trang 1" not in article_units_for_analysis(text)[0]
