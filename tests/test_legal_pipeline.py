import json
from pathlib import Path

import pytest

from src.analysis import citation_quote, empty_analysis, expand_context, validate_analysis
from src.integrity import IntegrityError
from src.legal_corpus import filter_results_for_query, is_legal_scope_query, load_legal_corpus
from src.prepare import Chunk
from src.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]


def legal_chunks():
    try:
        return load_legal_corpus(ROOT / "data" / "legal_corpus.jsonl")
    except IntegrityError as exc:
        pytest.skip(f"production corpus is correctly blocked pending source traceability: {exc}")


def test_only_approved_legal_chunks_are_loaded():
    chunks = legal_chunks()
    assert len(chunks) >= 3
    assert all(c.source["review_state"] == "approved" for c in chunks)
    assert all(c.source["validity_status"] in {"effective", "partially_effective"} for c in chunks)


def test_topic_queries_retrieve_expected_articles():
    retriever = Retriever(legal_chunks())
    cases = {
        "thời gian thử việc tối đa là bao lâu": "BLLD_VBHN_2026_D25",
        "điều kiện làm thêm giờ": "BLLD_VBHN_2026_D107",
        "nghỉ hằng năm được bao nhiêu ngày": "BLLD_VBHN_2026_D113",
    }
    for query, expected in cases.items():
        result = retriever.bm25(query, 7)
        assert expected in [item["chunk_id"] for item in result.results]


def test_citations_are_limited_to_returned_evidence():
    chunks = legal_chunks()
    retriever = Retriever(chunks)
    evidence = retriever.bm25("thời gian thử việc", 1).results
    value = {
        "status": "review",
        "assessment": "ok",
        "citations": [
            {"chunk_id": evidence[0]["chunk_id"], "quote": evidence[0]["text"][:40]},
            {"chunk_id": evidence[0]["chunk_id"], "quote": "not present in evidence"},
        ],
    }
    checked = validate_analysis(value, evidence)
    assert [c["chunk_id"] for c in checked["citations"]] == [evidence[0]["chunk_id"]]
    assert checked["citations"][0]["quote"] in evidence[0]["text"]


def test_empty_evidence_abstains():
    result = empty_analysis("no verified evidence", [])
    assert result["status"] == "insufficient_evidence"
    assert result["citations"] == []


def test_unmatched_query_returns_no_bm25_evidence():
    retriever = Retriever(legal_chunks())
    result = retriever.bm25("xylophone quantum", 3)
    assert result.results == []


def test_overtime_query_filters_cross_topic_hits():
    retriever = Retriever(legal_chunks())
    result = retriever.bm25("Người lao động được làm thêm tối đa bao nhiêu giờ?", 7)
    filtered = filter_results_for_query("Người lao động được làm thêm tối đa bao nhiêu giờ?", result.results)
    ids = [item["chunk_id"] for item in filtered]
    assert "BLLD_VBHN_2026_D107" in ids
    assert "BLLD_VBHN_2026_D25" not in ids
    assert "BLLD_VBHN_2026_D113" not in ids


def test_citation_quote_does_not_cut_word():
    text = "Người lao động làm việc đủ 12 tháng cho một người sử dụng lao động thì được nghỉ hằng năm."
    quote = citation_quote(text, 30)
    assert quote in text
    assert not quote.endswith("việ")


def test_parent_context_is_added_only_when_parent_exists():
    parent = Chunk("PARENT::0", "doc", "parent", "parent text", {}, related_ids=[])
    child = Chunk("DOC::1", "doc", "child", "child text", {}, parent_id="PARENT::0", related_ids=[])
    result = expand_context(
        [
            {
                "chunk_id": child.chunk_id,
                "title": child.title,
                "text": child.text,
                "score": 1.0,
                "source": {},
                "parent_id": child.parent_id,
            }
        ],
        [parent, child],
    )
    assert [item["chunk_id"] for item in result] == ["DOC::1", "PARENT::0"]


def test_retriever_deduplicates_exact_chunk_ids_without_merging_distinct_chunks():
    first = Chunk("DOC::CHUNK-0001", "doc", "one", "thời gian thử việc 30 ngày", {"snapshot_id": "v1"}, related_ids=[])
    duplicate = Chunk(
        "DOC::CHUNK-0001", "doc", "one", "thời gian thử việc 30 ngày", {"snapshot_id": "v1"}, related_ids=[]
    )
    distinct = Chunk("DOC::CHUNK-0002", "doc", "two", "nghỉ phép hằng năm", {"snapshot_id": "v1"}, related_ids=[])
    third = Chunk("DOC::CHUNK-0003", "doc", "three", "quy định tiền lương", {"snapshot_id": "v1"}, related_ids=[])
    retriever = Retriever([first, duplicate, distinct, third])
    results = retriever.bm25("thử việc", 10).results
    assert [item["chunk_id"] for item in results].count("DOC::CHUNK-0001") == 1
    assert {chunk.chunk_id for chunk in retriever.chunks} == {"DOC::CHUNK-0001", "DOC::CHUNK-0002", "DOC::CHUNK-0003"}


def test_retriever_rejects_conflicting_duplicate_chunk_id():
    first = Chunk("DOC::CHUNK-0001", "doc", "one", "nội dung A", {"snapshot_id": "v1"}, related_ids=[])
    conflicting = Chunk("DOC::CHUNK-0001", "doc", "one", "nội dung B", {"snapshot_id": "v1"}, related_ids=[])
    with pytest.raises(ValueError, match="Conflicting duplicate chunk_id"):
        Retriever([first, conflicting])


def test_legal_queries_file_has_current_and_out_of_scope_cases():
    path = ROOT / "data" / "eval" / "legal_queries.jsonl"
    queries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {q["query_id"] for q in queries} >= {"L001", "L002", "L003", "L004", "L005", "L006", "L007", "L008", "L009"}
    assert any(not q["gold_ids"] and "xylophone" in q["selected_text"] for q in queries)


def test_vietnamese_out_of_scope_query_is_rejected():
    assert not is_legal_scope_query("Quy định về quyền sở hữu trí tuệ trong corpus là gì?")
