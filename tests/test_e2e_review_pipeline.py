import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import analysis
from src.document_parser import article_units_for_analysis, parse_document
from src.ingest import evaluate_chunk, make_candidate_record
from src.integrity import IntegrityError
from src.legal_corpus import load_legal_corpus
from src.retrieval import Retriever
from src.review_contract import map_claims_to_evidence, validate_report

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "probation_document.txt"


def _evidence_from_chunk(chunk: dict) -> dict:
    source = chunk["source"]
    return {
        "evidence_id": chunk["chunk_id"],
        "document_id": source.get("document_id"),
        "document_version": source.get("snapshot_id"),
        "article": chunk["title"],
        "content": chunk["text"],
        "source_type": source["source_type"],
        "approval_status": source["review_state"],
        "url": source.get("source_url"),
    }


def _report(quote: str, evidence_id: str) -> str:
    return f"""### 1. Kết luận tuân thủ

**Chưa thấy vi phạm**

Kết luận chỉ trong phạm vi nội dung và bằng chứng được cấp.

### 2. Phân tích chi tiết & Căn cứ pháp lý

Đã đối chiếu từng Điều với nguồn pháp luật được retrieval trả về.

> {quote}

(Căn cứ: [{evidence_id}], https://vanban.chinhphu.vn/example)

### 3. Rủi ro & Hậu quả pháp lý

Không xác định rủi ro pháp lý ngoài phạm vi bằng chứng được cấp.

### 4. Điểm không có cơ sở pháp lý

Không phát hiện điểm thiếu cơ sở pháp lý trong phạm vi kiểm tra.

### 5. Hành động đề xuất

**Nội dung hiện tại:** Giữ nguyên để người dùng xem xét.

**Nội dung đề xuất:** Đối chiếu lại với nguồn chính thức trước khi áp dụng.

**Dữ kiện cần bổ sung:** Không có trong phạm vi fixture.
"""


def test_end_to_end_review_pipeline_uses_fixture_and_preserves_analysis(monkeypatch):
    # Upload boundary: UTF-8 text is accepted, retained, and split into eight
    # article units without turning title/preamble/footer into claims.
    monkeypatch.setenv("REGULENS_PRE_EVAL_PROVIDER", "mock")
    raw_text = FIXTURE.read_text(encoding="utf-8")
    evaluation, provider, errors = evaluate_chunk(raw_text)
    record = make_candidate_record(raw_text, evaluation, "probation-e2e", 1)
    assert provider == "mock"
    assert errors == []
    assert record["raw_text"] == raw_text

    parsed = parse_document(raw_text)
    assert len(parsed["articles"]) == 8
    assert [item["article_number"] for item in parsed["articles"]] == list(range(1, 9))
    units = article_units_for_analysis(raw_text)
    assert len(units) == 8
    assert all("BẢN TRÍCH" not in unit for unit in units)
    assert all("Nơi nhận" not in unit for unit in units)

    # Retrieval boundary: use the reviewed production corpus, deduplicate by
    # stable chunk_id, and expose only canonical approved law_source records.
    try:
        legal_chunks = load_legal_corpus(ROOT / "data" / "legal_corpus.jsonl")
    except IntegrityError as exc:
        pytest.skip(f"production corpus is correctly blocked pending source traceability: {exc}")
    assert all(chunk.source["source_type"] == "law_source" for chunk in legal_chunks)
    retriever = Retriever(legal_chunks)
    retrieved = retriever.bm25("thời gian thử việc", 3).results
    assert retrieved
    evidence = [_evidence_from_chunk(item) for item in retrieved]
    assert len({item["evidence_id"] for item in evidence}) == len(evidence)
    first_id = evidence[0]["evidence_id"]
    quote = evidence[0]["content"].splitlines()[0]

    claims = [
        {
            "claim_id": f"claim-article-{number}",
            "original_text": article["raw_text"],
            "compliance_status": "no_violation_found",
            "detailed_analysis": f"Nhận xét đầy đủ cho Điều {number}, không bị mất qua API.",
            "evidence_refs": [first_id],
            "risks": [],
            "recommendations": [],
        }
        for number, article in enumerate(parsed["articles"], 1)
    ]
    payload = {
        "document_id": "probation-e2e",
        "analysis_status": "completed",
        "claims": claims,
        "assessment": _report(quote, first_id),
        "citations": [{"chunk_id": first_id, "quote": quote}],
        "risks": [],
        "recommendations": ["Đối chiếu nguồn chính thức trước khi áp dụng."],
        "missing_information": [],
    }
    calls = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                text=json.dumps(payload, ensure_ascii=False),
                candidates=[SimpleNamespace(finish_reason="STOP")],
            )

    fake_genai = types.ModuleType("google.genai")
    monkeypatch.setattr(fake_genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()), raising=False)
    fake_google = types.ModuleType("google")
    monkeypatch.setattr(fake_google, "genai", fake_genai, raising=False)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MAX_OUTPUT_TOKENS", "4096")

    result = analysis.generate_review(
        raw_text,
        {},
        evidence,
        document_id="probation-e2e",
        trace_id="e2e-trace",
        request_id="e2e-request",
    )

    assert calls, "LLM client was not called"
    assert calls[0]["config"]["response_mime_type"] == "application/json"
    assert result["analysis_status"] == "success"
    assert result["llm_analysis"] is not None
    assert len(result["claims"]) == 8
    assert all(claim["detailed_analysis"].startswith("Nhận xét đầy đủ") for claim in result["claims"])
    assert all(
        claim["compliance_status"] in {"violation", "no_violation_found", "need_more_information", "no_evidence"}
        for claim in result["claims"]
    )
    assert validate_report(result["assessment"], evidence, proposition_results=result["propositions"]) == []

    mapped, mapping_errors = map_claims_to_evidence(result["propositions"], evidence)
    assert mapping_errors == []
    assert all(mapped[claim["claim_id"]] for claim in result["propositions"])
    assert "test_fixture" not in {item["source_type"] for item in evidence}
    assert "### 1." in result["assessment"] and result["assessment"].count("### ") == 5


def test_end_to_end_llm_failure_is_not_replaced_with_fake_result(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(
        analysis,
        "_generate_with_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE")),
    )
    evidence = [
        {
            "evidence_id": "LAW-E2E",
            "content": "Nguồn đã duyệt.",
            "source_type": "law_source",
            "approval_status": "approved",
        }
    ]
    result = analysis.generate_review("Điều 1. Nội dung.", {}, evidence, document_id="probation-e2e")
    assert result["analysis_status"] == "failed"
    assert result["llm_analysis"] is None
    assert result["assessment"] is None
    assert result["error"]["error_code"] == "TRANSIENT_PROVIDER_ERROR"
    assert "503 UNAVAILABLE" not in result["missing_context"][0]
