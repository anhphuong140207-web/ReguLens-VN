import json
import sys
import types
from types import SimpleNamespace

from src import analysis, ingest
from tests.test_review_integration import item, valid_report


def test_truncated_response_retries_without_concatenating(monkeypatch, caplog):
    report = valid_report()
    payload = {
        "status": "review",
        "assessment": report,
        "propositions": [
            {
                "claim": "Chính sách thử việc",
                "comment": "Đã đối chiếu với evidence được cung cấp.",
                "status": "no_violation_found",
                "evidence_ids": ["LAW-1"],
            }
        ],
        "citations": [{"chunk_id": "LAW-1", "quote": "Điều 25 quy định thời gian thử việc."}],
        "missing_context": [],
        "next_questions": [],
    }
    responses = [
        SimpleNamespace(text=json.dumps(payload), candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")]),
        SimpleNamespace(text=json.dumps(payload), candidates=[SimpleNamespace(finish_reason="STOP")]),
    ]
    calls = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs["config"]["max_output_tokens"])
            return responses.pop(0)

    fake_genai = types.ModuleType("google.genai")
    monkeypatch.setattr(fake_genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()), raising=False)
    fake_google = types.ModuleType("google")
    monkeypatch.setattr(fake_google, "genai", fake_genai, raising=False)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setenv("GEMINI_RETRY_MAX_OUTPUT_TOKENS", "4096")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    caplog.set_level("INFO", logger="regulens.pipeline")
    result = analysis._generate_with_gemini(
        "Điều 25. Chính sách thử việc.",
        {},
        [item("LAW-1", "Điều 25 quy định thời gian thử việc.")],
        trace_id="trace-test",
        request_id="request-test",
    )

    assert calls == [2048, 4096]
    assert result["assessment"] == report
    assert "Lần đầu" not in result["assessment"]
    log_text = "\n".join(record.message for record in caplog.records)
    assert "stage=llm_request" in log_text
    assert "stage=llm_response" in log_text
    assert "stage=llm_parser" in log_text
    assert "trace-test" in log_text and "request-test" in log_text


def test_invalid_report_fails_closed_after_retry(monkeypatch):
    # Keep this Gemini-path test independent from a developer's local
    # LLM_PROVIDER setting (for example, GROQ in .env).
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    invalid = SimpleNamespace(
        text=json.dumps({"assessment": "### 1. incomplete"}),
        candidates=[SimpleNamespace(finish_reason="STOP")],
    )

    class FakeModels:
        def generate_content(self, **kwargs):
            return invalid

    fake_genai = types.ModuleType("google.genai")
    monkeypatch.setattr(fake_genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()), raising=False)
    fake_google = types.ModuleType("google")
    monkeypatch.setattr(fake_google, "genai", fake_genai, raising=False)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setenv("GEMINI_RETRY_MAX_OUTPUT_TOKENS", "4096")

    result = analysis.generate_review(
        "Điều 25. Chính sách thử việc.",
        {},
        [item("LAW-1", "Điều 25 quy định thời gian thử việc.")],
    )

    assert result["status"] == "llm_incomplete"
    assert result["assessment"] is None
    assert result["missing_context"]


def test_pre_evaluation_retries_transient_503(monkeypatch):
    calls = {"count": 0}
    expected = {
        "classification": "needs_review",
        "summary": "ok",
        "claims": [],
        "risk_flags": [],
        "recommended_action": "human_review",
        "confidence": 0.2,
    }

    def fake_evaluate(_text):
        calls["count"] += 1
        if calls["count"] < 3:
            raise RuntimeError("503 UNAVAILABLE: model is currently experiencing high demand")
        return expected

    monkeypatch.setattr(ingest, "_evaluate_gemini", fake_evaluate)
    monkeypatch.setattr(ingest.time, "sleep", lambda _seconds: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("REGULENS_PRE_EVAL_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_PRE_EVAL_RETRY_ATTEMPTS", "3")

    evaluation, provider, errors = ingest.evaluate_chunk("Điều 25. Nội dung thử việc.")

    assert calls["count"] == 3
    assert evaluation == expected
    assert provider == "gemini"
    assert errors == []


def test_pre_evaluation_does_not_hide_exhausted_503(monkeypatch):
    monkeypatch.setattr(
        ingest, "_evaluate_gemini", lambda _text: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE"))
    )
    monkeypatch.setattr(ingest.time, "sleep", lambda _seconds: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("REGULENS_PRE_EVAL_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_PRE_EVAL_RETRY_ATTEMPTS", "2")

    _evaluation, provider, errors = ingest.evaluate_chunk("Điều 25. Nội dung thử việc.")

    assert provider == "mock"
    assert len(errors) == 2
    assert all("503 UNAVAILABLE" in error for error in errors)


def test_retrieval_only_is_not_llm_analysis():
    result = analysis.retrieval_only_review([item("LAW-1", "Điều 25 quy định thời gian thử việc.")])

    assert result["analysis_status"] == "not_run"
    assert result["retrieval_result"]["status"] == "success"
    assert result["llm_analysis"] is None
    assert result["assessment"] is None


def test_llm_success_is_exposed_in_separate_schema(monkeypatch):
    payload = {
        "status": "review",
        "assessment": valid_report(),
        "propositions": [
            {
                "claim": "Mệnh đề",
                "comment": "Đã đối chiếu đầy đủ.",
                "status": "no_violation_found",
                "evidence_ids": ["LAW-1"],
            }
        ],
        "citations": [{"chunk_id": "LAW-1", "quote": "Điều 25 quy định thời gian thử việc."}],
        "missing_context": [],
        "next_questions": [],
    }
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(analysis, "_generate_with_gemini", lambda *args, **kwargs: payload)

    result = analysis.generate_review("Điều 25.", {}, [item("LAW-1", "Điều 25 quy định thời gian thử việc.")])

    assert result["analysis_status"] == "success"
    assert result["llm_analysis"]["propositions"][0]["comment"] == "Đã đối chiếu đầy đủ."


def test_llm_failed_has_no_legal_analysis(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(
        analysis,
        "_generate_with_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("API unavailable")),
    )

    result = analysis.generate_review("Điều 25.", {}, [item("LAW-1", "Điều 25 quy định thời gian thử việc.")])

    assert result["analysis_status"] == "failed"
    assert result["llm_analysis"] is None
    assert result["assessment"] is None


def test_partial_llm_result_is_not_presented_as_success(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(
        analysis,
        "_generate_with_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(analysis.IncompleteReportError("missing proposition comment")),
    )

    result = analysis.generate_review("Điều 25.", {}, [item("LAW-1", "Điều 25 quy định thời gian thử việc.")])

    assert result["analysis_status"] == "partial"
    assert result["status"] == "llm_incomplete"
    assert result["llm_analysis"] is None
