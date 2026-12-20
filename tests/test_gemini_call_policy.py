import json
import sys
import types
from types import SimpleNamespace

from src import analysis
from src.gemini_runtime import GeminiRequestError
from tests.test_review_integration import item, valid_report


def _payload():
    value = {
        "status": "review",
        "assessment": valid_report("LAW-CALL", "Điều 25 quy định thời gian thử việc."),
        "propositions": [
            {
                "claim_id": "CALL-1",
                "claim": "Mệnh đề thử nghiệm",
                "comment": "Đã đối chiếu đầy đủ với nguồn.",
                "status": "no_violation_found",
                "evidence_ids": ["LAW-CALL"],
            }
        ],
        "citations": [{"chunk_id": "LAW-CALL", "quote": "Điều 25 quy định thời gian thử việc."}],
        "missing_context": [],
        "next_questions": [],
    }
    value["analysis_schema"] = {
        "document_id": "test",
        "analysis_status": "completed",
        "claims": [
            {
                "claim_id": "CALL-1",
                "original_text": "Mệnh đề thử nghiệm",
                "compliance_status": "no_violation_found",
                "detailed_analysis": "Đã đối chiếu đầy đủ với nguồn.",
                "evidence_refs": ["LAW-CALL"],
                "risks": [],
                "recommendations": [],
            }
        ],
        "risks": [],
        "recommendations": [],
        "missing_information": [],
    }
    return value


def test_daily_quota_calls_provider_once_and_returns_structured_error(monkeypatch):
    calls = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    fake_genai = types.ModuleType("google.genai")
    monkeypatch.setattr(fake_genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()), raising=False)
    fake_google = types.ModuleType("google")
    monkeypatch.setattr(fake_google, "genai", fake_genai, raising=False)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_RETRY_ATTEMPTS", "3")
    analysis._GEMINI_QUOTA_UNTIL = 0

    result = analysis.generate_review(
        "Điều 25. Chính sách thử việc.",
        {},
        [item("LAW-CALL", "Điều 25 quy định thời gian thử việc.")],
        document_id="quota-test",
    )
    assert len(calls) == 1
    assert result["error"]["error_code"] == "QUOTA_EXHAUSTED"
    assert result["error"]["provider"] == "gemini"
    assert result["assessment"] is None

    second = analysis.generate_review(
        "Điều 25. Chính sách thử việc.",
        {},
        [item("LAW-CALL", "Điều 25 quy định thời gian thử việc.")],
        document_id="quota-test-2",
    )
    assert len(calls) == 1
    assert second["error"]["error_code"] == "QUOTA_EXHAUSTED"
    analysis._GEMINI_QUOTA_UNTIL = 0


def test_temporary_429_retries_with_bounded_app_policy(monkeypatch):
    calls = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay 1s")
            return SimpleNamespace(
                text=json.dumps(_payload(), ensure_ascii=False), candidates=[SimpleNamespace(finish_reason="STOP")]
            )

    fake_genai = types.ModuleType("google.genai")
    monkeypatch.setattr(fake_genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()), raising=False)
    fake_google = types.ModuleType("google")
    monkeypatch.setattr(fake_google, "genai", fake_genai, raising=False)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_RETRY_ATTEMPTS", "2")
    monkeypatch.setenv("GEMINI_RETRY_MAX_DELAY_SECONDS", "0")
    analysis._GEMINI_QUOTA_UNTIL = 0

    result = analysis.generate_review(
        "Điều 25. Chính sách thử việc.",
        {},
        [item("LAW-CALL", "Điều 25 quy định thời gian thử việc.")],
        document_id="rate-limit-test",
    )
    assert len(calls) == 2
    assert result["analysis_status"] == "success"


def test_timeout_returns_user_safe_error_without_raw_exception(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(
        analysis,
        "_generate_with_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("socket internals")),
    )
    result = analysis.generate_review(
        "Điều 25. Chính sách thử việc.",
        {},
        [item("LAW-CALL", "Điều 25 quy định thời gian thử việc.")],
        document_id="timeout-test",
    )
    assert result["error"]["error_code"] == "TIMEOUT"
    assert "socket internals" not in result["missing_context"][0]


def test_same_analysis_click_is_cached_and_provider_called_once(monkeypatch):
    calls = {"count": 0}

    def fake_generate(*args, **kwargs):
        calls["count"] += 1
        return _payload()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(analysis, "_generate_with_gemini", fake_generate)
    text = "Điều 25. Nội dung cache click liên tục."
    evidence = [item("LAW-CALL", "Điều 25 quy định thời gian thử việc.")]
    first = analysis.generate_review(text, {}, evidence, document_id="cache-test", idempotency_key="same-click")
    second = analysis.generate_review(text, {}, evidence, document_id="cache-test", idempotency_key="same-click")
    assert first["analysis_status"] == "success"
    assert second["analysis_status"] == "success"
    assert second["cache_hit"] is True
    assert calls["count"] == 1


def test_configured_fallback_model_is_limited_and_keeps_same_schema(monkeypatch):
    calls = []

    def fake_generate(*args, **kwargs):
        model = kwargs["model_override"]
        calls.append(model)
        if model == "primary-model":
            raise GeminiRequestError("RATE_LIMITED", "gemini", model, "temporary")
        return _payload()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "primary-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "fallback-model,unused-model")
    monkeypatch.setenv("GEMINI_ALLOW_MODEL_FALLBACK", "true")
    monkeypatch.setenv("GEMINI_MAX_FALLBACKS", "1")
    monkeypatch.setattr(analysis, "_generate_with_gemini", fake_generate)
    result = analysis.generate_review(
        "Điều 25. Nội dung fallback.",
        {},
        [item("LAW-CALL", "Điều 25 quy định thời gian thử việc.")],
        document_id="fallback-test",
    )
    assert calls == ["primary-model", "fallback-model"]
    assert result["analysis_status"] == "success"
    assert result["analysis_schema"]["claims"]
