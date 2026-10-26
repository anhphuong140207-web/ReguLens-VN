from src.gemini_runtime import classify_error, is_retryable
from src.analysis import _prepare_evidence


def test_daily_quota_is_fail_fast_and_structured():
    error = classify_error(
        RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier retryDelay 3600s"),
        "gemini-flash-latest",
    )
    assert error.error_code == "QUOTA_EXHAUSTED"
    assert error.provider == "gemini"
    assert error.model == "gemini-flash-latest"
    assert error.retry_after_seconds == 3600
    assert not is_retryable(error)
    assert "quota" in error.user_message.lower()


def test_temporary_rate_limit_is_retryable_but_bounded():
    error = classify_error(RuntimeError("429 RESOURCE_EXHAUSTED retryDelay 2s"), "gemini-test")
    assert error.error_code == "RATE_LIMITED"
    assert error.retry_after_seconds == 2
    assert is_retryable(error)


def test_timeout_is_structured():
    error = classify_error(TimeoutError("request timed out"), "gemini-test")
    assert error.error_code == "TIMEOUT"
    assert error.retry_after_seconds is None


def test_prompt_evidence_is_deduplicated_and_unapproved_is_excluded():
    valid = {"evidence_id": "E1", "content": "law", "source_type": "law_source", "approval_status": "approved"}
    duplicate = dict(valid)
    pending = {"evidence_id": "E2", "content": "candidate", "source_type": "law_source", "approval_status": "pending"}
    assert _prepare_evidence([valid, duplicate, pending]) == [valid]
