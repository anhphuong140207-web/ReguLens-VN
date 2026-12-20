"""Bounded Gemini request policy shared by analysis and pre-evaluation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class GeminiRequestError(RuntimeError):
    error_code: str
    provider: str
    model: str
    user_message: str
    retry_after_seconds: int | None = None

    def __str__(self) -> str:
        return self.user_message

    def as_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "error_code": self.error_code,
            "provider": self.provider,
            "model": self.model,
            "user_message": self.user_message,
        }
        if self.retry_after_seconds is not None:
            value["retry_after_seconds"] = self.retry_after_seconds
        return value


def _setting(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        return max(minimum, min(maximum, float(os.getenv(name, str(default)))))
    except (TypeError, ValueError):
        return default


def request_timeout_ms() -> int:
    return int(_setting("GEMINI_REQUEST_TIMEOUT_SECONDS", 60.0, 1.0, 180.0) * 1000)


def total_timeout_seconds() -> float:
    return _setting("GEMINI_TOTAL_TIMEOUT_SECONDS", 120.0, 1.0, 300.0)


def retry_attempts() -> int:
    return int(_setting("GEMINI_API_RETRY_ATTEMPTS", 2.0, 1.0, 3.0))


def retry_base_seconds() -> float:
    return _setting("GEMINI_RETRY_BASE_SECONDS", 0.5, 0.0, 5.0)


def retry_max_delay_seconds() -> float:
    return _setting("GEMINI_RETRY_MAX_DELAY_SECONDS", 3.0, 0.0, 10.0)


def sdk_http_options() -> Any:
    """Disable SDK-level retries; application policy owns retry decisions."""
    from google.genai import types

    return types.HttpOptions(
        timeout=request_timeout_ms(),
        retry_options=types.HttpRetryOptions(
            attempts=1,
            initial_delay=0,
            max_delay=0,
            exp_base=2,
            jitter=0,
        ),
    )


def create_client(genai_module: Any, api_key: str) -> Any:
    # The fallback keeps the unit-test seam compatible with lightweight fake
    # clients while the real SDK always receives bounded HttpOptions.
    try:
        return genai_module.Client(api_key=api_key, http_options=sdk_http_options())
    except (TypeError, ImportError) as exc:
        if isinstance(exc, ImportError):
            return genai_module.Client(api_key=api_key)
        if "http_options" not in str(exc):
            raise
        return genai_module.Client(api_key=api_key)


def _status_code(exc: BaseException) -> int | None:
    for value in (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    return None


def retry_after_seconds(exc: BaseException) -> int | None:
    text = str(exc)
    match = re.search(r"retry[- ]after(?:\s*[:=]|\s+)(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"retryDelay[^0-9]*(\d+)s", text, flags=re.IGNORECASE)
    if not match:
        return None
    return max(0, int(float(match.group(1))))


def classify_error(exc: BaseException, model: str) -> GeminiRequestError:
    text = f"{type(exc).__name__}: {exc}".lower()
    code = _status_code(exc)
    is_429 = code == 429 or "429" in text or "resource_exhausted" in text or "resource exhausted" in text
    daily = any(
        marker in text
        for marker in (
            "perday",
            "per_day",
            "per day",
            "daily",
            "requestsperday",
            "quota exhausted",
            "quota_exhausted",
        )
    )
    retry_after = retry_after_seconds(exc)
    if is_429 and daily:
        return GeminiRequestError(
            "QUOTA_EXHAUSTED",
            "gemini",
            model,
            "Gemini đã hết quota theo ngày. Hãy thử lại sau khi quota được cấp lại.",
            retry_after,
        )
    if is_429:
        return GeminiRequestError(
            "RATE_LIMITED",
            "gemini",
            model,
            "Gemini đang giới hạn tần suất tạm thời. Hệ thống sẽ thử lại trong thời gian ngắn.",
            retry_after,
        )
    if code in {401, 403} or any(
        marker in text for marker in ("unauthorized", "authentication", "invalid api key", "api key not valid")
    ):
        return GeminiRequestError(
            "AUTH_ERROR",
            "gemini",
            model,
            "Gemini chưa được xác thực hoặc không có quyền truy cập model.",
        )
    if code in {408, 500, 502, 503, 504} or any(
        marker in text for marker in ("unavailable", "temporarily", "server error")
    ):
        return GeminiRequestError(
            "TRANSIENT_PROVIDER_ERROR",
            "gemini",
            model,
            "Gemini đang tạm thời không khả dụng. Hệ thống sẽ thử lại trong thời gian ngắn.",
            retry_after,
        )
    if isinstance(exc, TimeoutError) or "timeout" in text or "timed out" in text:
        return GeminiRequestError(
            "TIMEOUT",
            "gemini",
            model,
            "Gemini phản hồi quá thời gian cho phép. Bạn có thể thử lại.",
        )
    return GeminiRequestError(
        "PROVIDER_ERROR",
        "gemini",
        model,
        "Gemini không thể hoàn tất yêu cầu. Bạn có thể thử lại.",
    )


def is_retryable(error: GeminiRequestError) -> bool:
    return error.error_code in {"RATE_LIMITED", "TRANSIENT_PROVIDER_ERROR", "TIMEOUT"}
