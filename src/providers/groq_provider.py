"""Minimal Groq provider using the OpenAI-compatible API."""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class LLMProvider:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class GroqProvider(LLMProvider):
    def __init__(self, *, api_key: str | None = None, model: str | None = None, timeout: float | None = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "").strip()
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
        self.timeout = timeout or float(os.getenv("GROQ_REQUEST_TIMEOUT_SECONDS", "60"))
        try:
            self.max_output_tokens = max(256, int(os.getenv("GROQ_MAX_OUTPUT_TOKENS", "1400")))
        except ValueError:
            self.max_output_tokens = 1400

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.api_key,
                base_url=GROQ_BASE_URL,
                timeout=self.timeout,
                max_retries=0,
            )
            request = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": self.max_output_tokens,
            }
            # gpt-oss reasoning responses can fail Groq's JSON-mode validator;
            # the application validates/parses JSON after receiving text.
            if not self.model.startswith("openai/gpt-oss"):
                request["response_format"] = {"type": "json_object"}
            else:
                request["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "low")
            response = client.chat.completions.create(
                **request,
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("Groq returned an empty response")
            return content
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            safe_message = re.sub(
                r"(?i)(api[_-]?key|authorization|bearer|token)\s*[:=]?\s*\S+", r"\1=<redacted>", str(exc)
            )
            logger.exception(
                "groq_generate_failed provider=groq model=%s endpoint=%s status=%s exception_type=%s message=%s",
                self.model,
                GROQ_BASE_URL,
                status,
                type(exc).__name__,
                safe_message[:1000],
            )
            raise
