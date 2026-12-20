"""Unified multi-provider LLM router (Groq, Kaggle Model Proxy, Gemini) with retry & fallback.

- Reads credentials strictly from environment variables (.env / .env.kaggle); never hardcodes keys.
- Never returns mock responses in place of real inference.
- Fixes temperature=0 for deterministic benchmark parity.
- Tracks provider, model, latency, token usage, and every fallback event transparently.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import time
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import httpx

logger = logging.getLogger(__name__)
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass
class LLMCallResult:
    text: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    fallback_events: list[dict[str, str]] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.text and not self.error)


def _redact(msg: str) -> str:
    return re.sub(r"(?i)(api[_-]?key|authorization|bearer|token)\s*[:=]?\s*\S+", r"\1=<redacted>", str(msg))


class MultiProviderLLMRouter:
    """Routes LLM generation across Groq, Kaggle Model Proxy, and Gemini with bounded retries."""

    def __init__(
        self,
        *,
        primary_provider: str | None = None,
        groq_model: str | None = None,
        groq_fallback_models: list[str] | None = None,
        kaggle_model: str | None = None,
        gemini_model: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries_per_target: int = 3,
        strict_single_model: bool = False,
    ) -> None:
        self.primary_provider = (primary_provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
        self.groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model = (groq_model or os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")).strip()
        self.groq_fallback_models = (
            list(groq_fallback_models)
            if groq_fallback_models is not None
            else [m for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b") if m != self.groq_model]
        )
        self.kaggle_model = (kaggle_model or os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT", "")).strip()
        self.gemini_api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        self.gemini_model = (gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")).strip()
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries_per_target = max(1, int(max_retries_per_target))
        self.strict_single_model = strict_single_model
        self._http = httpx.Client(timeout=httpx.Timeout(connect=10.0, read=self.timeout_seconds, write=10.0, pool=10.0))
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_fallback_events: list[dict[str, str]] = []
        self._last_remaining_tokens = 8000
        self._last_total_tokens = 0
        self._last_call_end = 0.0
        self._exhausted_targets: set[tuple[str, str]] = set()

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._http.close()

    def _build_chain(self) -> list[tuple[str, str]]:
        """Return ordered (provider, model) targets prioritizing configured free providers."""
        chain: list[tuple[str, str]] = []
        if self.primary_provider == "kaggle":
            if self.kaggle_model:
                chain.append(("kaggle", self.kaggle_model))
            if not self.strict_single_model:
                if self.groq_api_key:
                    chain.append(("groq", self.groq_model))
                    for fm in self.groq_fallback_models:
                        chain.append(("groq", fm))
                if self.gemini_api_key:
                    chain.append(("gemini", self.gemini_model))
        elif self.primary_provider == "gemini":
            if self.gemini_api_key:
                chain.append(("gemini", self.gemini_model))
            if not self.strict_single_model:
                if self.groq_api_key:
                    chain.append(("groq", self.groq_model))
                    for fm in self.groq_fallback_models:
                        chain.append(("groq", fm))
                if self.kaggle_model:
                    chain.append(("kaggle", self.kaggle_model))
        else:
            # Default: Groq primary (verified live free tier), optional Groq fallback models -> Gemini -> Kaggle
            if self.groq_api_key:
                chain.append(("groq", self.groq_model))
                if not self.strict_single_model:
                    for fm in self.groq_fallback_models:
                        chain.append(("groq", fm))
            if not self.strict_single_model:
                if self.gemini_api_key:
                    chain.append(("gemini", self.gemini_model))
                if self.kaggle_model and os.getenv("MODEL_PROXY_API_KEY", "").strip():
                    chain.append(("kaggle", self.kaggle_model))
        # Deduplicate preserving order
        dedup: list[tuple[str, str]] = []
        for pair in chain:
            if pair not in dedup:
                dedup.append(pair)
        return dedup

    def _call_groq(self, model: str, prompt: str, *, max_tokens: int, json_mode: bool) -> tuple[str, float, int, int]:
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "low")
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries_per_target + 1):
            t0 = perf_counter()
            try:
                resp = self._http.post(
                    GROQ_CHAT_URL,
                    headers={"Authorization": f"Bearer {self.groq_api_key}"},
                    json=payload,
                )
                lat_ms = (perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    txt = (data["choices"][0]["message"].get("content") or "").strip()
                    usage = data.get("usage") or {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    rem_tok = int(resp.headers.get("x-ratelimit-remaining-tokens", "5000") or 5000)
                    self._last_remaining_tokens = rem_tok
                    self._last_total_tokens = pt + ct
                    self._last_call_end = perf_counter()
                    if not txt:
                        last_exc = RuntimeError(f"Groq/{model} returned empty content")
                        time.sleep(0.8)
                        continue
                    return txt, lat_ms, pt, ct
                if resp.status_code == 429:
                    body = resp.text[:300]
                    # If daily token/request limit exhausted, bail out immediately so fallback triggers cleanly
                    if "per day" in body.lower() or "tpd" in body.lower() or "rpd" in body.lower():
                        raise RuntimeError(f"Groq/{model} HTTP 429 daily quota exhausted: {_redact(body)}")
                    ra = resp.headers.get("retry-after")
                    cap = 35.0 if self.strict_single_model else 12.0
                    wait_s = float(ra) + 1.5 if (ra and ra.replace(".", "", 1).isdigit()) else min(8.0 * attempt, cap)
                    last_exc = RuntimeError(f"Groq/{model} HTTP 429 rate limited")
                    if attempt < self.max_retries_per_target:
                        time.sleep(min(wait_s, cap))
                        continue
                    raise last_exc
                if resp.status_code in {500, 502, 503, 504}:
                    last_exc = RuntimeError(f"Groq/{model} HTTP {resp.status_code}")
                    if attempt < self.max_retries_per_target:
                        time.sleep(min(1.5 * attempt, 5.0))
                        continue
                    raise last_exc
                raise RuntimeError(f"Groq/{model} HTTP {resp.status_code}: {_redact(resp.text[:250])}")
            except httpx.TimeoutException as exc:
                last_exc = TimeoutError(f"Groq/{model} timed out after {self.timeout_seconds}s")
                if attempt < self.max_retries_per_target:
                    time.sleep(1.0 * attempt)
                    continue
                raise last_exc from exc
            except Exception as exc:
                last_exc = exc
                if (
                    attempt >= self.max_retries_per_target
                    or "daily quota" in str(exc).lower()
                    or "http 401" in str(exc).lower()
                ):
                    raise
                time.sleep(1.0 * attempt)
        raise last_exc or RuntimeError(f"Groq/{model} failed")

    def _call_kaggle(self, model: str, prompt: str) -> tuple[str, float, int, int]:
        from .kaggle_provider import KaggleProvider

        t0 = perf_counter()
        raw = KaggleProvider(model=model, timeout=min(self.timeout_seconds, 15.0)).generate(prompt)
        lat_ms = (perf_counter() - t0) * 1000.0
        return raw.strip(), lat_ms, 0, 0

    def _call_gemini(self, model: str, prompt: str, *, max_tokens: int) -> tuple[str, float, int, int]:
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        from google import genai
        from google.genai import types

        t0 = perf_counter()
        client = genai.Client(api_key=self.gemini_api_key)
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_tokens),
        )
        lat_ms = (perf_counter() - t0) * 1000.0
        txt = (getattr(resp, "text", None) or "").strip()
        if not txt:
            raise RuntimeError(f"Gemini/{model} returned empty response")
        meta = getattr(resp, "usage_metadata", None)
        pt = int(getattr(meta, "prompt_token_count", 0) or 0)
        ct = int(getattr(meta, "candidates_token_count", 0) or 0)
        return txt, lat_ms, pt, ct

    def generate(self, prompt: str, *, max_tokens: int = 900, json_mode: bool = True) -> LLMCallResult:
        chain = self._build_chain()
        if not chain:
            return LLMCallResult(
                text="",
                provider="none",
                model="none",
                latency_ms=0.0,
                error="No configured LLM provider available (GROQ_API_KEY / GEMINI_API_KEY / KAGGLE_MODEL missing)",
            )
        fallbacks: list[dict[str, str]] = []
        last_err = ""
        for idx, (prov, model) in enumerate(chain):
            if (prov, model) in self._exhausted_targets:
                continue
            try:
                if prov == "groq":
                    txt, lat_ms, pt, ct = self._call_groq(model, prompt, max_tokens=max_tokens, json_mode=json_mode)
                elif prov == "kaggle":
                    txt, lat_ms, pt, ct = self._call_kaggle(model, prompt)
                elif prov == "gemini":
                    txt, lat_ms, pt, ct = self._call_gemini(model, prompt, max_tokens=max_tokens)
                else:
                    raise ValueError(f"Unknown provider: {prov}")
                self.total_calls += 1
                self.total_prompt_tokens += pt
                self.total_completion_tokens += ct
                return LLMCallResult(
                    text=txt,
                    provider=prov,
                    model=model,
                    latency_ms=round(lat_ms, 2),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    fallback_events=fallbacks,
                )
            except Exception as exc:
                err_msg = _redact(f"{type(exc).__name__}: {exc}")[:260]
                last_err = err_msg
                if "daily quota exhausted" in err_msg.lower() or "401" in err_msg:
                    self._exhausted_targets.add((prov, model))
                event = {"failed_provider": prov, "failed_model": model, "reason": err_msg}
                if idx + 1 < len(chain):
                    event["next_provider"] = chain[idx + 1][0]
                    event["next_model"] = chain[idx + 1][1]
                fallbacks.append(event)
                self.total_fallback_events.append(event)
                logger.warning("llm_router_fallback %s", event)
        return LLMCallResult(
            text="",
            provider=chain[-1][0],
            model=chain[-1][1],
            latency_ms=0.0,
            fallback_events=fallbacks,
            error=last_err or "All configured LLM providers failed",
        )
