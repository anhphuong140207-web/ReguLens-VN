"""Small adapter around the Kaggle benchmark provider used by the app."""

from __future__ import annotations

import json
import os
from time import perf_counter
from typing import Any

from .kaggle_provider import KaggleProvider


class KaggleAdapterError(RuntimeError):
    """Provider failure with stable fields for the UI and logs."""

    def __init__(self, error_code: str, model: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.model = model


def _parse_response(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("Kaggle response must be a JSON object")
    return value


def generate(
    *,
    system_prompt: str,
    selected_text: str,
    evidence_bundle: list[dict[str, Any]],
    generation_config: dict[str, Any],
    allowed_evidence_ids: set[str],
    document_id: str,
) -> dict[str, Any]:
    """Generate one JSON report and return the common provider envelope."""
    model = (os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT") or "").strip()
    prompt = f"""{system_prompt}

selected_text: {selected_text}
known_facts: {json.dumps(generation_config.get("known_facts") or {}, ensure_ascii=False)}
evidence:
{chr(10).join(f"[{item.get('chunk_id', '')}] {item.get('text', '')}" for item in evidence_bundle)}
allowed_evidence_ids: {json.dumps(sorted(allowed_evidence_ids), ensure_ascii=False)}
document_id: {document_id}"""
    started = perf_counter()
    try:
        raw = KaggleProvider(model=model).generate(prompt)
        content = _parse_response(raw)
    except Exception as exc:
        raise KaggleAdapterError("KAGGLE_PROVIDER_ERROR", model, str(exc)) from exc
    return {
        "content": content,
        "provider": "kaggle",
        "model": model,
        "latency_ms": round((perf_counter() - started) * 1000, 2),
        "usage": {},
    }
