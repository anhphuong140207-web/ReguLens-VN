"""Small, privacy-safe tracing helpers for the review pipeline."""

from __future__ import annotations

import logging
import uuid
from typing import Any

LOGGER = logging.getLogger("regulens.pipeline")


def new_trace_context() -> tuple[str, str]:
    trace_id = uuid.uuid4().hex[:16]
    request_id = uuid.uuid4().hex[:16]
    return trace_id, request_id


def log_stage(stage: str, *, trace_id: str, request_id: str, **fields: Any) -> None:
    """Log metadata only; callers must not pass prompts, keys, or raw documents."""
    safe_fields = {
        key: value for key, value in fields.items() if key not in {"api_key", "prompt", "raw_text", "response_text"}
    }
    LOGGER.info("stage=%s trace_id=%s request_id=%s %s", stage, trace_id, request_id, safe_fields)
