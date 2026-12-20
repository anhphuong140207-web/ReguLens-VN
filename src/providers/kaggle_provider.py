"""Kaggle Model Proxy provider backed by kaggle_benchmarks.llms."""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

logger = logging.getLogger(__name__)


class LLMProvider:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class KaggleProvider(LLMProvider):
    def __init__(self, *, model: str | None = None, timeout: float | None = None):
        self.model = (model or os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT", "")).strip()
        # Keep the UI responsive when the proxy/provider stalls. Override via
        # KAGGLE_REQUEST_TIMEOUT_SECONDS for slower models.
        self.timeout = timeout or float(os.getenv("KAGGLE_REQUEST_TIMEOUT_SECONDS", "30"))

    def generate(self, prompt: str) -> str:
        try:
            import kaggle_benchmarks as kbench

            available = sorted(kbench.llms.keys())
            if not self.model:
                raise RuntimeError("KAGGLE_MODEL/LLM_DEFAULT is not configured")
            if self.model not in kbench.llms:
                raise RuntimeError(f"Kaggle model unavailable: {self.model}; available={available}")

            executor = ThreadPoolExecutor(max_workers=1)

            def invoke() -> object:
                sink = StringIO()
                ui_handler = getattr(getattr(kbench, "config", None), "ui_handler", None)
                previous_output = getattr(ui_handler, "_output", None)
                try:
                    if ui_handler is not None and previous_output is not None:
                        ui_handler._output = sink
                    with redirect_stdout(sink), redirect_stderr(sink):
                        return kbench.llms[self.model].prompt(prompt)
                finally:
                    if ui_handler is not None and previous_output is not None:
                        ui_handler._output = previous_output

            future = executor.submit(invoke)
            try:
                response = future.result(timeout=self.timeout)
                executor.shutdown(wait=True)
            except FutureTimeoutError as exc:
                future.cancel()
                # Do not let Executor.__exit__ wait for a stalled provider call.
                executor.shutdown(wait=False, cancel_futures=True)
                raise TimeoutError(f"Kaggle inference timed out after {self.timeout}s") from exc
            except Exception:
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            response_type = type(response).__name__
            if isinstance(response, str):
                raw_text = response
            elif isinstance(response, dict):
                raw_text = json.dumps(response, ensure_ascii=False)
            else:
                raw_text = getattr(response, "text", None) or getattr(response, "content", None)
                if not isinstance(raw_text, str):
                    raw_text = str(response)
            if os.getenv("DEBUG_LLM", "false").lower() in {"1", "true", "yes"}:
                logger.debug("kaggle_raw_response type=%s repr=%r content=%s", response_type, response, raw_text)
            if not raw_text.strip():
                raise RuntimeError("Kaggle returned an empty response")
            return raw_text
        except Exception as exc:
            logger.exception(
                "kaggle_generate_failed provider=kaggle model=%s exception_type=%s message=%s",
                self.model,
                type(exc).__name__,
                str(exc)[:1000],
            )
            raise
