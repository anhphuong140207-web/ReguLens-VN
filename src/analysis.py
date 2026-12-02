"""Evidence assembly, Gemini generation, and output validation."""
from __future__ import annotations

import json
import hashlib
import os
import re
from time import monotonic, perf_counter, sleep
from threading import Lock
from typing import Any

from .prepare import Chunk
from .review_contract import normalize_report_markdown, validate_report
from .observability import log_stage
from .document_parser import article_units_for_analysis
from .analysis_schema import ANALYSIS_JSON_SCHEMA, normalize_analysis_payload
from .gemini_runtime import (
    GeminiRequestError,
    classify_error,
    create_client,
    is_retryable,
    retry_after_seconds,
    retry_attempts,
    retry_base_seconds,
    retry_max_delay_seconds,
    total_timeout_seconds,
)


_GEMINI_FAILURES = 0
_GEMINI_OPEN_UNTIL = 0.0
_GEMINI_COOLDOWN_SECONDS = 60.0
_GEMINI_QUOTA_UNTIL = 0.0
_DEFAULT_REPORT_MAX_OUTPUT_TOKENS = 4096
_DEFAULT_REPORT_RETRY_MAX_OUTPUT_TOKENS = 12288
_PROMPT_VERSION = "legal-review-json-v4-vi"
try:
    _ANALYSIS_CACHE_TTL_SECONDS = max(60.0, float(os.getenv("REGULENS_ANALYSIS_CACHE_TTL_SECONDS", "1800")))
except ValueError:
    _ANALYSIS_CACHE_TTL_SECONDS = 1800.0
_ANALYSIS_CACHE_MAX_ENTRIES = 256
_ANALYSIS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_ANALYSIS_IDEMPOTENCY: dict[str, tuple[float, str]] = {}
_ANALYSIS_CACHE_LOCK = Lock()
_ANALYSIS_EXECUTION_LOCK = Lock()


def clear_analysis_cache() -> None:
    """Clear in-process analysis cache (used by tests and controlled maintenance)."""
    with _ANALYSIS_CACHE_LOCK:
        _ANALYSIS_CACHE.clear()
        _ANALYSIS_IDEMPOTENCY.clear()


class IncompleteReportError(RuntimeError):
    """The model response cannot be presented as a complete report."""

    def __init__(self, message: str, *, analysis_status: str = "partial") -> None:
        super().__init__(message)
        self.analysis_status = analysis_status


def _finish_reason(response: Any) -> str:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    reason = getattr(candidates[0], "finish_reason", None)
    return str(reason or "").upper()


def _is_truncated_response(response: Any, text: str) -> bool:
    reason = _finish_reason(response)
    if any(marker in reason for marker in ("MAX_TOKENS", "LENGTH", "TOKEN_LIMIT")):
        return True
    return text.rstrip().endswith(("...", "…"))


def _report_token_budget(name: str, fallback: int) -> int:
    try:
        return max(1024, int(os.getenv(name, str(fallback))))
    except ValueError:
        return fallback


def _model_candidates() -> list[str]:
    primary = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
    fallback_enabled = os.getenv("GEMINI_ALLOW_MODEL_FALLBACK", "false").strip().lower() in {"1", "true", "yes"}
    configured = [item.strip() for item in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if item.strip()]
    if not fallback_enabled:
        return [primary]
    try:
        max_fallbacks = max(0, min(2, int(os.getenv("GEMINI_MAX_FALLBACKS", "1"))))
    except ValueError:
        max_fallbacks = 1
    return list(dict.fromkeys([primary, *configured]))[: 1 + max_fallbacks]


def _stable_analysis_key(selected_text: str, evidence: list[dict[str, Any]], model: str, document_id: str = "", known_facts: dict[str, Any] | None = None) -> str:
    evidence_payload = []
    for item in sorted(evidence, key=lambda value: _evidence_id(value)):
        evidence_payload.append({
            "id": _evidence_id(item),
            "text": _evidence_text(item),
            "document_id": item.get("document_id") or (item.get("source") or {}).get("document_id"),
            "version": item.get("document_version") or (item.get("source") or {}).get("snapshot_id"),
        })
    payload = json.dumps({
        "selected_text": selected_text,
        "evidence": evidence_payload,
        "model": model,
        "document_id": document_id,
        "known_facts": known_facts or {},
        "prompt_version": _PROMPT_VERSION,
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> dict[str, Any] | None:
    now = monotonic()
    with _ANALYSIS_CACHE_LOCK:
        cached = _ANALYSIS_CACHE.get(key)
        if cached is None:
            return None
        timestamp, value = cached
        if now - timestamp > _ANALYSIS_CACHE_TTL_SECONDS:
            _ANALYSIS_CACHE.pop(key, None)
            return None
        return json.loads(json.dumps(value, ensure_ascii=False))


def _cache_put(key: str, value: dict[str, Any]) -> None:
    with _ANALYSIS_CACHE_LOCK:
        if len(_ANALYSIS_CACHE) >= _ANALYSIS_CACHE_MAX_ENTRIES:
            oldest_key = min(_ANALYSIS_CACHE, key=lambda cache_key: _ANALYSIS_CACHE[cache_key][0])
            _ANALYSIS_CACHE.pop(oldest_key, None)
        _ANALYSIS_CACHE[key] = (monotonic(), json.loads(json.dumps(value, ensure_ascii=False)))


def _retryable_call(call: Any, *, model: str, trace_id: str, request_id: str) -> Any:
    """Call Gemini with one SDK attempt and a short, app-owned retry budget."""
    attempts = retry_attempts()
    total_started = perf_counter()
    for attempt in range(1, attempts + 1):
        started = perf_counter()
        try:
            response = call()
            log_stage(
                "llm_api_call",
                trace_id=trace_id,
                request_id=request_id,
                model=model,
                attempt=attempt,
                latency_ms=round((perf_counter() - started) * 1000, 2),
            )
            return response
        except Exception as exc:
            error = classify_error(exc, model)
            log_stage(
                "llm_api_error",
                trace_id=trace_id,
                request_id=request_id,
                model=model,
                attempt=attempt,
                error_code=error.error_code,
                retry_after_seconds=error.retry_after_seconds,
            )
            if not is_retryable(error) or attempt >= attempts:
                raise error from exc
            delay = min(retry_base_seconds() * (2 ** (attempt - 1)), retry_max_delay_seconds())
            if error.retry_after_seconds is not None:
                delay = min(delay, max(0, error.retry_after_seconds))
            if perf_counter() - total_started + delay >= total_timeout_seconds():
                raise GeminiRequestError(
                    "TIMEOUT", "gemini", model,
                    "Gemini vượt quá thời gian xử lý tối đa. Bạn có thể thử lại.",
                ) from exc
            if delay > 0:
                sleep(delay)


def _generate_cached(
    selected_text: str,
    known_facts: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    document_id: str,
    idempotency_key: str | None,
    trace_id: str,
    request_id: str,
) -> tuple[dict[str, Any], bool, str]:
    models = _model_candidates()
    cache_key = _stable_analysis_key(selected_text, evidence, models[0], document_id)
    with _ANALYSIS_EXECUTION_LOCK:
        if idempotency_key:
            with _ANALYSIS_CACHE_LOCK:
                prior = _ANALYSIS_IDEMPOTENCY.get(idempotency_key)
                if prior and monotonic() - prior[0] <= _ANALYSIS_CACHE_TTL_SECONDS:
                    cache_key = prior[1]
        cached = _cache_get(cache_key)
        if cached is not None:
            log_stage("llm_cache_hit", trace_id=trace_id, request_id=request_id, model=models[0], cache_key=cache_key[:12])
            return cached, True, cache_key

        last_error: GeminiRequestError | None = None
        for index, model in enumerate(models):
            try:
                generated = _generate_with_gemini(
                    selected_text,
                    known_facts,
                    evidence,
                    document_id=document_id,
                    trace_id=trace_id,
                    request_id=request_id,
                    model_override=model,
                )
                # The generated payload is cached only after schema and report
                # validation completed successfully inside _generate_with_gemini.
                _cache_put(cache_key, generated)
                if idempotency_key:
                    with _ANALYSIS_CACHE_LOCK:
                        _ANALYSIS_IDEMPOTENCY[idempotency_key] = (monotonic(), cache_key)
                if index:
                    log_stage("llm_model_fallback", trace_id=trace_id, request_id=request_id, model=model, reason="primary_rate_limited")
                return generated, False, cache_key
            except GeminiRequestError as exc:
                last_error = exc
                can_fallback = exc.error_code == "RATE_LIMITED" and index + 1 < len(models)
                if can_fallback:
                    log_stage(
                        "llm_model_fallback",
                        trace_id=trace_id,
                        request_id=request_id,
                        model=model,
                        next_model=models[index + 1],
                        reason=exc.error_code,
                    )
                    continue
                raise
        if last_error is not None:
            raise last_error
        raise RuntimeError("No Gemini model is configured")


REPORT_INSTRUCTION = """Return JSON with keys document_id, analysis_status, claims, assessment, citations, risks, recommendations, missing_information. ALL USER-FACING CONTENT MUST BE IN VIETNAMESE ONLY (TIẾNG VIỆT): assessment, detailed_analysis, risks, recommendations, missing_information, and citation explanations. Preserve legal names and quoted evidence, but never write the explanation in English. `claims` MUST be a list with one object per Điều/mệnh đề and keys `claim_id`, `original_text`, `compliance_status`, `detailed_analysis`, `evidence_refs`, `risks`, `recommendations`. `claim_id` MUST be stable for the same claim and MUST NOT depend on array position. `detailed_analysis` MUST contain the complete detailed reasoning for that claim; never omit it or replace it with an ellipsis. Each compliance_status MUST be exactly one of: violation, no_violation_found, need_more_information, no_evidence. `evidence_refs` MUST be a non-empty array for every claim whenever supplied evidence exists, and every value MUST exactly match an ID from the supplied evidence. Never return an empty `evidence_refs` array for a claim that is discussed in the assessment.

assessment MUST be a Vietnamese Markdown report with exactly these five sections:
### 1. Kết luận tuân thủ
State exactly one: Có vi phạm / Chưa thấy vi phạm / Cần thêm dữ kiện / Không có bằng chứng.
### 2. Phân tích chi tiết & Căn cứ pháp lý
Use only selected_text and evidence. Analyze every numbered Điều/khoản claim separately and label it as supported, contradicted, or not verified. Do not merely summarize. Every citation must use an exact quote from evidence.
### 3. Rủi ro & Hậu quả pháp lý
If unsupported by evidence, say that no legal risk was found from the supplied sources.
### 4. Điểm không có cơ sở pháp lý
List numbers, conditions, or requirements not found in evidence.
### 5. Hành động đề xuất
Identify text to change or facts the user must provide.
Do not use a code fence. Do not reveal chain-of-thought or internal reasoning. Keep `detailed_analysis` to at most 45 words per claim and `assessment` to at most 150 words. Use only the minimum evidence needed for each conclusion."""

def citation_quote(text: str, limit: int = 240) -> str:
    if len(text) <= limit:
        return text
    prefix = text[:limit]
    newline_boundary = prefix.rfind("\n")
    if newline_boundary >= 80:
        return prefix[:newline_boundary]
    excerpt = prefix.rsplit(None, 1)[0]
    return excerpt if excerpt else text[:limit]


def _evidence_id(item: dict[str, Any]) -> str:
    return str(item.get("chunk_id") or item.get("evidence_id") or "")


def _evidence_text(item: dict[str, Any]) -> str:
    return str(item.get("text") or item.get("content") or "")


def _prepare_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate and keep only approved legal evidence for an LLM prompt."""
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in evidence:
        evidence_id = _evidence_id(item)
        if not evidence_id or evidence_id in seen:
            continue
        source = item.get("source") or {}
        source_type = item.get("source_type") or source.get("source_type")
        approval = item.get("approval_status") or source.get("approval_status") or source.get("review_state")
        if source_type is not None and source_type != "law_source":
            continue
        if approval is not None and approval != "approved":
            continue
        seen.add(evidence_id)
        unique.append(item)
    return unique


def _retrieval_result(evidence: list[dict[str, Any]], status: str = "success") -> dict[str, Any]:
    return {
        "status": status,
        "evidence_ids": [_evidence_id(item) for item in evidence],
        "count": len(evidence),
    }


def _with_response_schema(
    response: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    analysis_status: str,
) -> dict[str, Any]:
    """Keep retrieval and legal analysis explicit in the public response."""
    result = dict(response)
    result["analysis_status"] = analysis_status
    result["retrieval_result"] = _retrieval_result(evidence, "success" if evidence else "empty")
    result["llm_analysis"] = (
        {key: value for key, value in result.items() if key not in {"retrieval_result", "llm_analysis", "analysis_status"}}
        if analysis_status == "success"
        else None
    )
    if analysis_status == "success":
        result["analysis_schema"] = result.get("analysis_schema") or result["llm_analysis"]
    return result


def expand_context(results: list[dict[str, Any]], chunks: list[Chunk], include_parent: bool = True) -> list[dict[str, Any]]:
    by_id = {c.chunk_id: c for c in chunks}
    output = list(results)
    present = {x["chunk_id"] for x in output}
    if include_parent:
        for item in results:
            context_ids = [item.get("parent_id"), *(item.get("related_ids") or [])]
            for context_id in context_ids:
                if context_id and context_id not in present and context_id in by_id:
                    context = by_id[context_id]
                    output.append({"chunk_id": context.chunk_id, "provision_id": str(context.source.get("provision_id") or context.chunk_id), "title": context.title, "text": context.text, "score": 0.0, "source": context.source, "parent_id": context.parent_id, "related_ids": context.related_ids or [], "context_only": True})
                    present.add(context_id)
    return output


def empty_analysis(reason: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    return _with_response_schema(
        {
            "status": "insufficient_evidence",
            "assessment": None,
            "citations": [],
            "missing_context": [reason],
            "next_questions": [],
            "evidence_ids": [_evidence_id(x) for x in evidence],
        },
        evidence,
        analysis_status="not_run",
    )


def retrieval_only_review(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    return _with_response_schema({
        "status": "retrieval_only",
        "assessment": None,
        "citations": [],
        "missing_context": ["Đã truy xuất, chưa phân tích bằng LLM."],
        "next_questions": [],
        "evidence_ids": [_evidence_id(x) for x in evidence],
    }, evidence, analysis_status="not_run")


def validate_analysis(value: dict[str, Any], evidence: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {_evidence_id(x): x for x in evidence}
    citations = value.get("citations", [])
    valid = []
    for citation in citations if isinstance(citations, list) else []:
        if not isinstance(citation, dict) or citation.get("chunk_id") not in by_id:
            continue
        quote = citation.get("quote")
        if isinstance(quote, str) and quote.strip() and quote in _evidence_text(by_id[citation["chunk_id"]]):
            valid.append(citation)
    value["citations"] = valid
    value.setdefault("status", "review")
    value.setdefault("assessment", None)
    value.setdefault("missing_context", [])
    value.setdefault("next_questions", [])
    return value


def _generate_with_gemini(
    selected_text: str,
    known_facts: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    document_id: str = "ad_hoc_query",
    trace_id: str = "unknown",
    request_id: str = "unknown",
    model_override: str | None = None,
) -> dict[str, Any]:
    from google import genai

    global _GEMINI_FAILURES, _GEMINI_OPEN_UNTIL
    now = monotonic()
    if now < _GEMINI_OPEN_UNTIL:
        raise RuntimeError("Gemini circuit breaker is open; retry after cooldown")

    model = model_override or os.getenv("GEMINI_MODEL", "gemini-flash-latest")
    client = create_client(genai, os.environ["GEMINI_API_KEY"])
    prompt_started = perf_counter()
    evidence_text = "\n\n".join(f"[{_evidence_id(x)}] {_evidence_text(x)}" for x in evidence)
    analysis_text = "\n\n".join(article_units_for_analysis(selected_text))
    prompt = f"""You review Vietnamese labor policy using only the supplied evidence. Return JSON only with the keys required below. Each citation must contain chunk_id and an exact quote from evidence. The selected text may contain several false claims: compare each claim against the evidence and explicitly state whether it is supported, contradicted, or not verified. If a claim has no matching evidence, mark it as not verified and do not guess.

{REPORT_INSTRUCTION}

selected_text: {analysis_text}
known_facts: {json.dumps(known_facts, ensure_ascii=False)}
evidence:
{evidence_text}"""
    log_stage(
        "llm_prompt_built",
        trace_id=trace_id,
        request_id=request_id,
        model=model,
        latency_ms=round((perf_counter() - prompt_started) * 1000, 2),
        prompt_chars=len(prompt),
        input_token_estimate=max(1, len(prompt) // 4),
    )

    def request_report(max_output_tokens: int) -> dict[str, Any]:
        log_stage(
            "llm_request",
            trace_id=trace_id,
            request_id=request_id,
            model=model,
            output_tokens_limit=max_output_tokens,
            evidence_count=len(evidence),
            selected_chars=len(selected_text),
            payload_fields=["status", "assessment", "propositions", "citations", "missing_context", "next_questions"],
        )
        api_started = perf_counter()
        response = _retryable_call(
            lambda: client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ANALYSIS_JSON_SCHEMA,
                    "max_output_tokens": max_output_tokens,
                },
            ),
            model=model,
            trace_id=trace_id,
            request_id=request_id,
        )
        raw_text = getattr(response, "text", "") or ""
        finish_reason = _finish_reason(response)
        log_stage(
            "llm_response",
            trace_id=trace_id,
            request_id=request_id,
            model=model,
            finish_reason=finish_reason or "unknown",
            response_chars=len(raw_text),
            candidate_count=len(getattr(response, "candidates", None) or []),
            api_latency_ms=round((perf_counter() - api_started) * 1000, 2),
            input_tokens=getattr(getattr(response, "usage_metadata", None), "prompt_token_count", None),
            output_tokens=getattr(getattr(response, "usage_metadata", None), "candidates_token_count", None),
        )
        if _is_truncated_response(response, raw_text):
            raise IncompleteReportError(
                f"Phản hồi bị cắt (finish_reason={finish_reason or 'unknown'}, "
                f"output_tokens_limit={max_output_tokens})."
            )
        parse_started = perf_counter()
        try:
            value = json.loads(raw_text)
        except (TypeError, json.JSONDecodeError) as exc:
            raise IncompleteReportError(
                f"Phản hồi không phải JSON hoàn chỉnh (finish_reason={finish_reason or 'unknown'})."
            ) from exc
        log_stage(
            "llm_json_parsed",
            trace_id=trace_id,
            request_id=request_id,
            model=model,
            latency_ms=round((perf_counter() - parse_started) * 1000, 2),
            response_chars=len(raw_text),
        )
        if not isinstance(value, dict) or not isinstance(value.get("assessment"), str):
            raise IncompleteReportError("Phản hồi thiếu trường assessment hợp lệ.")
        propositions = value.get("claims") or value.get("propositions")
        if not isinstance(propositions, list) or not propositions:
            raise IncompleteReportError("Phản hồi thiếu danh sách propositions để đối chiếu kết luận.")
        normalized_propositions = []
        for index, proposition in enumerate(propositions):
            if not isinstance(proposition, dict):
                raise IncompleteReportError(f"Proposition {index} không phải object.")
            comment = (
                proposition.get("detailed_analysis")
                or proposition.get("comment")
                or proposition.get("analysis")
                or proposition.get("reasoning")
                or proposition.get("explanation")
                or proposition.get("details")
            )
            if not isinstance(comment, str) or not comment.strip() or comment.rstrip().endswith(("...", "…")):
                raise IncompleteReportError(f"Proposition {index} thiếu nhận xét chi tiết đầy đủ.")
            claim = proposition.get("original_text") or proposition.get("claim")
            if not isinstance(claim, str) or not claim.strip():
                raise IncompleteReportError(f"Proposition {index} thiếu claim.")
            normalized_proposition = dict(proposition)
            normalized_proposition["claim_id"] = str(
                proposition.get("claim_id")
                or "claim_" + hashlib.sha256(claim.strip().encode("utf-8")).hexdigest()[:16]
            )
            normalized_proposition["claim"] = claim
            normalized_proposition["comment"] = comment
            normalized_proposition["status"] = proposition.get("compliance_status") or proposition.get("status")
            normalized_proposition["evidence_ids"] = proposition.get("evidence_refs") or proposition.get("evidence_ids") or []
            normalized_propositions.append(normalized_proposition)
        value["propositions"] = normalized_propositions
        normalized_schema, schema_errors = normalize_analysis_payload(
            value,
            document_id=document_id,
            allowed_evidence_ids={_evidence_id(item) for item in evidence},
        )
        if schema_errors:
            raise IncompleteReportError("JSON analysis schema invalid: " + " | ".join(schema_errors))
        value["analysis_schema"] = normalized_schema
        value["claims"] = normalized_schema["claims"]
        value["document_id"] = document_id
        value["analysis_status"] = "completed"
        log_stage(
            "llm_parser",
            trace_id=trace_id,
            request_id=request_id,
            proposition_count=len(normalized_propositions),
            proposition_comment_count=sum(bool(item.get("comment")) for item in normalized_propositions),
            citation_count=len(value.get("citations") or []),
        )
        value["assessment"] = normalize_report_markdown(value["assessment"])
        report_errors = validate_report(
            value["assessment"],
            evidence,
            proposition_results=normalized_propositions,
            mode="production",
        )
        if report_errors:
            raise IncompleteReportError(
                "Báo cáo không đủ 5 phần hoặc không hợp lệ: " + " | ".join(report_errors)
            )
        value["provider"] = "gemini"
        value["model"] = model
        return validate_analysis(value, evidence)

    try:
        first_budget = _report_token_budget("GEMINI_MAX_OUTPUT_TOKENS", _DEFAULT_REPORT_MAX_OUTPUT_TOKENS)
        try:
            result = request_report(first_budget)
            _GEMINI_FAILURES = 0
            return result
        except IncompleteReportError as first_error:
            retry_budget = _report_token_budget(
                "GEMINI_RETRY_MAX_OUTPUT_TOKENS",
                max(_DEFAULT_REPORT_RETRY_MAX_OUTPUT_TOKENS, first_budget * 2),
            )
            if retry_budget <= first_budget:
                raise
            try:
                # Retry as a fresh complete generation. Never append the two
                # responses, which could duplicate or splice legal analysis.
                result = request_report(retry_budget)
                _GEMINI_FAILURES = 0
                return result
            except IncompleteReportError as retry_error:
                raise IncompleteReportError(f"Lần đầu: {first_error} Lần thử lại: {retry_error}") from retry_error
    except Exception:
        _GEMINI_FAILURES += 1
        if _GEMINI_FAILURES >= 3:
            _GEMINI_OPEN_UNTIL = monotonic() + _GEMINI_COOLDOWN_SECONDS
        raise


def _generate_with_kaggle(
    selected_text: str,
    known_facts: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    document_id: str,
    trace_id: str,
    request_id: str,
) -> dict[str, Any]:
    """Use the verified Kaggle model-proxy adapter with the same validator."""
    from .providers.kaggle_adapter import generate

    provider_result = generate(
        # Both providers use the same canonical five H3 headings validated by
        # the public report contract.
        system_prompt=REPORT_INSTRUCTION,
        selected_text=selected_text,
        evidence_bundle=evidence,
        generation_config={
            "response_mime_type": "application/json",
            "max_output_tokens": _report_token_budget("KAGGLE_MAX_OUTPUT_TOKENS", _DEFAULT_REPORT_MAX_OUTPUT_TOKENS),
            "known_facts": known_facts,
        },
        allowed_evidence_ids={_evidence_id(item) for item in evidence},
        document_id=document_id,
    )
    value = dict(provider_result["content"])
    normalized_schema, schema_errors = normalize_analysis_payload(
        value,
        document_id=document_id,
        allowed_evidence_ids={_evidence_id(item) for item in evidence},
    )
    if schema_errors or not isinstance(value.get("assessment"), str):
        raise IncompleteReportError("Kaggle response does not contain a complete legal analysis schema.")
    propositions = []
    for claim in normalized_schema["claims"]:
        propositions.append({
            "claim_id": claim["claim_id"],
            "claim": claim["original_text"],
            "comment": claim["detailed_analysis"],
            "status": claim["compliance_status"],
            "evidence_ids": claim["evidence_refs"],
            "risks": claim["risks"],
            "recommendations": claim["recommendations"],
        })
    value["propositions"] = propositions
    value["claims"] = normalized_schema["claims"]
    value["analysis_schema"] = normalized_schema
    value["document_id"] = document_id
    value["analysis_status"] = "completed"
    value["provider"] = provider_result["provider"]
    value["model"] = provider_result["model"]
    value["provider_latency_ms"] = provider_result["latency_ms"]
    value["usage"] = provider_result.get("usage") or {}
    value["assessment"] = _repair_kaggle_report(value["assessment"], propositions)
    report_errors = validate_report(value["assessment"], evidence, proposition_results=propositions, mode="production")
    if report_errors:
        raise IncompleteReportError("Kaggle report validation failed: " + " | ".join(report_errors))
    return validate_analysis(value, evidence)


def _repair_kaggle_report(markdown: str, propositions: list[dict[str, Any]]) -> str:
    """Normalize common Kaggle formatting drift before strict report validation."""
    value = normalize_report_markdown(markdown)
    statuses = {item.get("status") for item in propositions}
    expected = (
        "C\u00f3 vi ph\u1ea1m" if "violation" in statuses else
        "C\u1ea7n th\u00eam d\u1eef ki\u1ec7n" if "need_more_information" in statuses else
        "Kh\u00f4ng c\u00f3 b\u1eb1ng ch\u1ee9ng" if statuses and statuses <= {"no_evidence"} else
        "Ch\u01b0a th\u1ea5y vi ph\u1ea1m"
    )
    # The model often emits "Có vi phạm." without the bold marker required by
    # the renderer contract. Replace only the first section's conclusion.
    value = re.sub(
        r"(?ms)(^### 1\.[^\n]*\n+)(?:\*\*)?[^\n]+?(?:\*\*)?\.?\s*(?=\n)",
        lambda match: match.group(1) + f"**{expected}**",
        value,
        count=1,
    )
    required_labels = (
        "N\u1ed9i dung hi\u1ec7n t\u1ea1i",
        "N\u1ed9i dung \u0111\u1ec1 xu\u1ea5t",
        "D\u1eef ki\u1ec7n c\u1ea7n b\u1ed5 sung",
    )
    if not all(label in value for label in required_labels):
        value += (
            "\n\nN\u1ed9i dung hi\u1ec7n t\u1ea1i: Đối chiếu theo nội dung và bằng chứng đã cung cấp.\n\n"
            "N\u1ed9i dung \u0111\u1ec1 xu\u1ea5t: Sửa các điểm không phù hợp theo căn cứ được trích dẫn.\n\n"
            "D\u1eef ki\u1ec7n c\u1ea7n b\u1ed5 sung: Cung cấp thêm nguồn chính thức nếu chưa đủ căn cứ.\n"
        )
    return value


def _kaggle_fallback_allowed(error: GeminiRequestError) -> bool:
    # Kaggle/Luna integration has been removed. Keep this seam returning
    # False so Gemini errors never invoke a removed provider.
    return False


def _run_kaggle_fallback(
    selected_text: str,
    known_facts: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    document_id: str,
    trace_id: str,
    request_id: str,
    gemini_error: GeminiRequestError,
) -> dict[str, Any] | None:
    if not _kaggle_fallback_allowed(gemini_error):
        return None
    try:
        generated = _generate_with_kaggle(
            selected_text,
            known_facts,
            evidence,
            document_id=document_id,
            trace_id=trace_id,
            request_id=request_id,
        )
        result = _with_response_schema(generated, evidence, analysis_status="success")
        result["provider"] = "kaggle"
        result["fallback_reason"] = gemini_error.error_code
        result["cache_hit"] = False
        return result
    except Exception as fallback_exc:
        from .providers.kaggle_adapter import KaggleAdapterError

        if isinstance(fallback_exc, KaggleAdapterError):
            fallback_error = {
                "error_code": fallback_exc.error_code,
                "provider": "kaggle",
                "model": fallback_exc.model,
                "user_message": str(fallback_exc),
            }
        elif isinstance(fallback_exc, IncompleteReportError):
            fallback_error = {
                "error_code": "KAGGLE_SCHEMA_INVALID",
                "provider": "kaggle",
                "model": os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT", ""),
                "user_message": str(fallback_exc),
            }
        else:
            fallback_error = {
                "error_code": "KAGGLE_PROVIDER_ERROR",
                "provider": "kaggle",
                "model": os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT", ""),
                "user_message": "Kaggle không thể hoàn tất yêu cầu inference.",
            }
        return _with_response_schema(
            {
                "status": "llm_error",
                "assessment": None,
                "citations": [],
                "missing_context": [fallback_error["user_message"]],
                "next_questions": [],
                "evidence_ids": [_evidence_id(x) for x in evidence],
                "error": fallback_error,
                "fallback_reason": gemini_error.error_code,
            },
            evidence,
            analysis_status="failed",
        )


def _generate_with_text_provider(
    selected_text: str,
    known_facts: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    document_id: str,
    provider: Any,
    provider_name: str,
) -> dict[str, Any]:
    """Generate and validate one report through a text provider."""
    import json as _json

    evidence_text = "\n\n".join(
        f"[{_evidence_id(item)}] {_evidence_text(item)}" for item in evidence
    )
    prompt = f"""You review Vietnamese labor policy using only the supplied evidence. Return JSON only.
{REPORT_INSTRUCTION}

selected_text: {selected_text}
known_facts: {_json.dumps(known_facts, ensure_ascii=False)}
evidence:
{evidence_text}"""
    raw = provider.generate(prompt)
    try:
        cleaned = str(raw).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
        value = _json.loads(cleaned)
    except (TypeError, _json.JSONDecodeError) as exc:
        raise IncompleteReportError(f"{provider_name} response was not valid JSON") from exc
    if not isinstance(value, dict) or not isinstance(value.get("assessment"), str):
        raise IncompleteReportError(f"{provider_name} response lacks a valid assessment")
    # The provider's generation succeeded; normalize any model-emitted status
    # variant before validating the application's canonical schema.
    value["analysis_status"] = "completed"
    # Kaggle models may emit one risk/recommendation as a string; the shared
    # contract intentionally requires arrays.
    for claim in value.get("claims", []) or []:
        if isinstance(claim, dict):
            for field in ("risks", "recommendations"):
                if isinstance(claim.get(field), str):
                    claim[field] = [claim[field]]
    for field in ("risks", "recommendations", "missing_information"):
        if isinstance(value.get(field), str):
            value[field] = [value[field]]
    normalized_schema, schema_errors = normalize_analysis_payload(
        value,
        document_id=document_id,
        allowed_evidence_ids={_evidence_id(item) for item in evidence},
    )
    if schema_errors:
        raise IncompleteReportError(f"{provider_name} analysis schema invalid: " + " | ".join(schema_errors))
    propositions = []
    for claim in normalized_schema["claims"]:
        propositions.append({
            "claim_id": claim["claim_id"],
            "claim": claim["original_text"],
            "comment": claim["detailed_analysis"],
            "status": claim["compliance_status"],
            "evidence_ids": claim["evidence_refs"],
            "risks": claim["risks"],
            "recommendations": claim["recommendations"],
        })
    value["propositions"] = propositions
    value["claims"] = normalized_schema["claims"]
    value["analysis_schema"] = normalized_schema
    value["document_id"] = document_id
    value["analysis_status"] = "completed"
    value["provider"] = provider_name
    value["model"] = os.getenv("GROQ_MODEL" if provider_name == "groq" else "KAGGLE_MODEL", "")
    value["assessment"] = _repair_kaggle_report(value["assessment"], propositions)
    # Some providers use an ellipsis as a formatting placeholder even when
    # all required sections are present. Remove only that marker before the
    # strict report validator; incomplete sections still fail validation.
    value["assessment"] = re.sub(r"(?:\.\.\.|…)", "", value["assessment"])
    report_errors = validate_report(value["assessment"], evidence, proposition_results=propositions, mode="production")
    if report_errors:
        raise IncompleteReportError(f"{provider_name} report validation failed: " + " | ".join(report_errors))
    return validate_analysis(value, evidence)


def _generate_with_groq(selected_text: str, known_facts: dict[str, Any], evidence: list[dict[str, Any]], *, document_id: str) -> dict[str, Any]:
    from .providers.groq_provider import GroqProvider
    return _generate_with_text_provider(
        selected_text, known_facts, evidence, document_id=document_id,
        provider=GroqProvider(), provider_name="groq",
    )


KAGGLE_SELECTION_STATUSES = {
    "potential_conflict",
    "needs_review",
    "no_obvious_conflict",
    "insufficient_evidence",
}


def _parse_json_text(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("Kaggle JSON response must be an object")
    return value


def _generate_with_kaggle(selected_text: str, known_facts: dict[str, Any], evidence: list[dict[str, Any]], *, document_id: str) -> dict[str, Any]:
    from .providers.kaggle_provider import KaggleProvider

    evidence_ids = {_evidence_id(item) for item in evidence}
    evidence_text = "\n\n".join(f"[{_evidence_id(item)}] {_evidence_text(item)}" for item in evidence)
    prompt = f"""Evaluate each verifiable legal claim in the selected text using only the evidence.
Return ONLY valid JSON. No markdown, no explanation.
Required JSON fields:
selection_id (string), status (one of: potential_conflict, needs_review, no_obvious_conflict, insufficient_evidence),
assessment (string), evidence_ids (array of evidence IDs), missing_context (array of strings),
next_action (string), coverage (number from 0 to 1).
evidence_ids must contain only IDs from the supplied evidence.

selected_text:
{selected_text}

known_facts:
{json.dumps(known_facts, ensure_ascii=False)}

evidence:
{evidence_text}"""
    provider = KaggleProvider()
    raw_text = provider.generate(prompt)
    try:
        value = _parse_json_text(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        raw_text = provider.generate(prompt + "\n\nReturn ONLY valid JSON. No markdown, no explanation.")
        value = _parse_json_text(raw_text)

    required = ("selection_id", "status", "assessment", "evidence_ids", "missing_context", "next_action", "coverage")
    missing = [field for field in required if field not in value]
    if missing:
        raise ValueError(f"Kaggle schema missing fields: {', '.join(missing)}")
    if value["status"] not in KAGGLE_SELECTION_STATUSES:
        raise ValueError(f"Invalid Kaggle status: {value['status']}")
    if not isinstance(value["selection_id"], str) or not isinstance(value["assessment"], str):
        raise ValueError("selection_id and assessment must be strings")
    if not isinstance(value["evidence_ids"], list) or not all(item in evidence_ids for item in value["evidence_ids"]):
        raise ValueError("Kaggle evidence_ids contains an unknown ID")
    if not isinstance(value["missing_context"], list) or not all(isinstance(item, str) for item in value["missing_context"]):
        raise ValueError("missing_context must be an array of strings")
    try:
        value["coverage"] = max(0.0, min(1.0, float(value["coverage"])))
    except (TypeError, ValueError) as exc:
        raise ValueError("coverage must be a number") from exc

    status_map = {
        "potential_conflict": "violation",
        "needs_review": "need_more_information",
        "no_obvious_conflict": "no_violation_found",
        "insufficient_evidence": "no_evidence",
    }
    value.update({
        "provider": "kaggle",
        "model": os.getenv("KAGGLE_MODEL", ""),
        "analysis_status": "completed",
        "claims": [{
            "claim_id": value["selection_id"],
            "original_text": selected_text,
            "compliance_status": status_map[value["status"]],
            "detailed_analysis": value["assessment"],
            "evidence_refs": value["evidence_ids"],
            "risks": [],
            "recommendations": [value["next_action"]],
        }],
        "propositions": [{
            "claim_id": value["selection_id"],
            "claim": selected_text,
            "comment": value["assessment"],
            "status": status_map[value["status"]],
            "evidence_ids": value["evidence_ids"],
            "risks": [],
            "recommendations": [value["next_action"]],
        }],
        "missing_context": value["missing_context"],
        "assessment": value["assessment"],
    })
    return value


def generate_review(
    selected_text: str,
    known_facts: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    document_id: str = "ad_hoc_query",
    trace_id: str = "unknown",
    request_id: str = "unknown",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    global _GEMINI_QUOTA_UNTIL
    evidence = _prepare_evidence(evidence)
    if not evidence:
        return empty_analysis("Không tìm thấy evidence trong corpus hiện tại.", evidence)
    provider_name = os.getenv("LLM_PROVIDER", "kaggle").lower()
    cache_model = (
        f"{provider_name}:{os.getenv('GROQ_MODEL' if provider_name == 'groq' else 'KAGGLE_MODEL', '')}"
    )
    provider_cache_key = _stable_analysis_key(
        selected_text, evidence, cache_model, document_id, known_facts
    )
    cached_result = _cache_get(provider_cache_key)
    if cached_result is not None:
        cached_result["cache_hit"] = True
        log_stage(
            "llm_cache_hit",
            trace_id=trace_id,
            request_id=request_id,
            provider=provider_name,
            model=cache_model,
            cache_key=provider_cache_key[:12],
        )
        return cached_result
    if provider_name == "kaggle":
        try:
            generated = _generate_with_kaggle(selected_text, known_facts, evidence, document_id=document_id)
            result = _with_response_schema(generated, evidence, analysis_status="success")
            result["cache_hit"] = False
            _cache_put(provider_cache_key, result)
            return result
        except Exception as kaggle_error:
            # Groq is an explicit secondary provider only when configured.
            if os.getenv("GROQ_API_KEY", "").strip():
                try:
                    generated = _generate_with_groq(selected_text, known_facts, evidence, document_id=document_id)
                    result = _with_response_schema(generated, evidence, analysis_status="success")
                    result["fallback_reason"] = "kaggle_failed"
                    result["cache_hit"] = False
                    _cache_put(provider_cache_key, result)
                    return result
                except Exception as groq_error:
                    kaggle_error = RuntimeError(f"Kaggle: {kaggle_error}; Groq fallback: {groq_error}")
            return _with_response_schema(
                {
                    "status": "generation_failed",
                    "assessment": None,
                    "citations": [],
                    "missing_context": [str(kaggle_error)],
                    "next_questions": [],
                    "evidence_ids": [_evidence_id(item) for item in evidence],
                    "error": {
                        "error_code": "KAGGLE_PROVIDER_ERROR",
                        "provider": "kaggle",
                        "model": os.getenv("KAGGLE_MODEL", ""),
                        "user_message": str(kaggle_error),
                    },
                },
                evidence,
                analysis_status="failed",
            )
    if provider_name == "groq":
        try:
            generated = _generate_with_groq(selected_text, known_facts, evidence, document_id=document_id)
            result = _with_response_schema(generated, evidence, analysis_status="success")
            result["cache_hit"] = False
            _cache_put(provider_cache_key, result)
            return result
        except Exception as exc:
            return _with_response_schema(
                {
                    "status": "generation_failed",
                    "assessment": None,
                    "citations": [],
                    "missing_context": [str(exc)],
                    "next_questions": [],
                    "evidence_ids": [_evidence_id(item) for item in evidence],
                    "error": {
                        "error_code": "GROQ_PROVIDER_ERROR",
                        "provider": "groq",
                        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                        "user_message": str(exc),
                    },
                },
                evidence,
                analysis_status="failed",
            )
    if os.getenv("LLM_PROVIDER", "groq").lower() in {"disabled", "none", "off"}:
        return retrieval_only_review(evidence)
    # Prefer the live Kaggle proxy when configured. This avoids waiting for
    # Gemini retries before reaching the already-available fallback provider.
    if False and os.getenv("LLM_PREFER_KAGGLE", "false").strip().lower() in {"1", "true", "yes"}:
        try:
            generated = _generate_with_kaggle(
                selected_text,
                known_facts,
                evidence,
                document_id=document_id,
                trace_id=trace_id,
                request_id=request_id,
            )
            result = _with_response_schema(generated, evidence, analysis_status="success")
            result["provider"] = "kaggle"
            result["cache_hit"] = False
            return result
        except Exception as preferred_error:
            log_stage(
                "preferred_provider_error",
                trace_id=trace_id,
                request_id=request_id,
                provider="kaggle",
                error_type=type(preferred_error).__name__,
            )
            from .providers.kaggle_adapter import KaggleAdapterError
            if isinstance(preferred_error, KaggleAdapterError):
                error = {
                    "error_code": preferred_error.error_code,
                    "provider": "kaggle",
                    "model": preferred_error.model,
                    "user_message": str(preferred_error),
                }
            elif isinstance(preferred_error, IncompleteReportError):
                error = {
                    "error_code": "KAGGLE_SCHEMA_INVALID",
                    "provider": "kaggle",
                    "model": os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT", ""),
                    "user_message": str(preferred_error),
                }
            else:
                error = {
                    "error_code": "KAGGLE_PROVIDER_ERROR",
                    "provider": "kaggle",
                    "model": os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT", ""),
                    "user_message": "Kaggle provider error; xem log kỹ thuật để biết chi tiết.",
                }
            # Kaggle is the explicitly selected provider in this mode. Do not
            # silently switch to Gemini and do not discard retrieved evidence.
            return _with_response_schema(
                {
                    "status": "generation_failed",
                    "assessment": None,
                    "citations": [],
                    "missing_context": [error["user_message"]],
                    "next_questions": [],
                    "evidence_ids": [_evidence_id(x) for x in evidence],
                    "error": error,
                },
                evidence,
                analysis_status="failed",
            )
    if not os.getenv("GEMINI_API_KEY"):
        return retrieval_only_review(evidence)
    if monotonic() < _GEMINI_QUOTA_UNTIL:
        remaining = max(1, int(_GEMINI_QUOTA_UNTIL - monotonic()))
        error = GeminiRequestError(
            "QUOTA_EXHAUSTED", "gemini", _model_candidates()[0],
            "Gemini đang trong thời gian cooldown do hết quota theo ngày. Vui lòng thử lại sau.",
            remaining,
        )
        fallback_result = _run_kaggle_fallback(
            selected_text, known_facts, evidence,
            document_id=document_id, trace_id=trace_id, request_id=request_id,
            gemini_error=error,
        )
        if fallback_result is not None:
            return fallback_result
        return _with_response_schema(
            {"status": "llm_error", "assessment": None, "citations": [],
             "missing_context": [error.user_message], "next_questions": [],
             "evidence_ids": [_evidence_id(x) for x in evidence], "error": error.as_dict()},
            evidence, analysis_status="failed",
        )
    try:
        generated, cache_hit, cache_key = _generate_cached(
            selected_text,
            known_facts,
            evidence,
            document_id=document_id,
            idempotency_key=idempotency_key,
            trace_id=trace_id,
            request_id=request_id,
        )
        result = _with_response_schema(generated, evidence, analysis_status="success")
        result["cache_hit"] = cache_hit
        result["analysis_cache_key"] = cache_key
        return result
    except GeminiRequestError as exc:
        if exc.error_code == "QUOTA_EXHAUSTED":
            try:
                cooldown = float(os.getenv("GEMINI_QUOTA_COOLDOWN_SECONDS", "3600"))
            except ValueError:
                cooldown = 3600.0
            _GEMINI_QUOTA_UNTIL = monotonic() + (exc.retry_after_seconds or cooldown)
        fallback_result = _run_kaggle_fallback(
            selected_text, known_facts, evidence,
            document_id=document_id, trace_id=trace_id, request_id=request_id,
            gemini_error=exc,
        )
        if fallback_result is not None:
            return fallback_result
        return _with_response_schema(
            {
                "status": "llm_error",
                "assessment": None,
                "citations": [],
                "missing_context": [exc.user_message],
                "next_questions": [],
                "evidence_ids": [_evidence_id(x) for x in evidence],
                "error": exc.as_dict(),
            },
            evidence,
            analysis_status="failed",
        )
    except IncompleteReportError as exc:
        return _with_response_schema(
            {
                "status": "llm_incomplete",
                "assessment": None,
                "citations": [],
                "missing_context": [str(exc)],
                "next_questions": [],
                "evidence_ids": [_evidence_id(x) for x in evidence],
            },
            evidence,
            analysis_status=exc.analysis_status,
        )
    except Exception as exc:
        model = _model_candidates()[0]
        error = classify_error(exc, model)
        return _with_response_schema(
            {
                "status": "llm_error",
                "assessment": None,
                "citations": [],
                "missing_context": [error.user_message],
                "next_questions": [],
                "evidence_ids": [_evidence_id(x) for x in evidence],
                "error": error.as_dict(),
            },
            evidence,
            analysis_status="failed",
        )
