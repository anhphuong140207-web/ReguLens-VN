"""Upload, chunking, Gemini pre-evaluation, and corpus approval helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .gemini_runtime import classify_error, create_client, retry_max_delay_seconds
from .observability import log_stage

SCHEMA_KEYS = ("classification", "summary", "claims", "risk_flags", "recommended_action", "confidence")
REVIEW_STATUSES = frozenset(("pending", "approved", "rejected", "needs_review"))
ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "legal_corpus.jsonl"
DATA_DIR = Path(os.getenv("REGULENS_DATA_DIR", str(ROOT / "data" / "runs")))
PENDING_PATH = DATA_DIR / "pending_candidates.jsonl"


def chunk_text(text: str, target_tokens: int = 750, overlap_tokens: int = 60) -> list[str]:
    words = re.findall(r"\S+", text.strip())
    if not words:
        return []
    target_tokens = max(500, min(target_tokens, 1000))
    overlap_tokens = max(0, min(overlap_tokens, target_tokens - 1))
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + target_tokens)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap_tokens
    return chunks


def _mock_evaluation(text: str) -> dict[str, Any]:
    relevant = any(
        term in text.lower() for term in ("lao động", "hợp đồng", "làm thêm", "nghỉ", "tiền lương", "thử việc")
    )
    return {
        "classification": "relevant_labor_policy" if relevant else "needs_review",
        "summary": "Đoạn văn có thể liên quan chính sách lao động; cần đối chiếu nguồn chính thức.",
        "claims": ["Nội dung cần được kiểm chứng với văn bản pháp lý chính thức."],
        "risk_flags": ["missing_official_source", "human_review_required"],
        "recommended_action": "human_review",
        "confidence": 0.35,
    }


def _unavailable_evaluation() -> dict[str, Any]:
    """Neutral result used when Gemini cannot be reached or quota is exhausted."""
    return {
        "classification": "llm_unavailable",
        "summary": "Chưa thể đánh giá đúng/sai vì Gemini không khả dụng; cần thử lại hoặc kiểm tra thủ công với nguồn chính thức.",
        "claims": [],
        "risk_flags": ["llm_unavailable", "official_source_required", "human_review_required"],
        "recommended_action": "retry_or_human_review",
        "confidence": 0.0,
    }


def _parse_evaluation(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str):
        raw = getattr(raw, "text", None) or str(raw)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    value = json.loads(cleaned)
    if not isinstance(value, dict) or any(key not in value for key in SCHEMA_KEYS):
        raise ValueError("Gemini response does not match the pre-evaluation schema")
    if isinstance(value["claims"], str):
        value["claims"] = [value["claims"]]
    if isinstance(value["risk_flags"], str):
        value["risk_flags"] = [value["risk_flags"]]
    if not isinstance(value["claims"], list) or not isinstance(value["risk_flags"], list):
        raise ValueError("claims and risk_flags must be arrays")
    confidence = value["confidence"]
    if isinstance(confidence, str):
        normalized_confidence = confidence.strip().lower()
        if normalized_confidence.startswith("high"):
            confidence = 0.85
        elif normalized_confidence.startswith("medium"):
            confidence = 0.60
        elif normalized_confidence.startswith("low"):
            confidence = 0.30
        else:
            match = re.search(r"(?:0(?:\.\d+)?|1(?:\.0+)?)", normalized_confidence)
            confidence = float(match.group(0)) if match else 0.0
    value["confidence"] = max(0.0, min(1.0, float(confidence)))
    return {key: value[key] for key in SCHEMA_KEYS}


def _prompt(text: str) -> str:
    return f"""Đánh giá sơ bộ đoạn văn chính sách lao động tiếng Việt dưới đây. Không kết luận đây là luật hiện hành. Chỉ trả về JSON hợp lệ với các key: classification, summary, claims, risk_flags, recommended_action, confidence. Luôn nêu cần human review nếu thiếu nguồn chính thức.

TEXT:
{text}"""


def _evaluate_gemini(text: str) -> dict[str, Any]:
    from google import genai

    load_dotenv(ROOT / ".env", override=False)
    client = create_client(genai, os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
        contents=_prompt(text),
        config={"response_mime_type": "application/json"},
    )
    return _parse_evaluation(response.text)


def _evaluate_kaggle(text: str) -> dict[str, Any]:
    from .providers.kaggle_provider import KaggleProvider

    prompt = (
        "Perform a preliminary triage of this Vietnamese employment-policy text. "
        "Do not conclude that it is current law. Return ONLY valid JSON with keys: "
        "classification, summary, claims, risk_flags, recommended_action, confidence. "
        "Always require human review when an official source is missing.\n\nTEXT:\n" + text
    )
    return _parse_evaluation(KaggleProvider().generate(prompt))


def _is_transient_gemini_error(exc: Exception) -> bool:
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in message
        for marker in (
            "429",
            "500",
            "502",
            "503",
            "504",
            "unavailable",
            "resource exhausted",
            "rate limit",
            "timeout",
            "timed out",
        )
    )


def _is_non_retryable_kaggle_error(exc: Exception) -> bool:
    """Authentication/configuration failures will not improve on retry."""
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in message
        for marker in (
            "401",
            "authenticationerror",
            "authorization failed",
            "expired token",
            "invalid api key",
            "unauthorized",
            "authentication failed",
        )
    )


def _retry_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(maximum, int(os.getenv(name, str(default)))))
    except ValueError:
        return default


def evaluate_chunk(
    text: str,
    *,
    trace_id: str = "unknown",
    request_id: str = "unknown",
) -> tuple[dict[str, Any], str, list[str]]:
    load_dotenv(ROOT / ".env.kaggle", override=False)
    load_dotenv(ROOT / ".env", override=False)
    provider = (os.getenv("REGULENS_PRE_EVAL_PROVIDER") or os.getenv("LLM_PROVIDER", "gemini")).lower()
    if os.getenv("REGULENS_PRE_EVAL_FAST", "false").strip().lower() in {"1", "true", "yes"}:
        # Pre-evaluation is only an upload triage step. Keep it local for all
        # providers and reserve the network model call for the full review.
        return _mock_evaluation(text), "local_precheck", []
    if provider == "mock":
        return _mock_evaluation(text), "mock", []
    if provider in {"kaggle", "model_proxy"}:
        kaggle_errors: list[str] = []
        for attempt in range(1, 3):
            try:
                log_stage(
                    "pre_eval_llm_request",
                    trace_id=trace_id,
                    request_id=request_id,
                    provider="kaggle",
                    attempt=attempt,
                    text_chars=len(text),
                )
                evaluation = _evaluate_kaggle(text)
                log_stage(
                    "pre_eval_parser",
                    trace_id=trace_id,
                    request_id=request_id,
                    provider="kaggle",
                    fields=sorted(evaluation),
                    has_summary=bool(evaluation.get("summary")),
                )
                return evaluation, "kaggle", []
            except Exception as exc:
                kaggle_errors.append(f"kaggle attempt {attempt}/2: {type(exc).__name__}: {exc}")
                if _is_non_retryable_kaggle_error(exc):
                    break
        return _unavailable_evaluation(), "kaggle", kaggle_errors
    if not os.getenv("GEMINI_API_KEY"):
        return _mock_evaluation(text), "mock", []
    max_attempts = _retry_setting("GEMINI_PRE_EVAL_RETRY_ATTEMPTS", 3, 1, 4)
    try:
        base_delay = max(0.0, min(float(os.getenv("GEMINI_PRE_EVAL_RETRY_BASE_SECONDS", "1.0")), 5.0))
    except ValueError:
        base_delay = 1.0
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        try:
            log_stage(
                "pre_eval_llm_request",
                trace_id=trace_id,
                request_id=request_id,
                model=os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
                attempt=attempt,
                text_chars=len(text),
            )
            evaluation = _evaluate_gemini(text)
            log_stage(
                "pre_eval_parser",
                trace_id=trace_id,
                request_id=request_id,
                fields=sorted(evaluation),
                has_summary=bool(evaluation.get("summary")),
            )
            return evaluation, "gemini", []
        except Exception as exc:
            classified = classify_error(exc, os.getenv("GEMINI_MODEL", "gemini-flash-latest"))
            error = f"gemini attempt {attempt}/{max_attempts}: {classified.error_code}: {type(exc).__name__}: {exc}"
            errors.append(error)
            log_stage(
                "pre_eval_error",
                trace_id=trace_id,
                request_id=request_id,
                attempt=attempt,
                error_type=type(exc).__name__,
                retryable=classified.error_code in {"RATE_LIMITED", "TRANSIENT_PROVIDER_ERROR", "TIMEOUT"},
            )
            if (
                classified.error_code == "QUOTA_EXHAUSTED"
                or classified.error_code not in {"RATE_LIMITED", "TRANSIENT_PROVIDER_ERROR", "TIMEOUT"}
                or attempt >= max_attempts
            ):
                break
            time.sleep(min(base_delay * (2 ** (attempt - 1)), retry_max_delay_seconds()))
    # Do not present a keyword-based mock as a legal conclusion. A neutral
    # result makes the unavailable-provider state explicit and prevents users
    # from mistaking the fallback for Gemini's analysis.
    return _unavailable_evaluation(), "mock", errors


def make_candidate_record(text: str, evaluation: dict[str, Any], document_id: str, chunk_number: int) -> dict[str, Any]:
    chunk_id = f"{document_id}::CHUNK-{chunk_number:04d}"
    return {
        "chunk_id": chunk_id,
        "provision_id": chunk_id,
        "document_id": document_id,
        "document_number": "UPLOADED",
        "document_title": document_id,
        "article_number": chunk_number,
        "locator": f"Uploaded chunk {chunk_number}",
        "citation_text": f"{document_id}, chunk {chunk_number}",
        "raw_text": text,
        "embedding_text": text,
        "source_url": "",
        "source_type": "user_uploaded_pending_verification",
        "parent_ids": [],
        "related_ids": [],
        "validity_status": "unknown",
        "approval_status": "pending",
        "review_state": "pending",
        "snapshot_id": f"upload_{date.today().isoformat()}",
        "text_hash_algorithm": "sha256",
        "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "schema_version": "1.0",
        "evidence_role": "candidate",
        "pre_evaluation": evaluation,
    }


def save_review_record(record: dict[str, Any], status: str, reason: str | None = None) -> dict[str, Any]:
    """Persist a review status consistently in the pending backend store."""
    if status not in REVIEW_STATUSES:
        raise ValueError(f"Unsupported review status: {status}")
    clean_reason = (reason or "").strip()
    if status == "rejected" and not clean_reason:
        raise ValueError("A rejection reason is required")
    updated = dict(record)
    updated["approval_status"] = status
    updated["review_state"] = status
    if status == "rejected":
        updated["rejection_reason"] = clean_reason
    save_pending_record(updated)
    return updated


def can_approve() -> bool:
    """Return whether this deployment explicitly grants approval permission."""
    return os.getenv("REGULENS_CAN_APPROVE", "").strip().lower() in {"1", "true", "yes"}


def load_review_record(chunk_id: str) -> dict[str, Any] | None:
    """Load the persisted review record, preferring the pending store."""
    for path in (PENDING_PATH, CORPUS_PATH):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("chunk_id") == chunk_id:
                return row
    return None


def append_approved_record(record: dict[str, Any]) -> dict[str, Any]:
    if not can_approve():
        raise PermissionError("Approval permission is not enabled for this user/deployment")
    record = dict(record)
    existing_ids = {
        json.loads(line).get("chunk_id")
        for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if record.get("chunk_id") in existing_ids:
        raise ValueError(f"chunk_id already exists: {record.get('chunk_id')}")
    record.update(
        {
            "approval_status": "approved",
            "review_state": "approved",
            "validity_status": "effective",
            "evidence_role": "current_reference_candidate",
            "reviewer": "human_approved_after_gemini_pre_evaluation",
            "verification_date": date.today().isoformat(),
        }
    )
    with CORPUS_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return record


def save_pending_record(record: dict[str, Any]) -> None:
    PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = (
        [json.loads(line) for line in PENDING_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        if PENDING_PATH.exists()
        else []
    )
    rows = [row for row in rows if row.get("chunk_id") != record.get("chunk_id")]
    rows.append(record)
    PENDING_PATH.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def remove_pending_record(chunk_id: str) -> None:
    if not PENDING_PATH.exists():
        return
    rows = [
        json.loads(line)
        for line in PENDING_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("chunk_id") != chunk_id
    ]
    if rows:
        PENDING_PATH.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    else:
        PENDING_PATH.unlink()


def validate_and_rebuild() -> tuple[str, str]:
    validation = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_legal_json.py"), str(CORPUS_PATH)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if validation.returncode:
        raise RuntimeError(validation.stdout + validation.stderr)
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "disabled"
    rebuild = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_rag_pipeline.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    if rebuild.returncode:
        raise RuntimeError(rebuild.stdout + rebuild.stderr)
    return validation.stdout.strip(), rebuild.stdout[-1000:].strip()
