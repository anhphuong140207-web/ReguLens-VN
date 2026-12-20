"""Conservative Vietnamese legal OCR/text-quality audit; never rewrites source text."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import contains_mojibake, read_jsonl

PAGE_MARKER = re.compile(r"=+\s*PAGE\s+\d+\s*=+", re.I)
PAGE_NUMBER = re.compile(r"(?:^|\n)\s*[;,._\-]*\s*\d{1,4}\s*(?:\n|$)")
DUPLICATE_WORD = re.compile(r"\b([\wÀ-ỹ]{2,})\s+\1\b", re.I | re.UNICODE)
JOINED_WORD = re.compile(r"(?:người|lao|động|bảo|hiểm|pháp|luật)[a-zÀ-ỹ]{3,}", re.I)
SPLIT_WORD = re.compile(r"\b(?:ngư\s+ời|lao\s+độ\s+ng|bảo\s+hiể\s+m|pháp\s+luậ\s+t)\b", re.I)
# Only malformed/OCR-like variants are flagged. Correct forms such as
# "Điều", "Khoản", "Điểm", and "người lao động" are intentionally excluded.
OCR_LEGAL = re.compile(r"(?:Điêu|Diều|D[ií]eu|Digu|Didu|Diéu|Khoàn|Khoan|Diem|Di[eé]m)", re.I)
LETTER_DIGIT = re.compile(r"(?:\b\d+[OoIl]\b|\b[OoIl]\d+\b|\b\d{1,3}[.,]\d{3}[.,]\d{1,2}\b)")
GARBAGE = re.compile(r"(?:[@$]|\uFFFD)")
UNUSUAL = re.compile(r"[^\w\sÀ-ỹ.,;:!?%()\[\]{}\-/\n\"'“”‘’+*=<>\u00a0]", re.UNICODE)


def audit(text: str, record: dict) -> tuple[list[dict], int]:
    issues: list[dict] = []

    def add(kind: str, severity: str, pattern: re.Pattern | None = None, note: str = ""):
        matches = list(pattern.finditer(text)) if pattern else []
        if matches:
            issues.append(
                {
                    "type": kind,
                    "severity": severity,
                    "count": len(matches),
                    "examples": [
                        {"offset": m.start(), "context": text[max(0, m.start() - 50) : m.end() + 80]}
                        for m in matches[:3]
                    ],
                    "note": note,
                }
            )

    def flag(kind: str, severity: str, note: str = ""):
        issues.append({"type": kind, "severity": severity, "count": 1, "examples": [], "note": note})

    flag("MOJIBAKE", "critical") if contains_mojibake(text) else None
    add(
        "PAGE_NUMBER_CONTAMINATION",
        "minor",
        PAGE_MARKER,
        "Page marker is not legal text; preserve page lineage and remove only from derived retrieval text.",
    )
    add(
        "PAGE_NUMBER_CONTAMINATION",
        "minor",
        PAGE_NUMBER,
        "Standalone page number is suspected and requires page-aware confirmation.",
    )
    add("DUPLICATED_WORD", "review", DUPLICATE_WORD)
    add(
        "WORD_JOIN_ERROR", "review", JOINED_WORD, "Pattern is a suspicion only; legal compound terms must be protected."
    )
    add("WORD_SPLIT_ERROR", "review", SPLIT_WORD)
    add(
        "OCR_LEGAL_REFERENCE",
        "review",
        OCR_LEGAL,
        "Possible OCR spelling/diacritic issue in a legal term or identifier.",
    )
    add("OCR_LETTER_DIGIT_CONFUSION", "high", LETTER_DIGIT)
    add("OCR_GARBAGE", "high", GARBAGE)
    add("UNUSUAL_CHARACTER", "review", UNUSUAL)
    flag("MISSING_PAGE_PROVENANCE", "high") if not record.get("source_page") else None
    flag("MISSING_SOURCE_URL", "high") if not record.get("source_url") else None
    score = 0
    for issue in issues:
        score += {"critical": 40, "high": 20, "review": 8, "minor": 3}.get(issue["severity"], 1) * min(
            issue["count"], 3
        )
    score = min(100, score)
    return issues, score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "data/reports/text_quality_report.json")
    parser.add_argument("--issues", type=Path, default=ROOT / "data/reports/text_quality_issues.jsonl")
    parser.add_argument("--review-queue", type=Path, default=ROOT / "data/review/high_risk_text_review_queue.jsonl")
    parser.add_argument(
        "--correction-queue", type=Path, default=ROOT / "data/review/spelling_correction_candidates.jsonl"
    )
    args = parser.parse_args()
    paths = [
        ROOT / "data/legal_corpus.jsonl",
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
    ]
    summary = Counter()
    risk_bands = Counter()
    total = 0
    high: list[dict] = []
    corrections: list[dict] = []
    issue_lines: list[str] = []
    for path in paths:
        for record in read_jsonl(path):
            total += 1
            issues, score = audit(str(record.get("raw_text", "")), record)
            band = (
                "LOW_RISK"
                if score <= 10
                else "MINOR_ISSUES"
                if score <= 30
                else "NEEDS_REVIEW"
                if score <= 60
                else "HIGH_RISK"
                if score <= 80
                else "CRITICAL"
            )
            risk_bands[band] += 1
            for issue in issues:
                summary[issue["type"]] += 1
            if issues:
                item = {
                    "record_id": record.get("chunk_id"),
                    "document_id": record.get("document_id"),
                    "source": str(path.relative_to(ROOT)),
                    "risk_score": score,
                    "risk_band": band,
                    "issues": issues,
                    "original_content_hash": record.get("text_hash"),
                    "correction_status": "REVIEW_REQUIRED",
                }
                issue_lines.append(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
                if score >= 31:
                    high.append(item)
                if any(
                    i["type"]
                    in {
                        "OCR_LEGAL_REFERENCE",
                        "OCR_LETTER_DIGIT_CONFUSION",
                        "OCR_GARBAGE",
                        "WORD_JOIN_ERROR",
                        "WORD_SPLIT_ERROR",
                        "DUPLICATED_WORD",
                    }
                    for i in issues
                ):
                    corrections.append(item)
    report = {
        "report_type": "text_quality",
        "policy": "Confirmed source-grounded corrections are separate from suspected OCR/spelling issues; this audit never mutates text.",
        "records": total,
        "issue_counts": dict(sorted(summary.items())),
        "risk_bands": dict(sorted(risk_bands.items())),
        "confirmed_corrections": 0,
        "source_verified_corrections": 0,
        "review_required_corrections": len(corrections),
        "original_texts_changed": 0,
    }
    for target in (args.report, args.issues, args.review_queue, args.correction_queue):
        target = target if target.is_absolute() else ROOT / target
        target.parent.mkdir(parents=True, exist_ok=True)
    (args.report if args.report.is_absolute() else ROOT / args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.issues if args.issues.is_absolute() else ROOT / args.issues).write_text(
        "\n".join(issue_lines) + ("\n" if issue_lines else ""), encoding="utf-8"
    )
    (args.review_queue if args.review_queue.is_absolute() else ROOT / args.review_queue).write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in high), encoding="utf-8"
    )
    (args.correction_queue if args.correction_queue.is_absolute() else ROOT / args.correction_queue).write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in corrections),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
