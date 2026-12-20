"""Read-only UTF-8/mojibake audit with conservative, optional repair."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MOJIBAKE_RE = re.compile(
    r"(?:\u00c3[\u0080-\u00bf]|\u00c2[\u0080-\u00bf]|"
    r"\u00c4[\u0080-\u00bf]|\u00e1[\u0080-\u00bf]{1,2}|"
    r"\u00e2[\u0080-\u00bf]{1,2}|\ufffd)"
)
REPLACEMENT = "\ufffd"


def suspicion_score(value: str) -> int:
    score = len(MOJIBAKE_RE.findall(value))
    score += value.count(REPLACEMENT) * 4
    return score


def conservative_repair(value: str) -> tuple[str, str]:
    """Return unchanged, safe repair, or ambiguous; never drops characters."""
    before = suspicion_score(value)
    if not before:
        return value, "not_suspect"
    try:
        candidate = value.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value, "ambiguous"
    after = suspicion_score(candidate)
    if after < before and candidate.encode("utf-8").decode("utf-8") == candidate:
        return candidate, "safe_roundtrip"
    return value, "ambiguous"


def audit_text(value: str) -> dict[str, Any]:
    repaired, action = conservative_repair(value)
    return {
        "characters": len(value),
        "suspicion_score": suspicion_score(value),
        "repair_action": action,
        "after_score": suspicion_score(repaired),
        "changed": repaired != value,
        "before_example": value[:180].encode("unicode_escape").decode("ascii") if suspicion_score(value) else None,
        "after_example": repaired[:180].encode("unicode_escape").decode("ascii") if repaired != value else None,
    }


def audit_file(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    result: dict[str, Any] = {
        "path": str(path.relative_to(ROOT)),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "utf8_valid": True,
        "fields": [],
        "records": 0,
    }
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        result["utf8_valid"] = False
        result["decode_error"] = str(exc)
        return result
    if path.suffix.lower() in {".json", ".jsonl"}:
        if path.suffix.lower() == ".json":
            try:
                values = [(1, json.loads(text))]
            except json.JSONDecodeError as exc:
                result.setdefault("parse_errors", []).append(str(exc))
                values = []
        else:
            values = []
            for line_number, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    values.append((line_number, json.loads(line)))
                except json.JSONDecodeError as exc:
                    result.setdefault("parse_errors", []).append(f"line {line_number}: {exc}")

        def walk(value: Any, location: str, record_number: int) -> None:
            if isinstance(value, dict):
                for field, field_value in value.items():
                    walk(field_value, f"{location}.{field}", record_number)
            elif isinstance(value, list):
                for index, field_value in enumerate(value):
                    walk(field_value, f"{location}[{index}]", record_number)
            elif isinstance(value, str):
                report = audit_text(value)
                if report["suspicion_score"] or report["changed"]:
                    result["fields"].append({"record": record_number, "field": location, **report})

        for record_number, value in values:
            result["records"] += 1
            walk(value, "$", record_number)
    else:
        report = audit_text(text)
        if report["suspicion_score"] or report["changed"]:
            result["fields"].append({"record": None, "field": "__file__", **report})
    result["suspect_field_count"] = len(result["fields"])
    result["safe_repair_count"] = sum(1 for item in result["fields"] if item["repair_action"] == "safe_roundtrip")
    result["ambiguous_count"] = sum(1 for item in result["fields"] if item["repair_action"] == "ambiguous")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", action="append", type=Path, help="file or directory; repeatable")
    parser.add_argument("--output", type=Path, default=ROOT / "data/reports/encoding_audit.json")
    parser.add_argument(
        "--repair", action="store_true", help="not enabled for bulk legal data; use only with an explicit single file"
    )
    args = parser.parse_args()
    paths = args.path or [
        ROOT / "data/legal_corpus.jsonl",
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
        ROOT / "data/source_registry.json",
        ROOT / "data/corpus_manifest.json",
        ROOT / "data/legal_documents",
    ]
    files: list[Path] = []
    for path in paths:
        path = path if path.is_absolute() else ROOT / path
        if path.is_dir():
            files.extend(
                sorted(
                    item
                    for item in path.rglob("*")
                    if item.is_file() and item.suffix.lower() in {".json", ".jsonl", ".txt", ".md"}
                )
            )
        elif path.exists():
            files.append(path)
    results = [audit_file(path) for path in sorted(set(files))]
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "audit_type": "encoding",
        "mode": "read_only" if not args.repair else "repair_requested_but_not_applied",
        "files": results,
        "repair_policy": "Only conservative reversible round-trip candidates are reported; no bulk mutation is performed.",
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "files": len(results),
                "suspect_fields": sum(item.get("suspect_field_count", 0) for item in results),
                "safe_repairs": sum(item.get("safe_repair_count", 0) for item in results),
                "ambiguous": sum(item.get("ambiguous_count", 0) for item in results),
                "output": str(output.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
