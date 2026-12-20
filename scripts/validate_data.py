"""Centralized data quality validator with PASS/WARNING/ERROR/BLOCKED states."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import IntegrityError, audit_records, read_jsonl, validate_active_index


def check(name: str, status: str, detail: str) -> dict[str, str]:
    return {"check": name, "status": status, "detail": detail}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--production", action="store_true", help="return non-zero when mandatory production gates fail"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/reports/validation_report.json")
    args = parser.parse_args()
    checks: list[dict[str, str]] = []
    corpus_path = ROOT / "data/legal_corpus.jsonl"
    try:
        records = read_jsonl(corpus_path)
        audit = audit_records(records, ROOT)
        if audit.errors or audit.candidates or audit.duplicate_ids:
            checks.append(
                check(
                    "corpus_production_gate",
                    "ERROR",
                    f"eligible={audit.eligible} total={audit.total} candidates={audit.candidates} duplicates={audit.duplicate_ids}; {list(audit.errors[:3])}",
                )
            )
        else:
            checks.append(check("corpus_production_gate", "PASS", f"eligible={audit.eligible} total={audit.total}"))
    except Exception as exc:
        checks.append(check("corpus_parse", "ERROR", str(exc)))
    for path in (
        ROOT / "data/review/legal_clause_candidates.jsonl",
        ROOT / "data/review/legal_clause_candidates_32.jsonl",
    ):
        if not path.exists():
            checks.append(check(f"candidate:{path.name}", "WARNING", "missing candidate artifact"))
            continue
        rows = read_jsonl(path)
        # Candidate audit is structural/read-only. Do not hash the same large
        # source PDF once per candidate; source hashes are checked by the
        # source inventory and production gate with a bounded file set.
        audit = audit_records(rows)
        checks.append(
            check(
                f"candidate:{path.name}",
                "WARNING",
                f"candidate_only expected; rows={len(rows)} duplicates={audit.duplicate_ids} mojibake={audit.mojibake_records}",
            )
        )
    try:
        index = validate_active_index(ROOT)
        checks.append(
            check("active_index", "PASS", f"snapshot={index['manifest']['snapshot_id']} chunks={index['chunk_count']}")
        )
    except IntegrityError as exc:
        checks.append(check("active_index", "BLOCKED", str(exc)))
    except Exception as exc:
        checks.append(check("active_index", "ERROR", str(exc)))
    manifest = ROOT / "data/survey/extracted/extraction_manifest.json"
    queue = ROOT / "data/survey/ocr_queue_manifest.json"
    if manifest.exists() and queue.exists():
        entries = json.loads(manifest.read_text(encoding="utf-8")).get("entries", [])
        queue_payload = json.loads(queue.read_text(encoding="utf-8"))
        checks.append(
            check(
                "manifest_mapping",
                "PASS",
                f"sources={len(entries)} ocr_tasks={len(queue_payload.get('entries', []))} review_tasks={len(queue_payload.get('review_entries', []))}",
            )
        )
    else:
        checks.append(check("manifest_mapping", "ERROR", "required manifests missing"))
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "production" if args.production else "audit",
        "checks": checks,
        "critical_failures": [item for item in checks if item["status"] in {"ERROR", "BLOCKED"}],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in checks:
        print(f"{item['status']}: {item['check']}: {item['detail']}")
    return 1 if args.production and payload["critical_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
