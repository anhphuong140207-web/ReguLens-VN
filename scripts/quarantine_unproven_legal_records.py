"""Move legal-corpus rows that cannot be current evidence into review storage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def should_quarantine(row: dict) -> bool:
    if row.get("review_state") != "approved":
        return False
    source_url = row.get("source_url")
    return (
        not isinstance(source_url, str)
        or not source_url.startswith("https://")
        or row.get("source_type") == "user_uploaded_pending_verification"
        or not row.get("article_number")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/legal_corpus.jsonl"))
    parser.add_argument(
        "--quarantine",
        type=Path,
        default=Path("data/review/quarantined_legal_records.jsonl"),
    )
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept: list[dict] = []
    quarantined: list[dict] = []
    for row in rows:
        if should_quarantine(row):
            row = dict(row)
            row["review_state"] = "needs_human_verification"
            row["validity_status"] = "unknown"
            row["evidence_role"] = "draft_navigation_only"
            row["quarantine_reason"] = "approved record lacked official provenance or article locator"
            quarantined.append(row)
        else:
            kept.append(row)

    if quarantined:
        args.quarantine.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if args.quarantine.exists():
            existing = [
                json.loads(line) for line in args.quarantine.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        existing_ids = {row.get("chunk_id") for row in existing}
        existing.extend(row for row in quarantined if row.get("chunk_id") not in existing_ids)
        args.quarantine.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in existing) + "\n",
            encoding="utf-8",
        )
        args.input.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in kept) + "\n",
            encoding="utf-8",
        )
    print(f"kept={len(kept)} quarantined={len(quarantined)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
