"""Validate ReguLens article-level JSONL records without approving legal content."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import require_eligible_corpus

REQUIRED = {
    "chunk_id",
    "provision_id",
    "document_id",
    "document_number",
    "document_title",
    "article_number",
    "locator",
    "citation_text",
    "raw_text",
    "embedding_text",
    "source_url",
    "source_type",
    "parent_ids",
    "related_ids",
    "validity_status",
    "review_state",
    "snapshot_id",
    "text_hash",
    "text_hash_algorithm",
    "schema_version",
}
REQUIRED_DRAFT = {
    "chunk_id",
    "provision_id",
    "document_id",
    "document_number",
    "document_title",
    "article_number",
    "locator",
    "citation_text",
    "raw_text",
    "source_url",
    "source_type",
    "validity_status",
    "review_state",
    "snapshot_id",
    "schema_version",
}


def main(path: str, production: bool = False) -> int:
    if production:
        try:
            records, audit = require_eligible_corpus(path, ROOT)
        except Exception as exc:
            print(f"PRODUCTION GATE FAILED: {exc}")
            return 1
        print(
            f"Valid production corpus: {len(records)} record(s); eligible={audit.eligible}; candidates={audit.candidates}"
        )
        return 0
    errors: list[str] = []
    seen: set[str] = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc}")
            continue
        required = REQUIRED_DRAFT if row.get("review_state") == "needs_human_verification" else REQUIRED
        missing = required - row.keys()
        if missing:
            errors.append(f"line {line_no}: missing {sorted(missing)}")
        chunk_id = row.get("chunk_id")
        if chunk_id in seen:
            errors.append(f"line {line_no}: duplicate chunk_id {chunk_id}")
        seen.add(chunk_id)
        if not isinstance(row.get("raw_text"), str) or not row.get("raw_text", "").strip():
            errors.append(f"line {line_no}: raw_text is empty")
        if row.get("review_state") == "approved" and row.get("validity_status") == "effective_candidate":
            errors.append(f"line {line_no}: candidate validity cannot be approved")
        if row.get("review_state") == "approved":
            if not isinstance(row.get("source_url"), str) or not row.get("source_url", "").startswith("https://"):
                errors.append(f"line {line_no}: approved record requires an official https source_url")
            if row.get("source_type") == "user_uploaded_pending_verification":
                errors.append(f"line {line_no}: user-uploaded pending-verification record cannot be approved")
            if not row.get("article_number"):
                errors.append(f"line {line_no}: approved record requires article_number")
        if row.get("text_hash_algorithm") == "md5":
            expected = hashlib.md5(row["raw_text"].encode("utf-8")).hexdigest()
            if row.get("text_hash") != expected:
                errors.append(f"line {line_no}: md5 does not match raw_text")
        if row.get("text_hash_algorithm") == "sha256":
            expected = hashlib.sha256(row["raw_text"].encode("utf-8")).hexdigest()
            if row.get("text_hash") != expected:
                errors.append(f"line {line_no}: sha256 does not match raw_text")
    if errors:
        print("\\n".join(errors))
        return 1
    print(f"Valid JSONL: {len(seen)} record(s)")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="data/legal_corpus.jsonl")
    parser.add_argument(
        "--production", action="store_true", help="apply fail-closed source/hash/encoding/snapshot gates"
    )
    args = parser.parse_args()
    raise SystemExit(main(args.path, args.production))
