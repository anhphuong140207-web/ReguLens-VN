"""Build a deterministic, fail-closed approved corpus snapshot."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import corpus_checksum, require_eligible_corpus, sha256_file


def git_revision() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
            ).stdout.strip()
            or "unknown"
        )
    except OSError:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/legal_corpus.jsonl")
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/snapshots")
    parser.add_argument("--source-registry-version", default="source_registry.json@working-tree")
    args = parser.parse_args()
    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    all_records, audit = require_eligible_corpus(input_path, ROOT)
    records = [record for record in all_records if record.get("evidence_role") != "provenance_only"]
    records = sorted(
        records,
        key=lambda row: (
            str(row.get("document_id")),
            str(row.get("article_number")),
            str(row.get("locator")),
            str(row.get("chunk_id")),
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    staging = output_dir / ".staging" / args.snapshot_id
    if staging.exists():
        raise SystemExit(f"refusing to overwrite existing staging directory: {staging}")
    staging.mkdir(parents=True)
    snapshot_path = staging / "legal_corpus.jsonl"
    snapshot_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in records),
        encoding="utf-8",
    )
    manifest = {
        "snapshot_id": args.snapshot_id,
        "schema_version": "1.0",
        "corpus_checksum": corpus_checksum(records),
        "corpus_file_sha256": sha256_file(snapshot_path),
        "source_registry_version": args.source_registry_version,
        "approved_record_count": len(records),
        "provenance_only_record_count": len(all_records) - len(records),
        "candidate_record_count": 0,
        "quarantined_record_count": 0,
        "included_document_versions": sorted({f"{row.get('document_id')}@{row.get('snapshot_id')}" for row in records}),
        "build_timestamp": datetime.now(UTC).isoformat(),
        "code_version": git_revision(),
        "validator_results": {
            "eligible": audit.eligible,
            "duplicates": audit.duplicate_ids,
            "errors": list(audit.errors),
        },
        "coverage_limitations": [
            "Core reviewed records only; candidate and OCR material excluded.",
            "Graph artifacts not built.",
        ],
        "deterministic_order": "document_id, article_number, locator, chunk_id",
        "platform": platform.platform(),
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    final_dir = output_dir / args.snapshot_id
    if final_dir.exists():
        raise SystemExit(f"refusing to overwrite existing snapshot: {final_dir}")
    staging.rename(final_dir)
    print(json.dumps({"snapshot_dir": str(final_dir.relative_to(ROOT)), **manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
