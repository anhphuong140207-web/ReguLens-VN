"""Export a portable review bundle for external/GPT verification."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "legal_corpus.jsonl"
OUTPUT = ROOT / "data" / "eval" / "review_bundle.md"


def main() -> None:
    rows = [json.loads(line) for line in INPUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = [
        "# ReguLens VN — Legal Corpus Review Bundle",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Review each `raw_text` against `source_url`. Do not change a record to `approved` unless the official source matches character-by-character.",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['chunk_id']}",
                "",
                f"- Document: {row.get('document_number')} — {row.get('document_title')}",
                f"- Locator: {row.get('locator')}",
                f"- Review state: `{row.get('review_state')}`",
                f"- Validity status: `{row.get('validity_status')}`",
                f"- Evidence role: `{row.get('evidence_role', '')}`",
                f"- Snapshot: `{row.get('snapshot_id')}`",
                f"- Verification date: `{row.get('verification_date', '')}`",
                f"- SHA-256: `{row.get('text_hash', '')}`",
                f"- Official source: {row.get('source_url')}",
                f"- Transcription source: {row.get('transcription_source_url', '')}",
                "",
                "### raw_text",
                "",
                "```text",
                row.get("raw_text", ""),
                "```",
                "",
            ]
        )
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
