"""Convert the survey catalog into opt-in, unapproved retrieval chunks."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "survey" / "survey_catalog_utf8.txt"
OUTPUT = ROOT / "data" / "survey" / "survey_draft_corpus.jsonl"


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8").strip()
    sections = [part.strip() for part in re.split(r"\n(?=\d+\.\s+)", text) if part.strip()]
    records = []
    for index, section in enumerate(sections):
        words = section.split()
        for part_index in range(0, len(words), 650):
            chunk_text = " ".join(words[part_index : part_index + 650]).strip()
            if not chunk_text:
                continue
            chunk_id = f"SURVEY_CATALOG_2026::DRAFT-{index:04d}-{part_index // 650:03d}"
            records.append(
                {
                    "chunk_id": chunk_id,
                    "provision_id": chunk_id,
                    "document_id": "SURVEY_CATALOG_2026",
                    "document_number": "survey-reference-2026-10-06",
                    "document_title": "Danh mục survey pháp luật lao động",
                    "header_dieu": f"Survey draft {index + 1}",
                    "raw_text": chunk_text,
                    "source_type": "survey_reference_draft",
                    "review_state": "needs_human_verification",
                    "validity_status": "unknown",
                    "evidence_role": "draft_navigation_only",
                    "source_url": None,
                    "locator": f"survey_catalog_utf8.txt section {index + 1}",
                }
            )
    OUTPUT.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} draft chunks to {OUTPUT}")


if __name__ == "__main__":
    main()
