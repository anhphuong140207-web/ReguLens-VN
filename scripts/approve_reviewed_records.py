"""Apply an explicit human confirmation to the reviewed draft records."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "data" / "legal_corpus.jsonl"
CONFIRMED = {
    "BLLD2019_C3_D25_K2",
    "BLLD_VBHN_2026_D25",
    "BLLD_VBHN_2026_D107",
    "BLLD_VBHN_2026_D113",
    "ND145_2020_D60",
    "ND145_2020_D61",
    "ND145_2020_D66",
}


def main() -> None:
    rows = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    found = set()
    for row in rows:
        if row.get("chunk_id") not in CONFIRMED:
            continue
        found.add(row["chunk_id"])
        row["review_state"] = "approved"
        row["reviewer"] = "user_confirmed"
        row["verification_date"] = "2026-10-20"
        row["validity_status"] = "effective"
        row["embedding_text"] = f"{row.get('document_title', '')}\n{row.get('locator', '')}\n{row['raw_text']}"
        row.setdefault("parent_ids", [])
        row.setdefault("related_ids", [])
        row["text_hash_algorithm"] = "sha256"
        row["text_hash"] = hashlib.sha256(row["raw_text"].encode("utf-8")).hexdigest()
        if row["chunk_id"] == "BLLD2019_C3_D25_K2":
            row["parent_ids"] = ["BLLD2019_C3_D25_CauDan"]
    missing = CONFIRMED - found
    if missing:
        raise SystemExit(f"Missing confirmed records: {sorted(missing)}")

    existing_ids = {row.get("chunk_id") for row in rows}
    for row in rows:
        if row.get("chunk_id") not in CONFIRMED:
            continue
        row["review_note"] = "Human-confirmed against the official PDF after correction review."
        row["parent_ids"] = [
            parent_id for parent_id in row.get("parent_ids", []) if parent_id in existing_ids
        ]

    PATH.write_text("\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n", encoding="utf-8")
    print(f"Approved {len(found)} records: {', '.join(sorted(found))}")


if __name__ == "__main__":
    main()
