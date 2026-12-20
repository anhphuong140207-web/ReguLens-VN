"""Apply explicit CSV text corrections to the review candidate corpus."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "review" / "legal_clause_candidates.jsonl"
BACKUP = ROOT / "data" / "review" / "legal_clause_candidates.pre_csv.jsonl"
DETAILS = Path(r"C:\Users\Admin\Downloads\bang_loi_chinh_ta_chi_tiet.csv")


def main() -> None:
    shutil.copy2(TARGET, BACKUP)
    rows = [json.loads(line) for line in TARGET.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["chunk_id"]: row for row in rows}
    corrections: dict[str, list[tuple[str, str]]] = {}
    with DETAILS.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            chunk_id = (item.get("chunk_id") or "").strip()
            before = item.get("truoc") or ""
            after = item.get("sau") or ""
            if chunk_id and before and before != after:
                corrections.setdefault(chunk_id, []).append((before, after))

    changed_chunks = 0
    replacements = 0
    unmatched = Counter()
    for chunk_id, edits in corrections.items():
        row = by_id.get(chunk_id)
        if row is None:
            unmatched["missing_chunk"] += len(edits)
            continue
        original = row["raw_text"]
        text = original
        for before, after in sorted(edits, key=lambda pair: len(pair[0]), reverse=True):
            count = text.count(before)
            if not count:
                unmatched[before] += 1
                continue
            text = text.replace(before, after)
            replacements += count
        if text != original:
            row["raw_text"] = text
            row["embedding_text"] = f"{row.get('document_title', '')}\n{row.get('locator', '')}\n{text}"
            row["text_hash_algorithm"] = "sha256"
            row["text_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            changed_chunks += 1

    TARGET.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n", encoding="utf-8"
    )
    print(f"CHUNKS={len(rows)}")
    print(f"CHANGED_CHUNKS={changed_chunks}")
    print(f"REPLACEMENTS={replacements}")
    print(f"UNMATCHED={sum(unmatched.values())}")
    if unmatched:
        print("UNMATCHED_TOP=" + json.dumps(unmatched.most_common(20), ensure_ascii=False))
    print(f"BACKUP={BACKUP}")


if __name__ == "__main__":
    main()
