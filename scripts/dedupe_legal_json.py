"""Remove exact duplicate chunk records from the legal JSONL corpus."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def dedupe(path: Path) -> int:
    rows: list[dict] = []
    by_id: dict[str, str] = {}
    duplicates = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        chunk_id = row.get("chunk_id")
        fingerprint = json.dumps(row, ensure_ascii=False, sort_keys=True)
        if chunk_id in by_id:
            if by_id[chunk_id] != fingerprint:
                raise ValueError(f"conflicting duplicate chunk_id at line {line_number}: {chunk_id}")
            duplicates += 1
            continue
        by_id[chunk_id] = fingerprint
        rows.append(row)
    if duplicates:
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n",
            encoding="utf-8",
        )
        temp.replace(path)
    return duplicates


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/legal_corpus.jsonl")
    print(f"removed_exact_duplicates={dedupe(target)} path={target}")
