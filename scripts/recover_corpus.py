"""Safely isolate candidate-derived rows from the production corpus.

Default is read-only. `--apply` creates a verified backup and writes a new
candidate-only recovery artifact plus a clean, versioned corpus snapshot.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import corpus_checksum, is_candidate_record, read_jsonl, sha256_file, sha256_text


def repair_mojibake(value: str) -> tuple[str, bool]:
    """Apply only a reversible UTF-8-as-Latin-1 repair when it improves markers."""
    if not isinstance(value, str):
        return value, False
    before = sum(value.count(marker) for marker in ("Ã", "Ä", "áº", "â€"))
    try:
        candidate = value.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value, False
    after = sum(candidate.count(marker) for marker in ("Ã", "Ä", "áº", "â€"))
    if before and after < before:
        return candidate, True
    return value, False


def enrich_core_record(record: dict, root: Path) -> dict:
    mapping = {
        "BLLD2019": "data/raw/45.signed.pdf",
        "BLLD_VBHN_2026": "data/raw/18-vbhn-vpqh.pdf",
        "ND145_2020": "data/raw/145.signed.pdf",
    }
    updated = dict(record)
    pdf = mapping.get(record.get("document_id"))
    if pdf:
        pdf_path = root / pdf
        updated["source_pdf"] = pdf
        updated["source_pdf_sha256"] = sha256_file(pdf_path)
    repaired_fields: list[str] = []
    for field in ("document_title", "locator", "citation_text", "raw_text", "embedding_text"):
        if isinstance(updated.get(field), str):
            repaired, changed = repair_mojibake(updated[field])
            if changed:
                updated[field] = repaired
                repaired_fields.append(field)
    if repaired_fields:
        updated["encoding_repair"] = {
            "method": "reversible_latin1_utf8_roundtrip",
            "fields": repaired_fields,
            "original_raw_text_hash": record.get("text_hash"),
        }
        updated["text_hash_algorithm"] = "sha256"
        updated["text_hash"] = sha256_text(updated.get("raw_text", ""))
    updated["snapshot_id"] = "corpus_2026-12-06_core_recovered_v1"
    updated.setdefault("source_registry_version", "source_registry.json@working-tree-2026-12-06")
    return updated


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="perform the non-destructive, backed-up migration")
    args = parser.parse_args()
    source = ROOT / "data/legal_corpus.jsonl"
    rows = read_jsonl(source)
    candidates = [row for row in rows if is_candidate_record(row)]
    canonical = [row for row in rows if not is_candidate_record(row)]
    stamp = "2026-12-06"
    backup_dir = ROOT / "data/review/backups" / f"corpus-recovery-{stamp}"
    print(f"source={source.relative_to(ROOT)} total={len(rows)} candidate={len(candidates)} canonical={len(canonical)}")
    if not args.apply:
        print("dry-run only; rerun with --apply to create backup and recovery snapshot")
        return 0
    if backup_dir.exists() and not candidates:
        print(f"already recovered; verified backup retained at {backup_dir.relative_to(ROOT)}; no-op")
        return 0
    if backup_dir.exists():
        raise SystemExit(f"refusing to overwrite existing backup: {backup_dir}")
    backup_dir.mkdir(parents=True)
    backup = backup_dir / source.name
    shutil.copy2(source, backup)
    manifest = {
        "migration_id": f"corpus-recovery-{stamp}",
        "created_at": datetime.now(UTC).isoformat(),
        "source": str(source.relative_to(ROOT)),
        "backup": str(backup.relative_to(ROOT)),
        "source_sha256": sha256_file(source),
        "backup_sha256": sha256_file(backup),
        "source_records": len(rows),
        "candidate_records_moved": len(candidates),
        "canonical_records_retained": len(canonical),
        "candidate_checksum": corpus_checksum(candidates),
        "canonical_before_checksum": corpus_checksum(canonical),
        "rollback": f"copy {backup.relative_to(ROOT)} back to {source.relative_to(ROOT)} after verifying backup_sha256",
    }
    if manifest["source_sha256"] != manifest["backup_sha256"]:
        raise SystemExit("backup checksum mismatch; source was not changed")
    candidate_path = ROOT / "data/review" / f"recovered_candidates_{stamp}.jsonl"
    write_jsonl(candidate_path, candidates)
    clean = [enrich_core_record(row, ROOT) for row in canonical]
    snapshot_path = ROOT / "data/snapshots/corpus_2026-12-06_core_recovered_v1.jsonl"
    write_jsonl(snapshot_path, clean)
    write_jsonl(source, clean)
    manifest.update(
        {
            "candidate_artifact": str(candidate_path.relative_to(ROOT)),
            "snapshot_artifact": str(snapshot_path.relative_to(ROOT)),
            "new_corpus_sha256": sha256_file(source),
            "new_corpus_checksum": corpus_checksum(clean),
            "new_corpus_records": len(clean),
            "encoding_repair": "reversible repair recorded per changed record; candidate rows unchanged",
        }
    )
    (backup_dir / "migration_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
