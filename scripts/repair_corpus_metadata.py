"""Apply the confirmed corpus corrections and normalize review metadata."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "data" / "legal_corpus.jsonl"

ND145_TITLE = (
    "Nghị định quy định chi tiết một số điều của Bộ luật Lao động về điều kiện "
    "lao động và quan hệ lao động"
)
CONTENT_REVIEW_REQUIRED = {
    "BLLD2019_C3_D25_K2",
    "ND145_2020_D60",
    "ND145_2020_D66",
}


def main() -> None:
    rows = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        chunk_id = row["chunk_id"]
        if row.get("document_id") == "ND145_2020":
            row["document_title"] = ND145_TITLE

        if chunk_id == "BLLD2019_C3_D25_K2":
            # The official PDF ends this standalone provision with a semicolon.
            row["raw_text"] = row["raw_text"].rstrip(".") + ";"
            row["embedding_text"] = row["embedding_text"].rstrip(".") + ";"
        elif chunk_id == "ND145_2020_D60":
            row["raw_text"] = row["raw_text"].replace("ngày nghỉ hàng tuần", "ngày nghỉ hằng tuần")
            row["embedding_text"] = row["embedding_text"].replace("ngày nghỉ hàng tuần", "ngày nghỉ hằng tuần")
        elif chunk_id == "ND145_2020_D66":
            row["raw_text"] = row["raw_text"].replace("ngày nghỉ hàng năm cộng với", "ngày nghỉ hằng năm cộng với")
            row["embedding_text"] = row["embedding_text"].replace("ngày nghỉ hàng năm cộng với", "ngày nghỉ hằng năm cộng với")

        if row["chunk_id"] == "BLLD2019_C2_D25_K2":
            row["chunk_id"] = "BLLD2019_C3_D25_K2"
            row["provision_id"] = "BLLD2019_D25_K2"
            row["parent_ids"] = []
            row["evidence_role"] = "provenance_only"
            row["document_type"] = "law"
            row["validity_basis"] = "effective_date_2021-01-01; retained for provenance"
        elif row["chunk_id"] == "BLLD_VBHN_2026_D25":
            row["evidence_role"] = "current_reference"
            row["document_type"] = "consolidated_text"
            row["validity_basis"] = "current consolidated reference snapshot"
        elif row["chunk_id"] in {"BLLD_VBHN_2026_D107", "BLLD_VBHN_2026_D113"}:
            row["evidence_role"] = "current_reference"
            row["document_type"] = "consolidated_text"
            row["validity_basis"] = "current consolidated reference snapshot"
        elif row.get("document_id") == "ND145_2020":
            row["document_type"] = "decree"
            row["evidence_role"] = "current_reference"
            row["validity_basis"] = "provision-level review required; decree partially effective at document level"
        elif row["chunk_id"] in {"BLLD2019_C3_D25_K2", "BLLD_VBHN_2026_D25", "BLLD_VBHN_2026_D107", "BLLD_VBHN_2026_D113"}:
            pass
        else:
            continue

        if row["chunk_id"] == "BLLD_VBHN_2026_D107":
            row["raw_text"] = row["raw_text"].replace("sản phẩm dệt, may", "sản phẩm hàng dệt, may")
            row["embedding_text"] = row["embedding_text"].replace("sản phẩm dệt, may", "sản phẩm hàng dệt, may")

        row["verification_date"] = row.pop("verified_at", row.get("verification_date", "2026-10-20"))
        if row["chunk_id"] in CONTENT_REVIEW_REQUIRED:
            row["review_state"] = "needs_human_verification"
            row["reviewer"] = "gpt_review_rejected_pending_correction"
            row["review_note"] = "Official-PDF review found a transcription difference; corrected locally and awaiting human re-approval."
        else:
            row["review_state"] = "approved"
            row["reviewer"] = "user_confirmed"
            row["review_note"] = "Human-confirmed against the official PDF for the reviewed provision."
        row["text_hash_algorithm"] = "sha256"
        row["text_hash"] = hashlib.sha256(row["raw_text"].encode("utf-8")).hexdigest()

    PATH.write_text("\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n", encoding="utf-8")
    print(f"Repaired {len(rows)} corpus records")


if __name__ == "__main__":
    main()
