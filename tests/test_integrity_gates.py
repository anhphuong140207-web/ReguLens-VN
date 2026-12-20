import json
from pathlib import Path

import pytest

from src.integrity import IntegrityError, audit_records, corpus_checksum, require_eligible_corpus, validate_active_index


def _record(tmp_path: Path, **overrides):
    pdf = tmp_path / "source.pdf"
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with pdf.open("wb") as handle:
        writer.write(handle)
    raw = "Nội dung tiếng Việt đã được xác minh."
    record = {
        "chunk_id": "DOC::D1::1",
        "provision_id": "DOC::D1::1",
        "document_id": "DOC",
        "document_number": "1/2026",
        "document_title": "Văn bản thử nghiệm",
        "article_number": 1,
        "locator": "Điều 1",
        "citation_text": "Điều 1",
        "raw_text": raw,
        "embedding_text": raw,
        "source_url": "https://example.test/source",
        "source_type": "official_government_portal",
        "source_pdf": "source.pdf",
        "source_pdf_sha256": __import__("hashlib").sha256(pdf.read_bytes()).hexdigest(),
        "source_page": 1,
        "parent_ids": [],
        "related_ids": [],
        "validity_status": "effective",
        "review_state": "approved",
        "snapshot_id": "test_snapshot",
        "text_hash": __import__("hashlib").sha256(raw.encode()).hexdigest(),
        "text_hash_algorithm": "sha256",
        "schema_version": "1.0",
        "evidence_role": "current_reference",
    }
    record.update(overrides)
    return record


def _write(path: Path, records):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def test_candidate_marked_approved_fails_closed(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write(path, [_record(tmp_path, snapshot_id="candidate_snapshot")])
    with pytest.raises(IntegrityError, match="production corpus gate failed"):
        require_eligible_corpus(path, tmp_path)


def test_approval_without_source_hash_fails(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write(path, [_record(tmp_path, source_pdf_sha256=None)])
    with pytest.raises(IntegrityError):
        require_eligible_corpus(path, tmp_path)


def test_invalid_source_hash_fails(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write(path, [_record(tmp_path, source_pdf_sha256="0" * 64)])
    with pytest.raises(IntegrityError, match="hash mismatch"):
        require_eligible_corpus(path, tmp_path)


def test_known_mojibake_fails(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write(path, [_record(tmp_path, raw_text="Bá»™ luáº­t")])
    with pytest.raises(IntegrityError, match="mojibake"):
        require_eligible_corpus(path, tmp_path)


def test_missing_page_traceability_fails(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write(path, [_record(tmp_path, source_page=None)])
    with pytest.raises(IntegrityError, match="source_page"):
        require_eligible_corpus(path, tmp_path)


def test_duplicate_ids_fail(tmp_path):
    path = tmp_path / "corpus.jsonl"
    first = _record(tmp_path)
    second = _record(
        tmp_path, raw_text="Nội dung khác", text_hash=__import__("hashlib").sha256("Nội dung khác".encode()).hexdigest()
    )
    _write(path, [first, second])
    with pytest.raises(IntegrityError, match="duplicates=1"):
        require_eligible_corpus(path, tmp_path)


def test_provenance_only_is_not_a_production_chunk(tmp_path):
    rows = [_record(tmp_path, evidence_role="provenance_only")]
    audit = audit_records(rows, tmp_path)
    assert audit.eligible == 1
    assert corpus_checksum(rows)


def test_valid_utf8_record_passes(tmp_path):
    path = tmp_path / "corpus.jsonl"
    _write(path, [_record(tmp_path)])
    records, audit = require_eligible_corpus(path, tmp_path)
    assert len(records) == 1 and audit.errors == ()


def test_active_index_missing_fails(tmp_path):
    with pytest.raises(IntegrityError, match="active index pointer"):
        validate_active_index(tmp_path)
