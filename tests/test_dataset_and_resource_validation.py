"""Automated dataset integrity, Unicode NFC, anti-leakage, and CPU/RAM resource tests.

Bilingual summary / Tóm tắt song ngữ:
- EN: Verifies JSON/JSONL/CSV validity, Unicode NFC normalization, zero dev/test leakage,
  zero duplicate IDs, provenance invariants, and low-RAM CPU execution bounds (<1024 MB RSS).
- VI: Xác minh tính hợp lệ JSON/JSONL/CSV, chuẩn hóa Unicode NFC, không rò rỉ dev/test,
  không trùng ID, tính truy xuất nguồn gốc và giới hạn RAM CPU (<1024 MB RSS).
"""

from __future__ import annotations

import csv
import json
import os
import unicodedata
from pathlib import Path

import psutil

from src.adaptive_rag import AdaptiveLegalEngine
from src.integrity import contains_mojibake

ROOT = Path(__file__).resolve().parents[1]


def _is_nfc(text: str) -> bool:
    return text == unicodedata.normalize("NFC", text)


def test_golden_qa_integrity_nfc_and_zero_leakage() -> None:
    qa_path = ROOT / "Datasat_in_my_RAG" / "golden_qa.json"
    data = json.loads(qa_path.read_text(encoding="utf-8"))
    items = data["items"]
    assert len(items) == 120

    qids = [item["qid"] for item in items]
    assert len(qids) == len(set(qids)), "Duplicate qid found in golden_qa.json"

    dev_qs = {item["question"].strip().casefold() for item in items if item["split"] == "dev"}
    test_qs = {item["question"].strip().casefold() for item in items if item["split"] == "test"}
    assert len(dev_qs) == 30
    assert len(test_qs) == 90
    assert dev_qs.isdisjoint(test_qs), "Train/Dev vs Test exact question leakage detected"

    for item in items:
        assert _is_nfc(item["question"]), f"Non-NFC question: {item['qid']}"
        assert _is_nfc(item["expected_rubric"]), f"Non-NFC rubric: {item['qid']}"
        assert not contains_mojibake(item["question"]), f"Mojibake in question: {item['qid']}"
        if item["hop_type"] == "out_of_scope":
            assert item["gold_articles"] == []
        else:
            assert len(item["gold_articles"]) >= 1


def test_research_corpus_integrity_and_gold_coverage() -> None:
    corp_path = ROOT / "results" / "benchmarks" / "paper_regulens_corpus.jsonl"
    chunks = [json.loads(ln) for ln in corp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(chunks) == 250

    cids = [c["chunk_id"] for c in chunks]
    akeys = {c["article_key"] for c in chunks}
    assert len(cids) == len(set(cids)), "Duplicate chunk_id in research corpus"

    for c in chunks:
        assert str(c.get("text", "")).strip(), f"Empty text in {c['chunk_id']}"
        assert _is_nfc(c["text"]), f"Non-NFC chunk text: {c['chunk_id']}"

    qa = json.loads((ROOT / "Datasat_in_my_RAG" / "golden_qa.json").read_text(encoding="utf-8"))["items"]
    for item in qa:
        for g in item["gold_articles"]:
            assert g in akeys, f"Gold article {g} from {item['qid']} missing in research corpus"


def test_compliance_15_plus_6_test_suite_files_and_nfc() -> None:
    gt = json.loads((ROOT / "ground_truth.json").read_text(encoding="utf-8"))
    assert len(gt["primary_tests"]) == 15
    assert len(gt["holdout_tests"]) == 6

    seen_ids: set[str] = set()
    for entry in gt["primary_tests"] + gt["holdout_tests"]:
        tid = entry["test_id"]
        assert tid not in seen_ids
        seen_ids.add(tid)
        fpath = ROOT / entry["file"]
        assert fpath.exists(), f"Missing compliance test file: {entry['file']}"
        txt = fpath.read_text(encoding="utf-8")
        assert txt.strip()
        assert _is_nfc(txt), f"Non-NFC compliance test file: {entry['file']}"


def test_audited_benchmark_csv_tables_parse_cleanly() -> None:
    expected_csvs = {
        "test_results.csv": 21,
        "benchmark_results.csv": 4,
        "experiments/audited_v2/domain_retrieval_test90.csv": 10,
        "experiments/audited_v2/domain_e2e_summary.csv": 10,
        "experiments/audited_v2/ablation_test90.csv": 8,
        "experiments/audited_v2/cross_domain_retrieval_4ds.csv": 11,
    }
    for rel_path, expected_rows in expected_csvs.items():
        path = ROOT / rel_path
        assert path.exists(), f"Missing benchmark CSV: {rel_path}"
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == expected_rows, f"Unexpected row count in {rel_path}: {len(rows)} != {expected_rows}"


def test_cpu_memory_budget_for_adaptive_engine() -> None:
    proc = psutil.Process(os.getpid())
    engine = AdaptiveLegalEngine(use_dense=False)
    ev, latency_ms = engine.retrieve("Thử việc tối đa bao nhiêu ngày đối với trình độ đại học?", top_k=5)
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    assert len(ev) == 5
    assert latency_ms < 500.0
    assert rss_mb < 1024.0, f"Excessive CPU RSS footprint for lexical/graph engine: {rss_mb:.1f} MB"
